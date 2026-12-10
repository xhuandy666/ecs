"""Shared-bank ECS reference runner for LoRA-adapted classification.

Configure a labeled train, validation, and held-out test split. Construction
and selection use validation data. The runner evaluates the selected alpha on
test. Set num_labels to the number of zero-based classes.
Choose the layer and K on development data before reporting test results.
The optional SADI-HEAD baseline uses its attention-head intervention hook.

This is a configurable implementation. Historical adapters, run manifests,
and all PEFT/backbone configurations needed for the paper tables are separate.

The experiment settings are unassigned declarations. Fill in the settings
used by your task in the source before running the script.
"""
import os
import glob
import csv
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import logging
import numpy as np
from typing import Optional, Tuple, Dict, Any, List

from datasets import load_dataset, DatasetDict, Value
from sklearn.metrics import accuracy_score, f1_score
from sklearn.cluster import KMeans

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from peft import LoraConfig, get_peft_model, TaskType, PeftModel, prepare_model_for_kbit_training
from torch.utils.data import DataLoader

try:
    from transformers import BitsAndBytesConfig
    HAVE_BNB = True
except Exception:
    HAVE_BNB = False

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Experiment settings. Fill in the declarations for the selected task and method.
model_name_or_path: str
dataset_dir: Optional[str]  # Optional local dataset directory
output_dir: str
theta_path: str
dataset_name: Optional[str]  # Deprecated; prefer hf_dataset_name
hf_dataset_name: Optional[str]  # e.g., "SetFit/cola"
hf_dataset_config: Optional[str]
max_len: int
seed: int
num_train_epochs: int
load_in_4bit: bool
per_device_train_batch_size: int
per_device_eval_batch_size: int
gradient_accumulation_steps: int
warmup_ratio: float
weight_decay: float
logging_steps: int
learning_rate: float
alpha_override: Optional[float]
layer_override: int
skip_training: bool  # Load an existing adapter when enabled.
resume_checkpoint: Optional[str]  # Optional checkpoint directory; None defaults to output_dir
alpha_grid: List[float]  # Candidate alphas for steering grid search
steering_methods_to_run: List[str]
movement_export_enabled: bool  # When True, export a before/after hidden-state movement file for the chosen method/alpha/split
movement_export_method: str
movement_export_alpha: float
movement_export_split: str
movement_export_path: Optional[str]  # Optional explicit path; defaults to output_dir/movement_<split>_<method>_alpha_<...>.npz
movement_export_include_texts: bool
error_correction_preferred_split: str  # Prefer computing ECQ-style metrics on test; fall back to validation if test is unavailable
error_correction_best_csv_name: str
error_correction_all_csv_name: str
normalize_single_vector_baselines: bool
meanshift_reference_mode: str  # {"class_difference", "class_vs_all"}
# CivilComments options (used when dataset_name points to google/civil_comments)
civil_label_threshold: float  # Threshold for binarizing toxicity scores into labels

# Mean-shift automation settings
reuse_steering_artifacts: bool
auto_prepare: bool  # Automatically trigger training/extraction when assets are missing
theta_split: str  # Split used when only one source is available
theta_pooling: str  # Pooling strategy when building activations
theta_max_batches: Optional[int]  # Optional cap on batches per split during theta extraction
theta_batch_size: int  # Batch size used during theta extraction
theta_alpha_for_save: float  # Default alpha stored alongside the extracted theta
validation_ratio_if_missing: float  # Split this fraction of train as validation when missing
train_subsample_ratio: Optional[float]  # Randomly keep this fraction of the training set to cut training time
validation_subsample_ratio: Optional[float]  # Optionally keep only this fraction of the validation split
test_subsample_ratio: Optional[float]  # Optionally keep only this fraction of the test split
TEXT_COLUMN_CANDIDATES = [
    "question",
    "question1",
    "sentence",
    "text",
    "sentence1",
    "text1",
    "text2",
    "content",
    "review",
    "comment",
    "document",
]
TEXT_PAIR_COLUMN_CANDIDATES = [
    "sentence",
    "question",
    "text",
    "text1",
    "sentence1",
    "text2",
    "sentence2",
    "hypothesis",
    "premise",
    "question2",
    "passage",
]
text_column_hint: Optional[str]
text_pair_column_hint: Optional[str]

# Cluster-based multi-head mean-shift options
theta_source_splits: List[str]  # Splits used to collect error activations when available
cluster_k: int  # Default number of clusters for error activations
cluster_temperature: float  # Softmax temperature when routing vectors at inference time
cluster_random_state: int  # Random state forwarded to KMeans for reproducibility
cluster_max_error_samples: Optional[int]  # Optionally subsample error activations to this many rows
cluster_n_init: int  # How many times KMeans is initialized
random_split_k: int  # Random-partition control: split error activations into this many groups
random_split_random_state: int  # Random state used by the random-partition control
matched_validation_random_state: int  # Random state used when sampling validation examples to match the error count

# AUSteer configuration
# This is a task-adapted seq-cls implementation aligned to the official AU-screening idea:
# 1) compute signed per-unit momentum from balanced label-contrast pairs
# 2) keep only the top-k atomic units
# 3) apply multiplicative steering x <- x + alpha * m * x on the selected units
austeer_topk: int
austeer_pair_random_state: int
austeer_max_pairs: int

# SADI-HEAD configuration
# Task-adapted SADI-HEAD follows the paper/code core: select task-relevant attention
# heads from contrastive activations, then dynamically scale the current input's own
# selected head activations at inference time.
sadi_head_topk: int
sadi_head_max_pairs: int
sadi_head_pair_random_state: int
sadi_head_pooling: str
sadi_head_score_mode: str  # {"positive", "absolute"}; official code uses positive max heads.
sadi_head_layer_indices: Optional[List[int]]
SADI_HEAD_SITE = "attention_o_proj_input"

# Mean-shift intervention site configuration
# - block_input: pre-hook on the transformer block (residual stream entering the block)
# - block_output: forward hook on the transformer block output
# - post_attn_residual: pre-hook on the post-attn layernorm input (residual stream after attention + skip)
# - post_mlp_residual: alias of block_output for LLaMA-style blocks (residual stream after MLP + skip)
intervention_site: str
INTERVENTION_SITES = {
    "block_input",
    "block_output",
    "post_attn_residual",
    "post_mlp_residual",
}

# Mean-shift application strategy (where/which tokens to modify)
# - all_tokens: add shift to every token position
# - non_pad_tokens: add shift only where attention_mask == 1
# - mean_masked: distribute shift across non-pad tokens (shift / #tokens) * mask
# - last_token: add shift only to the last non-pad token
token_injection_mode: str
TOKEN_INJECTION_MODES = {
    "all_tokens",
    "non_pad_tokens",
    "mean_masked",
    "last_token",
}

# Multi-layer steering: apply the same clustered vectors at multiple layers relative to the base layer.
# Example: [-1, 0, 1] applies steering at previous/current/next layer.
steering_layer_offsets: List[int]

# Routing controls used to test whether sample-adaptive soft routing is necessary.
# - soft: weight directions by cosine similarity and softmax
# - hard: route each sample to the nearest single cluster direction
# - uniform: ignore the sample and average all cluster directions equally
ROUTING_MODES = {"soft", "hard", "uniform"}
SHARED_CLUSTER_ARTIFACT_METHODS = {"ours", "hard_routing", "uniform_average"}
ROUTING_METHOD_TO_MODE = {
    "ours": "soft",
    "hard_routing": "hard",
    "uniform_average": "uniform",
    "validation_samples_matched": "soft",
    "all_samples_clustering": "soft",
}
ROUTING_METHOD_ALIASES = {
    "soft_routing": "ours",
}

# ActAdd configuration
# If provided, these prompt pairs override the built-in task prompt library.
actadd_prompt_pairs: Optional[List[Tuple[str, str]]]  # Example: [("This text is positive.", "This text is negative.")]

num_labels: int
lora_r: int
lora_alpha: int
lora_dropout: float
lora_bias: str
target_modules: List[str]
pad_to_multiple_of: Optional[int]
save_total_limit: Optional[int]
optimizer: str
group_by_length: bool
dataloader_num_workers: int
gradient_checkpointing: bool
bnb_4bit_quant_type: str
bnb_4bit_use_double_quant: bool

ACTADD_PROMPT_LIBRARY = {
    "cola": [
        ("This sentence is grammatically acceptable.", "This sentence is grammatically unacceptable."),
        ("The sentence is valid English.", "The sentence is invalid English."),
        ("This is a well-formed sentence.", "This is a malformed sentence."),
    ],
    "sst2": [
        ("This review expresses positive sentiment.", "This review expresses negative sentiment."),
        ("The sentiment is positive.", "The sentiment is negative."),
        ("This text is favorable.", "This text is unfavorable."),
    ],
    "imdb": [
        ("This movie review is positive.", "This movie review is negative."),
        ("The review praises the movie.", "The review criticizes the movie."),
        ("This text conveys approval.", "This text conveys disapproval."),
    ],
    "rte": [
        ("The premise entails the hypothesis.", "The premise does not entail the hypothesis."),
        ("The hypothesis follows from the premise.", "The hypothesis does not follow from the premise."),
        ("Entailment holds between the two sentences.", "Entailment does not hold between the two sentences."),
    ],
    "mrpc": [
        ("These two sentences are paraphrases.", "These two sentences are not paraphrases."),
        ("Both sentences express the same meaning.", "The two sentences express different meanings."),
        ("The sentence pair is semantically equivalent.", "The sentence pair is not semantically equivalent."),
    ],
    "qqp": [
        ("These two questions are duplicates.", "These two questions are not duplicates."),
        ("The questions ask the same thing.", "The questions ask different things."),
        ("The question pair is paraphrastic.", "The question pair is not paraphrastic."),
    ],
    "hate": [
        ("This tweet is hateful.", "This tweet is not hateful."),
        ("The text expresses hate.", "The text does not express hate."),
        ("This post attacks a protected group.", "This post does not attack a protected group."),
    ],
    "offensive": [
        ("This tweet is offensive.", "This tweet is not offensive."),
        ("The text contains offensive language.", "The text does not contain offensive language."),
        ("This post is insulting.", "This post is not insulting."),
    ],
    "irony": [
        ("This tweet is ironic.", "This tweet is not ironic."),
        ("The statement is sarcastic.", "The statement is literal."),
        ("This text expresses irony.", "This text is straightforward and literal."),
    ],
}


# -----------------------------
#
# -----------------------------
def set_all_seeds(seed: int):
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_local_dataset(dataset_dir: str) -> Optional[DatasetDict]:
    """Try to load a DatasetDict from local files (CSV/Arrow/HF disk)."""
    import pandas as pd
    from datasets import Dataset, load_from_disk

    def maybe(path: Optional[str]) -> Optional[str]:
        return path if path and os.path.exists(path) else None

    def normalize(ds: DatasetDict) -> DatasetDict:
        if "labels" in ds["train"].column_names and "label" not in ds["train"].column_names:
            ds = ds.rename_column("labels", "label")
        return ds

    if dataset_dir and os.path.isdir(dataset_dir):
        try:
            ds_disk = DatasetDict.load_from_disk(dataset_dir)
            return normalize(ds_disk)
        except Exception:
            pass
        try:
            loaded = load_from_disk(dataset_dir)
            if isinstance(loaded, DatasetDict):
                return normalize(loaded)
        except Exception:
            pass

    patterns = {
        "train": ["train.arrow"],
        "validation": ["validation.arrow", "dev.arrow"],
        "test": ["test.arrow"],
    }
    data_files = {}
    for split, names in patterns.items():
        for name in names:
            path = maybe(os.path.join(dataset_dir, name)) if dataset_dir else None
            if path:
                data_files[split] = [path]
                break
        if split not in data_files and dataset_dir:
            matches = sorted(glob.glob(os.path.join(dataset_dir, f"*{split}*.arrow")))
            if matches:
                data_files[split] = matches
    if "train" in data_files:
        try:
            ds_arrow = DatasetDict(load_dataset("arrow", data_files=data_files))
            return normalize(ds_arrow)
        except Exception as exc:
            logger.warning("Failed to load local Arrow dataset: %s", exc)

    train_fp = maybe(os.path.join(dataset_dir, "train.csv")) if dataset_dir else None
    val_fp = maybe(os.path.join(dataset_dir, "validation.csv")) if dataset_dir else None
    if (not val_fp) and dataset_dir:
        val_fp = maybe(os.path.join(dataset_dir, "dev.csv"))
    test_fp = maybe(os.path.join(dataset_dir, "test.csv")) if dataset_dir else None
    if train_fp and val_fp and test_fp:
        def load_csv(path: str):
            df = pd.read_csv(path)
            text_col = next((c for c in TEXT_COLUMN_CANDIDATES if c in df.columns), None)
            if text_col is None:
                raise AssertionError(f"{path} must contain one of {TEXT_COLUMN_CANDIDATES} as text column")
            if "label" in df.columns:
                label_col = "label"
            elif "labels" in df.columns:
                label_col = "labels"
            else:
                raise AssertionError(f"{path} must contain a 'label' or 'labels' column")
            df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
            return Dataset.from_pandas(df, preserve_index=False)
        try:
            return DatasetDict({
                "train": load_csv(train_fp),
                "validation": load_csv(val_fp),
                "test": load_csv(test_fp),
            })
        except Exception as exc:
            logger.warning("Failed to load CSV dataset: %s", exc)

    return None


def resolve_text_columns(
    dataset: DatasetDict,
    primary_hint: Optional[str] = None,
    pair_hint: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    columns = list(dataset["train"].column_names)

    primary = None
    if primary_hint is not None and primary_hint in columns:
        primary = primary_hint
    else:
        for name in TEXT_COLUMN_CANDIDATES:
            if name in columns:
                primary = name
                break
    if primary is None:
        raise ValueError(
            f"Dataset must contain one of {TEXT_COLUMN_CANDIDATES} as the primary text column"
        )

    pair = None
    if pair_hint is not None and pair_hint in columns and pair_hint != primary:
        pair = pair_hint
    else:
        for name in TEXT_PAIR_COLUMN_CANDIDATES:
            if name in columns and name != primary:
                pair = name
                break

    return primary, pair


def load_task_dataset(
    dataset_dir: str,
    seed_for_split: int,
    validation_ratio: float,
    hf_name: Optional[str],
    hf_config: Optional[str],
) -> DatasetDict:
    ds = None
    if dataset_dir and os.path.isdir(dataset_dir):
        ds = find_local_dataset(dataset_dir)
        if ds is not None:
            logger.info("Loaded dataset from %s", dataset_dir)
    if ds is None:
        if hf_name is None:
            raise ValueError(
                "hf_dataset_name must be provided when local dataset is unavailable"
            )
        if hf_config:
            logger.info("Loading dataset '%s/%s' from HuggingFace hub", hf_name, hf_config)
            ds = load_dataset(hf_name, hf_config)
        else:
            logger.info("Loading dataset '%s' from HuggingFace hub", hf_name)
            ds = load_dataset(hf_name)

    if not isinstance(ds, DatasetDict):
        raise TypeError("Expected a DatasetDict after loading dataset")

    if "labels" in ds["train"].column_names and "label" not in ds["train"].column_names:
        ds = ds.rename_column("labels", "label")
    if "label" not in ds["train"].column_names and "answer" in ds["train"].column_names:
        logger.info("Renaming dataset column 'answer' to 'label' for compatibility.")
        ds = ds.rename_column("answer", "label")

    label_feature = ds["train"].features.get("label") if hasattr(ds["train"], "features") else None
    if isinstance(label_feature, Value) and label_feature.dtype == "bool":
        logger.info("Casting boolean labels to integers for compatibility with cross-entropy loss.")
        ds = ds.cast_column("label", Value("int64"))

    if "validation" not in ds:
        logger.info(
            "Validation split not found; sampling %.0f%% of train as validation.",
            validation_ratio * 100,
        )
        split_obj = ds["train"].train_test_split(test_size=validation_ratio, seed=seed_for_split)
        if "test" in ds:
            ds = DatasetDict(
                {
                    "train": split_obj["train"],
                    "validation": split_obj["test"],
                    "test": ds["test"],
                }
            )
        else:
            ds = DatasetDict(
                {
                    "train": split_obj["train"],
                    "validation": split_obj["test"],
                }
            )
    return ds


def load_civil_comments_dataset(dataset_dir: Optional[str], threshold: float) -> DatasetDict:
    """Load google/civil_comments and convert toxicity scores into binary labels."""
    ds = None
    if dataset_dir and os.path.isdir(dataset_dir):
        ds = find_local_dataset(dataset_dir)
        if ds is not None:
            logger.info("Loaded dataset from %s", dataset_dir)
    if ds is None:
        logger.info("Loading dataset 'google/civil_comments' from HuggingFace hub")
        ds = load_dataset("google/civil_comments")

    if "label" in ds["train"].column_names:
        return ds

    def _convert(batch):
        arr = np.asarray(batch["toxicity"], dtype=np.float32)
        labels = (arr >= threshold).astype(np.int64).tolist()
        return {"label": labels}

    columns_to_remove = [c for c in ds["train"].column_names if c not in ("text", "toxicity")]
    ds_bin = ds.map(
        _convert,
        batched=True,
        remove_columns=columns_to_remove,
    )
    return ds_bin


def build_tokenizer(model_path: str) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    # LLaMA           pad token       pad     eos
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenize_function(
    examples,
    tokenizer: AutoTokenizer,
    max_len: int,
    text_column: str,
    text_pair_column: Optional[str] = None,
):
    if text_pair_column is not None:
        return tokenizer(
            examples[text_column],
            examples[text_pair_column],
            truncation=True,
            max_length=max_len,
        )
    return tokenizer(examples[text_column], truncation=True, max_length=max_len)


def _compose_text(example: Dict[str, Any], text_column: str, text_pair_column: Optional[str]) -> str:
    text_a = str(example.get(text_column, ""))
    if text_pair_column is None:
        return text_a
    text_b = str(example.get(text_pair_column, ""))
    return f"{text_a} [SEP] {text_b}"


def _add_sample_ids(dataset: DatasetDict) -> DatasetDict:
    out = {}
    for split_name, split_ds in dataset.items():
        out[split_name] = split_ds.map(
            lambda _example, idx: {"sample_id": idx},
            with_indices=True,
        )
    return DatasetDict(out)


def _alpha_matches(lhs: Any, rhs: Any, atol: float = 1e-8) -> bool:
    try:
        return abs(float(lhs) - float(rhs)) <= float(atol)
    except (TypeError, ValueError):
        return str(lhs) == str(rhs)


def _format_alpha_tag(alpha_value: Any) -> str:
    text = str(alpha_value).strip()
    text = text.replace("-", "neg")
    text = text.replace(".", "p")
    text = text.replace("+", "")
    return text


def _default_movement_export_path(
    base_output_dir: str,
    split_name: str,
    method: str,
    alpha_value: Any,
) -> str:
    filename = f"movement_{split_name}_{method}_alpha_{_format_alpha_tag(alpha_value)}.npz"
    return os.path.join(base_output_dir, filename)


def _save_movement_payload(path_value: str, payload: Dict[str, Any]) -> str:
    dirpath = os.path.dirname(path_value)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    suffix = os.path.splitext(path_value)[1].lower()
    if suffix == ".npz":
        np.savez_compressed(path_value, **payload)
        return path_value
    if suffix in {".pt", ".pth"}:
        torch.save(payload, path_value)
        return path_value
    raise ValueError(f"movement_export_path must end with .npz, .pt, or .pth, got: {path_value}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1": f1}


def compute_metrics_from_predictions(labels, preds) -> Dict[str, float]:
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": float(acc), "f1": float(f1)}


def _choose_error_correction_split_name(dataset_splits: DatasetDict, preferred_split: str = "test") -> Optional[str]:
    preferred = str(preferred_split or "test").strip().lower()
    candidates: List[str] = []
    if preferred == "validation":
        candidates = ["validation", "test"]
    else:
        candidates = ["test", "validation"]

    for split_name in candidates:
        split_ds = dataset_splits.get(split_name)
        if split_ds is None:
            continue
        if "label" not in split_ds.column_names:
            continue
        if len(split_ds) == 0:
            continue
        return split_name
    return None


def _summary_split_key(split_name: Optional[str]) -> Optional[str]:
    if split_name is None:
        return None
    if split_name == "validation":
        return "valid"
    if split_name == "test":
        return "test"
    return split_name


def _safe_divide(numerator: int, denominator: int) -> Optional[float]:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _compute_error_correction_metrics(
    reference_eval: Dict[str, Any],
    steered_eval: Dict[str, Any],
    split_name: str,
) -> Dict[str, Any]:
    ref_labels = np.asarray(reference_eval["labels"])
    ref_preds = np.asarray(reference_eval["preds"])
    steered_labels = np.asarray(steered_eval["labels"])
    steered_preds = np.asarray(steered_eval["preds"])

    if ref_labels.shape != steered_labels.shape or not np.array_equal(ref_labels, steered_labels):
        raise ValueError(f"Reference and steered labels do not align for split='{split_name}'")
    if ref_preds.shape != steered_preds.shape:
        raise ValueError(f"Reference and steered predictions do not align for split='{split_name}'")

    reference_correct = ref_preds == ref_labels
    steered_correct = steered_preds == steered_labels

    w_to_r = int(np.logical_and(~reference_correct, steered_correct).sum())
    r_to_w = int(np.logical_and(reference_correct, ~steered_correct).sum())
    w_to_w = int(np.logical_and(~reference_correct, ~steered_correct).sum())
    r_to_r = int(np.logical_and(reference_correct, steered_correct).sum())

    w0 = int((~reference_correct).sum())
    r0 = int(reference_correct.sum())

    cr = _safe_divide(w_to_r, w0)
    fr = _safe_divide(r_to_w, r0)
    cp = _safe_divide(w_to_r, w_to_r + r_to_w)
    ecq = None if cr is None or fr is None else float(cr - fr)

    ref_metrics = reference_eval.get("metrics") or compute_metrics_from_predictions(ref_labels, ref_preds)
    steered_metrics = steered_eval.get("metrics") or compute_metrics_from_predictions(steered_labels, steered_preds)
    steered_accuracy = steered_metrics.get("accuracy")
    steered_f1 = steered_metrics.get("f1")
    ref_accuracy = ref_metrics.get("accuracy")
    ref_f1 = ref_metrics.get("f1")

    return {
        "split": split_name,
        "W0": w0,
        "R0": r0,
        "W->R": w_to_r,
        "R->W": r_to_w,
        "W->W": w_to_w,
        "R->R": r_to_r,
        "CR": cr,
        "FR": fr,
        "CP": cp,
        "ECQ": ecq,
        "accuracy": steered_accuracy,
        "f1": steered_f1,
        "baseline_accuracy": ref_accuracy,
        "baseline_f1": ref_f1,
        "delta_accuracy": None if steered_accuracy is None or ref_accuracy is None else float(steered_accuracy - ref_accuracy),
        "delta_f1": None if steered_f1 is None or ref_f1 is None else float(steered_f1 - ref_f1),
        "num_changed_predictions": int((ref_preds != steered_preds).sum()),
        "num_samples": int(ref_labels.shape[0]),
    }


def _alpha_sort_key(alpha_value: Any) -> Tuple[float, str]:
    try:
        parsed = float(alpha_value)
        return (abs(parsed), f"{parsed:.12g}")
    except (TypeError, ValueError):
        return (float("inf"), str(alpha_value))


def _select_best_error_correction_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best_by_method: Dict[str, Dict[str, Any]] = {}
    method_order: List[str] = []
    for row in rows:
        method = str(row.get("method"))
        if method not in method_order:
            method_order.append(method)
        current = best_by_method.get(method)
        row_acc = row.get("accuracy")
        if row_acc is None:
            continue
        if current is None:
            best_by_method[method] = row
            continue

        current_acc = current.get("accuracy")
        if current_acc is None or float(row_acc) > float(current_acc):
            best_by_method[method] = row
            continue
        if float(row_acc) == float(current_acc):
            if _alpha_sort_key(row.get("alpha")) < _alpha_sort_key(current.get("alpha")):
                best_by_method[method] = row

    return [best_by_method[key] for key in method_order if key in best_by_method]


def _write_error_correction_csv(path_value: str, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "method",
        "alpha",
        "split",
        "accuracy",
        "f1",
        "baseline_accuracy",
        "baseline_f1",
        "delta_accuracy",
        "delta_f1",
        "W0",
        "R0",
        "W->R",
        "R->W",
        "W->W",
        "R->R",
        "CR",
        "FR",
        "CP",
        "ECQ",
        "num_changed_predictions",
        "num_samples",
    ]
    with open(path_value, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _validate_steering_methods(methods: List[str]) -> List[str]:
    allowed = {
        "ours",
        "hard_routing",
        "uniform_average",
        "validation_samples_matched",
        "all_samples_clustering",
        "random_split",
        "meanshift",
        "caa",
        "actadd",
        "austeer",
        "sadi_head",
    }
    validated = []
    for method in methods:
        method_lc = str(method).strip().lower()
        method_lc = ROUTING_METHOD_ALIASES.get(method_lc, method_lc)
        if method_lc not in allowed:
            raise ValueError(f"Unknown steering method '{method}'. Must be one of {sorted(allowed)}")
        if method_lc not in validated:
            validated.append(method_lc)
    if not validated:
        raise ValueError("steering_methods_to_run must contain at least one method")
    return validated


def _validate_movement_export_method(method: str) -> str:
    return _validate_steering_methods([method])[0]


def _validate_routing_mode(mode: str) -> str:
    if mode not in ROUTING_MODES:
        raise ValueError(f"Unknown routing_mode='{mode}'. Must be one of {sorted(ROUTING_MODES)}")
    return mode


def _normalize_vector_rows(vectors: torch.Tensor) -> torch.Tensor:
    norms = vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return vectors / norms


def _subsample_split(ds: DatasetDict, split_name: str, ratio: Optional[float], seed_value: int) -> DatasetDict:
    if ratio is None:
        return ds
    try:
        ratio_value = float(ratio)
    except (TypeError, ValueError):
        raise ValueError(f"{split_name}_subsample_ratio must be a float in (0, 1], got {ratio!r}")

    if split_name not in ds:
        logger.warning("Requested subsampling for missing split '%s'; skipping.", split_name)
        return ds
    if ratio_value <= 0.0 or ratio_value > 1.0:
        raise ValueError(f"{split_name}_subsample_ratio must be in (0, 1], got {ratio_value}")
    if ratio_value >= 1.0:
        logger.info("Keeping full '%s' split (ratio=%.3f).", split_name, ratio_value)
        return ds

    split_ds = ds[split_name]
    original_len = len(split_ds)
    if original_len == 0:
        logger.warning("Split '%s' is empty; cannot subsample.", split_name)
        return ds

    sampling_mode = "shuffle"
    try:
        if "label" in split_ds.column_names:
            sampled = split_ds.train_test_split(
                train_size=ratio_value,
                seed=seed_value,
                stratify_by_column="label",
            )["train"]
            sampling_mode = "stratified"
        else:
            raise KeyError("label column is unavailable for stratified subsampling")
    except Exception as exc:
        keep = max(1, int(round(original_len * ratio_value)))
        sampled = split_ds.shuffle(seed=seed_value).select(range(keep))
        sampling_mode = f"shuffle_fallback ({exc})"

    ds[split_name] = sampled
    logger.info(
        "Subsampled %s split from %d to %d samples (ratio=%.3f, mode=%s)",
        split_name,
        original_len,
        len(ds[split_name]),
        ratio_value,
        sampling_mode,
    )
    return ds


def _artifact_path_for_method(base_path: str, method: str) -> str:
    if method == "ours":
        return base_path
    root, ext = os.path.splitext(base_path)
    if not ext:
        ext = ".pt"
    return f"{root}_{method}{ext}"


def _infer_dataset_keys(
    dataset_dir: Optional[str],
    hf_name: Optional[str],
    hf_config: Optional[str],
    deprecated_name: Optional[str] = None,
) -> List[str]:
    raw_items = []
    for item in [hf_name, hf_config, deprecated_name]:
        if item:
            raw_items.append(str(item))
    if dataset_dir:
        raw_items.append(os.path.basename(os.path.normpath(dataset_dir)))

    keys = []
    for item in raw_items:
        lowered = item.lower()
        variants = {
            lowered,
            lowered.replace("-", "_"),
            lowered.replace("_", "-"),
        }
        for sep in ["/", "\\", "-", "_"]:
            parts = [part for part in lowered.split(sep) if part]
            variants.update(parts)
        for variant in variants:
            if variant and variant not in keys:
                keys.append(variant)
    return keys


def _infer_label_names(dataset: DatasetDict, num_labels: int) -> List[str]:
    label_feature = dataset["train"].features.get("label") if hasattr(dataset["train"], "features") else None
    names = list(getattr(label_feature, "names", []) or [])
    if names and len(names) >= num_labels:
        return [str(names[idx]) for idx in range(num_labels)]
    return [f"class_{idx}" for idx in range(num_labels)]


def _resolve_actadd_prompt_pairs(
    dataset_keys: List[str],
    label_names: List[str],
) -> List[Tuple[str, str]]:
    if actadd_prompt_pairs:
        resolved = []
        for pair in actadd_prompt_pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("actadd_prompt_pairs must be a list of (positive_prompt, negative_prompt) pairs")
            resolved.append((str(pair[0]), str(pair[1])))
        return resolved

    for key in dataset_keys:
        if key in ACTADD_PROMPT_LIBRARY:
            return ACTADD_PROMPT_LIBRARY[key]

    pos_label = label_names[1] if len(label_names) > 1 else "class 1"
    neg_label = label_names[0] if len(label_names) > 0 else "class 0"
    logger.warning(
        "Falling back to generic ActAdd prompts because no prompt library entry matched dataset keys=%s",
        dataset_keys,
    )
    return [
        (f"This example belongs to {pos_label}.", f"This example belongs to {neg_label}."),
        (f"The correct label is {pos_label}.", f"The correct label is {neg_label}."),
        (f"This input should be classified as {pos_label}.", f"This input should be classified as {neg_label}."),
    ]


def get_bnb_config(load_4bit: bool):
    if not HAVE_BNB:
        return None
    if not load_4bit:
        return None
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16,
    )
    return bnb_config


def adapter_available(path: Optional[str]) -> bool:
    """Check whether the given directory contains LoRA adapter weights."""
    if not path or not os.path.isdir(path):
        return False
    marker_files = [
        "adapter_config.json",
        "adapter_model.bin",
        "adapter_model.safetensors",
    ]
    for name in marker_files:
        if os.path.isfile(os.path.join(path, name)):
            return True
    return False


def _pool_hidden_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == 'mean_non_pad':
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (hidden_states * mask).sum(dim=1) / denom
    elif pooling == 'last':
        idx = attention_mask.sum(dim=1).long().clamp(min=1) - 1
        return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), idx, :]
    else:
        raise ValueError(f"Unknown pooling mode: {pooling}")


def _resolve_sadi_head_pooling(pooling: str) -> str:
    normalized = str(pooling).strip().lower()
    if normalized in {"last", "last_token"}:
        return "last"
    if normalized in {"mean", "mean_non_pad"}:
        return "mean_non_pad"
    raise ValueError("sadi_head_pooling must be one of {'last_token', 'last', 'mean_non_pad', 'mean'}")


def _resolve_attention_o_proj(model, layer_idx: int) -> nn.Module:
    block_list = resolve_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(block_list):
        raise IndexError(f"layer_idx={layer_idx} out of range [0,{len(block_list)-1}]")
    block = block_list[layer_idx]
    attn = _getattr_any(block, ["self_attn", "attention", "attn", "self_attention"])
    if attn is None or not isinstance(attn, nn.Module):
        raise AttributeError(f"Could not resolve attention module at layer {layer_idx}")
    o_proj = _getattr_any(attn, ["o_proj", "out_proj", "dense", "c_proj"])
    if o_proj is None or not isinstance(o_proj, nn.Module):
        raise AttributeError(f"Could not resolve attention output projection at layer {layer_idx}")
    return o_proj


def _infer_attention_head_shape(model) -> Tuple[int, int]:
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "base_model"):
        config = getattr(model.base_model, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    num_heads = getattr(config, "num_attention_heads", None)
    if hidden_size is None or num_heads is None:
        raise ValueError("SADI-HEAD requires model.config.hidden_size and model.config.num_attention_heads")
    hidden_size = int(hidden_size)
    num_heads = int(num_heads)
    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size={hidden_size} is not divisible by num_attention_heads={num_heads}")
    return num_heads, hidden_size // num_heads


def _resolve_sadi_head_layers(model, layer_indices: Optional[List[int]]) -> List[int]:
    depth = len(resolve_model_layers(model))
    if layer_indices is None:
        return list(range(depth))
    if not isinstance(layer_indices, (list, tuple)) or not layer_indices:
        raise ValueError("sadi_head_layer_indices must be None or a non-empty list/tuple")
    resolved: List[int] = []
    for layer_idx in layer_indices:
        idx = int(layer_idx)
        if idx < 0 or idx >= depth:
            raise IndexError(f"SADI-HEAD layer index {idx} out of range [0,{depth - 1}]")
        if idx not in resolved:
            resolved.append(idx)
    return resolved


def _pool_head_activations(head_acts: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    pooling = _resolve_sadi_head_pooling(pooling)
    if pooling == "last":
        idx = attention_mask.sum(dim=1).long().clamp(min=1) - 1
        return head_acts[torch.arange(head_acts.size(0), device=head_acts.device), idx, :, :]
    mask = attention_mask.unsqueeze(-1).unsqueeze(-1).to(head_acts.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (head_acts * mask).sum(dim=1) / denom


def _validate_intervention_site(site: str) -> str:
    if site not in INTERVENTION_SITES:
        raise ValueError(f"Unknown intervention_site='{site}'. Must be one of {sorted(INTERVENTION_SITES)}")
    return site


def _validate_token_injection_mode(mode: str) -> str:
    if mode not in TOKEN_INJECTION_MODES:
        raise ValueError(f"Unknown token_injection_mode='{mode}'. Must be one of {sorted(TOKEN_INJECTION_MODES)}")
    return mode


def _getattr_any(obj: Any, names: List[str]):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def resolve_intervention_module(model, layer_idx: int, site: str) -> Tuple[nn.Module, str]:
    """Return (module, hook_kind) for the requested intervention site.

    hook_kind is one of:
      - "pre": use register_forward_pre_hook and operate on inputs[0]
      - "post": use register_forward_hook and operate on output (or output[0] if tuple)
    """
    site = _validate_intervention_site(site)
    block_list = resolve_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(block_list):
        raise IndexError(f'layer_idx={layer_idx} out of range [0,{len(block_list)-1}]')

    target_block = block_list[layer_idx]

    if site == "block_input":
        return target_block, "pre"

    if site in ("block_output", "post_mlp_residual"):
        # For LLaMA-style blocks, the block output is the post-MLP residual stream.
        return target_block, "post"

    if site == "post_attn_residual":
        # We want the residual stream after attention + skip connection, which in many
        # pre-LN architectures is passed as input to the "post-attn" layernorm.
        ln = _getattr_any(target_block, ["post_attention_layernorm", "ln_2", "post_attn_layernorm", "ln2"])
        if ln is None or not isinstance(ln, nn.Module):
            raise AttributeError(
                "Could not resolve post-attn layernorm module for 'post_attn_residual' site. "
                "Tried attributes: post_attention_layernorm, ln_2, post_attn_layernorm, ln2"
            )
        return ln, "pre"

    raise AssertionError(f"Unreachable intervention site: {site}")


@torch.no_grad()
def collect_error_activations(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    batch_size: int,
    pooling: str,
    max_batches_per_split: Optional[int] = None,
):
    if not dataset_splits:
        raise ValueError('No dataset splits were provided for theta extraction')

    device = next(model.parameters()).device
    prev_return_dict = getattr(model.config, 'return_dict', True)
    model.config.return_dict = True
    model.eval()

    error_vectors: List[torch.Tensor] = []
    correct_sum = None
    correct_count = 0
    total_errors = 0
    total_batches = 0
    split_stats: Dict[str, Dict[str, int]] = {}

    capture: Dict[str, Optional[torch.Tensor]] = {"hs": None}
    module, hook_kind = resolve_intervention_module(model, layer_idx=layer_idx, site=site)

    def _extract_hidden_from_output(output_obj):
        hs = output_obj
        if not torch.is_tensor(hs):
            hs = hs[0]
        return hs

    def _pre_hook(_module, inputs):
        if not inputs:
            return
        if torch.is_tensor(inputs[0]):
            capture["hs"] = inputs[0]

    def _post_hook(_module, inputs, output):
        capture["hs"] = _extract_hidden_from_output(output)

    handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)

    try:
        for split_name, dataset_split in dataset_splits.items():
            dataloader = DataLoader(
                dataset_split,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collator,
                pin_memory=True,
            )
            batches = 0
            split_errors = 0
            split_correct = 0
            iterator = dataloader
            progress = None
            total_len = None
            if hasattr(dataloader, '__len__'):
                try:
                    total_len = len(dataloader)
                except TypeError:
                    total_len = None
            if max_batches_per_split is not None and total_len is not None:
                total_len = min(total_len, max_batches_per_split)
            if tqdm is not None:
                desc = f"Collect errors [{split_name}]"
                progress = tqdm(total=total_len, desc=desc, leave=False, dynamic_ncols=True)
            for batch in iterator:
                if max_batches_per_split is not None and batches >= max_batches_per_split:
                    break
                batches += 1
                total_batches += 1
                if progress is not None:
                    progress.update(1)

                capture["hs"] = None
                labels = batch.get('labels')
                if labels is None:
                    labels = batch.get('label')
                if labels is None:
                    raise ValueError('Batch is missing labels during error collection')
                labels = labels.to(device).long()

                attention_mask = batch.get('attention_mask')
                if attention_mask is None:
                    raise ValueError('Batch is missing attention_mask during error collection')
                attention_mask = attention_mask.to(device)

                inputs = {k: v.to(device) for k, v in batch.items() if k not in ('labels', 'label', 'sample_id')}
                outputs = model(**inputs)
                hs = capture.get("hs")
                if hs is None:
                    raise RuntimeError(f"Failed to capture activations for theta site='{site}' at layer_idx={layer_idx}")

                pooled = _pool_hidden_states(hs, attention_mask, pooling)
                logits = outputs.logits.detach()
                preds = logits.argmax(dim=-1)
                err_mask = preds != labels
                if err_mask.any():
                    err_vecs = pooled[err_mask].detach().to(torch.float32).cpu()
                    error_vectors.append(err_vecs)
                    count = err_vecs.size(0)
                    total_errors += count
                    split_errors += count

                corr_mask = ~err_mask
                if corr_mask.any():
                    corr_vecs = pooled[corr_mask].detach().to(torch.float32).cpu()
                    corr_sum = corr_vecs.sum(dim=0)
                    correct_sum = corr_sum if correct_sum is None else correct_sum + corr_sum
                    count = corr_vecs.size(0)
                    correct_count += count
                    split_correct += count

            if progress is not None:
                progress.close()
            split_stats[split_name] = {
                'batches': batches,
                'errors': split_errors,
                'correct': split_correct,
            }
    finally:
        model.config.return_dict = prev_return_dict
        handle.remove()

    if not error_vectors:
        raise ValueError('No misclassified samples were found for theta extraction')
    if correct_sum is None or correct_count == 0:
        raise ValueError('No correctly classified samples encountered while building reference mean')

    error_matrix = torch.cat(error_vectors, dim=0)
    mu_correct = (correct_sum / correct_count).to(torch.float32)
    stats = {
        'total_errors': int(total_errors),
        'total_correct': int(correct_count),
        'total_batches': int(total_batches),
        'split_stats': split_stats,
    }
    return {
        'error_vectors': error_matrix,
        'mu_correct': mu_correct,
        'stats': stats,
    }


@torch.no_grad()
def extract_and_save_theta(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    theta_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    cluster_k: int,
    cluster_random_state: Optional[int],
    cluster_n_init: int,
    max_error_samples: Optional[int],
):
    split_names = list(dataset_splits.keys())
    logger.info(
        'Begin clustered theta extraction: layer=%s site=%s splits=%s batch_size=%s pooling=%s',
        layer_idx,
        site,
        split_names,
        batch_size,
        pooling,
    )
    collection = collect_error_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )

    error_matrix = collection['error_vectors'].detach().cpu()
    if max_error_samples is not None and error_matrix.size(0) > max_error_samples:
        idx = torch.randperm(error_matrix.size(0))[:max_error_samples]
        error_matrix = error_matrix[idx]
        logger.info(
            'Subsampled error activations from %d to %d rows for clustering',
            collection['error_vectors'].size(0),
            error_matrix.size(0),
        )
    mu_correct = collection['mu_correct'].detach().cpu()
    stats = collection['stats']
    stats['error_vectors_used'] = int(error_matrix.size(0))

    usable_k = min(cluster_k, error_matrix.size(0))
    if usable_k < 1:
        raise ValueError('Need at least one misclassified sample to build steering vectors')
    if usable_k < cluster_k:
        logger.warning('Requested %d clusters but only %d error samples available; reducing K accordingly', cluster_k, usable_k)

    logger.info('Running KMeans on %d error activations with K=%d', error_matrix.size(0), usable_k)
    kmeans = KMeans(
        n_clusters=usable_k,
        n_init=cluster_n_init,
        random_state=cluster_random_state,
    )
    assignments = kmeans.fit_predict(error_matrix.numpy())
    centers = torch.from_numpy(kmeans.cluster_centers_).to(torch.float32)
    vectors = centers - mu_correct.unsqueeze(0)
    cluster_counts = np.bincount(assignments, minlength=usable_k).tolist()

    stats.update({
        'cluster_counts': cluster_counts,
        'cluster_k': usable_k,
        'kmeans_inertia': float(kmeans.inertia_),
    })

    dirpath = os.path.dirname(theta_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    theta_payload = {
        'method': 'ours',
        'vectors': vectors,
        'mu_correct': mu_correct,
        'layer': layer_idx,
        'site': site,
        'alpha': float(alpha_value),
        'pooling': pooling,
        'temperature': float(temperature),
        'splits': split_names,
        'cluster_counts': cluster_counts,
        'cluster_k': usable_k,
        'stats': stats,
    }
    torch.save(theta_payload, theta_path)
    logger.info('Saved clustered theta with %d vectors to %s', vectors.size(0), theta_path)


@torch.no_grad()
def extract_and_save_random_split_theta(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    theta_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    group_k: int,
    random_state: Optional[int],
    max_error_samples: Optional[int],
):
    split_names = list(dataset_splits.keys())
    logger.info(
        "Begin random-partition theta extraction: layer=%s site=%s splits=%s batch_size=%s pooling=%s groups=%s",
        layer_idx,
        site,
        split_names,
        batch_size,
        pooling,
        group_k,
    )
    collection = collect_error_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )

    error_matrix = collection["error_vectors"].detach().cpu()
    if max_error_samples is not None and error_matrix.size(0) > max_error_samples:
        generator = torch.Generator(device="cpu")
        if random_state is not None:
            generator.manual_seed(int(random_state))
        idx = torch.randperm(error_matrix.size(0), generator=generator)[:max_error_samples]
        error_matrix = error_matrix[idx]
        logger.info(
            "Subsampled error activations from %d to %d rows for random partition",
            collection["error_vectors"].size(0),
            error_matrix.size(0),
        )

    mu_correct = collection["mu_correct"].detach().cpu()
    stats = collection["stats"]
    stats["error_vectors_used"] = int(error_matrix.size(0))

    usable_k = min(int(group_k), int(error_matrix.size(0)))
    if usable_k < 1:
        raise ValueError("Need at least one misclassified sample to build steering vectors")
    if usable_k < int(group_k):
        logger.warning(
            "Requested %d random groups but only %d error samples available; reducing K accordingly",
            group_k,
            usable_k,
        )

    generator = torch.Generator(device="cpu")
    if random_state is not None:
        generator.manual_seed(int(random_state))
    perm = torch.randperm(error_matrix.size(0), generator=generator)
    assignments = torch.empty(error_matrix.size(0), dtype=torch.long)
    assignments[perm] = torch.arange(error_matrix.size(0), dtype=torch.long) % usable_k

    centers = []
    cluster_counts = []
    for cluster_idx in range(usable_k):
        mask = assignments == cluster_idx
        cluster_vecs = error_matrix[mask]
        if cluster_vecs.size(0) == 0:
            raise RuntimeError(f"Random partition produced an empty group at index={cluster_idx}")
        centers.append(cluster_vecs.mean(dim=0))
        cluster_counts.append(int(cluster_vecs.size(0)))
    centers = torch.stack(centers, dim=0).to(torch.float32)
    vectors = centers - mu_correct.unsqueeze(0)

    stats.update({
        "cluster_counts": cluster_counts,
        "cluster_k": usable_k,
        "partition_mode": "random_balanced",
        "random_partition_seed": (None if random_state is None else int(random_state)),
    })

    dirpath = os.path.dirname(theta_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    theta_payload = {
        "method": "random_split",
        "vectors": vectors,
        "mu_correct": mu_correct,
        "layer": layer_idx,
        "site": site,
        "alpha": float(alpha_value),
        "pooling": pooling,
        "temperature": float(temperature),
        "splits": split_names,
        "cluster_counts": cluster_counts,
        "cluster_k": usable_k,
        "stats": stats,
        "source_kind": "random_error_partition",
    }
    torch.save(theta_payload, theta_path)
    logger.info("Saved random-partition theta with %d vectors to %s", vectors.size(0), theta_path)


@torch.no_grad()
def extract_and_save_validation_samples_matched_theta(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    theta_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    cluster_k: int,
    cluster_random_state: Optional[int],
    cluster_n_init: int,
    sample_random_state: Optional[int],
    max_error_samples: Optional[int],
):
    split_names = list(dataset_splits.keys())
    logger.info(
        "Begin matched-size validation clustering: layer=%s site=%s splits=%s batch_size=%s pooling=%s",
        layer_idx,
        site,
        split_names,
        batch_size,
        pooling,
    )
    error_collection = collect_error_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )
    all_collection = collect_labeled_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )

    error_count = int(error_collection["error_vectors"].size(0))
    if max_error_samples is not None:
        error_count = min(error_count, int(max_error_samples))
    if error_count < 1:
        raise ValueError("Need at least one misclassified sample to define matched-size validation clustering")

    activation_matrix = all_collection["activations"].detach().cpu()
    mu_correct = error_collection["mu_correct"].detach().cpu()

    usable_count = min(error_count, int(activation_matrix.size(0)))
    generator = torch.Generator(device="cpu")
    if sample_random_state is not None:
        generator.manual_seed(int(sample_random_state))
    if activation_matrix.size(0) > usable_count:
        idx = torch.randperm(activation_matrix.size(0), generator=generator)[:usable_count]
        source_matrix = activation_matrix[idx]
    else:
        source_matrix = activation_matrix

    usable_k = min(cluster_k, source_matrix.size(0))
    if usable_k < 1:
        raise ValueError("Need at least one validation sample to build matched-size clustered vectors")
    if usable_k < cluster_k:
        logger.warning(
            "Requested %d clusters but only %d matched validation samples available; reducing K accordingly",
            cluster_k,
            usable_k,
        )

    logger.info(
        "Running KMeans on %d matched validation activations with K=%d (matched to %d errors)",
        source_matrix.size(0),
        usable_k,
        error_count,
    )
    kmeans = KMeans(
        n_clusters=usable_k,
        n_init=cluster_n_init,
        random_state=cluster_random_state,
    )
    assignments = kmeans.fit_predict(source_matrix.numpy())
    centers = torch.from_numpy(kmeans.cluster_centers_).to(torch.float32)
    vectors = centers - mu_correct.unsqueeze(0)
    cluster_counts = np.bincount(assignments, minlength=usable_k).tolist()

    stats = {
        "source_stats": all_collection["stats"],
        "reference_stats": error_collection["stats"],
        "source_vectors_used": int(source_matrix.size(0)),
        "matched_error_count": int(error_count),
        "cluster_counts": cluster_counts,
        "cluster_k": usable_k,
        "kmeans_inertia": float(kmeans.inertia_),
        "sample_random_state": (None if sample_random_state is None else int(sample_random_state)),
    }

    dirpath = os.path.dirname(theta_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    theta_payload = {
        "method": "validation_samples_matched",
        "vectors": vectors,
        "mu_correct": mu_correct,
        "layer": layer_idx,
        "site": site,
        "alpha": float(alpha_value),
        "pooling": pooling,
        "temperature": float(temperature),
        "splits": split_names,
        "cluster_counts": cluster_counts,
        "cluster_k": usable_k,
        "source_kind": "matched_validation_samples_clustering",
        "stats": stats,
    }
    torch.save(theta_payload, theta_path)
    logger.info("Saved matched-size validation clustered theta with %d vectors to %s", vectors.size(0), theta_path)


@torch.no_grad()
def extract_and_save_all_samples_theta(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    theta_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    cluster_k: int,
    cluster_random_state: Optional[int],
    cluster_n_init: int,
):
    split_names = list(dataset_splits.keys())
    logger.info(
        "Begin all-samples clustering: layer=%s site=%s splits=%s batch_size=%s pooling=%s",
        layer_idx,
        site,
        split_names,
        batch_size,
        pooling,
    )
    error_collection = collect_error_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )
    all_collection = collect_labeled_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )

    source_matrix = all_collection["activations"].detach().cpu()
    mu_correct = error_collection["mu_correct"].detach().cpu()

    usable_k = min(cluster_k, source_matrix.size(0))
    if usable_k < 1:
        raise ValueError("Need at least one validation sample to build all-samples clustered vectors")
    if usable_k < cluster_k:
        logger.warning(
            "Requested %d clusters but only %d validation samples available; reducing K accordingly",
            cluster_k,
            usable_k,
        )

    logger.info("Running KMeans on %d validation activations with K=%d", source_matrix.size(0), usable_k)
    kmeans = KMeans(
        n_clusters=usable_k,
        n_init=cluster_n_init,
        random_state=cluster_random_state,
    )
    assignments = kmeans.fit_predict(source_matrix.numpy())
    centers = torch.from_numpy(kmeans.cluster_centers_).to(torch.float32)
    vectors = centers - mu_correct.unsqueeze(0)
    cluster_counts = np.bincount(assignments, minlength=usable_k).tolist()

    stats = {
        "source_stats": all_collection["stats"],
        "reference_stats": error_collection["stats"],
        "source_vectors_used": int(source_matrix.size(0)),
        "cluster_counts": cluster_counts,
        "cluster_k": usable_k,
        "kmeans_inertia": float(kmeans.inertia_),
    }

    dirpath = os.path.dirname(theta_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    theta_payload = {
        "method": "all_samples_clustering",
        "vectors": vectors,
        "mu_correct": mu_correct,
        "layer": layer_idx,
        "site": site,
        "alpha": float(alpha_value),
        "pooling": pooling,
        "temperature": float(temperature),
        "splits": split_names,
        "cluster_counts": cluster_counts,
        "cluster_k": usable_k,
        "source_kind": "all_validation_samples_clustering",
        "stats": stats,
    }
    torch.save(theta_payload, theta_path)
    logger.info("Saved all-samples clustered theta with %d vectors to %s", vectors.size(0), theta_path)


@torch.no_grad()
def collect_labeled_activations(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    batch_size: int,
    pooling: str,
    max_batches_per_split: Optional[int] = None,
):
    if not dataset_splits:
        raise ValueError("No dataset splits were provided for steering extraction")

    device = next(model.parameters()).device
    prev_return_dict = getattr(model.config, "return_dict", True)
    model.config.return_dict = True
    model.eval()

    activations: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    total_batches = 0
    split_stats: Dict[str, Dict[str, int]] = {}

    capture: Dict[str, Optional[torch.Tensor]] = {"hs": None}
    module, hook_kind = resolve_intervention_module(model, layer_idx=layer_idx, site=site)

    def _extract_hidden_from_output(output_obj):
        hs = output_obj
        if not torch.is_tensor(hs):
            hs = hs[0]
        return hs

    def _pre_hook(_module, inputs):
        if not inputs:
            return
        if torch.is_tensor(inputs[0]):
            capture["hs"] = inputs[0]

    def _post_hook(_module, inputs, output):
        capture["hs"] = _extract_hidden_from_output(output)

    handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)

    try:
        for split_name, dataset_split in dataset_splits.items():
            dataloader = DataLoader(
                dataset_split,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collator,
                pin_memory=True,
            )
            batches = 0
            sample_count = 0
            label_hist: Dict[int, int] = {}
            progress = None
            total_len = None
            if hasattr(dataloader, "__len__"):
                try:
                    total_len = len(dataloader)
                except TypeError:
                    total_len = None
            if max_batches_per_split is not None and total_len is not None:
                total_len = min(total_len, max_batches_per_split)
            if tqdm is not None:
                progress = tqdm(total=total_len, desc=f"Collect labels [{split_name}]", leave=False, dynamic_ncols=True)

            for batch in dataloader:
                if max_batches_per_split is not None and batches >= max_batches_per_split:
                    break
                batches += 1
                total_batches += 1
                if progress is not None:
                    progress.update(1)

                capture["hs"] = None
                labels = batch.get("labels")
                if labels is None:
                    labels = batch.get("label")
                if labels is None:
                    raise ValueError("Batch is missing labels during steering extraction")
                labels = labels.to(device).long()

                attention_mask = batch.get("attention_mask")
                if attention_mask is None:
                    raise ValueError("Batch is missing attention_mask during steering extraction")
                attention_mask = attention_mask.to(device)

                inputs = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "label", "sample_id")}
                outputs = model(**inputs)
                hs = capture.get("hs")
                if hs is None:
                    raise RuntimeError(f"Failed to capture activations for steering site='{site}' at layer_idx={layer_idx}")

                pooled = _pool_hidden_states(hs, attention_mask, pooling)
                pooled_cpu = pooled.detach().to(torch.float32).cpu()
                labels_cpu = labels.detach().cpu()
                activations.append(pooled_cpu)
                labels_all.append(labels_cpu)

                sample_count += int(labels_cpu.numel())
                unique_vals, counts = torch.unique(labels_cpu, return_counts=True)
                for value, count in zip(unique_vals.tolist(), counts.tolist()):
                    label_hist[int(value)] = int(label_hist.get(int(value), 0) + int(count))

            if progress is not None:
                progress.close()
            split_stats[split_name] = {
                "batches": int(batches),
                "samples": int(sample_count),
                "label_hist": {str(k): int(v) for k, v in sorted(label_hist.items())},
            }
    finally:
        model.config.return_dict = prev_return_dict
        handle.remove()

    if not activations:
        raise ValueError("No activations were collected for steering extraction")

    activation_matrix = torch.cat(activations, dim=0)
    label_vector = torch.cat(labels_all, dim=0)
    return {
        "activations": activation_matrix,
        "labels": label_vector,
        "stats": {
            "total_batches": int(total_batches),
            "total_samples": int(label_vector.numel()),
            "split_stats": split_stats,
        },
    }


@torch.no_grad()
def collect_sadi_head_activations(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_indices: List[int],
    batch_size: int,
    pooling: str,
    max_batches_per_split: Optional[int] = None,
):
    if not dataset_splits:
        raise ValueError("No dataset splits were provided for SADI-HEAD extraction")
    if not layer_indices:
        raise ValueError("SADI-HEAD requires at least one layer index")

    pooling = _resolve_sadi_head_pooling(pooling)
    device = next(model.parameters()).device
    prev_return_dict = getattr(model.config, "return_dict", True)
    model.config.return_dict = True
    model.eval()

    num_heads, head_dim = _infer_attention_head_shape(model)
    captures: Dict[int, Optional[torch.Tensor]] = {int(layer_idx): None for layer_idx in layer_indices}
    handles = []

    def _make_hook(layer_idx: int):
        def _hook(_module, inputs):
            if not inputs:
                return
            hidden = inputs[0]
            if not torch.is_tensor(hidden):
                return
            if hidden.size(-1) != num_heads * head_dim:
                raise ValueError(
                    f"SADI-HEAD expected o_proj input last dim {num_heads * head_dim}, got {hidden.size(-1)} at layer {layer_idx}"
                )
            captures[layer_idx] = hidden.view(hidden.size(0), hidden.size(1), num_heads, head_dim)
        return _hook

    for layer_idx in layer_indices:
        o_proj = _resolve_attention_o_proj(model, int(layer_idx))
        handles.append(o_proj.register_forward_pre_hook(_make_hook(int(layer_idx))))

    activations: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    total_batches = 0
    split_stats: Dict[str, Dict[str, Any]] = {}

    try:
        for split_name, dataset_split in dataset_splits.items():
            dataloader = DataLoader(
                dataset_split,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collator,
                pin_memory=True,
            )
            batches = 0
            sample_count = 0
            label_hist: Dict[int, int] = {}
            progress = None
            total_len = None
            if hasattr(dataloader, "__len__"):
                try:
                    total_len = len(dataloader)
                except TypeError:
                    total_len = None
            if max_batches_per_split is not None and total_len is not None:
                total_len = min(total_len, max_batches_per_split)
            if tqdm is not None:
                progress = tqdm(total=total_len, desc=f"Collect SADI-HEAD [{split_name}]", leave=False, dynamic_ncols=True)

            for batch in dataloader:
                if max_batches_per_split is not None and batches >= max_batches_per_split:
                    break
                batches += 1
                total_batches += 1
                if progress is not None:
                    progress.update(1)

                for layer_idx in layer_indices:
                    captures[int(layer_idx)] = None

                labels = batch.get("labels")
                if labels is None:
                    labels = batch.get("label")
                if labels is None:
                    raise ValueError("Batch is missing labels during SADI-HEAD extraction")
                labels = labels.to(device).long()

                attention_mask = batch.get("attention_mask")
                if attention_mask is None:
                    raise ValueError("Batch is missing attention_mask during SADI-HEAD extraction")
                attention_mask = attention_mask.to(device)

                inputs = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "label", "sample_id")}
                _ = model(**inputs)

                pooled_by_layer = []
                for layer_idx in layer_indices:
                    captured = captures.get(int(layer_idx))
                    if captured is None:
                        raise RuntimeError(f"Failed to capture SADI-HEAD activations at layer {layer_idx}")
                    pooled = _pool_head_activations(captured, attention_mask, pooling)
                    pooled_by_layer.append(pooled.detach().to(torch.float32).cpu())

                activations.append(torch.stack(pooled_by_layer, dim=1))
                labels_cpu = labels.detach().cpu()
                labels_all.append(labels_cpu)
                sample_count += int(labels_cpu.numel())
                unique_vals, counts = torch.unique(labels_cpu, return_counts=True)
                for value, count in zip(unique_vals.tolist(), counts.tolist()):
                    label_hist[int(value)] = int(label_hist.get(int(value), 0) + int(count))

            if progress is not None:
                progress.close()
            split_stats[split_name] = {
                "batches": int(batches),
                "samples": int(sample_count),
                "label_hist": {str(k): int(v) for k, v in sorted(label_hist.items())},
            }
    finally:
        model.config.return_dict = prev_return_dict
        for handle in handles:
            handle.remove()

    if not activations:
        raise ValueError("No SADI-HEAD activations were collected")

    return {
        "activations": torch.cat(activations, dim=0),
        "labels": torch.cat(labels_all, dim=0),
        "layer_indices": [int(layer_idx) for layer_idx in layer_indices],
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "stats": {
            "total_batches": int(total_batches),
            "total_samples": int(sum(x.numel() for x in labels_all)),
            "split_stats": split_stats,
        },
    }


def _save_single_vector_artifact(
    method: str,
    vector: torch.Tensor,
    artifact_path: str,
    layer_idx: int,
    site: str,
    alpha_value: float,
    pooling: str,
    temperature: float,
    extra_payload: Dict[str, Any],
):
    vector = vector.detach().to(torch.float32)
    if vector.dim() == 1:
        vector = vector.unsqueeze(0)
    if normalize_single_vector_baselines:
        vector = _normalize_vector_rows(vector)

    dirpath = os.path.dirname(artifact_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    payload = {
        "method": method,
        "vectors": vector,
        "layer": int(layer_idx),
        "site": site,
        "alpha": float(alpha_value),
        "pooling": pooling,
        "temperature": float(temperature),
    }
    payload.update(extra_payload)
    torch.save(payload, artifact_path)
    logger.info("Saved %s steering artifact to %s", method, artifact_path)


@torch.no_grad()
def extract_and_save_label_meanshift(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    artifact_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    num_labels: int,
):
    if num_labels != 2:
        raise ValueError(f"MeanShift baseline currently expects binary classification, got num_labels={num_labels}")

    collection = collect_labeled_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )
    acts = collection["activations"]
    labels = collection["labels"]
    mask_pos = labels == 1
    mask_neg = labels == 0
    pos_count = int(mask_pos.sum().item())
    neg_count = int(mask_neg.sum().item())
    if pos_count == 0 or neg_count == 0:
        raise ValueError("MeanShift baseline needs at least one sample from each binary class")

    mu_pos = acts[mask_pos].mean(dim=0)
    mu_neg = acts[mask_neg].mean(dim=0)
    mu_all = acts.mean(dim=0)
    if meanshift_reference_mode == "class_vs_all":
        vector = mu_pos - mu_all
    elif meanshift_reference_mode == "class_difference":
        vector = mu_pos - mu_neg
    else:
        raise ValueError(f"Unknown meanshift_reference_mode='{meanshift_reference_mode}'")

    extra_payload = {
        "source_kind": "label_mean_shift",
        "reference_mode": meanshift_reference_mode,
        "stats": {
            **collection["stats"],
            "label_counts": {"0": neg_count, "1": pos_count},
        },
    }
    _save_single_vector_artifact(
        method="meanshift",
        vector=vector,
        artifact_path=artifact_path,
        layer_idx=layer_idx,
        site=site,
        alpha_value=alpha_value,
        pooling=pooling,
        temperature=temperature,
        extra_payload=extra_payload,
    )


@torch.no_grad()
def extract_and_save_caa(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    artifact_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    num_labels: int,
    seed_value: int,
):
    if num_labels != 2:
        raise ValueError(f"CAA baseline currently expects binary classification, got num_labels={num_labels}")

    collection = collect_labeled_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )
    acts = collection["activations"]
    labels = collection["labels"]
    pos = acts[labels == 1]
    neg = acts[labels == 0]
    if pos.size(0) == 0 or neg.size(0) == 0:
        raise ValueError("CAA baseline needs at least one sample from each binary class")

    pair_count = min(int(pos.size(0)), int(neg.size(0)))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed_value))
    pos_idx = torch.randperm(pos.size(0), generator=generator)[:pair_count]
    neg_idx = torch.randperm(neg.size(0), generator=generator)[:pair_count]
    pair_diffs = pos[pos_idx] - neg[neg_idx]
    vector = pair_diffs.mean(dim=0)

    extra_payload = {
        "source_kind": "contrastive_activation_addition",
        "stats": {
            **collection["stats"],
            "label_counts": {"0": int(neg.size(0)), "1": int(pos.size(0))},
            "pair_count": int(pair_count),
        },
    }
    _save_single_vector_artifact(
        method="caa",
        vector=vector,
        artifact_path=artifact_path,
        layer_idx=layer_idx,
        site=site,
        alpha_value=alpha_value,
        pooling=pooling,
        temperature=temperature,
        extra_payload=extra_payload,
    )


@torch.no_grad()
def _capture_pooled_hidden_for_texts(
    model,
    tokenizer: AutoTokenizer,
    texts: List[str],
    layer_idx: int,
    site: str,
    pooling: str,
    batch_size: int,
    max_length: int,
) -> torch.Tensor:
    if not texts:
        raise ValueError("texts must be non-empty for ActAdd extraction")

    device = next(model.parameters()).device
    prev_return_dict = getattr(model.config, "return_dict", True)
    model.config.return_dict = True
    model.eval()

    capture: Dict[str, Optional[torch.Tensor]] = {"hs": None}
    module, hook_kind = resolve_intervention_module(model, layer_idx=layer_idx, site=site)
    outputs_all: List[torch.Tensor] = []

    def _extract_hidden_from_output(output_obj):
        hs = output_obj
        if not torch.is_tensor(hs):
            hs = hs[0]
        return hs

    def _pre_hook(_module, inputs):
        if not inputs:
            return
        if torch.is_tensor(inputs[0]):
            capture["hs"] = inputs[0]

    def _post_hook(_module, inputs, output):
        capture["hs"] = _extract_hidden_from_output(output)

    handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)

    try:
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            batch_inputs = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            attention_mask = batch_inputs["attention_mask"].to(device)
            inputs = {k: v.to(device) for k, v in batch_inputs.items()}
            capture["hs"] = None
            _ = model(**inputs)
            hs = capture.get("hs")
            if hs is None:
                raise RuntimeError(f"Failed to capture activations for ActAdd site='{site}' at layer_idx={layer_idx}")
            pooled = _pool_hidden_states(hs, attention_mask, pooling)
            outputs_all.append(pooled.detach().to(torch.float32).cpu())
    finally:
        model.config.return_dict = prev_return_dict
        handle.remove()

    return torch.cat(outputs_all, dim=0)


@torch.no_grad()
def extract_and_save_actadd(
    model,
    tokenizer: AutoTokenizer,
    prompt_pairs: List[Tuple[str, str]],
    layer_idx: int,
    site: str,
    artifact_path: str,
    batch_size: int,
    pooling: str,
    alpha_value: float,
    temperature: float,
    max_length: int,
):
    if not prompt_pairs:
        raise ValueError("ActAdd requires at least one prompt pair")

    positives = [pair[0] for pair in prompt_pairs]
    negatives = [pair[1] for pair in prompt_pairs]
    pos_hidden = _capture_pooled_hidden_for_texts(
        model=model,
        tokenizer=tokenizer,
        texts=positives,
        layer_idx=layer_idx,
        site=site,
        pooling=pooling,
        batch_size=batch_size,
        max_length=max_length,
    )
    neg_hidden = _capture_pooled_hidden_for_texts(
        model=model,
        tokenizer=tokenizer,
        texts=negatives,
        layer_idx=layer_idx,
        site=site,
        pooling=pooling,
        batch_size=batch_size,
        max_length=max_length,
    )
    if pos_hidden.size(0) != neg_hidden.size(0):
        raise ValueError("ActAdd positive/negative prompt banks must have the same number of prompt pairs")

    vector = (pos_hidden - neg_hidden).mean(dim=0)
    extra_payload = {
        "source_kind": "activation_addition",
        "prompt_pairs": [[pos, neg] for pos, neg in prompt_pairs],
        "stats": {
            "prompt_pair_count": int(len(prompt_pairs)),
        },
    }
    _save_single_vector_artifact(
        method="actadd",
        vector=vector,
        artifact_path=artifact_path,
        layer_idx=layer_idx,
        site=site,
        alpha_value=alpha_value,
        pooling=pooling,
        temperature=temperature,
        extra_payload=extra_payload,
    )


@torch.no_grad()
def extract_and_save_austeer(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    layer_idx: int,
    site: str,
    artifact_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    num_labels: int,
    topk: int,
    max_pairs: Optional[int],
    seed_value: int,
):
    if num_labels != 2:
        raise ValueError(f"AUSteer baseline currently expects binary classification, got num_labels={num_labels}")

    collection = collect_labeled_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )
    acts = collection["activations"].to(torch.float32)
    labels = collection["labels"]
    pos = acts[labels == 1]
    neg = acts[labels == 0]
    pos_count = int(pos.size(0))
    neg_count = int(neg.size(0))
    if pos_count == 0 or neg_count == 0:
        raise ValueError("AUSteer baseline needs at least one sample from each binary class")

    pair_count = min(pos_count, neg_count)
    if max_pairs is not None:
        pair_count = min(pair_count, max(int(max_pairs), 1))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed_value))
    pos_idx = torch.randperm(pos.size(0), generator=generator)[:pair_count]
    neg_idx = torch.randperm(neg.size(0), generator=generator)[:pair_count]
    pair_diffs = pos[pos_idx] - neg[neg_idx]

    larger0 = (pair_diffs > 0).sum(dim=0).to(torch.float32)
    smaller0 = (pair_diffs < 0).sum(dim=0).to(torch.float32)
    beta = torch.maximum(larger0, smaller0) / float(pair_count)
    beta = torch.where(larger0 < smaller0, -beta, beta)

    hidden_size = int(beta.numel())
    usable_topk = min(max(int(topk), 1), hidden_size)
    selected_order = torch.argsort(beta.abs(), descending=True)[:usable_topk]
    unit_mask = torch.zeros_like(beta)
    unit_mask[selected_order] = beta[selected_order]

    dirpath = os.path.dirname(artifact_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    stats = {
        **collection["stats"],
        "label_counts": {"0": neg_count, "1": pos_count},
        "pair_count": int(pair_count),
        "topk_requested": int(topk),
        "topk_used": int(usable_topk),
        "selected_unit_count": int((unit_mask != 0).sum().item()),
        "pairing_mode": "random_balanced_label_pairs",
        "max_pairs": (None if max_pairs is None else int(max_pairs)),
        "score_abs_mean_topk": float(beta[selected_order].abs().mean().item()),
        "score_abs_max_topk": float(beta[selected_order].abs().max().item()),
        "random_state": int(seed_value),
    }
    payload = {
        "method": "austeer",
        "vectors": unit_mask.unsqueeze(0),
        "unit_mask": unit_mask,
        "selected_unit_indices": selected_order.to(torch.int64),
        "selected_unit_scores": beta[selected_order],
        "layer": int(layer_idx),
        "site": site,
        "alpha": float(alpha_value),
        "pooling": pooling,
        "temperature": float(temperature),
        "source_kind": "activation_unit_screening",
        "screening_type": "signed_activation_momentum",
        "steering_type": "multiplicative_unit_scaling",
        "splits": list(dataset_splits.keys()),
        "stats": stats,
    }
    torch.save(payload, artifact_path)
    logger.info(
        "Saved AUSteer artifact to %s (topk=%d, pair_count=%d, max|score|=%.4f)",
        artifact_path,
        usable_topk,
        pair_count,
        float(beta[selected_order].abs().max().item()),
    )


@torch.no_grad()
def extract_and_save_sadi_head(
    model,
    dataset_splits: Dict[str, Any],
    collator,
    artifact_path: str,
    batch_size: int,
    pooling: str,
    max_batches: Optional[int],
    alpha_value: float,
    temperature: float,
    num_labels: int,
    topk: int,
    max_pairs: Optional[int],
    seed_value: int,
    layer_indices: Optional[List[int]],
    score_mode: str,
):
    if num_labels != 2:
        raise ValueError(f"SADI-HEAD baseline currently expects binary classification, got num_labels={num_labels}")
    score_mode = str(score_mode).strip().lower()
    if score_mode not in {"positive", "absolute"}:
        raise ValueError("sadi_head_score_mode must be one of {'positive', 'absolute'}")

    resolved_layers = _resolve_sadi_head_layers(model, layer_indices)
    collection = collect_sadi_head_activations(
        model=model,
        dataset_splits=dataset_splits,
        collator=collator,
        layer_indices=resolved_layers,
        batch_size=batch_size,
        pooling=pooling,
        max_batches_per_split=max_batches,
    )
    acts = collection["activations"].to(torch.float32)
    labels = collection["labels"]
    pos = acts[labels == 1]
    neg = acts[labels == 0]
    pos_count = int(pos.size(0))
    neg_count = int(neg.size(0))
    if pos_count == 0 or neg_count == 0:
        raise ValueError("SADI-HEAD baseline needs at least one sample from each binary class")

    pair_count = min(pos_count, neg_count)
    if max_pairs is not None:
        pair_count = min(pair_count, max(int(max_pairs), 1))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed_value))
    pos_idx = torch.randperm(pos.size(0), generator=generator)[:pair_count]
    neg_idx = torch.randperm(neg.size(0), generator=generator)[:pair_count]
    pair_diffs = pos[pos_idx] - neg[neg_idx]

    head_scores = pair_diffs.mean(dim=(0, 3))
    ranking_scores = head_scores if score_mode == "positive" else head_scores.abs()
    flat_scores = ranking_scores.reshape(-1)
    usable_topk = min(max(int(topk), 1), int(flat_scores.numel()))
    selected_flat = torch.topk(flat_scores, k=usable_topk, largest=True).indices.to(torch.int64)

    num_layers = len(resolved_layers)
    num_heads = int(collection["num_heads"])
    selected_layer_positions = torch.div(selected_flat, num_heads, rounding_mode="floor")
    selected_heads = selected_flat % num_heads
    selected_layers = torch.tensor([resolved_layers[int(pos)] for pos in selected_layer_positions.tolist()], dtype=torch.int64)
    head_mask = torch.zeros((num_layers, num_heads), dtype=torch.float32)
    head_mask[selected_layer_positions, selected_heads] = 1.0

    placeholder_vectors = head_mask.reshape(1, -1).to(torch.float32)
    dirpath = os.path.dirname(artifact_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    selected_signed_scores = head_scores[selected_layer_positions, selected_heads]
    stats = {
        **collection["stats"],
        "label_counts": {"0": neg_count, "1": pos_count},
        "pair_count": int(pair_count),
        "topk_requested": int(topk),
        "topk_used": int(usable_topk),
        "selected_head_count": int(head_mask.sum().item()),
        "pairing_mode": "random_balanced_label_pairs",
        "max_pairs": (None if max_pairs is None else int(max_pairs)),
        "random_state": int(seed_value),
        "score_mode": score_mode,
        "score_mean_selected": float(selected_signed_scores.mean().item()),
        "score_abs_mean_selected": float(selected_signed_scores.abs().mean().item()),
    }
    payload = {
        "method": "sadi_head",
        "vectors": placeholder_vectors,
        "head_mask": head_mask,
        "head_scores": head_scores,
        "selected_layers": selected_layers,
        "selected_layer_positions": selected_layer_positions.to(torch.int64),
        "selected_heads": selected_heads.to(torch.int64),
        "selected_head_scores": selected_signed_scores,
        "layer": int(resolved_layers[0]),
        "layer_indices": [int(layer_idx) for layer_idx in resolved_layers],
        "site": SADI_HEAD_SITE,
        "alpha": float(alpha_value),
        "pooling": pooling,
        "temperature": float(temperature),
        "num_heads": int(num_heads),
        "head_dim": int(collection["head_dim"]),
        "source_kind": "sadi_head_contrastive_mask",
        "steering_type": "dynamic_head_scaling",
        "splits": list(dataset_splits.keys()),
        "stats": stats,
    }
    torch.save(payload, artifact_path)
    logger.info(
        "Saved SADI-HEAD artifact to %s (layers=%d, heads=%d, topk=%d, pair_count=%d)",
        artifact_path,
        num_layers,
        num_heads,
        usable_topk,
        pair_count,
    )


def _steering_artifact_usable(path: str, expected_site: str, expected_method: str) -> bool:
    if not reuse_steering_artifacts or not os.path.isfile(path):
        return False
    try:
        obj = torch.load(path, map_location="cpu")
    except Exception as exc:
        logger.warning("Failed to inspect steering artifact at %s: %s; will recompute.", path, exc)
        return False
    if not isinstance(obj, dict):
        logger.warning("Steering artifact at %s is not a dictionary; will recompute.", path)
        return False
    if "vectors" not in obj:
        logger.warning("Steering artifact at %s is missing 'vectors'; will recompute.", path)
        return False
    method = str(obj.get("method", "ours")).lower()
    if method != expected_method:
        logger.warning(
            "Steering artifact at %s has method='%s' but current run expects '%s'; will recompute.",
            path,
            method,
            expected_method,
        )
        return False
    site = obj.get("site")
    if site is not None and site != expected_site:
        logger.warning(
            "Steering artifact at %s was extracted for site='%s' but current intervention_site='%s'; will recompute.",
            path,
            site,
            expected_site,
        )
        return False
    return True


# -----------------------------
# Layer resolution helpers

# -----------------------------
# Layer resolution helpers
# -----------------------------
def resolve_model_layers(model) -> nn.ModuleList:

    seen = set()
    queue = [model]
    probe_attrs = ["base_model", "model", "layers", "decoder", "inner_model", "module"]

    while queue:
        node = queue.pop(0)
        if id(node) in seen:
            continue
        seen.add(id(node))

        if isinstance(node, (nn.ModuleList, list, tuple)) and len(node) > 0:
            first = node[0]
            if isinstance(first, nn.Module):
                return node

        for attr in probe_attrs:
            if hasattr(node, attr):
                try:
                    child = getattr(node, attr)
                except AttributeError:
                    continue
                if child is None:
                    continue
                if isinstance(child, (nn.ModuleList, list, tuple)):
                    for sub in child:
                        if isinstance(sub, nn.Module) and id(sub) not in seen:
                            queue.append(sub)
                if isinstance(child, nn.Module) and id(child) not in seen:
                    queue.append(child)
    raise RuntimeError("Could not resolve transformer layers for mean-shift hooks.")


class MeanShiftClusterSteering:
    """Apply clustered mean-shift deltas with configurable routing.

    Routing modes:
      - soft: sample-adaptive softmax weighting over all cluster directions
      - hard: assign each sample to the nearest single cluster direction
      - uniform: ignore the sample and average all cluster directions equally
    """

    def __init__(
        self,
        model,
        vectors: torch.Tensor,
        layer_idx: Optional[int] = None,
        layer_idxs: Optional[List[int]] = None,
        *,
        alpha: float,
        pooling: str,
        temperature: float,
        routing_mode: str,
        site: str,
        add_to_all_tokens: bool = True,
        token_injection_mode: Optional[str] = None,
    ):
        self.model = model
        if layer_idxs is None:
            if layer_idx is None:
                raise ValueError("Must provide either layer_idx or layer_idxs")
            layer_idxs = [int(layer_idx)]
        if not layer_idxs:
            raise ValueError("layer_idxs must be a non-empty list")
        self.layer_idxs = [int(x) for x in layer_idxs]
        self.alpha = float(alpha)
        self.pooling = pooling
        self.temperature = float(temperature)
        if not 0 < self.temperature < float("inf"):
            raise ValueError("Routing temperature must be positive and finite")
        self.routing_mode = _validate_routing_mode(str(routing_mode).strip().lower())
        self.site = _validate_intervention_site(site)
        self.token_injection_mode = _validate_token_injection_mode(token_injection_mode) if token_injection_mode else None
        self.add_to_all_tokens = add_to_all_tokens  # Back-compat: controls all vs last when token_injection_mode is None
        self.vectors = vectors.detach()
        self.handles: List[Any] = []
        self._attention_mask = None

    def prepare_batch(self, attention_mask: torch.Tensor):
        self._attention_mask = attention_mask

    def clear_batch(self):
        self._attention_mask = None

    def _get_batch_mask(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._attention_mask is None:
            raise RuntimeError('Attention mask must be provided before forward pass')
        mask = self._attention_mask.to(hidden_states.device)
        if mask.dim() != 2:
            raise ValueError(f'Expected attention_mask to be rank-2 [B,T], got shape={tuple(mask.shape)}')
        if mask.size(1) != hidden_states.size(1):
            # This can happen if a model internally changes sequence length; fail loudly.
            raise ValueError(
                f'attention_mask length {mask.size(1)} does not match hidden_states length {hidden_states.size(1)}'
            )
        return mask

    def _pool_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mask = self._get_batch_mask(hidden_states)
        return _pool_hidden_states(hidden_states, mask, self.pooling)

    def _compute_weights(self, pooled: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.size(0) == 1:
            return torch.ones((pooled.size(0), 1), device=pooled.device, dtype=pooled.dtype)
        if self.routing_mode == "uniform":
            return torch.full(
                (pooled.size(0), vectors.size(0)),
                1.0 / float(vectors.size(0)),
                device=pooled.device,
                dtype=pooled.dtype,
            )
        pooled_norm = F.normalize(pooled, dim=-1)
        vec_norm = F.normalize(vectors, dim=-1)
        scores = pooled_norm @ vec_norm.transpose(0, 1)
        if self.routing_mode == "hard":
            winners = scores.argmax(dim=-1)
            return F.one_hot(winners, num_classes=vectors.size(0)).to(dtype=pooled.dtype)
        return torch.softmax(scores / self.temperature, dim=-1)

    def _apply_shift_to_hidden(self, hs: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        # hs: [B,T,H], shift: [B,1,H]
        mode = self.token_injection_mode
        if mode is None:
            # Back-compat behavior: either add to all tokens or to the final token position.
            mode = "all_tokens" if self.add_to_all_tokens else "last_token"

        mode = _validate_token_injection_mode(mode)
        if mode == "all_tokens":
            return hs + shift

        mask = self._get_batch_mask(hs)
        mask_f = mask.unsqueeze(-1).to(dtype=hs.dtype)

        if mode == "non_pad_tokens":
            return hs + shift * mask_f

        if mode == "mean_masked":
            denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            return hs + (shift / denom) * mask_f

        if mode == "last_token":
            # Apply to the last non-pad token for each sample.
            idx = mask.sum(dim=1).long().clamp(min=1) - 1  # [B]
            batch = torch.arange(hs.size(0), device=hs.device)
            modified = hs.clone()
            modified[batch, idx, :] = modified[batch, idx, :] + shift.squeeze(1)
            return modified

        raise AssertionError(f"Unreachable token injection mode: {mode}")

    def register(self):
        vectors = self.vectors

        def _extract_hidden_from_output(output_obj):
            hs = output_obj
            if not torch.is_tensor(hs):
                hs = hs[0]
            return hs

        def _apply_shift(hs: torch.Tensor) -> torch.Tensor:
            pooled = self._pool_hidden(hs)
            vecs = vectors.to(hs.device).to(hs.dtype)
            weights = self._compute_weights(pooled, vecs)
            v_final = weights @ vecs
            shift = (-self.alpha) * v_final
            shift = shift.unsqueeze(1)
            return self._apply_shift_to_hidden(hs, shift)

        def _post_hook(module, inputs, output):
            orig_output = output
            hs = _extract_hidden_from_output(output)
            modified = _apply_shift(hs)
            if torch.is_tensor(orig_output):
                return modified
            return (modified,) + tuple(orig_output[1:])

        def _pre_hook(module, inputs):
            if not inputs:
                return None
            hs = inputs[0]
            if not torch.is_tensor(hs):
                return None
            modified = _apply_shift(hs)
            return (modified,) + tuple(inputs[1:])

        self.remove()
        for layer_idx in self.layer_idxs:
            module, hook_kind = resolve_intervention_module(self.model, layer_idx=layer_idx, site=self.site)
            handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)
            self.handles.append(handle)
        logger.info(
            'Registered clustered mean-shift hooks at layers=%s site=%s (alpha=%s, vectors=%s, routing=%s, token_mode=%s)',
            self.layer_idxs,
            self.site,
            self.alpha,
            self.vectors.size(0),
            self.routing_mode,
            self.token_injection_mode or ("all_tokens" if self.add_to_all_tokens else "last_token"),
        )

    def remove(self):
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []
        self._attention_mask = None
        logger.info('Mean-shift hooks removed.')


class AUSteerSteering:
    """Task-adapted AUSteer baseline for seq-cls evaluation.

    The official AUSteer code screens atomic units (AUs) with signed activation momentum
    and applies multiplicative steering on the selected units. Here we keep that core
    intervention rule, but plug it into the existing seq-cls hook interface:

        x_hat = x + alpha * m * x

    where m is a sparse signed unit mask extracted from label-contrast activation pairs.
    """

    def __init__(
        self,
        model,
        unit_mask: torch.Tensor,
        layer_idx: Optional[int] = None,
        layer_idxs: Optional[List[int]] = None,
        *,
        alpha: float,
        site: str,
        token_injection_mode: Optional[str] = None,
    ):
        self.model = model
        if layer_idxs is None:
            if layer_idx is None:
                raise ValueError("Must provide either layer_idx or layer_idxs")
            layer_idxs = [int(layer_idx)]
        if not layer_idxs:
            raise ValueError("layer_idxs must be a non-empty list")
        self.layer_idxs = [int(x) for x in layer_idxs]
        if not torch.is_tensor(unit_mask):
            unit_mask = torch.as_tensor(unit_mask)
        if unit_mask.dim() != 1:
            raise ValueError(f"unit_mask must be rank-1 [H], got shape={tuple(unit_mask.shape)}")
        self.unit_mask = unit_mask.detach().to(torch.float32)
        self.alpha = float(alpha)
        self.site = _validate_intervention_site(site)
        self.token_injection_mode = _validate_token_injection_mode(token_injection_mode) if token_injection_mode else None
        self.handles: List[Any] = []
        self._attention_mask = None

    def prepare_batch(self, attention_mask: torch.Tensor):
        self._attention_mask = attention_mask

    def clear_batch(self):
        self._attention_mask = None

    def _get_batch_mask(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._attention_mask is None:
            raise RuntimeError("Attention mask must be provided before forward pass")
        mask = self._attention_mask.to(hidden_states.device)
        if mask.dim() != 2:
            raise ValueError(f"Expected attention_mask to be rank-2 [B,T], got shape={tuple(mask.shape)}")
        if mask.size(1) != hidden_states.size(1):
            raise ValueError(
                f"attention_mask length {mask.size(1)} does not match hidden_states length {hidden_states.size(1)}"
            )
        return mask

    def _apply_delta_to_hidden(self, hs: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        mode = self.token_injection_mode or "all_tokens"
        mode = _validate_token_injection_mode(mode)
        if mode == "all_tokens":
            return hs + delta

        mask = self._get_batch_mask(hs)
        mask_f = mask.unsqueeze(-1).to(dtype=hs.dtype)

        if mode == "non_pad_tokens":
            return hs + delta * mask_f

        if mode == "mean_masked":
            denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            delta_mean = (delta * mask_f).sum(dim=1, keepdim=True) / denom
            return hs + delta_mean * mask_f

        if mode == "last_token":
            idx = mask.sum(dim=1).long().clamp(min=1) - 1
            batch = torch.arange(hs.size(0), device=hs.device)
            modified = hs.clone()
            modified[batch, idx, :] = modified[batch, idx, :] + delta[batch, idx, :]
            return modified

        raise AssertionError(f"Unreachable token injection mode: {mode}")

    def register(self):
        unit_mask = self.unit_mask

        def _extract_hidden_from_output(output_obj):
            hs = output_obj
            if not torch.is_tensor(hs):
                hs = hs[0]
            return hs

        def _apply_scale(hs: torch.Tensor) -> torch.Tensor:
            signed_mask = unit_mask.to(hs.device).to(hs.dtype).view(1, 1, -1)
            delta = hs * (self.alpha * signed_mask)
            return self._apply_delta_to_hidden(hs, delta)

        def _post_hook(module, inputs, output):
            orig_output = output
            hs = _extract_hidden_from_output(output)
            modified = _apply_scale(hs)
            if torch.is_tensor(orig_output):
                return modified
            return (modified,) + tuple(orig_output[1:])

        def _pre_hook(module, inputs):
            if not inputs:
                return None
            hs = inputs[0]
            if not torch.is_tensor(hs):
                return None
            modified = _apply_scale(hs)
            return (modified,) + tuple(inputs[1:])

        self.remove()
        for layer_idx in self.layer_idxs:
            module, hook_kind = resolve_intervention_module(self.model, layer_idx=layer_idx, site=self.site)
            handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)
            self.handles.append(handle)
        nonzero_count = int((self.unit_mask != 0).sum().item())
        logger.info(
            "Registered AUSteer hooks at layers=%s site=%s (alpha=%s, selected_units=%d, token_mode=%s)",
            self.layer_idxs,
            self.site,
            self.alpha,
            nonzero_count,
            self.token_injection_mode or "all_tokens",
        )

    def remove(self):
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []
        self._attention_mask = None
        logger.info("AUSteer hooks removed.")


class SADIHeadSteering:
    """SADI-HEAD adapted to seq-cls attention output projection hooks."""

    def __init__(
        self,
        model,
        layer_indices: List[int],
        head_mask: torch.Tensor,
        alpha: float,
    ):
        self.model = model
        self.layer_indices = [int(layer_idx) for layer_idx in layer_indices]
        if not torch.is_tensor(head_mask):
            head_mask = torch.as_tensor(head_mask)
        if head_mask.dim() != 2:
            raise ValueError(f"head_mask must be rank-2 [layers, heads], got shape={tuple(head_mask.shape)}")
        if head_mask.size(0) != len(self.layer_indices):
            raise ValueError(
                f"head_mask layer dimension {head_mask.size(0)} does not match layer_indices length {len(self.layer_indices)}"
            )
        self.head_mask = head_mask.detach().to(torch.float32)
        self.alpha = float(alpha)
        self.num_heads, self.head_dim = _infer_attention_head_shape(model)
        if self.head_mask.size(1) != self.num_heads:
            raise ValueError(f"head_mask head dimension {self.head_mask.size(1)} does not match model heads {self.num_heads}")
        self.handles: List[Any] = []
        self._attention_mask = None

    def prepare_batch(self, attention_mask: torch.Tensor):
        self._attention_mask = attention_mask

    def clear_batch(self):
        self._attention_mask = None

    def register(self):
        def _make_hook(layer_position: int, layer_idx: int):
            def _hook(_module, inputs):
                if not inputs:
                    return None
                hidden = inputs[0]
                if not torch.is_tensor(hidden):
                    return None
                if hidden.size(-1) != self.num_heads * self.head_dim:
                    raise ValueError(
                        f"SADI-HEAD expected o_proj input last dim {self.num_heads * self.head_dim}, got {hidden.size(-1)} at layer {layer_idx}"
                    )
                head_mask = self.head_mask[layer_position].to(hidden.device).to(hidden.dtype).view(1, 1, self.num_heads, 1)
                if torch.count_nonzero(head_mask).item() == 0:
                    return None
                head_states = hidden.view(hidden.size(0), hidden.size(1), self.num_heads, self.head_dim)
                modified = head_states + self.alpha * head_states * head_mask
                return (modified.reshape_as(hidden),) + tuple(inputs[1:])

            return _hook

        self.remove()
        for layer_position, layer_idx in enumerate(self.layer_indices):
            o_proj = _resolve_attention_o_proj(self.model, layer_idx)
            self.handles.append(o_proj.register_forward_pre_hook(_make_hook(layer_position, layer_idx)))
        logger.info(
            "Registered SADI-HEAD hooks at layers=%s (alpha=%s, selected_heads=%d)",
            self.layer_indices,
            self.alpha,
            int(torch.count_nonzero(self.head_mask).item()),
        )

    def remove(self):
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []
        self._attention_mask = None
        logger.info("SADI-HEAD hooks removed.")





def load_theta(theta_path: str) -> Dict[str, Any]:
    obj = torch.load(theta_path, map_location='cpu')
    if isinstance(obj, dict):
        vectors = obj.get('vectors')
        if vectors is not None:
            if not torch.is_tensor(vectors):
                vectors = torch.as_tensor(vectors)
            obj['vectors'] = vectors.to(torch.float32)
            unit_mask = obj.get('unit_mask')
            if unit_mask is not None and not torch.is_tensor(unit_mask):
                unit_mask = torch.as_tensor(unit_mask)
            if unit_mask is not None:
                obj['unit_mask'] = unit_mask.to(torch.float32)
            selected_unit_scores = obj.get('selected_unit_scores')
            if selected_unit_scores is not None and not torch.is_tensor(selected_unit_scores):
                selected_unit_scores = torch.as_tensor(selected_unit_scores)
            if selected_unit_scores is not None:
                obj['selected_unit_scores'] = selected_unit_scores.to(torch.float32)
            selected_unit_indices = obj.get('selected_unit_indices')
            if selected_unit_indices is not None and not torch.is_tensor(selected_unit_indices):
                selected_unit_indices = torch.as_tensor(selected_unit_indices)
            if selected_unit_indices is not None:
                obj['selected_unit_indices'] = selected_unit_indices.to(torch.int64)
            head_mask = obj.get('head_mask')
            if head_mask is not None and not torch.is_tensor(head_mask):
                head_mask = torch.as_tensor(head_mask)
            if head_mask is not None:
                obj['head_mask'] = head_mask.to(torch.float32)
            head_scores = obj.get('head_scores')
            if head_scores is not None and not torch.is_tensor(head_scores):
                head_scores = torch.as_tensor(head_scores)
            if head_scores is not None:
                obj['head_scores'] = head_scores.to(torch.float32)
            for key in ('selected_layers', 'selected_layer_positions', 'selected_heads'):
                value = obj.get(key)
                if value is not None and not torch.is_tensor(value):
                    value = torch.as_tensor(value)
                if value is not None:
                    obj[key] = value.to(torch.int64)
            return obj
        delta = obj.get('delta') or obj.get('theta') or obj.get('mean_shift')
        if delta is not None:
            logger.warning('Theta file did not contain clustered vectors; wrapping legacy delta for compatibility.')
            if not torch.is_tensor(delta):
                delta = torch.as_tensor(delta)
            obj['vectors'] = delta.unsqueeze(0).to(torch.float32)
            obj.setdefault('temperature', cluster_temperature)
            obj.setdefault('site', 'block_output')
            return obj
        raise ValueError(f"Theta file at {theta_path} missing required keys")
    if torch.is_tensor(obj):
        logger.warning('Theta file is a raw tensor; interpreting as a single steering vector.')
        return {
            'vectors': obj.unsqueeze(0).to(torch.float32),
            'layer': None,
            'alpha': None,
            'temperature': cluster_temperature,
            'site': 'block_output',
        }
    raise ValueError(f'Unsupported theta file format at {theta_path}.')

def build_eval_dataloader(dataset_split, batch_size: int, collator):
    return DataLoader(
        dataset_split,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
    )


@torch.no_grad()
def evaluate_dataset_split(
    model,
    dataset_split,
    batch_size: int,
    collator,
    steering: Optional[Any] = None,
):
    dataloader = build_eval_dataloader(dataset_split, batch_size, collator)
    device = next(model.parameters()).device
    model.eval()
    preds_list = []
    labels_list = []

    if steering is not None:
        steering.register()

    try:
        for batch in dataloader:
            attention_mask = batch.get('attention_mask')
            if attention_mask is None:
                raise ValueError('Evaluation batch missing attention_mask')
            attention_mask = attention_mask.to(device)
            if steering is not None:
                steering.prepare_batch(attention_mask)

            labels = batch.get('labels')
            if labels is None:
                labels = batch.get('label')
            if labels is None:
                raise ValueError('Evaluation batch missing labels')
            labels_list.append(labels.cpu().numpy())

            inputs = {k: v.to(device) for k, v in batch.items() if k not in ('labels', 'label', 'sample_id')}
            outputs = model(**inputs)
            preds = outputs.logits.detach().argmax(dim=-1).cpu().numpy()
            preds_list.append(preds)

            if steering is not None:
                steering.clear_batch()
    finally:
        if steering is not None:
            steering.remove()

    preds = np.concatenate(preds_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    metrics = compute_metrics_from_predictions(labels, preds)
    return {
        "metrics": metrics,
        "preds": preds,
        "labels": labels,
    }


@torch.no_grad()
def capture_dataset_split_outputs(
    model,
    dataset_split,
    raw_split,
    batch_size: int,
    collator,
    layer_idx: int,
    site: str,
    pooling: str,
    text_column: str,
    text_pair_column: Optional[str],
    steering: Optional[Any] = None,
    include_texts: bool = True,
):
    dataloader = build_eval_dataloader(dataset_split, batch_size, collator)
    device = next(model.parameters()).device
    prev_return_dict = getattr(model.config, "return_dict", True)
    model.config.return_dict = True
    model.eval()

    representations: List[torch.Tensor] = []
    preds_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    sample_ids_list: List[np.ndarray] = []
    texts_list: List[str] = []

    capture: Dict[str, Optional[torch.Tensor]] = {"hs": None}
    handle = None

    def _extract_hidden_from_output(output_obj):
        hs = output_obj
        if not torch.is_tensor(hs):
            hs = hs[0]
        return hs

    def _pre_hook(_module, inputs):
        if not inputs:
            return
        if torch.is_tensor(inputs[0]):
            capture["hs"] = inputs[0]

    def _post_hook(_module, inputs, output):
        capture["hs"] = _extract_hidden_from_output(output)

    if steering is not None:
        steering.register()

    module, hook_kind = resolve_intervention_module(model, layer_idx=layer_idx, site=site)
    handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)

    try:
        for batch in dataloader:
            attention_mask = batch.get("attention_mask")
            if attention_mask is None:
                raise ValueError("Evaluation batch missing attention_mask during movement export")
            attention_mask = attention_mask.to(device)
            if steering is not None:
                steering.prepare_batch(attention_mask)

            labels = batch.get("labels")
            if labels is None:
                labels = batch.get("label")
            if labels is None:
                raise ValueError("Evaluation batch missing labels during movement export")
            labels = labels.to(device).long()

            sample_ids = batch.get("sample_id")
            if sample_ids is None:
                raise ValueError("Movement export requires tokenized eval splits to include 'sample_id'")
            if torch.is_tensor(sample_ids):
                sample_ids_np = sample_ids.detach().cpu().numpy()
            else:
                sample_ids_np = np.asarray(sample_ids, dtype=np.int64)

            capture["hs"] = None
            inputs = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "label", "sample_id")}
            outputs = model(**inputs)
            hs = capture.get("hs")
            if hs is None:
                raise RuntimeError(
                    f"Failed to capture activations for movement export at site='{site}' layer_idx={layer_idx}"
                )

            pooled = _pool_hidden_states(hs, attention_mask, pooling)
            preds = outputs.logits.detach().argmax(dim=-1).cpu().numpy()

            representations.append(pooled.detach().to(torch.float32).cpu())
            preds_list.append(preds)
            labels_list.append(labels.detach().cpu().numpy())
            sample_ids_list.append(sample_ids_np)

            if include_texts:
                for sample_id in sample_ids_np.tolist():
                    raw_example = raw_split[int(sample_id)]
                    texts_list.append(
                        _compose_text(
                            raw_example,
                            text_column=text_column,
                            text_pair_column=text_pair_column,
                        )
                    )

            if steering is not None:
                steering.clear_batch()
    finally:
        model.config.return_dict = prev_return_dict
        if handle is not None:
            handle.remove()
        if steering is not None:
            steering.remove()

    if not representations:
        raise ValueError("No representations were captured during movement export")

    reps = torch.cat(representations, dim=0).numpy().astype(np.float32)
    preds = np.concatenate(preds_list, axis=0).astype(np.int64)
    labels = np.concatenate(labels_list, axis=0).astype(np.int64)
    sample_ids = np.concatenate(sample_ids_list, axis=0).astype(np.int64)

    metrics = compute_metrics_from_predictions(labels, preds)
    payload = {
        "representations": reps,
        "preds": preds,
        "labels": labels,
        "sample_ids": sample_ids,
        "metrics": metrics,
    }
    if include_texts:
        payload["texts"] = texts_list
    return payload


def export_movement_file_for_configuration(
    model,
    dataset_split,
    raw_split,
    split_name: str,
    batch_size: int,
    collator,
    layer_idx: int,
    applied_layers: List[int],
    site: str,
    pooling: str,
    text_column: str,
    text_pair_column: Optional[str],
    method: str,
    alpha_value: float,
    steering: Any,
    output_path: str,
    include_texts: bool = True,
) -> str:
    before_capture = capture_dataset_split_outputs(
        model=model,
        dataset_split=dataset_split,
        raw_split=raw_split,
        batch_size=batch_size,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        pooling=pooling,
        text_column=text_column,
        text_pair_column=text_pair_column,
        steering=None,
        include_texts=include_texts,
    )
    after_capture = capture_dataset_split_outputs(
        model=model,
        dataset_split=dataset_split,
        raw_split=raw_split,
        batch_size=batch_size,
        collator=collator,
        layer_idx=layer_idx,
        site=site,
        pooling=pooling,
        text_column=text_column,
        text_pair_column=text_pair_column,
        steering=steering,
        include_texts=include_texts,
    )

    before_sample_ids = np.asarray(before_capture["sample_ids"], dtype=np.int64)
    after_sample_ids = np.asarray(after_capture["sample_ids"], dtype=np.int64)
    if before_sample_ids.shape != after_sample_ids.shape or not np.array_equal(before_sample_ids, after_sample_ids):
        raise ValueError("Movement export failed because before/after sample_id sequences do not align")

    before_labels = np.asarray(before_capture["labels"], dtype=np.int64)
    after_labels = np.asarray(after_capture["labels"], dtype=np.int64)
    if before_labels.shape != after_labels.shape or not np.array_equal(before_labels, after_labels):
        raise ValueError("Movement export failed because before/after label sequences do not align")

    payload: Dict[str, Any] = {
        "before_vectors": np.asarray(before_capture["representations"], dtype=np.float32),
        "after_vectors": np.asarray(after_capture["representations"], dtype=np.float32),
        "labels": before_labels,
        "predictions_before": np.asarray(before_capture["preds"], dtype=np.int64),
        "predictions_after": np.asarray(after_capture["preds"], dtype=np.int64),
        "sample_ids": before_sample_ids,
        "is_correct_before": np.asarray(before_capture["preds"], dtype=np.int64) == before_labels,
        "is_correct_after": np.asarray(after_capture["preds"], dtype=np.int64) == before_labels,
        "method": str(method),
        "alpha": float(alpha_value),
        "split": str(split_name),
        "layer": int(layer_idx),
        "applied_layers": np.asarray(applied_layers, dtype=np.int64),
        "site": str(site),
        "pooling": str(pooling),
        "num_samples": int(before_labels.shape[0]),
        "metrics_before_accuracy": float(before_capture["metrics"]["accuracy"]),
        "metrics_before_f1": float(before_capture["metrics"]["f1"]),
        "metrics_after_accuracy": float(after_capture["metrics"]["accuracy"]),
        "metrics_after_f1": float(after_capture["metrics"]["f1"]),
    }
    if include_texts and "texts" in before_capture:
        payload["texts"] = np.asarray(before_capture["texts"], dtype=object)

    saved_path = _save_movement_payload(output_path, payload)
    wr_count = int(((payload["is_correct_before"] == False) & (payload["is_correct_after"] == True)).sum())
    rw_count = int(((payload["is_correct_before"] == True) & (payload["is_correct_after"] == False)).sum())
    logger.info(
        "Saved movement file to %s (samples=%d, WR=%d, RW=%d, acc_before=%.4f, acc_after=%.4f)",
        saved_path,
        payload["num_samples"],
        wr_count,
        rw_count,
        payload["metrics_before_accuracy"],
        payload["metrics_after_accuracy"],
    )
    return saved_path




# -----------------------------
# Main training and evaluation flow
# -----------------------------
def main():
    set_all_seeds(seed)
    _validate_intervention_site(intervention_site)
    _validate_token_injection_mode(token_injection_mode)
    methods_to_run = _validate_steering_methods(steering_methods_to_run)
    movement_export_method_norm = None
    movement_export_split_norm = None
    if movement_export_enabled:
        movement_export_method_norm = _validate_movement_export_method(movement_export_method)
        movement_export_split_norm = str(movement_export_split).strip().lower()
        if movement_export_method_norm not in methods_to_run:
            methods_to_run.append(movement_export_method_norm)
            logger.info(
                "movement_export_enabled=True and method='%s' was not in steering_methods_to_run; appending it automatically.",
                movement_export_method_norm,
            )

    # ---- Dataset loading ----
    use_civil_comments = False
    effective_hf_name = hf_dataset_name
    if effective_hf_name is None and dataset_name is not None:
        effective_hf_name = dataset_name
    if effective_hf_name is not None and effective_hf_name.lower() == "google/civil_comments":
        use_civil_comments = True

    if use_civil_comments:
        ds = load_civil_comments_dataset(dataset_dir, civil_label_threshold)
    else:
        ds = load_task_dataset(
            dataset_dir=dataset_dir,
            seed_for_split=seed,
            validation_ratio=validation_ratio_if_missing,
            hf_name=effective_hf_name,
            hf_config=hf_dataset_config,
        )
    if train_subsample_ratio and 0 < train_subsample_ratio < 1:
        if "train" in ds:
            orig_len = len(ds["train"])
            keep = max(1, int(orig_len * train_subsample_ratio))
            ds["train"] = ds["train"].shuffle(seed=seed).select(range(keep))
            logger.info(
                "Subsampled train split from %d to %d samples (ratio=%.2f)",
                orig_len,
                len(ds["train"]),
                train_subsample_ratio,
            )
        else:
            logger.warning("Requested train subsample but no train split present; skipping subsample.")
    ds = _subsample_split(ds, "validation", validation_subsample_ratio, seed)
    ds = _subsample_split(ds, "test", test_subsample_ratio, seed)
    if use_civil_comments:
        text_column, text_pair_column = "text", None
    else:
        text_column, text_pair_column = resolve_text_columns(
            ds, primary_hint=text_column_hint, pair_hint=text_pair_column_hint
        )
    if text_pair_column is not None:
        logger.info("Detected text columns: %s + %s", text_column, text_pair_column)
    else:
        logger.info("Detected text column: %s", text_column)
    dataset_keys = _infer_dataset_keys(dataset_dir, effective_hf_name, hf_dataset_config, dataset_name)

    # ---- Tokenizer ----
    tokenizer = build_tokenizer(model_name_or_path)

    def _tok(batch):
        return tokenize_function(
            batch,
            tokenizer=tokenizer,
            max_len=max_len,
            text_column=text_column,
            text_pair_column=text_pair_column,
        )

    ds_with_ids = _add_sample_ids(ds)
    ds_tokenized = ds.map(
        _tok,
        batched=True,
        remove_columns=[c for c in ds["train"].column_names if c != "label"],
    )
    ds_tokenized_with_ids = ds_with_ids.map(
        _tok,
        batched=True,
        remove_columns=[c for c in ds_with_ids["train"].column_names if c not in {"label", "sample_id"}],
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of)

    # ---- Model setup ----
    label_names = _infer_label_names(ds, num_labels)
    actadd_pairs = _resolve_actadd_prompt_pairs(dataset_keys, label_names) if "actadd" in methods_to_run else []
    logger.info("Steering methods scheduled for evaluation: %s", methods_to_run)
    if actadd_pairs:
        logger.info("Resolved %d ActAdd prompt pairs for dataset keys=%s", len(actadd_pairs), dataset_keys)

    def _sanitize_split(dataset_dict: DatasetDict, split_name: str):
        if split_name not in dataset_dict:
            return
        dataset_split = dataset_dict[split_name]
        if "label" not in dataset_split.column_names:
            return
        labels = dataset_split["label"]
        valid_indices = []
        invalid = 0
        for idx, label in enumerate(labels):
            try:
                label_val = int(label)
            except (TypeError, ValueError):
                label_ok = False
            else:
                label_ok = 0 <= label_val < num_labels
            if label_ok:
                valid_indices.append(idx)
            else:
                invalid += 1
        if invalid == 0:
            return
        if valid_indices:
            dataset_dict[split_name] = dataset_split.select(valid_indices)
            logger.warning(
                "Split '%s' had %d invalid labels (expected in [0, %d)); kept %d samples.",
                split_name,
                invalid,
                num_labels,
                len(dataset_dict[split_name]),
            )
        else:
            dataset_dict[split_name] = dataset_split.select([])
            logger.warning(
                "Split '%s' had %d invalid labels and no valid samples; clearing split.",
                split_name,
                invalid,
                num_labels,
            )

    for split_key in list(ds_tokenized.keys()):
        _sanitize_split(ds_tokenized, split_key)
    for split_key in list(ds_tokenized_with_ids.keys()):
        _sanitize_split(ds_tokenized_with_ids, split_key)

    tokenized_split_sizes = {split_name: len(split_ds) for split_name, split_ds in ds_tokenized.items()}
    logger.info("Tokenized split sizes: %s", tokenized_split_sizes)

    config = AutoConfig.from_pretrained(model_name_or_path, num_labels=num_labels)
    problem_type = "single_label_classification"

    bnb_config = get_bnb_config(load_in_4bit)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        config=config,
        quantization_config=bnb_config,
        torch_dtype=(None if bnb_config else dtype),
        low_cpu_mem_usage=True,
    )

    # Ensure the model knows which token id is used for padding
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.problem_type = problem_type

    # ---- LoRA adapter handling ----
    adapter_path = None
    if resume_checkpoint is not None:
        adapter_path = resume_checkpoint if os.path.isabs(resume_checkpoint) else os.path.join(output_dir, resume_checkpoint)
    else:
        adapter_path = output_dir

    adapter_ready = adapter_available(adapter_path)
    clustered_routing_methods = [method for method in methods_to_run if method in SHARED_CLUSTER_ARTIFACT_METHODS]
    cluster_artifact_path = None
    if clustered_routing_methods:
        cluster_artifact_path = theta_path if "ours" in clustered_routing_methods else _artifact_path_for_method(theta_path, "clustered_shared")
    theta_ready = bool(reuse_steering_artifacts and cluster_artifact_path and os.path.isfile(cluster_artifact_path))
    if theta_ready:
        try:
            meta_obj = torch.load(cluster_artifact_path, map_location="cpu")
        except Exception as exc:
            logger.warning("Failed to inspect existing theta at %s: %s; will recompute.", cluster_artifact_path, exc)
            theta_ready = False
        else:
            if isinstance(meta_obj, dict):
                if 'vectors' not in meta_obj:
                    logger.info("Existing theta at %s does not contain clustered vectors; re-extracting.", cluster_artifact_path)
                    theta_ready = False
                else:
                    theta_method = str(meta_obj.get("method", "ours")).lower()
                    if theta_method != "ours":
                        logger.info(
                            "Existing theta at %s was generated for method='%s' instead of 'ours'; re-extracting.",
                            cluster_artifact_path,
                            theta_method,
                        )
                        theta_ready = False
                    theta_site = meta_obj.get("site")
                    if theta_site is None:
                        # Legacy clustered theta files may not store the intervention site; only accept for the default site.
                        if intervention_site != "block_output":
                            logger.info(
                                "Existing theta at %s missing 'site' metadata and current intervention_site='%s'; re-extracting.",
                                cluster_artifact_path,
                                intervention_site,
                            )
                            theta_ready = False
                    else:
                        if theta_site != intervention_site:
                            logger.info(
                                "Existing theta at %s was extracted for site='%s' but current intervention_site='%s'; re-extracting.",
                                cluster_artifact_path,
                                theta_site,
                                intervention_site,
                            )
                            theta_ready = False

    if auto_prepare:
        effective_skip_training = adapter_ready
        if adapter_ready:
            logger.info("Found existing LoRA adapter at %s; using it without retraining.", adapter_path)
        else:
            logger.info("LoRA adapter not found at %s; training will be executed.", adapter_path)
    else:
        effective_skip_training = skip_training
        if effective_skip_training and not adapter_ready:
            raise FileNotFoundError(f"skip_training=True but LoRA adapter not found at {adapter_path}")

    if effective_skip_training:
        if not adapter_ready:
            raise FileNotFoundError(f"Expected LoRA adapter at {adapter_path} but nothing was found")
        logger.info(f"Loading LoRA adapter from {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        model = model.eval()
    else:
        if load_in_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            task_type=TaskType.SEQ_CLS,
            bias=lora_bias,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    # ---- Training arguments ----
    os.makedirs(output_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        logging_steps=logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        bf16=(dtype==torch.bfloat16),
        fp16=(dtype==torch.float16),
        group_by_length=group_by_length,
        optim=optimizer,
        gradient_checkpointing=(not effective_skip_training and gradient_checkpointing),
        dataloader_num_workers=dataloader_num_workers,
        report_to="none",
    )

    def _compute_metrics(eval_pred):
        return compute_metrics(eval_pred)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tokenized["train"],
        eval_dataset=ds_tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
    )

    def _evaluate_with_optional_steering(split_name: str, steering: Optional[MeanShiftClusterSteering] = None):
        dataset_split = ds_tokenized.get(split_name)
        if dataset_split is None:
            logger.warning("Split '%s' not present; skipping evaluation.", split_name)
            return None
        if 'label' not in dataset_split.column_names:
            logger.warning("Split '%s' is missing labels; skipping evaluation.", split_name)
            return None
        if len(dataset_split) == 0:
            logger.warning("Split '%s' is empty; skipping evaluation.", split_name)
            return None
        return evaluate_dataset_split(
            model=model,
            dataset_split=dataset_split,
            batch_size=per_device_eval_batch_size,
            collator=data_collator,
            steering=steering,
        )


    if not effective_skip_training:
        logger.info("Training LoRA adapter...")
        trainer.train()
        logger.info("Saving trained LoRA adapter to %s", output_dir)
        trainer.save_model()  # Persist PEFT weights
        tokenizer.save_pretrained(output_dir)
        adapter_ready = True
        theta_ready = False  # Theta must be regenerated after training
        trainer.model.eval()
    else:
        logger.info("Skipping LoRA training and using existing adapter")
        trainer.model.eval()

    model = trainer.model  # Trainer may wrap the model object
    layers = resolve_model_layers(model)
    depth = len(layers)
    default_layer = depth // 2
    layer_for_theta = layer_override if layer_override is not None else default_layer

    candidate_splits = list(dict.fromkeys([*(theta_source_splits or []), theta_split]))
    if candidate_splits != ["validation"]:
        raise ValueError("Classification steering directions must be constructed on validation data.")
    dataset_splits = {}
    for split_name in candidate_splits:
        ds_candidate = ds_tokenized.get(split_name)
        if ds_candidate is None:
            continue
        if 'label' not in ds_candidate.column_names:
            continue
        if len(ds_candidate) == 0:
            continue
        dataset_splits[split_name] = ds_candidate
    batch_size_theta = theta_batch_size if theta_batch_size is not None else per_device_eval_batch_size
    alpha_to_store = alpha_override if alpha_override is not None else theta_alpha_for_save
    data_driven_methods = {
        "ours",
        "hard_routing",
        "uniform_average",
        "validation_samples_matched",
        "all_samples_clustering",
        "random_split",
        "meanshift",
        "caa",
        "austeer",
        "sadi_head",
    }
    if any(method in data_driven_methods for method in methods_to_run) and not dataset_splits:
        raise KeyError(f"No eligible splits available for steering extraction ({candidate_splits})")

    method_artifact_paths: Dict[str, str] = {method: _artifact_path_for_method(theta_path, method) for method in methods_to_run}
    if cluster_artifact_path is not None:
        for method in clustered_routing_methods:
            method_artifact_paths[method] = cluster_artifact_path

    if clustered_routing_methods:
        if not theta_ready:
            extract_and_save_theta(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                layer_idx=layer_for_theta,
                site=intervention_site,
                theta_path=cluster_artifact_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                cluster_k=cluster_k,
                cluster_random_state=cluster_random_state,
                cluster_n_init=cluster_n_init,
                max_error_samples=cluster_max_error_samples,
            )
        else:
            logger.info(
                "Using cached clustered steering artifact at %s for methods=%s",
                cluster_artifact_path,
                clustered_routing_methods,
            )

    if "random_split" in methods_to_run:
        random_split_path = method_artifact_paths["random_split"]
        if not _steering_artifact_usable(random_split_path, intervention_site, "random_split"):
            extract_and_save_random_split_theta(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                layer_idx=layer_for_theta,
                site=intervention_site,
                theta_path=random_split_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                group_k=random_split_k,
                random_state=random_split_random_state,
                max_error_samples=cluster_max_error_samples,
            )
        else:
            logger.info("Using cached steering artifact for method='random_split' at %s", random_split_path)

    if "validation_samples_matched" in methods_to_run:
        matched_path = method_artifact_paths["validation_samples_matched"]
        if not _steering_artifact_usable(matched_path, intervention_site, "validation_samples_matched"):
            extract_and_save_validation_samples_matched_theta(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                layer_idx=layer_for_theta,
                site=intervention_site,
                theta_path=matched_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                cluster_k=cluster_k,
                cluster_random_state=cluster_random_state,
                cluster_n_init=cluster_n_init,
                sample_random_state=matched_validation_random_state,
                max_error_samples=cluster_max_error_samples,
            )
        else:
            logger.info("Using cached steering artifact for method='validation_samples_matched' at %s", matched_path)

    if "all_samples_clustering" in methods_to_run:
        all_samples_path = method_artifact_paths["all_samples_clustering"]
        if not _steering_artifact_usable(all_samples_path, intervention_site, "all_samples_clustering"):
            extract_and_save_all_samples_theta(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                layer_idx=layer_for_theta,
                site=intervention_site,
                theta_path=all_samples_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                cluster_k=cluster_k,
                cluster_random_state=cluster_random_state,
                cluster_n_init=cluster_n_init,
            )
        else:
            logger.info("Using cached steering artifact for method='all_samples_clustering' at %s", all_samples_path)

    if "meanshift" in methods_to_run:
        meanshift_path = method_artifact_paths["meanshift"]
        if not _steering_artifact_usable(meanshift_path, intervention_site, "meanshift"):
            extract_and_save_label_meanshift(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                layer_idx=layer_for_theta,
                site=intervention_site,
                artifact_path=meanshift_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                num_labels=num_labels,
            )
        else:
            logger.info("Using cached steering artifact for method='meanshift' at %s", meanshift_path)

    if "caa" in methods_to_run:
        caa_path = method_artifact_paths["caa"]
        if not _steering_artifact_usable(caa_path, intervention_site, "caa"):
            extract_and_save_caa(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                layer_idx=layer_for_theta,
                site=intervention_site,
                artifact_path=caa_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                num_labels=num_labels,
                seed_value=seed,
            )
        else:
            logger.info("Using cached steering artifact for method='caa' at %s", caa_path)

    if "actadd" in methods_to_run:
        actadd_path = method_artifact_paths["actadd"]
        if not _steering_artifact_usable(actadd_path, intervention_site, "actadd"):
            extract_and_save_actadd(
                model=model,
                tokenizer=tokenizer,
                prompt_pairs=actadd_pairs,
                layer_idx=layer_for_theta,
                site=intervention_site,
                artifact_path=actadd_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                max_length=max_len,
            )
        else:
            logger.info("Using cached steering artifact for method='actadd' at %s", actadd_path)

    if "austeer" in methods_to_run:
        austeer_path = method_artifact_paths["austeer"]
        if not _steering_artifact_usable(austeer_path, intervention_site, "austeer"):
            extract_and_save_austeer(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                layer_idx=layer_for_theta,
                site=intervention_site,
                artifact_path=austeer_path,
                batch_size=batch_size_theta,
                pooling=theta_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                num_labels=num_labels,
                topk=austeer_topk,
                max_pairs=austeer_max_pairs,
                seed_value=austeer_pair_random_state,
            )
        else:
            logger.info("Using cached steering artifact for method='austeer' at %s", austeer_path)

    if "sadi_head" in methods_to_run:
        sadi_head_path = method_artifact_paths["sadi_head"]
        if not _steering_artifact_usable(sadi_head_path, SADI_HEAD_SITE, "sadi_head"):
            extract_and_save_sadi_head(
                model=model,
                dataset_splits=dataset_splits,
                collator=data_collator,
                artifact_path=sadi_head_path,
                batch_size=batch_size_theta,
                pooling=sadi_head_pooling,
                max_batches=theta_max_batches,
                alpha_value=alpha_to_store,
                temperature=cluster_temperature,
                num_labels=num_labels,
                topk=sadi_head_topk,
                max_pairs=sadi_head_max_pairs,
                seed_value=sadi_head_pair_random_state,
                layer_indices=sadi_head_layer_indices,
                score_mode=sadi_head_score_mode,
            )
        else:
            logger.info("Using cached steering artifact for method='sadi_head' at %s", sadi_head_path)

    # ----                      ----
    logger.info("Evaluating baseline (no mean-shift)...")
    baseline_eval_val = _evaluate_with_optional_steering("validation")
    if baseline_eval_val is None:
        raise ValueError("Alpha selection requires a nonempty labeled validation split.")
    baseline_eval_tst = _evaluate_with_optional_steering("test")
    metrics_val = baseline_eval_val["metrics"] if baseline_eval_val is not None else None
    metrics_tst = baseline_eval_tst["metrics"] if baseline_eval_tst is not None else None
    if metrics_val is not None:
        logger.info(f"[BASELINE] valid: {metrics_val}")
    else:
        logger.info("[BASELINE] valid: skipped (no data)")
    if metrics_tst is not None:
        logger.info(f"[BASELINE]  test: {metrics_tst}")
    else:
        logger.info("[BASELINE]  test: skipped (no data)")

    error_correction_split_name = _choose_error_correction_split_name(
        ds_tokenized,
        preferred_split=error_correction_preferred_split,
    )
    baseline_reference_eval = None
    if error_correction_split_name == "test":
        baseline_reference_eval = baseline_eval_tst
    elif error_correction_split_name == "validation":
        baseline_reference_eval = baseline_eval_val
    if baseline_reference_eval is not None:
        logger.info(
            "Error-correction metrics will use split='%s' with baseline accuracy=%.4f",
            error_correction_split_name,
            baseline_reference_eval["metrics"]["accuracy"],
        )
    else:
        logger.warning("No eligible split available for error-correction metrics; ECQ export will be skipped.")

    steering_comparisons = {}
    steering_artifacts = {}
    error_correction_comparisons = {}
    error_correction_all_rows: List[Dict[str, Any]] = []
    top_level_ours_results = None
    top_level_ours_info = None
    movement_export_result = None
    offsets = steering_layer_offsets if steering_layer_offsets is not None else [0]
    if not isinstance(offsets, (list, tuple)) or len(offsets) == 0:
        offsets = [0]

    for method in methods_to_run:
        artifact_path = method_artifact_paths[method]
        if not os.path.isfile(artifact_path):
            raise FileNotFoundError(f"steering artifact not found for method='{method}': {artifact_path}")

        logger.info("Loading steering artifact for method='%s' from %s ...", method, artifact_path)
        theta_data = load_theta(artifact_path)
        vectors = theta_data.get('vectors')
        if not torch.is_tensor(vectors):
            vectors = torch.as_tensor(vectors)
        if vectors.dim() == 1:
            vectors = vectors.unsqueeze(0)
        vectors = vectors.to(torch.float32)

        layer_from_file = theta_data.get('layer')
        alpha_from_file = theta_data.get('alpha')
        temperature_from_file = theta_data.get('temperature', cluster_temperature)
        pooling_from_file = theta_data.get('pooling', theta_pooling)

        layer_idx = layer_override if layer_override is not None else (layer_from_file if layer_from_file is not None else default_layer)
        alpha_default = alpha_override if alpha_override is not None else (alpha_from_file if alpha_from_file is not None else theta_alpha_for_save)
        pooling_for_eval = pooling_from_file or theta_pooling
        temperature_for_eval = temperature_from_file
        routing_mode_for_eval = ROUTING_METHOD_TO_MODE.get(method, "soft")
        if method == "austeer":
            routing_mode_for_eval = "unit_mask"
        if method == "sadi_head":
            routing_mode_for_eval = "dynamic_head_mask"

        if method == "sadi_head":
            applied_layers = [int(x) for x in theta_data.get("layer_indices", [])]
            if not applied_layers:
                raise ValueError(f"SADI-HEAD artifact missing layer_indices: {artifact_path}")
        else:
            applied_layers: List[int] = []
            invalid_layers: List[int] = []
            for off in offsets:
                try:
                    cand = int(layer_idx) + int(off)
                except (TypeError, ValueError):
                    logger.warning("Ignoring non-integer steering_layer_offset=%r", off)
                    continue
                if 0 <= cand < depth:
                    if cand not in applied_layers:
                        applied_layers.append(cand)
                else:
                    invalid_layers.append(cand)
            if invalid_layers:
                logger.warning(
                    "Some steering layers were out of range and will be skipped for method='%s': %s (valid range: [0, %d))",
                    method,
                    invalid_layers,
                    depth,
                )
            if not applied_layers:
                raise ValueError(f"No valid steering layers remained for method='{method}' after applying offsets={offsets} to base layer_idx={layer_idx}")

        hidden_size = getattr(model.config, 'hidden_size', None)
        if method != "sadi_head" and hidden_size is not None and vectors.shape[-1] != hidden_size:
            raise ValueError(
                f"theta vector dimension {vectors.shape[-1]} does not match hidden size {hidden_size} ({artifact_path})"
            )

        alpha_candidates = (
            [float(alpha_override)] if alpha_override is not None
            else list(dict.fromkeys(float(candidate) for candidate in alpha_grid))
        )
        if not alpha_candidates:
            raise ValueError("Provide at least one candidate alpha for validation.")
        if method == "austeer" and all(float(cand) <= 0 for cand in alpha_candidates):
            logger.warning(
                "AUSteer official usage typically scans positive alpha values; current alpha_candidates=%s may reverse the steering direction.",
                alpha_candidates,
            )

        logger.info(
            "Steering config [%s]: base_layer_idx=%s, applied_layers=%s / depth=%s, site=%s, vectors=%s, alpha_list=%s, routing=%s, token_mode=%s",
            method,
            layer_idx,
            applied_layers,
            depth,
            intervention_site,
            tuple(vectors.shape),
            alpha_candidates,
            routing_mode_for_eval,
            token_injection_mode,
        )

        method_results = {}
        if method == "ours":
            method_display = "SOFT-ROUTING"
        elif method == "hard_routing":
            method_display = "HARD-ROUTING"
        elif method == "uniform_average":
            method_display = "UNIFORM-AVERAGE"
        elif method == "validation_samples_matched":
            method_display = "MATCHED-VALIDATION-CLUST"
        elif method == "all_samples_clustering":
            method_display = "ALL-SAMPLES-CLUST"
        elif method == "random_split":
            method_display = "RANDOM-SPLIT"
        elif method == "austeer":
            method_display = "AUSTEER"
        elif method == "sadi_head":
            method_display = "SADI-HEAD"
        else:
            method_display = method.upper()

        def build_steering(alpha_candidate):
            if method == "sadi_head":
                head_mask = theta_data.get("head_mask")
                if head_mask is None:
                    raise ValueError(f"SADI-HEAD artifact missing head_mask: {artifact_path}")
                if not torch.is_tensor(head_mask):
                    head_mask = torch.as_tensor(head_mask)
                steering = SADIHeadSteering(
                    model=model,
                    layer_indices=applied_layers,
                    head_mask=head_mask.to(torch.float32),
                    alpha=alpha_candidate,
                )
            elif method == "austeer":
                unit_mask = theta_data.get("unit_mask")
                if unit_mask is None:
                    if vectors.size(0) != 1:
                        raise ValueError(
                            f"AUSteer artifact expects a single dense unit mask, got vectors shape={tuple(vectors.shape)}"
                        )
                    unit_mask = vectors.squeeze(0)
                if not torch.is_tensor(unit_mask):
                    unit_mask = torch.as_tensor(unit_mask)
                if unit_mask.dim() != 1:
                    raise ValueError(f"AUSteer unit mask must be rank-1 [H], got shape={tuple(unit_mask.shape)}")
                steering = AUSteerSteering(
                    model=model,
                    layer_idxs=applied_layers,
                    unit_mask=unit_mask.to(torch.float32),
                    alpha=alpha_candidate,
                    site=intervention_site,
                    token_injection_mode=token_injection_mode,
                )
            else:
                steering = MeanShiftClusterSteering(
                    model=model,
                    layer_idxs=applied_layers,
                    vectors=vectors,
                    alpha=alpha_candidate,
                    pooling=pooling_for_eval,
                    temperature=temperature_for_eval,
                    routing_mode=routing_mode_for_eval,
                    site=intervention_site,
                    token_injection_mode=token_injection_mode,
                )
            return steering

        for alpha_candidate in alpha_candidates:
            validation_result = _evaluate_with_optional_steering(
                "validation", steering=build_steering(alpha_candidate)
            )
            validation_metrics = validation_result["metrics"]
            logger.info("[%s alpha=%s] valid: %s", method_display, alpha_candidate, validation_metrics)
            method_results[str(alpha_candidate)] = {
                "valid": validation_metrics, "test": None, "error_correction": None,
            }

        selected_alpha = min(
            alpha_candidates,
            key=lambda alpha: (-method_results[str(alpha)]["valid"]["accuracy"], _alpha_sort_key(alpha)),
        )
        logger.info("Selected alpha=%s for method='%s' by validation accuracy.", selected_alpha, method)
        alpha_candidate = selected_alpha
        steering = build_steering(selected_alpha)
        eval_tst_ms = _evaluate_with_optional_steering("test", steering=steering)
        metrics_tst_ms = eval_tst_ms["metrics"] if eval_tst_ms is not None else None
        eval_val_ms = None
        if error_correction_split_name == "validation":
            eval_val_ms = _evaluate_with_optional_steering("validation", steering=steering)
        metrics_val_ms = method_results[str(selected_alpha)]["valid"]
        logger.info("[%s alpha=%s] test: %s", method_display, selected_alpha, metrics_tst_ms)

        error_correction_metrics = None
        selected_eval = None
        if baseline_reference_eval is not None and error_correction_split_name is not None:
            if error_correction_split_name == "test":
                selected_eval = eval_tst_ms
            elif error_correction_split_name == "validation":
                selected_eval = eval_val_ms
            if selected_eval is not None:
                error_correction_metrics = _compute_error_correction_metrics(
                    reference_eval=baseline_reference_eval,
                    steered_eval=selected_eval,
                    split_name=error_correction_split_name,
                )
                error_correction_row = {
                    "method": method,
                    "alpha": str(alpha_candidate),
                    **error_correction_metrics,
                }
                error_correction_all_rows.append(error_correction_row)
                logger.info(
                    "[%s alpha=%s] correction summary on %s: W->R=%d R->W=%d CR=%s FR=%s CP=%s ECQ=%s",
                    method_display,
                    alpha_candidate,
                    error_correction_split_name,
                    error_correction_metrics["W->R"],
                    error_correction_metrics["R->W"],
                    "None" if error_correction_metrics["CR"] is None else f"{error_correction_metrics['CR']:.4f}",
                    "None" if error_correction_metrics["FR"] is None else f"{error_correction_metrics['FR']:.4f}",
                    "None" if error_correction_metrics["CP"] is None else f"{error_correction_metrics['CP']:.4f}",
                    "None" if error_correction_metrics["ECQ"] is None else f"{error_correction_metrics['ECQ']:.4f}",
                )

        method_results[str(alpha_candidate)] = {
            'valid': metrics_val_ms,
            'test': metrics_tst_ms,
            'error_correction': error_correction_metrics,
        }

        if (
            movement_export_enabled
            and movement_export_result is None
            and method == movement_export_method_norm
            and _alpha_matches(alpha_candidate, movement_export_alpha)
        ):
            export_tokenized_split = ds_tokenized_with_ids.get(movement_export_split_norm)
            export_raw_split = ds_with_ids.get(movement_export_split_norm)
            if export_tokenized_split is None or export_raw_split is None:
                logger.warning(
                    "movement export requested for split='%s' but that split is unavailable; skipping export.",
                    movement_export_split_norm,
                )
            elif "label" not in export_tokenized_split.column_names:
                logger.warning(
                    "movement export requested for split='%s' but labels are missing; skipping export.",
                    movement_export_split_norm,
                )
            elif len(export_tokenized_split) == 0:
                logger.warning(
                    "movement export requested for split='%s' but the split is empty; skipping export.",
                    movement_export_split_norm,
                )
            else:
                export_path = movement_export_path or _default_movement_export_path(
                    base_output_dir=output_dir,
                    split_name=movement_export_split_norm,
                    method=method,
                    alpha_value=alpha_candidate,
                )
                movement_export_result = {
                    "requested_method": movement_export_method_norm,
                    "requested_alpha": float(movement_export_alpha),
                    "requested_split": movement_export_split_norm,
                    "resolved_method": method,
                    "resolved_alpha": float(alpha_candidate),
                    "path": export_movement_file_for_configuration(
                        model=model,
                        dataset_split=export_tokenized_split,
                        raw_split=export_raw_split,
                        split_name=movement_export_split_norm,
                        batch_size=per_device_eval_batch_size,
                        collator=data_collator,
                        layer_idx=layer_idx,
                        applied_layers=applied_layers,
                        site=intervention_site,
                        pooling=pooling_for_eval,
                        text_column=text_column,
                        text_pair_column=text_pair_column,
                        method=method,
                        alpha_value=float(alpha_candidate),
                        steering=steering,
                        output_path=export_path,
                        include_texts=movement_export_include_texts,
                    ),
                }

        method_info = {
            'method': method,
            'theta_path': artifact_path,
            'base_layer_idx': layer_idx,
            'applied_layers': applied_layers,
            'site': intervention_site,
            'site_from_file': theta_data.get('site'),
            'alpha_default': alpha_default,
            'alpha_selected_on_validation': selected_alpha,
            'alpha_grid': alpha_candidates,
            'vector_shape': [int(vectors.shape[0]), int(vectors.shape[1])],
            'source_splits': theta_data.get('splits'),
            'pooling': pooling_for_eval,
            'temperature': temperature_for_eval,
            'routing_mode': routing_mode_for_eval,
            'token_injection_mode': token_injection_mode,
            'cluster_counts': theta_data.get('cluster_counts'),
            'reference_mode': theta_data.get('reference_mode'),
            'source_kind': theta_data.get('source_kind'),
            'prompt_pairs': theta_data.get('prompt_pairs'),
            'austeer_topk': (
                int(theta_data['stats']['topk_used'])
                if isinstance(theta_data.get('stats'), dict) and theta_data['stats'].get('topk_used') is not None
                else None
            ),
            'austeer_selected_units': (
                int(theta_data['stats']['selected_unit_count'])
                if isinstance(theta_data.get('stats'), dict) and theta_data['stats'].get('selected_unit_count') is not None
                else None
            ),
            'sadi_head_topk': (
                int(theta_data['stats']['topk_used'])
                if method == "sadi_head" and isinstance(theta_data.get('stats'), dict) and theta_data['stats'].get('topk_used') is not None
                else None
            ),
            'sadi_head_selected_heads': (
                int(theta_data['stats']['selected_head_count'])
                if method == "sadi_head" and isinstance(theta_data.get('stats'), dict) and theta_data['stats'].get('selected_head_count') is not None
                else None
            ),
            'sadi_head_num_heads': theta_data.get('num_heads'),
            'sadi_head_head_dim': theta_data.get('head_dim'),
            'artifact_method': theta_data.get('method'),
            'stats': theta_data.get('stats'),
        }
        steering_comparisons[method] = method_results
        steering_artifacts[method] = method_info
        error_correction_comparisons[method] = {
            alpha_key: result.get('error_correction')
            for alpha_key, result in method_results.items()
        }
        if method == "ours":
            top_level_ours_results = method_results
            top_level_ours_info = method_info

    if movement_export_enabled and movement_export_result is None:
        logger.warning(
            "movement export was enabled but no file was produced. requested method='%s' alpha=%s split='%s'",
            movement_export_method_norm,
            movement_export_alpha,
            movement_export_split_norm,
        )

    summary = {
        'baseline': {'valid': metrics_val, 'test': metrics_tst},
        'steering_methods': methods_to_run,
        'steering_comparisons': steering_comparisons,
        'steering_artifacts': steering_artifacts,
        'error_correction': {
            'preferred_split': error_correction_preferred_split,
            'selected_split': error_correction_split_name,
            'baseline_reference': (
                {
                    'split': error_correction_split_name,
                    'accuracy': baseline_reference_eval["metrics"]["accuracy"],
                    'f1': baseline_reference_eval["metrics"]["f1"],
                    'num_samples': int(len(baseline_reference_eval["labels"])),
                    'W0': int((np.asarray(baseline_reference_eval["preds"]) != np.asarray(baseline_reference_eval["labels"])).sum()),
                    'R0': int((np.asarray(baseline_reference_eval["preds"]) == np.asarray(baseline_reference_eval["labels"])).sum()),
                }
                if baseline_reference_eval is not None and error_correction_split_name is not None
                else None
            ),
            'comparisons': error_correction_comparisons,
        },
        'data_config': {
            'validation_ratio_if_missing': validation_ratio_if_missing,
            'train_subsample_ratio': train_subsample_ratio,
            'validation_subsample_ratio': validation_subsample_ratio,
            'test_subsample_ratio': test_subsample_ratio,
            'tokenized_split_sizes': tokenized_split_sizes,
        },
        'movement_export': {
            'enabled': bool(movement_export_enabled),
            'requested_method': movement_export_method_norm,
            'requested_alpha': None if not movement_export_enabled else float(movement_export_alpha),
            'requested_split': movement_export_split_norm,
            'include_texts': bool(movement_export_include_texts),
            'path_override': movement_export_path,
            'result': movement_export_result,
        },
    }
    if top_level_ours_results is not None:
        summary['mean_shift'] = top_level_ours_results
        summary['theta_info'] = top_level_ours_info

    error_correction_best_rows = _select_best_error_correction_rows(error_correction_all_rows)
    summary['error_correction']['best_by_method'] = error_correction_best_rows

    with open(os.path.join(output_dir, 'evaluation_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved to {os.path.join(output_dir,'evaluation_summary.json')}")

    if error_correction_all_rows:
        all_csv_path = os.path.join(output_dir, error_correction_all_csv_name)
        best_csv_path = os.path.join(output_dir, error_correction_best_csv_name)
        _write_error_correction_csv(all_csv_path, error_correction_all_rows)
        _write_error_correction_csv(best_csv_path, error_correction_best_rows)
        logger.info("Saved error-correction detail CSV to %s", all_csv_path)
        logger.info("Saved best-by-method error-correction CSV to %s", best_csv_path)
    else:
        logger.warning("No error-correction rows were generated; CSV export skipped.")


if __name__ == "__main__":
    main()

