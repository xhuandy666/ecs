"""Plot errors and intervention trajectories from a specified model and split.

K-means uses hidden representations. PCA and optional UMAP are visualization
steps. Pass --adapter-path for an adapted model and --movement-file for a
trusted trajectory export. Plot settings and the chosen split are configurable.

The experiment settings are unassigned declarations. Fill in the settings
used by your task in the source before running the script.
"""
import argparse
import csv
import glob
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset, DatasetDict, Value, load_dataset as hf_load_dataset, load_from_disk
from peft import PeftModel
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    set_seed,
)

try:
    from transformers import BitsAndBytesConfig

    HAVE_BNB = True
except Exception:
    HAVE_BNB = False

try:
    import umap.umap_ as umap_module

    HAVE_UMAP = True
except Exception:
    HAVE_UMAP = False


logger = logging.getLogger("pca-error-visualization")


# Experiment settings. Fill in the declarations before running.
# The existing CLI arguments can override the values supplied here.
base_model_path: str
adapter_path: Optional[str]
dataset_dir: Optional[str]
hf_dataset_name: Optional[str]
hf_dataset_config: Optional[str]
split: str
validation_ratio_if_missing: float
text_column_hint: Optional[str]
text_pair_column_hint: Optional[str]
max_len: int
batch_size: int
layer: int
site: str
pooling: str
cluster_k: int
cluster_random_state: int
cluster_n_init: int
top_n: int
device: str
dtype: str
load_in_4bit: bool
seed: int
output_dir: str
title: str
movement_file: Optional[str]
movement_filter_mode: str
movement_max_samples: int
movement_selection_mode: str
movement_export_csv: bool
movement_correct_reference_max_samples: int
movement_correct_reference_alpha: float
movement_correct_reference_color: str
movement_background_error_alpha: float
movement_background_error_max_samples: int
movement_before_color: str
movement_before_marker: str
movement_after_color: str
movement_arrow_alpha: float
disable_hidden_state_fallback: bool
visualization_preprocessing: str
outlier_mode: str
outlier_percentile: float
outlier_affects_clustering: bool
include_correct_references: bool
correct_reference_max_samples: int
correct_reference_selection_mode: str
correct_reference_group_mode: str
correct_reference_alpha: float
correct_reference_color: str
pca_component_pairs: str
fit_pca_on_misclassified_only: bool
generate_umap: bool
umap_n_neighbors: int
umap_min_dist: float
umap_metric: str
save_pdf_for_all_plots: bool
plot_nearest_fraction_per_cluster: float
plot_nearest_min_points_per_cluster: int
plot_nearest_max_points_per_cluster: Optional[int]
show_mu_corr_in_misclassified_only: bool
show_arrows_in_misclassified_only: bool
share_pca_axis_limits_with_movement: bool

pad_to_multiple_of: Optional[int]
bnb_4bit_quant_type: str
bnb_4bit_use_double_quant: bool

TEXT_COLUMN_CANDIDATES = [
    "question",
    "question1",
    "sentence",
    "text",
    "text_a",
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
    "text_pair",
    "text_b",
    "text1",
    "sentence1",
    "text2",
    "sentence2",
    "hypothesis",
    "premise",
    "question2",
    "passage",
]
INTERVENTION_SITES = {
    "block_input",
    "block_output",
    "post_attn_residual",
    "post_mlp_residual",
}
POOLING_MODES = {"mean_non_pad", "last"}
PREPROCESSING_MODES = {"raw", "mean_centered", "l2_normalized", "mean_centered_l2_normalized"}
OUTLIER_MODES = {"none", "distance_to_mean_percentile", "distance_to_nearest_center_percentile"}
CORRECT_REFERENCE_SELECTION_MODES = {"random", "nearest_to_mu_corr"}
CORRECT_REFERENCE_GROUP_MODES = {"none", "auto_binary"}
MOVEMENT_FILTER_MODES = {"all", "wr_only"}
MOVEMENT_SELECTION_MODES = {"all", "random", "largest_shift"}


def set_all_seeds(seed: int) -> None:
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _maybe(path_value: Optional[str]) -> Optional[str]:
    return path_value if path_value and os.path.exists(path_value) else None


def _infer_label_names(dataset: DatasetDict, split_name: str, num_labels: int) -> List[str]:
    split_ds = dataset[split_name]
    label_feature = split_ds.features.get("label") if hasattr(split_ds, "features") else None
    names = list(getattr(label_feature, "names", []) or [])
    if names and len(names) >= num_labels:
        return [str(names[idx]) for idx in range(num_labels)]
    return [str(idx) for idx in range(num_labels)]


def _infer_num_labels(dataset: DatasetDict, split_name: str) -> int:
    split_ds = dataset[split_name]
    label_feature = split_ds.features.get("label") if hasattr(split_ds, "features") else None
    names = list(getattr(label_feature, "names", []) or [])
    if names:
        return len(names)

    labels = np.asarray(split_ds["label"], dtype=np.int64)
    if labels.size == 0:
        raise ValueError(f"Split '{split_name}' contains no labels.")
    return int(labels.max()) + 1


def _normalize_dataset_dict(ds: DatasetDict) -> DatasetDict:
    if not isinstance(ds, DatasetDict):
        raise TypeError("Expected a DatasetDict after loading dataset.")
    if "train" in ds and "labels" in ds["train"].column_names and "label" not in ds["train"].column_names:
        ds = ds.rename_column("labels", "label")
    if "train" in ds and "label" not in ds["train"].column_names and "answer" in ds["train"].column_names:
        ds = ds.rename_column("answer", "label")

    if "train" in ds:
        label_feature = ds["train"].features.get("label") if hasattr(ds["train"], "features") else None
        if isinstance(label_feature, Value) and label_feature.dtype == "bool":
            ds = ds.cast_column("label", Value("int64"))
    return ds


def _load_local_dataset(dataset_dir: str) -> Optional[DatasetDict]:
    import pandas as pd

    if not dataset_dir or not os.path.isdir(dataset_dir):
        return None

    try:
        loaded = DatasetDict.load_from_disk(dataset_dir)
        return _normalize_dataset_dict(loaded)
    except Exception:
        pass

    try:
        loaded = load_from_disk(dataset_dir)
        if isinstance(loaded, DatasetDict):
            return _normalize_dataset_dict(loaded)
    except Exception:
        pass

    patterns = {
        "train": ["train.arrow"],
        "validation": ["validation.arrow", "dev.arrow"],
        "test": ["test.arrow"],
    }
    data_files: Dict[str, List[str]] = {}
    for split_name, filenames in patterns.items():
        for filename in filenames:
            path_value = _maybe(os.path.join(dataset_dir, filename))
            if path_value:
                data_files[split_name] = [path_value]
                break
        if split_name not in data_files:
            matches = sorted(glob.glob(os.path.join(dataset_dir, f"*{split_name}*.arrow")))
            if matches:
                data_files[split_name] = matches
    if "train" in data_files:
        try:
            ds = DatasetDict(hf_load_dataset("arrow", data_files=data_files))
            return _normalize_dataset_dict(ds)
        except Exception as exc:
            logger.warning("Failed to load Arrow dataset from %s: %s", dataset_dir, exc)

    train_fp = _maybe(os.path.join(dataset_dir, "train.csv"))
    val_fp = _maybe(os.path.join(dataset_dir, "validation.csv")) or _maybe(os.path.join(dataset_dir, "dev.csv"))
    test_fp = _maybe(os.path.join(dataset_dir, "test.csv"))

    if train_fp and val_fp:
        def load_csv(path_value: str) -> Dataset:
            df = pd.read_csv(path_value)
            text_col = next((name for name in TEXT_COLUMN_CANDIDATES if name in df.columns), None)
            if text_col is None:
                raise ValueError(f"{path_value} must contain one of {TEXT_COLUMN_CANDIDATES} as text column")
            if "label" in df.columns:
                label_col = "label"
            elif "labels" in df.columns:
                label_col = "labels"
            else:
                raise ValueError(f"{path_value} must contain a 'label' or 'labels' column")
            text_pair_col = next((name for name in TEXT_PAIR_COLUMN_CANDIDATES if name in df.columns and name != text_col), None)
            keep_cols = [text_col, label_col]
            rename_map = {text_col: "text", label_col: "label"}
            if text_pair_col is not None:
                keep_cols.append(text_pair_col)
                rename_map[text_pair_col] = "text_pair"
            df = df[keep_cols].rename(columns=rename_map)
            return Dataset.from_pandas(df, preserve_index=False)

        try:
            out = {
                "train": load_csv(train_fp),
                "validation": load_csv(val_fp),
            }
            if test_fp:
                out["test"] = load_csv(test_fp)
            return _normalize_dataset_dict(DatasetDict(out))
        except Exception as exc:
            logger.warning("Failed to load CSV dataset from %s: %s", dataset_dir, exc)

    return None


def resolve_text_columns(
    dataset: DatasetDict,
    primary_hint: Optional[str] = None,
    pair_hint: Optional[str] = None,
    split_name: str = "train",
) -> Tuple[str, Optional[str]]:
    split_to_probe = split_name if split_name in dataset else next(iter(dataset.keys()))
    columns = list(dataset[split_to_probe].column_names)

    primary = None
    if primary_hint and primary_hint in columns:
        primary = primary_hint
    else:
        for name in TEXT_COLUMN_CANDIDATES:
            if name in columns:
                primary = name
                break
    if primary is None:
        raise ValueError(
            f"Dataset must contain one of {TEXT_COLUMN_CANDIDATES} as the primary text column."
        )

    pair = None
    if pair_hint and pair_hint in columns and pair_hint != primary:
        pair = pair_hint
    else:
        for name in TEXT_PAIR_COLUMN_CANDIDATES:
            if name in columns and name != primary:
                pair = name
                break
    return primary, pair


def load_dataset(
    dataset_dir: Optional[str],
    hf_dataset_name: Optional[str],
    hf_dataset_config: Optional[str],
    validation_ratio_if_missing: float,
    seed: int,
) -> DatasetDict:
    ds = None
    if dataset_dir:
        ds = _load_local_dataset(dataset_dir)
        if ds is not None:
            logger.info("Loaded dataset from %s", dataset_dir)

    if ds is None:
        if not hf_dataset_name:
            raise ValueError("Either dataset_dir or hf_dataset_name must be provided.")
        if hf_dataset_config:
            logger.info("Loading dataset '%s/%s' from HuggingFace hub", hf_dataset_name, hf_dataset_config)
            ds = hf_load_dataset(hf_dataset_name, hf_dataset_config)
        else:
            logger.info("Loading dataset '%s' from HuggingFace hub", hf_dataset_name)
            ds = hf_load_dataset(hf_dataset_name)
        ds = _normalize_dataset_dict(ds)

    if "train" not in ds:
        raise ValueError("Loaded dataset does not contain a 'train' split.")

    if "validation" not in ds:
        logger.info(
            "Validation split is missing; sampling %.0f%% of train as validation.",
            validation_ratio_if_missing * 100.0,
        )
        split_obj = ds["train"].train_test_split(test_size=validation_ratio_if_missing, seed=seed)
        out = {
            "train": split_obj["train"],
            "validation": split_obj["test"],
        }
        if "test" in ds:
            out["test"] = ds["test"]
        ds = DatasetDict(out)

    return ds


def build_tokenizer(model_source: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenize_function(
    examples: Dict[str, List[Any]],
    tokenizer: AutoTokenizer,
    max_len: int,
    text_column: str,
    text_pair_column: Optional[str],
) -> Dict[str, Any]:
    if text_pair_column is not None:
        return tokenizer(
            examples[text_column],
            examples[text_pair_column],
            truncation=True,
            max_length=max_len,
        )
    return tokenizer(
        examples[text_column],
        truncation=True,
        max_length=max_len,
    )


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    lowered = str(dtype_name).strip().lower()
    if lowered == "auto":
        if torch.cuda.is_available():
            major = torch.cuda.get_device_capability(0)[0]
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if lowered not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'.")
    return mapping[lowered]


def _resolve_device(device_name: str) -> str:
    lowered = str(device_name).strip().lower()
    if lowered == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return lowered


def _get_bnb_config(load_in_4bit: bool, dtype: torch.dtype, device: str):
    if not load_in_4bit:
        return None
    if device == "cpu":
        logger.warning("load_in_4bit=True but device=cpu; disabling 4-bit loading.")
        return None
    if not HAVE_BNB:
        logger.warning("BitsAndBytes is unavailable; disabling 4-bit loading.")
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=dtype,
    )


def load_model_and_tokenizer(
    base_model_path: str,
    adapter_path: Optional[str],
    num_labels: int,
    load_in_4bit: bool,
    dtype_name: str,
    device_name: str,
) -> Tuple[torch.nn.Module, AutoTokenizer, str]:
    device = _resolve_device(device_name)
    dtype = _resolve_dtype(dtype_name)
    bnb_config = _get_bnb_config(load_in_4bit=load_in_4bit, dtype=dtype, device=device)

    tokenizer_source = base_model_path
    if adapter_path and os.path.isdir(adapter_path):
        if os.path.isfile(os.path.join(adapter_path, "tokenizer_config.json")):
            tokenizer_source = adapter_path
    tokenizer = build_tokenizer(tokenizer_source)

    config = AutoConfig.from_pretrained(base_model_path, num_labels=num_labels)
    model_kwargs: Dict[str, Any] = {
        "config": config,
        "low_cpu_mem_usage": True,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = dtype

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        **model_kwargs,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if adapter_path:
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(f"Adapter path does not exist: {adapter_path}")
        logger.info("Loading PEFT adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)

    if bnb_config is None:
        model.to(device)
    model.eval()
    return model, tokenizer, device


def _maybe_module_sequence(obj: Any) -> Optional[Sequence[nn.Module]]:
    if isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
        first = obj[0]
        if isinstance(first, nn.Module):
            return obj
    return None


def _resolve_attr_path(root: Any, path: str) -> Optional[Any]:
    current = root
    for part in path.split("."):
        if current is None or not hasattr(current, part):
            return None
        try:
            current = getattr(current, part)
        except AttributeError:
            return None
    return current


def resolve_model_layers(model) -> Sequence[nn.Module]:
    candidate_paths = [
        "base_model.model.model.layers",
        "base_model.model.layers",
        "model.model.layers",
        "model.layers",
        "base_model.model.decoder.layers",
        "model.decoder.layers",
        "decoder.layers",
        "transformer.h",
    ]

    for path in candidate_paths:
        obj = _resolve_attr_path(model, path)
        module_seq = _maybe_module_sequence(obj)
        if module_seq is not None:
            logger.info("Resolved transformer layers via path: %s", path)
            return module_seq

    seen = set()
    queue: List[Tuple[str, Any]] = [("model", model)]

    while queue:
        node_name, node = queue.pop(0)
        if id(node) in seen:
            continue
        seen.add(id(node))

        module_seq = _maybe_module_sequence(node)
        if module_seq is not None:
            logger.info("Resolved transformer layers via recursive search at: %s", node_name)
            return module_seq

        if isinstance(node, nn.Module):
            for child_name, child in node.named_children():
                if id(child) not in seen:
                    queue.append((f"{node_name}.{child_name}", child))
        elif isinstance(node, (list, tuple)):
            for idx, child in enumerate(node):
                if isinstance(child, nn.Module) and id(child) not in seen:
                    queue.append((f"{node_name}[{idx}]", child))

    raise RuntimeError("Could not resolve transformer layers for the loaded model.")


def _getattr_any(obj: Any, names: Sequence[str]) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def resolve_intervention_module(model, layer_idx: int, site: str) -> Tuple[nn.Module, str]:
    if site not in INTERVENTION_SITES:
        raise ValueError(f"Unknown site '{site}'. Must be one of {sorted(INTERVENTION_SITES)}")
    block_list = resolve_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(block_list):
        raise IndexError(f"layer_idx={layer_idx} out of range [0, {len(block_list) - 1}]")

    target_block = block_list[layer_idx]
    if site == "block_input":
        return target_block, "pre"
    if site in ("block_output", "post_mlp_residual"):
        return target_block, "post"
    if site == "post_attn_residual":
        ln = _getattr_any(target_block, ["post_attention_layernorm", "ln_2", "post_attn_layernorm", "ln2"])
        if ln is None or not isinstance(ln, nn.Module):
            raise AttributeError(
                "Could not resolve post-attn layernorm module for 'post_attn_residual'."
            )
        return ln, "pre"
    raise AssertionError(f"Unhandled site '{site}'")


def _pool_hidden_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling not in POOLING_MODES:
        raise ValueError(f"Unknown pooling mode '{pooling}'. Must be one of {sorted(POOLING_MODES)}")
    if pooling == "mean_non_pad":
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (hidden_states * mask).sum(dim=1) / denom
    idx = attention_mask.sum(dim=1).long().clamp(min=1) - 1
    return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), idx, :]


def _fallback_hidden_from_outputs(
    outputs,
    layer_idx: int,
    site: str,
) -> Optional[torch.Tensor]:
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is None:
        return None

    if site == "block_input":
        if layer_idx < len(hidden_states):
            return hidden_states[layer_idx]
        return None
    if site in ("block_output", "post_mlp_residual"):
        hs_idx = layer_idx + 1
        if hs_idx < len(hidden_states):
            return hidden_states[hs_idx]
        return None
    return None


def _compose_text(example: Dict[str, Any], text_column: str, text_pair_column: Optional[str]) -> str:
    text_a = str(example.get(text_column, ""))
    if text_pair_column is None:
        return text_a
    text_b = str(example.get(text_pair_column, ""))
    return f"{text_a} [SEP] {text_b}"


def _add_sample_ids(dataset: DatasetDict) -> DatasetDict:
    out: Dict[str, Dataset] = {}
    for split_name, split_ds in dataset.items():
        out[split_name] = split_ds.map(
            lambda _example, idx: {"sample_id": idx},
            with_indices=True,
        )
    return DatasetDict(out)


def build_tokenized_split(
    split_ds: Dataset,
    tokenizer: AutoTokenizer,
    max_len: int,
    text_column: str,
    text_pair_column: Optional[str],
) -> Dataset:
    remove_columns = [column for column in split_ds.column_names if column not in {"label", "sample_id"}]

    def _tok(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
        return tokenize_function(
            batch,
            tokenizer=tokenizer,
            max_len=max_len,
            text_column=text_column,
            text_pair_column=text_pair_column,
        )

    tokenized = split_ds.map(_tok, batched=True, remove_columns=remove_columns)
    return tokenized


@torch.no_grad()
def extract_representations(
    model,
    dataset_split: Dataset,
    raw_split: Dataset,
    collator,
    batch_size: int,
    layer_idx: int,
    pooling: str,
    site: str,
    text_column: str,
    text_pair_column: Optional[str],
    use_hidden_state_fallback: bool = True,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    model.eval()

    dataloader = DataLoader(
        dataset_split,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        pin_memory=(str(device).startswith("cuda")),
    )

    capture: Dict[str, Optional[torch.Tensor]] = {"hs": None}
    module, hook_kind = resolve_intervention_module(model, layer_idx=layer_idx, site=site)
    prev_return_dict = getattr(model.config, "return_dict", True)
    model.config.return_dict = True

    def _extract_hidden_from_output(output_obj) -> torch.Tensor:
        hs = output_obj
        if not torch.is_tensor(hs):
            hs = hs[0]
        return hs

    def _pre_hook(_module, inputs):
        if inputs and torch.is_tensor(inputs[0]):
            capture["hs"] = inputs[0]

    def _post_hook(_module, _inputs, output):
        capture["hs"] = _extract_hidden_from_output(output)

    handle = (
        module.register_forward_pre_hook(_pre_hook)
        if hook_kind == "pre"
        else module.register_forward_hook(_post_hook)
    )

    vectors: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    preds_all: List[np.ndarray] = []
    sample_ids_all: List[np.ndarray] = []
    texts_all: List[str] = []

    try:
        for batch in dataloader:
            capture["hs"] = None
            sample_ids = batch["sample_id"].cpu().numpy()

            labels = batch.get("labels")
            if labels is None:
                labels = batch.get("label")
            if labels is None:
                raise ValueError("Batch is missing labels.")
            labels = labels.to(device).long()

            attention_mask = batch.get("attention_mask")
            if attention_mask is None:
                raise ValueError("Batch is missing attention_mask.")
            attention_mask = attention_mask.to(device)

            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key not in {"labels", "label", "sample_id"}
            }

            outputs = model(**inputs)
            hidden_states = capture.get("hs")
            if hidden_states is None and use_hidden_state_fallback:
                outputs = model(**inputs, output_hidden_states=True, return_dict=True)
                hidden_states = _fallback_hidden_from_outputs(outputs, layer_idx=layer_idx, site=site)
            if hidden_states is None:
                raise RuntimeError(
                    f"Failed to capture hidden states at layer={layer_idx}, site={site}. "
                    "Try block_output or enable fallback support."
                )

            pooled = _pool_hidden_states(hidden_states, attention_mask, pooling)
            logits = outputs.logits.detach()
            preds = logits.argmax(dim=-1)

            vectors.append(pooled.detach().to(torch.float32).cpu().numpy())
            labels_all.append(labels.detach().cpu().numpy())
            preds_all.append(preds.detach().cpu().numpy())
            sample_ids_all.append(sample_ids)

            for sample_id in sample_ids.tolist():
                raw_example = raw_split[int(sample_id)]
                texts_all.append(_compose_text(raw_example, text_column=text_column, text_pair_column=text_pair_column))
    finally:
        handle.remove()
        model.config.return_dict = prev_return_dict

    representations = np.concatenate(vectors, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)
    preds_np = np.concatenate(preds_all, axis=0)
    sample_ids_np = np.concatenate(sample_ids_all, axis=0)
    is_correct = preds_np == labels_np

    if representations.shape[0] != len(texts_all):
        raise RuntimeError("Representation count does not match collected text count.")

    return {
        "representations": representations,
        "labels": labels_np,
        "predictions": preds_np,
        "sample_ids": sample_ids_np,
        "texts": texts_all,
        "is_correct": is_correct,
    }


def preprocess_representations(
    vectors: np.ndarray,
    mode: str,
    fit_vectors: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    mode = str(mode).strip().lower()
    if mode not in PREPROCESSING_MODES:
        raise ValueError(f"Unknown preprocessing mode '{mode}'. Must be one of {sorted(PREPROCESSING_MODES)}")
    vectors = np.asarray(vectors, dtype=np.float32)
    fit_vectors = vectors if fit_vectors is None else np.asarray(fit_vectors, dtype=np.float32)

    mean_vector = None
    transformed = vectors.copy()

    if mode in {"mean_centered", "mean_centered_l2_normalized"}:
        mean_vector = fit_vectors.mean(axis=0).astype(np.float32)
        transformed = transformed - mean_vector
    if mode in {"l2_normalized", "mean_centered_l2_normalized"}:
        norms = np.linalg.norm(transformed, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)
        transformed = transformed / norms

    state = {
        "mode": mode,
        "mean_vector": mean_vector,
    }
    return transformed.astype(np.float32), state


def apply_preprocessing(vectors: np.ndarray, state: Dict[str, Any]) -> np.ndarray:
    mode = str(state.get("mode", "raw")).strip().lower()
    mean_vector = state.get("mean_vector")
    transformed = np.asarray(vectors, dtype=np.float32).copy()
    if mode in {"mean_centered", "mean_centered_l2_normalized"} and mean_vector is not None:
        transformed = transformed - np.asarray(mean_vector, dtype=np.float32)
    if mode in {"l2_normalized", "mean_centered_l2_normalized"}:
        norms = np.linalg.norm(transformed, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)
        transformed = transformed / norms
    return transformed.astype(np.float32)


def _parse_component_pairs(spec: str) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid PCA component pair specification: '{chunk}'")
        first, second = int(parts[0]), int(parts[1])
        if first <= 0 or second <= 0 or first == second:
            raise ValueError(f"Invalid PCA component pair: '{chunk}'")
        pair = (first, second)
        if pair not in pairs:
            pairs.append(pair)
    if not pairs:
        raise ValueError("At least one PCA component pair must be provided.")
    return pairs


def _derive_dataset_name(dataset_dir: Optional[str], hf_name: Optional[str], hf_config: Optional[str]) -> str:
    if hf_name:
        return f"{hf_name}:{hf_config}" if hf_config else str(hf_name)
    if dataset_dir:
        return os.path.basename(os.path.normpath(dataset_dir))
    return "unknown_dataset"


def _sample_reference_indices(total_count: int, max_samples: Optional[int], random_state: int) -> np.ndarray:
    if max_samples is None or total_count <= max_samples:
        return np.arange(total_count, dtype=np.int64)
    rng = np.random.default_rng(random_state)
    sampled = rng.choice(total_count, size=int(max_samples), replace=False)
    return np.sort(sampled.astype(np.int64))


def select_correct_reference_indices(
    reference_vectors: np.ndarray,
    mu_corr: np.ndarray,
    max_samples: Optional[int],
    selection_mode: str,
    random_state: int,
    preprocess_state: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    selection_mode = str(selection_mode).strip().lower()
    if selection_mode not in CORRECT_REFERENCE_SELECTION_MODES:
        raise ValueError(
            f"Unknown correct reference selection mode '{selection_mode}'. "
            f"Must be one of {sorted(CORRECT_REFERENCE_SELECTION_MODES)}"
        )

    reference_vectors = np.asarray(reference_vectors, dtype=np.float32)
    total_count = int(reference_vectors.shape[0])
    if total_count == 0:
        return np.zeros(0, dtype=np.int64)

    if selection_mode == "random":
        return _sample_reference_indices(
            total_count=total_count,
            max_samples=max_samples,
            random_state=random_state,
        )

    reference_for_distance = reference_vectors
    mu_corr_for_distance = np.asarray(mu_corr, dtype=np.float32).reshape(1, -1)
    if preprocess_state is not None:
        reference_for_distance = apply_preprocessing(reference_vectors, preprocess_state)
        mu_corr_for_distance = apply_preprocessing(mu_corr_for_distance, preprocess_state)

    distances = np.linalg.norm(reference_for_distance - mu_corr_for_distance, axis=1)
    order = np.argsort(distances, kind="stable")
    if max_samples is not None:
        order = order[: int(max_samples)]
    return order.astype(np.int64)


def select_nearest_points_per_cluster(
    vectors: np.ndarray,
    cluster_ids: np.ndarray,
    centers: np.ndarray,
    fraction: float,
    min_points_per_cluster: int,
    max_points_per_cluster: Optional[int] = None,
) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    centers = np.asarray(centers, dtype=np.float32)

    if fraction is None or float(fraction) >= 1.0:
        return np.ones(vectors.shape[0], dtype=bool)
    if float(fraction) <= 0.0:
        raise ValueError(f"plot_nearest_fraction_per_cluster must be in (0, 1], got {fraction}")

    selected_mask = np.zeros(vectors.shape[0], dtype=bool)
    unique_clusters = sorted(set(cluster_ids.tolist()))
    for cluster_id in unique_clusters:
        cluster_mask = cluster_ids == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_vectors = vectors[cluster_mask]
        cluster_size = int(cluster_vectors.shape[0])
        if cluster_size == 0:
            continue

        keep_count = int(np.ceil(cluster_size * float(fraction)))
        keep_count = max(int(min_points_per_cluster), keep_count)
        keep_count = min(cluster_size, keep_count)
        if max_points_per_cluster is not None:
            keep_count = min(keep_count, int(max_points_per_cluster))
            keep_count = max(1, keep_count)

        distances = np.linalg.norm(cluster_vectors - centers[cluster_id], axis=1)
        nearest_local = np.argsort(distances)[:keep_count]
        selected_mask[cluster_indices[nearest_local]] = True

    return selected_mask


def detect_outliers(
    error_vectors: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_centers: np.ndarray,
    mode: str,
    percentile: float,
) -> Dict[str, Any]:
    mode = str(mode).strip().lower()
    if mode not in OUTLIER_MODES:
        raise ValueError(f"Unknown outlier mode '{mode}'. Must be one of {sorted(OUTLIER_MODES)}")

    error_vectors = np.asarray(error_vectors, dtype=np.float32)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    cluster_centers = np.asarray(cluster_centers, dtype=np.float32)
    num_points = int(error_vectors.shape[0])

    distance_to_mean = np.linalg.norm(error_vectors - error_vectors.mean(axis=0, keepdims=True), axis=1)
    distance_to_center = np.linalg.norm(error_vectors - cluster_centers[cluster_ids], axis=1)

    if mode == "none" or percentile <= 0.0 or num_points == 0:
        mask = np.zeros(num_points, dtype=bool)
        return {
            "mask": mask,
            "distance_to_mean": distance_to_mean,
            "distance_to_center": distance_to_center,
            "threshold": None,
            "mode": mode,
        }

    score = distance_to_mean if mode == "distance_to_mean_percentile" else distance_to_center
    num_remove = int(np.floor(num_points * float(percentile) / 100.0))
    if num_remove <= 0:
        mask = np.zeros(num_points, dtype=bool)
        return {
            "mask": mask,
            "distance_to_mean": distance_to_mean,
            "distance_to_center": distance_to_center,
            "threshold": None,
            "mode": mode,
        }
    threshold = np.percentile(score, 100.0 - float(percentile))
    mask = score >= threshold
    num_marked = int(mask.sum())

    logger.info(
        "Outlier detection mode=%s percentile=%.3f removed=%d/%d",
        mode,
        percentile,
        num_marked,
        num_points,
    )
    return {
        "mask": mask,
        "distance_to_mean": distance_to_mean,
        "distance_to_center": distance_to_center,
        "threshold": float(threshold),
        "mode": mode,
    }


def cluster_errors(
    error_vectors: np.ndarray,
    cluster_k: int,
    random_state: int,
    n_init: int,
) -> Dict[str, Any]:
    if error_vectors.size == 0 or error_vectors.shape[0] == 0:
        raise ValueError("No misclassified samples were found; cannot run clustering.")

    usable_k = min(int(cluster_k), int(error_vectors.shape[0]))
    if usable_k <= 0:
        raise ValueError(f"cluster_k must be positive, got {cluster_k}")
    if usable_k != cluster_k:
        logger.warning(
            "Requested cluster_k=%d but only %d error samples are available; using K=%d.",
            cluster_k,
            error_vectors.shape[0],
            usable_k,
        )

    kmeans = KMeans(
        n_clusters=usable_k,
        random_state=random_state,
        n_init=n_init,
    )
    cluster_ids = kmeans.fit_predict(error_vectors)
    centers = kmeans.cluster_centers_.astype(np.float32)

    silhouette = None
    if usable_k >= 2 and error_vectors.shape[0] > usable_k:
        try:
            silhouette = float(silhouette_score(error_vectors, cluster_ids))
        except Exception as exc:
            logger.warning("Failed to compute silhouette score: %s", exc)

    return {
        "cluster_ids": cluster_ids,
        "centers": centers,
        "kmeans": kmeans,
        "usable_k": usable_k,
        "silhouette_score": silhouette,
    }


def compute_cluster_diagnostics(
    error_vectors: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_centers: np.ndarray,
    mu_corr: np.ndarray,
) -> Dict[str, Any]:
    error_vectors = np.asarray(error_vectors, dtype=np.float32)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    cluster_centers = np.asarray(cluster_centers, dtype=np.float32)
    mu_corr = np.asarray(mu_corr, dtype=np.float32)

    silhouette = None
    davies_bouldin = None
    calinski_harabasz = None
    unique_clusters = sorted(set(cluster_ids.tolist()))
    if len(unique_clusters) >= 2 and error_vectors.shape[0] > len(unique_clusters):
        try:
            silhouette = float(silhouette_score(error_vectors, cluster_ids))
        except Exception as exc:
            logger.warning("Failed to compute silhouette score: %s", exc)
        try:
            davies_bouldin = float(davies_bouldin_score(error_vectors, cluster_ids))
        except Exception as exc:
            logger.warning("Failed to compute Davies-Bouldin index: %s", exc)
        try:
            calinski_harabasz = float(calinski_harabasz_score(error_vectors, cluster_ids))
        except Exception as exc:
            logger.warning("Failed to compute Calinski-Harabasz score: %s", exc)

    cluster_rows = []
    for cluster_id in unique_clusters:
        mask = cluster_ids == cluster_id
        cluster_vectors = error_vectors[mask]
        distances = np.linalg.norm(cluster_vectors - cluster_centers[cluster_id], axis=1)
        cluster_rows.append(
            {
                "cluster_id": int(cluster_id),
                "cluster_size": int(mask.sum()),
                "center_norm": float(np.linalg.norm(cluster_centers[cluster_id])),
                "distance_to_mu_corr": float(np.linalg.norm(mu_corr - cluster_centers[cluster_id])),
                "avg_within_cluster_distance": float(distances.mean()) if distances.size else None,
            }
        )

    return {
        "silhouette_score": silhouette,
        "davies_bouldin": davies_bouldin,
        "calinski_harabasz": calinski_harabasz,
        "cluster_rows": cluster_rows,
    }


def fit_pca_on_misclassified(
    error_vectors_for_fit: np.ndarray,
    random_state: int,
    max_components: int = 3,
) -> Dict[str, Any]:
    error_vectors_for_fit = np.asarray(error_vectors_for_fit, dtype=np.float32)
    n_components = min(max_components, error_vectors_for_fit.shape[0], error_vectors_for_fit.shape[1])
    if n_components < 2:
        raise ValueError(
            f"PCA requires at least 2 components, but only n_components={n_components} is available."
        )
    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(error_vectors_for_fit)
    return {
        "pca": pca,
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float32),
        "n_components": int(n_components),
    }


def transform_correct_references(
    reference_vectors: np.ndarray,
    preprocess_state: Dict[str, Any],
    pca: PCA,
) -> np.ndarray:
    transformed = apply_preprocessing(reference_vectors, preprocess_state)
    return pca.transform(transformed)


def build_correct_reference_groups(
    projected_vectors: Optional[np.ndarray],
    label_ids: Optional[np.ndarray],
    label_names: Sequence[str],
    group_mode: str,
    default_color: str,
    default_alpha: float,
) -> List[Dict[str, Any]]:
    if projected_vectors is None:
        return []

    projected_vectors = np.asarray(projected_vectors, dtype=np.float32)
    if projected_vectors.size == 0 or projected_vectors.shape[0] == 0:
        return []

    group_mode = str(group_mode).strip().lower()
    if group_mode not in CORRECT_REFERENCE_GROUP_MODES:
        raise ValueError(
            f"Unknown correct reference group mode '{group_mode}'. "
            f"Must be one of {sorted(CORRECT_REFERENCE_GROUP_MODES)}"
        )

    if label_ids is not None:
        label_ids = np.asarray(label_ids, dtype=np.int64)

    if group_mode == "auto_binary" and label_ids is not None:
        unique_labels = sorted(set(label_ids.tolist()))
        if len(unique_labels) == 2:
            fill_colors = ["#D7E6F4", "#F1E1DB"]
            edge_colors = ["#9CB5CC", "#C7AAA1"]
            grouped: List[Dict[str, Any]] = []
            for idx, label_id in enumerate(unique_labels):
                mask = label_ids == label_id
                if not np.any(mask):
                    continue
                label_text = (
                    str(label_names[int(label_id)])
                    if 0 <= int(label_id) < len(label_names)
                    else str(int(label_id))
                )
                grouped.append(
                    {
                        "proj": projected_vectors[mask],
                        "label": f"Correct refs ({label_text})",
                        "color": fill_colors[idx % len(fill_colors)],
                        "alpha": default_alpha,
                        "edgecolor": edge_colors[idx % len(edge_colors)],
                        "linewidths": 0.20,
                    }
                )
            if grouped:
                return grouped

    return [
        {
            "proj": projected_vectors,
            "label": "Correct references",
            "color": default_color,
            "alpha": default_alpha,
            "edgecolor": "none",
            "linewidths": 0.0,
        }
    ]


def fit_umap(
    fit_vectors: np.ndarray,
    random_state: int,
    n_neighbors: int,
    min_dist: float,
    metric: str,
) -> Optional[Any]:
    if not HAVE_UMAP:
        logger.warning("UMAP is unavailable in the current environment; skipping UMAP visualizations.")
        return None
    reducer = umap_module.UMAP(
        n_components=2,
        metric=metric,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        transform_seed=random_state,
    )
    reducer.fit(fit_vectors)
    return reducer


def _cluster_palette(num_clusters: int) -> List[str]:
    palette = [
        "#D1495B",
        "#2E86AB",
        "#F79256",
        "#7DCFB6",
        "#6C5CE7",
        "#00A8E8",
        "#9C6644",
        "#EF476F",
    ]
    if num_clusters <= len(palette):
        return palette[:num_clusters]
    repeated = []
    for idx in range(num_clusters):
        repeated.append(palette[idx % len(palette)])
    return repeated


def _save_figure(fig, base_path: str, save_pdf: bool = True) -> None:
    fig.savefig(f"{base_path}.png", dpi=300, bbox_inches="tight")
    if save_pdf:
        fig.savefig(f"{base_path}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _style_axes(
    ax,
    title: str,
    axis_prefix: str,
    component_pair: Tuple[int, int],
    explained_variance_ratio: Optional[Sequence[float]] = None,
) -> None:
    first, second = component_pair
    ax.set_title(title, fontsize=13, pad=12)
    if axis_prefix == "PC" and explained_variance_ratio is not None:
        ax.set_xlabel(f"PC{first}", fontsize=11)
        ax.set_ylabel(f"PC{second}", fontsize=11)
    else:
        ax.set_xlabel(f"{axis_prefix}{first}", fontsize=11)
        ax.set_ylabel(f"{axis_prefix}{second}", fontsize=11)
    ax.grid(True, alpha=0.18, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("white")


def _expanded_axis_limits(points: Sequence[np.ndarray], pad_fraction: float = 0.08) -> Optional[Tuple[float, float, float, float]]:
    arrays: List[np.ndarray] = []
    for item in points:
        if item is None:
            continue
        arr = np.asarray(item, dtype=np.float32)
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] < 2:
            continue
        arrays.append(arr[:, :2])
    if not arrays:
        return None
    merged = np.concatenate(arrays, axis=0)
    x_min, y_min = np.nanmin(merged, axis=0)
    x_max, y_max = np.nanmax(merged, axis=0)
    x_span = float(max(x_max - x_min, 1e-6))
    y_span = float(max(y_max - y_min, 1e-6))
    return (
        float(x_min - x_span * pad_fraction),
        float(x_max + x_span * pad_fraction),
        float(y_min - y_span * pad_fraction),
        float(y_max + y_span * pad_fraction),
    )


def _apply_axis_limits(ax, axis_limits: Optional[Tuple[float, float, float, float]]) -> None:
    if axis_limits is None:
        return
    ax.set_xlim(axis_limits[0], axis_limits[1])
    ax.set_ylim(axis_limits[2], axis_limits[3])


def _project_axis_limits(pca: PCA, preprocess_state: Dict[str, Any], vectors: Sequence[np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    projected: List[np.ndarray] = []
    for item in vectors:
        if item is None:
            continue
        arr = np.asarray(item, dtype=np.float32)
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        projected.append(pca.transform(apply_preprocessing(arr, preprocess_state))[:, :2])
    return _expanded_axis_limits(projected)


def _plot_embedding_panel(
    ax,
    error_proj: np.ndarray,
    cluster_ids: np.ndarray,
    center_proj: np.ndarray,
    mu_corr_proj: np.ndarray,
    component_pair: Tuple[int, int],
    title: str,
    axis_prefix: str,
    explained_variance_ratio: Optional[Sequence[float]] = None,
    correct_proj_groups: Optional[Sequence[Dict[str, Any]]] = None,
    correct_proj: Optional[np.ndarray] = None,
    correct_color: Optional[str] = None,
    correct_alpha_value: Optional[float] = None,
    show_mu_corr_marker: bool = True,
    show_correction_arrows: bool = True,
    axis_limits: Optional[Tuple[float, float, float, float]] = None,
    legend: bool = True,
) -> None:
    if correct_proj_groups or (correct_proj is not None and correct_proj.size > 0):
        if correct_color is None:
            correct_color = correct_reference_color
        if correct_alpha_value is None:
            correct_alpha_value = correct_reference_alpha
    x_idx, y_idx = component_pair[0] - 1, component_pair[1] - 1
    colors = _cluster_palette(int(center_proj.shape[0]))

    if correct_proj_groups:
        for group in correct_proj_groups:
            group_proj = np.asarray(group.get("proj"), dtype=np.float32)
            if group_proj.size == 0:
                continue
            ax.scatter(
                group_proj[:, x_idx],
                group_proj[:, y_idx],
                s=18,
                c=group.get("color", correct_color),
                alpha=float(group.get("alpha", correct_alpha_value)),
                edgecolors=group.get("edgecolor", "none"),
                linewidths=float(group.get("linewidths", 0.0)),
                label=group.get("label", "Correct references"),
                zorder=1,
            )
    elif correct_proj is not None and correct_proj.size > 0:
        ax.scatter(
            correct_proj[:, x_idx],
            correct_proj[:, y_idx],
            s=18,
            c=correct_color,
            alpha=correct_alpha_value,
            linewidths=0.0,
            label="Correct references",
            zorder=1,
        )

    for cluster_id in range(int(center_proj.shape[0])):
        mask = cluster_ids == cluster_id
        points = error_proj[mask]
        ax.scatter(
            points[:, x_idx],
            points[:, y_idx],
            s=26,
            c=colors[cluster_id],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.35,
            label=f"Misclassified cluster {cluster_id}",
            zorder=3,
        )
        ax.scatter(
            center_proj[cluster_id, x_idx],
            center_proj[cluster_id, y_idx],
            s=240,
            c=colors[cluster_id],
            marker="*",
            edgecolors="black",
            linewidths=0.9,
            label=f"Cluster center {cluster_id}",
            zorder=5,
        )
        if show_correction_arrows:
            ax.annotate(
                "",
                xy=(mu_corr_proj[x_idx], mu_corr_proj[y_idx]),
                xytext=(center_proj[cluster_id, x_idx], center_proj[cluster_id, y_idx]),
                arrowprops=dict(
                    arrowstyle="->",
                    lw=1.5,
                    color=colors[cluster_id],
                    alpha=0.90,
                    shrinkA=0.0,
                    shrinkB=0.0,
                ),
                zorder=4,
            )

    if show_mu_corr_marker:
        ax.scatter(
            mu_corr_proj[x_idx],
            mu_corr_proj[y_idx],
            s=180,
            c="black",
            marker="X",
            linewidths=0.9,
            label=r"$\mu_{\mathrm{corr}}$",
            zorder=6,
        )
    _style_axes(
        ax=ax,
        title=title,
        axis_prefix=axis_prefix,
        component_pair=component_pair,
        explained_variance_ratio=explained_variance_ratio,
    )
    _apply_axis_limits(ax, axis_limits)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        dedup: Dict[str, Any] = {}
        for handle, label in zip(handles, labels):
            if label not in dedup:
                dedup[label] = handle
        ax.legend(dedup.values(), dedup.keys(), fontsize=9, frameon=True, loc="best", ncol=1)


def plot_pca_pair(
    error_proj: np.ndarray,
    cluster_ids: np.ndarray,
    center_proj: np.ndarray,
    mu_corr_proj: np.ndarray,
    explained_variance_ratio: Sequence[float],
    output_base: str,
    component_pair: Tuple[int, int],
    title: str,
    correct_proj_groups: Optional[Sequence[Dict[str, Any]]] = None,
    correct_proj: Optional[np.ndarray] = None,
    correct_color: Optional[str] = None,
    correct_alpha_value: Optional[float] = None,
    show_mu_corr_marker: bool = True,
    show_correction_arrows: bool = True,
    axis_limits: Optional[Tuple[float, float, float, float]] = None,
    save_pdf: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 8.4))
    _plot_embedding_panel(
        ax=ax,
        error_proj=error_proj,
        cluster_ids=cluster_ids,
        center_proj=center_proj,
        mu_corr_proj=mu_corr_proj,
        component_pair=component_pair,
        title=title,
        axis_prefix="PC",
        explained_variance_ratio=explained_variance_ratio,
        correct_proj_groups=correct_proj_groups,
        correct_proj=correct_proj,
        correct_color=correct_color,
        correct_alpha_value=correct_alpha_value,
        show_mu_corr_marker=show_mu_corr_marker,
        show_correction_arrows=show_correction_arrows,
        axis_limits=axis_limits,
        legend=True,
    )
    fig.tight_layout()
    _save_figure(fig, output_base, save_pdf=save_pdf)
    logger.info("Saved PCA plot to %s(.png/.pdf)", output_base)


def plot_umap(
    correct_proj_groups: Optional[Sequence[Dict[str, Any]]],
    correct_proj: Optional[np.ndarray],
    error_proj: np.ndarray,
    cluster_ids: np.ndarray,
    center_proj: np.ndarray,
    mu_corr_proj: np.ndarray,
    output_base: str,
    title: str,
    show_mu_corr_marker: bool = True,
    show_correction_arrows: bool = True,
    save_pdf: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 8.4))
    _plot_embedding_panel(
        ax=ax,
        error_proj=error_proj,
        cluster_ids=cluster_ids,
        center_proj=center_proj,
        mu_corr_proj=mu_corr_proj,
        component_pair=(1, 2),
        title=title,
        axis_prefix="UMAP",
        explained_variance_ratio=None,
        correct_proj_groups=correct_proj_groups,
        correct_proj=correct_proj,
        show_mu_corr_marker=show_mu_corr_marker,
        show_correction_arrows=show_correction_arrows,
        legend=True,
    )
    fig.tight_layout()
    _save_figure(fig, output_base, save_pdf=save_pdf)
    logger.info("Saved UMAP plot to %s(.png/.pdf)", output_base)


def export_cluster_examples(
    output_dir: str,
    top_n: int,
    error_vectors: np.ndarray,
    error_cluster_ids: np.ndarray,
    error_sample_ids: np.ndarray,
    error_texts: List[str],
    error_labels: List[str],
    error_predictions: List[str],
    centers: np.ndarray,
) -> str:
    rows: List[Dict[str, Any]] = []
    for cluster_id in range(int(centers.shape[0])):
        cluster_mask = error_cluster_ids == cluster_id
        cluster_vectors = error_vectors[cluster_mask]
        cluster_sample_ids = error_sample_ids[cluster_mask]
        cluster_texts = np.asarray(error_texts, dtype=object)[cluster_mask]
        cluster_labels = np.asarray(error_labels, dtype=object)[cluster_mask]
        cluster_predictions = np.asarray(error_predictions, dtype=object)[cluster_mask]

        distances = np.linalg.norm(cluster_vectors - centers[cluster_id], axis=1)
        order = np.argsort(distances)[:top_n]
        for rank, idx in enumerate(order.tolist(), start=1):
            rows.append(
                {
                    "cluster_id": cluster_id,
                    "rank": rank,
                    "sample_id": int(cluster_sample_ids[idx]),
                    "label": str(cluster_labels[idx]),
                    "prediction": str(cluster_predictions[idx]),
                    "distance_to_center": float(distances[idx]),
                    "text": str(cluster_texts[idx]),
                }
            )

    output_path = os.path.join(output_dir, f"cluster_examples_top{top_n}.csv")
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "cluster_id",
                "rank",
                "sample_id",
                "label",
                "prediction",
                "distance_to_center",
                "text",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved cluster representative examples to %s", output_path)
    return output_path


def _export_sample_projection_csv(
    output_dir: str,
    rows: List[Dict[str, Any]],
) -> str:
    output_path = os.path.join(output_dir, "sample_projection.csv")
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "text",
                "label",
                "prediction",
                "is_correct",
                "cluster_id",
                "was_removed_as_outlier",
                "selected_for_plot",
                "source_split",
                "representation_norm",
                "pca_pc1",
                "pca_pc2",
                "pca_pc3",
                "umap_x",
                "umap_y",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved per-sample PCA projections to %s", output_path)
    return output_path


def _export_cluster_summary_csv(
    output_dir: str,
    cluster_rows: List[Dict[str, Any]],
) -> str:
    output_path = os.path.join(output_dir, "cluster_summary.csv")
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "cluster_id",
                "cluster_size",
                "center_norm",
                "distance_to_mu_corr",
                "avg_within_cluster_distance",
            ],
        )
        writer.writeheader()
        writer.writerows(cluster_rows)
    logger.info("Saved cluster summary to %s", output_path)
    return output_path


def _export_removed_outliers_csv(output_dir: str, rows: List[Dict[str, Any]]) -> str:
    output_path = os.path.join(output_dir, "removed_outliers.csv")
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "text",
                "label",
                "prediction",
                "distance_to_mean",
                "cluster_id",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved removed outliers to %s", output_path)
    return output_path


def _write_diagnostics_json(output_dir: str, diagnostics: Dict[str, Any]) -> str:
    output_path = os.path.join(output_dir, "diagnostics.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2, ensure_ascii=False)
    logger.info("Saved diagnostics to %s", output_path)
    return output_path


def _describe_separability(silhouette: Optional[float]) -> str:
    if silhouette is None:
        return "Silhouette score is unavailable for this setting."
    if silhouette >= 0.40:
        return f"Silhouette score = {silhouette:.4f}, suggesting relatively clear local structures among misclassified samples."
    if silhouette >= 0.20:
        return f"Silhouette score = {silhouette:.4f}, suggesting moderate local grouping among misclassified samples."
    return f"Silhouette score = {silhouette:.4f}, suggesting weak-to-mild local grouping among misclassified samples."


def _write_summary_txt(
    output_dir: str,
    summary_lines: List[str],
) -> str:
    output_path = os.path.join(output_dir, "summary.txt")
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(summary_lines) + "\n")
    logger.info("Saved textual summary to %s", output_path)
    return output_path


def _load_movement_file(path_value: str) -> Dict[str, Any]:
    suffix = Path(path_value).suffix.lower()
    if suffix in {".pt", ".pth"}:
        obj = torch.load(path_value, map_location="cpu")
        if not isinstance(obj, dict):
            raise ValueError("Movement file must contain a dictionary.")
        return obj
    if suffix == ".npz":
        arr = np.load(path_value, allow_pickle=True)
        return {key: arr[key] for key in arr.files}
    if suffix == ".json":
        with open(path_value, "r", encoding="utf-8") as handle:
            obj = json.load(handle)
        if not isinstance(obj, dict):
            raise ValueError("Movement JSON must contain an object.")
        return obj
    raise ValueError(f"Unsupported movement file format: {path_value}")


def _to_numpy_matrix(obj: Any, key: str) -> np.ndarray:
    value = obj.get(key)
    if value is None:
        raise ValueError(f"Movement file is missing key '{key}'.")
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"Movement matrix '{key}' must be rank-2, got shape={value.shape}.")
    return value


def _get_first_present_key(obj: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        if key in obj and obj[key] is not None:
            return key
    return None


def _to_numpy_vector_optional(
    obj: Dict[str, Any],
    keys: Sequence[str],
    dtype: Optional[np.dtype] = None,
) -> Optional[np.ndarray]:
    key = _get_first_present_key(obj, keys)
    if key is None:
        return None
    value = obj[key]
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value if dtype is None else np.asarray(value, dtype=dtype))
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"Movement vector '{key}' must be rank-1, got shape={arr.shape}.")
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def _coerce_optional_bool_vector(
    obj: Dict[str, Any],
    keys: Sequence[str],
) -> Optional[np.ndarray]:
    arr = _to_numpy_vector_optional(obj, keys)
    if arr is None:
        return None
    if arr.dtype == np.bool_:
        return arr.astype(bool)
    if arr.dtype.kind in {"i", "u", "f"}:
        return arr.astype(np.float32) != 0
    lowered = np.asarray([str(x).strip().lower() for x in arr], dtype=object)
    true_values = {"1", "true", "t", "yes", "y"}
    false_values = {"0", "false", "f", "no", "n"}
    bools = np.zeros(lowered.shape[0], dtype=bool)
    for idx, item in enumerate(lowered.tolist()):
        if item in true_values:
            bools[idx] = True
        elif item in false_values:
            bools[idx] = False
        else:
            raise ValueError(f"Unsupported boolean movement metadata value: '{item}'")
    return bools


def _derive_movement_correctness(
    obj: Dict[str, Any],
    num_rows: int,
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    labels = _to_numpy_vector_optional(obj, ("labels", "gold_labels", "gold", "label_ids"), dtype=np.int64)
    preds_before = _to_numpy_vector_optional(
        obj,
        ("predictions_before", "preds_before", "pred_before", "before_predictions"),
        dtype=np.int64,
    )
    preds_after = _to_numpy_vector_optional(
        obj,
        ("predictions_after", "preds_after", "pred_after", "after_predictions"),
        dtype=np.int64,
    )
    is_correct_before = _coerce_optional_bool_vector(
        obj,
        ("is_correct_before", "correct_before", "before_correct"),
    )
    is_correct_after = _coerce_optional_bool_vector(
        obj,
        ("is_correct_after", "correct_after", "after_correct"),
    )

    if labels is not None and labels.shape[0] != num_rows:
        raise ValueError(f"Movement labels length mismatch: expected {num_rows}, got {labels.shape[0]}")
    if preds_before is not None and preds_before.shape[0] != num_rows:
        raise ValueError(f"Movement preds_before length mismatch: expected {num_rows}, got {preds_before.shape[0]}")
    if preds_after is not None and preds_after.shape[0] != num_rows:
        raise ValueError(f"Movement preds_after length mismatch: expected {num_rows}, got {preds_after.shape[0]}")
    if is_correct_before is not None and is_correct_before.shape[0] != num_rows:
        raise ValueError(
            f"Movement is_correct_before length mismatch: expected {num_rows}, got {is_correct_before.shape[0]}"
        )
    if is_correct_after is not None and is_correct_after.shape[0] != num_rows:
        raise ValueError(
            f"Movement is_correct_after length mismatch: expected {num_rows}, got {is_correct_after.shape[0]}"
        )

    if is_correct_before is None and labels is not None and preds_before is not None:
        is_correct_before = preds_before == labels
    if is_correct_after is None and labels is not None and preds_after is not None:
        is_correct_after = preds_after == labels

    return labels, preds_before, preds_after, is_correct_before, is_correct_after


def _select_movement_indices(
    before_vectors: np.ndarray,
    after_vectors: np.ndarray,
    preprocess_state: Dict[str, Any],
    filter_mode: str,
    selection_mode: str,
    max_samples: Optional[int],
    random_state: int,
    wr_mask: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    filter_mode = str(filter_mode).strip().lower()
    selection_mode = str(selection_mode).strip().lower()
    if filter_mode not in MOVEMENT_FILTER_MODES:
        raise ValueError(f"Unknown movement filter mode '{filter_mode}'. Must be one of {sorted(MOVEMENT_FILTER_MODES)}")
    if selection_mode not in MOVEMENT_SELECTION_MODES:
        raise ValueError(
            f"Unknown movement selection mode '{selection_mode}'. Must be one of {sorted(MOVEMENT_SELECTION_MODES)}"
        )

    total_count = int(before_vectors.shape[0])
    candidate_indices = np.arange(total_count, dtype=np.int64)
    if filter_mode == "wr_only":
        if wr_mask is None:
            logger.warning(
                "Movement file does not expose enough metadata to derive WR samples; assuming provided pairs are already WR."
            )
        else:
            candidate_indices = np.where(wr_mask)[0].astype(np.int64)
            if candidate_indices.size == 0:
                raise ValueError("No WR samples were found in movement_file under the current metadata.")

    if selection_mode == "all" or max_samples is None or candidate_indices.size <= int(max_samples):
        return candidate_indices, candidate_indices

    if selection_mode == "random":
        rng = np.random.default_rng(random_state)
        picked = rng.choice(candidate_indices, size=int(max_samples), replace=False)
        picked = np.sort(picked.astype(np.int64))
        return picked, candidate_indices

    before_for_distance = apply_preprocessing(before_vectors, preprocess_state)
    after_for_distance = apply_preprocessing(after_vectors, preprocess_state)
    movement_scores = np.linalg.norm(after_for_distance - before_for_distance, axis=1)
    order = np.argsort(-movement_scores[candidate_indices], kind="stable")
    picked = candidate_indices[order[: int(max_samples)]]
    return picked.astype(np.int64), candidate_indices


def _scatter_correct_reference_groups_on_axis(
    ax,
    correct_proj_groups: Optional[Sequence[Dict[str, Any]]],
    correct_proj: Optional[np.ndarray],
    x_idx: int,
    y_idx: int,
) -> None:
    if correct_proj_groups:
        for group in correct_proj_groups:
            group_proj = np.asarray(group.get("proj"), dtype=np.float32)
            if group_proj.size == 0:
                continue
            ax.scatter(
                group_proj[:, x_idx],
                group_proj[:, y_idx],
                s=16,
                c=group.get("color", "#B0B0B0"),
                alpha=float(group.get("alpha", 0.18)),
                edgecolors=group.get("edgecolor", "none"),
                linewidths=float(group.get("linewidths", 0.0)),
                label=group.get("label", "Correct references"),
                zorder=1,
            )
    elif correct_proj is not None and correct_proj.size > 0:
        ax.scatter(
            correct_proj[:, x_idx],
            correct_proj[:, y_idx],
            s=16,
            c="#B0B0B0",
            alpha=0.18,
            linewidths=0.0,
            label="Correct references",
            zorder=1,
        )


def _combine_correct_reference_proj(
    correct_proj_groups: Optional[Sequence[Dict[str, Any]]],
    correct_proj: Optional[np.ndarray],
) -> np.ndarray:
    if correct_proj is not None:
        correct_proj = np.asarray(correct_proj, dtype=np.float32)
        if correct_proj.size > 0:
            return correct_proj

    if not correct_proj_groups:
        return np.zeros((0, 2), dtype=np.float32)

    arrays: List[np.ndarray] = []
    for group in correct_proj_groups:
        arr = np.asarray(group.get("proj"), dtype=np.float32)
        if arr.size == 0 or arr.shape[0] == 0:
            continue
        arrays.append(arr)
    if not arrays:
        return np.zeros((0, 2), dtype=np.float32)
    return np.concatenate(arrays, axis=0).astype(np.float32)


def _select_correct_reference_region_for_movement(
    correct_proj: np.ndarray,
    after_proj: np.ndarray,
    max_samples: Optional[int],
) -> np.ndarray:
    correct_proj = np.asarray(correct_proj, dtype=np.float32)
    after_proj = np.asarray(after_proj, dtype=np.float32)
    if correct_proj.size == 0 or correct_proj.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if after_proj.size == 0 or after_proj.shape[0] == 0:
        if max_samples is None or correct_proj.shape[0] <= int(max_samples):
            return correct_proj
        return correct_proj[: int(max_samples)]

    if max_samples is None or correct_proj.shape[0] <= int(max_samples):
        return correct_proj

    diff = correct_proj[:, None, :2] - after_proj[None, :, :2]
    distances = np.linalg.norm(diff, axis=2).min(axis=1)
    order = np.argsort(distances, kind="stable")[: int(max_samples)]
    return correct_proj[order].astype(np.float32)


def _subsample_points_for_plot(points: Optional[np.ndarray], max_samples: Optional[int]) -> Optional[np.ndarray]:
    if points is None:
        return None
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0 or max_samples is None or points.shape[0] <= int(max_samples):
        return points
    keep_idx = np.linspace(0, points.shape[0] - 1, int(max_samples), dtype=np.int64)
    return points[keep_idx]


def _export_movement_csv(output_dir: str, rows: List[Dict[str, Any]], axis_prefix: str) -> str:
    file_tag = "pca" if str(axis_prefix).strip().upper() == "PC" else str(axis_prefix).strip().lower()
    output_path = os.path.join(output_dir, f"{file_tag}_wr_movement_samples.csv")
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "text",
                "label",
                "prediction_before",
                "prediction_after",
                "is_correct_before",
                "is_correct_after",
                "movement_distance_preprocessed",
                "before_x",
                "before_y",
                "after_x",
                "after_y",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved movement sample CSV to %s", output_path)
    return output_path


def _plot_movement_space(
    output_dir: str,
    axis_prefix: str,
    title: str,
    before_proj: np.ndarray,
    after_proj: np.ndarray,
    background_error_proj: np.ndarray,
    background_correct_proj_groups: Optional[Sequence[Dict[str, Any]]] = None,
    background_correct_proj: Optional[np.ndarray] = None,
    explained_variance_ratio: Optional[Sequence[float]] = None,
    export_rows: Optional[List[Dict[str, Any]]] = None,
    axis_limits: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[str]:
    if before_proj.shape[0] == 0:
        logger.warning("No movement samples are available for %s plot; skipping.", axis_prefix)
        return None

    combined_correct_proj = _combine_correct_reference_proj(
        correct_proj_groups=background_correct_proj_groups,
        correct_proj=background_correct_proj,
    )
    movement_correct_region = _select_correct_reference_region_for_movement(
        correct_proj=combined_correct_proj,
        after_proj=after_proj,
        max_samples=movement_correct_reference_max_samples,
    )
    background_error_proj = _subsample_points_for_plot(
        background_error_proj,
        movement_background_error_max_samples,
    )

    fig, ax = plt.subplots(figsize=(10.5, 8.4))
    if movement_correct_region is not None and movement_correct_region.size > 0:
        ax.scatter(
            movement_correct_region[:, 0],
            movement_correct_region[:, 1],
            s=20,
            c=movement_correct_reference_color,
            alpha=movement_correct_reference_alpha,
            edgecolors="white",
            linewidths=0.25,
            label="Correct reference region",
            zorder=1,
        )
    if background_error_proj is not None and background_error_proj.size > 0:
        ax.scatter(
            background_error_proj[:, 0],
            background_error_proj[:, 1],
            s=14,
            c="#A7A7A7",
            alpha=movement_background_error_alpha,
            linewidths=0.0,
            label="Misclassified background",
            zorder=1,
        )
    for idx in range(before_proj.shape[0]):
        ax.annotate(
            "",
            xy=(after_proj[idx, 0], after_proj[idx, 1]),
            xytext=(before_proj[idx, 0], before_proj[idx, 1]),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.95,
                color="#505050",
                alpha=movement_arrow_alpha,
                mutation_scale=8.0,
                shrinkA=0.0,
                shrinkB=0.0,
            ),
            zorder=3,
        )
    ax.scatter(
        before_proj[:, 0],
        before_proj[:, 1],
        s=42,
        c=movement_before_color,
        marker=movement_before_marker,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.75,
        label="WR before intervention",
        zorder=5,
    )
    ax.scatter(
        after_proj[:, 0],
        after_proj[:, 1],
        s=42,
        c=movement_after_color,
        marker="o",
        alpha=0.96,
        edgecolors="white",
        linewidths=0.55,
        label="WR after intervention",
        zorder=6,
    )

    _style_axes(
        ax=ax,
        title=title,
        axis_prefix=axis_prefix,
        component_pair=(1, 2),
        explained_variance_ratio=explained_variance_ratio,
    )
    _apply_axis_limits(ax, axis_limits)
    handles, labels = ax.get_legend_handles_labels()
    dedup: Dict[str, Any] = {}
    for handle, label in zip(handles, labels):
        if label not in dedup:
            dedup[label] = handle
    ax.legend(
        dedup.values(),
        dedup.keys(),
        fontsize=9,
        frameon=True,
        loc="upper left",
        facecolor="white",
        framealpha=0.92,
        edgecolor="#D8D8D8",
    )
    fig.tight_layout()

    base_name = "pca_wr_movement" if str(axis_prefix).strip().upper() == "PC" else f"{str(axis_prefix).strip().lower()}_wr_movement"
    png_path = os.path.join(output_dir, f"{base_name}.png")
    pdf_path = os.path.join(output_dir, f"{base_name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s movement plot to %s and %s", axis_prefix, png_path, pdf_path)

    if export_rows:
        _export_movement_csv(output_dir=output_dir, rows=export_rows, axis_prefix=axis_prefix)
    return png_path


def _plot_movement(
    output_dir: str,
    pca: PCA,
    preprocess_state: Dict[str, Any],
    movement_file: str,
    random_state: int,
    filter_mode: str,
    selection_mode: str,
    max_samples: Optional[int],
    background_error_proj: np.ndarray,
    background_correct_proj_groups: Optional[Sequence[Dict[str, Any]]] = None,
    background_correct_proj: Optional[np.ndarray] = None,
    label_names: Optional[Sequence[str]] = None,
    export_csv: bool = True,
    title: str = "PCA visualization of correction movement",
    axis_limits: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[str]:
    obj = _load_movement_file(movement_file)
    before_vectors = _to_numpy_matrix(obj, "before_vectors")
    after_vectors = _to_numpy_matrix(obj, "after_vectors")
    if before_vectors.shape != after_vectors.shape:
        raise ValueError("before_vectors and after_vectors must have the same shape.")

    labels, preds_before, preds_after, is_correct_before, is_correct_after = _derive_movement_correctness(
        obj=obj,
        num_rows=before_vectors.shape[0],
    )
    wr_mask = None
    if is_correct_before is not None and is_correct_after is not None:
        wr_mask = (~is_correct_before) & is_correct_after

    selected_indices, candidate_indices = _select_movement_indices(
        before_vectors=before_vectors,
        after_vectors=after_vectors,
        preprocess_state=preprocess_state,
        filter_mode=filter_mode,
        selection_mode=selection_mode,
        max_samples=max_samples,
        random_state=random_state,
        wr_mask=wr_mask,
    )
    before_proj_all = pca.transform(apply_preprocessing(before_vectors, preprocess_state))
    after_proj_all = pca.transform(apply_preprocessing(after_vectors, preprocess_state))
    before_proj = before_proj_all[selected_indices]
    after_proj = after_proj_all[selected_indices]

    sample_ids = _to_numpy_vector_optional(obj, ("sample_ids", "ids", "example_ids"))
    texts = _to_numpy_vector_optional(obj, ("texts", "text", "examples"))
    movement_distance = np.linalg.norm(
        apply_preprocessing(after_vectors, preprocess_state) - apply_preprocessing(before_vectors, preprocess_state),
        axis=1,
    )
    export_rows: List[Dict[str, Any]] = []
    label_names = list(label_names or [])
    for idx in selected_indices.tolist():
        label_value = "" if labels is None else int(labels[idx])
        pred_before_value = "" if preds_before is None else int(preds_before[idx])
        pred_after_value = "" if preds_after is None else int(preds_after[idx])
        export_rows.append(
            {
                "sample_id": "" if sample_ids is None else str(sample_ids[idx]),
                "text": "" if texts is None else str(texts[idx]),
                "label": (
                    ""
                    if labels is None
                    else (
                        str(label_names[label_value])
                        if 0 <= label_value < len(label_names)
                        else str(label_value)
                    )
                ),
                "prediction_before": (
                    ""
                    if preds_before is None
                    else (
                        str(label_names[pred_before_value])
                        if 0 <= pred_before_value < len(label_names)
                        else str(pred_before_value)
                    )
                ),
                "prediction_after": (
                    ""
                    if preds_after is None
                    else (
                        str(label_names[pred_after_value])
                        if 0 <= pred_after_value < len(label_names)
                        else str(pred_after_value)
                    )
                ),
                "is_correct_before": "" if is_correct_before is None else bool(is_correct_before[idx]),
                "is_correct_after": "" if is_correct_after is None else bool(is_correct_after[idx]),
                "movement_distance_preprocessed": float(movement_distance[idx]),
                "before_x": float(before_proj_all[idx, 0]),
                "before_y": float(before_proj_all[idx, 1]),
                "after_x": float(after_proj_all[idx, 0]),
                "after_y": float(after_proj_all[idx, 1]),
            }
        )

    logger.info(
        "Movement plot selection: filter_mode=%s selection_mode=%s selected=%d candidate_pool=%d total_pairs=%d",
        filter_mode,
        selection_mode,
        int(selected_indices.size),
        int(candidate_indices.size),
        int(before_vectors.shape[0]),
    )

    return _plot_movement_space(
        output_dir=output_dir,
        axis_prefix="PC",
        title=title,
        before_proj=before_proj,
        after_proj=after_proj,
        background_error_proj=background_error_proj,
        background_correct_proj_groups=background_correct_proj_groups,
        background_correct_proj=background_correct_proj,
        explained_variance_ratio=pca.explained_variance_ratio_,
        export_rows=export_rows if export_csv else None,
        axis_limits=axis_limits,
    )


def _plot_movement_umap(
    output_dir: str,
    umap_model: Any,
    preprocess_state: Dict[str, Any],
    movement_file: str,
    random_state: int,
    filter_mode: str,
    selection_mode: str,
    max_samples: Optional[int],
    background_error_proj: np.ndarray,
    background_correct_proj_groups: Optional[Sequence[Dict[str, Any]]] = None,
    background_correct_proj: Optional[np.ndarray] = None,
    label_names: Optional[Sequence[str]] = None,
    export_csv: bool = False,
    title: str = "UMAP visualization of correction movement",
) -> Optional[str]:
    obj = _load_movement_file(movement_file)
    before_vectors = _to_numpy_matrix(obj, "before_vectors")
    after_vectors = _to_numpy_matrix(obj, "after_vectors")
    if before_vectors.shape != after_vectors.shape:
        raise ValueError("before_vectors and after_vectors must have the same shape.")

    labels, preds_before, preds_after, is_correct_before, is_correct_after = _derive_movement_correctness(
        obj=obj,
        num_rows=before_vectors.shape[0],
    )
    wr_mask = None
    if is_correct_before is not None and is_correct_after is not None:
        wr_mask = (~is_correct_before) & is_correct_after

    selected_indices, candidate_indices = _select_movement_indices(
        before_vectors=before_vectors,
        after_vectors=after_vectors,
        preprocess_state=preprocess_state,
        filter_mode=filter_mode,
        selection_mode=selection_mode,
        max_samples=max_samples,
        random_state=random_state,
        wr_mask=wr_mask,
    )
    before_proj_all = umap_model.transform(apply_preprocessing(before_vectors, preprocess_state))
    after_proj_all = umap_model.transform(apply_preprocessing(after_vectors, preprocess_state))
    before_proj = before_proj_all[selected_indices]
    after_proj = after_proj_all[selected_indices]

    sample_ids = _to_numpy_vector_optional(obj, ("sample_ids", "ids", "example_ids"))
    texts = _to_numpy_vector_optional(obj, ("texts", "text", "examples"))
    movement_distance = np.linalg.norm(
        apply_preprocessing(after_vectors, preprocess_state) - apply_preprocessing(before_vectors, preprocess_state),
        axis=1,
    )
    export_rows: List[Dict[str, Any]] = []
    label_names = list(label_names or [])
    for idx in selected_indices.tolist():
        label_value = "" if labels is None else int(labels[idx])
        pred_before_value = "" if preds_before is None else int(preds_before[idx])
        pred_after_value = "" if preds_after is None else int(preds_after[idx])
        export_rows.append(
            {
                "sample_id": "" if sample_ids is None else str(sample_ids[idx]),
                "text": "" if texts is None else str(texts[idx]),
                "label": (
                    ""
                    if labels is None
                    else (
                        str(label_names[label_value])
                        if 0 <= label_value < len(label_names)
                        else str(label_value)
                    )
                ),
                "prediction_before": (
                    ""
                    if preds_before is None
                    else (
                        str(label_names[pred_before_value])
                        if 0 <= pred_before_value < len(label_names)
                        else str(pred_before_value)
                    )
                ),
                "prediction_after": (
                    ""
                    if preds_after is None
                    else (
                        str(label_names[pred_after_value])
                        if 0 <= pred_after_value < len(label_names)
                        else str(pred_after_value)
                    )
                ),
                "is_correct_before": "" if is_correct_before is None else bool(is_correct_before[idx]),
                "is_correct_after": "" if is_correct_after is None else bool(is_correct_after[idx]),
                "movement_distance_preprocessed": float(movement_distance[idx]),
                "before_x": float(before_proj_all[idx, 0]),
                "before_y": float(before_proj_all[idx, 1]),
                "after_x": float(after_proj_all[idx, 0]),
                "after_y": float(after_proj_all[idx, 1]),
            }
        )

    logger.info(
        "UMAP movement plot selection: filter_mode=%s selection_mode=%s selected=%d candidate_pool=%d total_pairs=%d",
        filter_mode,
        selection_mode,
        int(selected_indices.size),
        int(candidate_indices.size),
        int(before_vectors.shape[0]),
    )

    return _plot_movement_space(
        output_dir=output_dir,
        axis_prefix="UMAP",
        title=title,
        before_proj=before_proj,
        after_proj=after_proj,
        background_error_proj=background_error_proj,
        background_correct_proj_groups=background_correct_proj_groups,
        background_correct_proj=background_correct_proj,
        explained_variance_ratio=None,
        export_rows=export_rows if export_csv else None,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCA visualization of misclassified representations and cluster-wise correction directions.",
    )
    parser.add_argument("--base-model-path", default=base_model_path, help="Base sequence classification model path.")
    parser.add_argument("--adapter-path", default=adapter_path, help="Optional LoRA/PEFT adapter checkpoint path.")
    parser.add_argument("--dataset-dir", default=dataset_dir, help="Optional local dataset directory.")
    parser.add_argument("--hf-dataset-name", default=hf_dataset_name, help="Optional HuggingFace dataset name.")
    parser.add_argument("--hf-dataset-config", default=hf_dataset_config, help="Optional HuggingFace dataset config.")
    parser.add_argument("--split", default=split, choices=["train", "validation", "test"], help="Split used for PCA analysis.")
    parser.add_argument("--validation-ratio-if-missing", type=float, default=validation_ratio_if_missing, help="Split ratio when validation is missing.")
    parser.add_argument("--text-column-hint", default=text_column_hint, help="Optional primary text column hint.")
    parser.add_argument("--text-pair-column-hint", default=text_pair_column_hint, help="Optional text-pair column hint.")
    parser.add_argument("--max-len", type=int, default=max_len, help="Tokenizer max length.")
    parser.add_argument("--batch-size", type=int, default=batch_size, help="Evaluation batch size.")
    parser.add_argument("--layer", type=int, default=layer, help="Representation layer index (0-based).")
    parser.add_argument("--site", default=site, choices=sorted(INTERVENTION_SITES), help="Intervention / extraction site.")
    parser.add_argument("--pooling", default=pooling, choices=sorted(POOLING_MODES), help="Pooling mode for sentence representations.")
    parser.add_argument("--cluster-k", type=int, default=cluster_k, help="KMeans cluster count for misclassified samples.")
    parser.add_argument("--cluster-random-state", type=int, default=cluster_random_state, help="Random state for KMeans and PCA.")
    parser.add_argument("--cluster-n-init", type=int, default=cluster_n_init, help="n_init for KMeans.")
    parser.add_argument("--top-n", type=int, default=top_n, help="Top-N representative samples per cluster.")
    parser.add_argument("--device", default=device, help="Device name: auto/cuda/cpu.")
    parser.add_argument("--dtype", default=dtype, help="Torch dtype: auto/float16/bfloat16/float32.")
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=load_in_4bit,
        help="Enable 4-bit loading when supported.",
    )
    parser.add_argument("--seed", type=int, default=seed, help="Random seed.")
    parser.add_argument("--output-dir", default=output_dir, help="Directory to save outputs.")
    parser.add_argument(
        "--title",
        default=title,
        help="Title for the main PCA figure.",
    )
    parser.add_argument(
        "--movement-file",
        default=movement_file,
        help=(
            "Optional .pt/.pth/.npz/.json file containing before_vectors and after_vectors for correction-movement plotting."
        ),
    )
    parser.add_argument(
        "--movement-filter-mode",
        default=movement_filter_mode,
        choices=sorted(MOVEMENT_FILTER_MODES),
        help="Which movement samples to visualize. 'wr_only' keeps only wrong->right samples when metadata is available.",
    )
    parser.add_argument(
        "--movement-max-samples",
        type=int,
        default=movement_max_samples,
        help="Maximum number of movement samples to plot.",
    )
    parser.add_argument(
        "--movement-selection-mode",
        default=movement_selection_mode,
        choices=sorted(MOVEMENT_SELECTION_MODES),
        help="How to subsample movement samples when there are too many candidates.",
    )
    parser.add_argument(
        "--movement-export-csv",
        action=argparse.BooleanOptionalAction,
        default=movement_export_csv,
        help="Export selected movement samples and their 2D coordinates to CSV.",
    )
    parser.add_argument(
        "--visualization-preprocessing",
        default=visualization_preprocessing,
        choices=sorted(PREPROCESSING_MODES),
        help="Preprocessing mode before PCA/UMAP.",
    )
    parser.add_argument(
        "--outlier-mode",
        default=outlier_mode,
        choices=sorted(OUTLIER_MODES),
        help="Outlier detection mode used before visualization.",
    )
    parser.add_argument(
        "--outlier-percentile",
        type=float,
        default=outlier_percentile,
        help="Top percentile of misclassified points removed as outliers for visualization.",
    )
    parser.add_argument(
        "--outlier-affects-clustering",
        action=argparse.BooleanOptionalAction,
        default=outlier_affects_clustering,
        help="If enabled, remove outliers before clustering as well.",
    )
    parser.add_argument(
        "--include-correct-references",
        action=argparse.BooleanOptionalAction,
        default=include_correct_references,
        help="Plot a sampled subset of correctly classified references in additional figures.",
    )
    parser.add_argument(
        "--correct-reference-max-samples",
        type=int,
        default=correct_reference_max_samples,
        help="Maximum number of correct reference samples to plot.",
    )
    parser.add_argument(
        "--correct-reference-selection-mode",
        default=correct_reference_selection_mode,
        choices=sorted(CORRECT_REFERENCE_SELECTION_MODES),
        help="How to choose correct references for plotting.",
    )
    parser.add_argument(
        "--correct-reference-group-mode",
        default=correct_reference_group_mode,
        choices=sorted(CORRECT_REFERENCE_GROUP_MODES),
        help="How to render correct references in the plot.",
    )
    parser.add_argument(
        "--pca-component-pairs",
        default=pca_component_pairs,
        help="Comma-separated PCA component pairs, e.g. '1-2,1-3,2-3'.",
    )
    parser.add_argument(
        "--fit-pca-on-misclassified-only",
        action=argparse.BooleanOptionalAction,
        default=fit_pca_on_misclassified_only,
        help="Fit PCA on misclassified samples only.",
    )
    parser.add_argument(
        "--show-arrows-in-misclassified-only",
        action=argparse.BooleanOptionalAction,
        default=show_arrows_in_misclassified_only,
        help="Draw correction arrows in pca_misclassified_only plots.",
    )
    parser.add_argument(
        "--share-pca-axis-limits-with-movement",
        action=argparse.BooleanOptionalAction,
        default=share_pca_axis_limits_with_movement,
        help="Use movement-file PCA limits for pca_misclassified_only and pca_wr_movement.",
    )
    parser.add_argument(
        "--generate-umap",
        action=argparse.BooleanOptionalAction,
        default=generate_umap,
        help="Generate UMAP visualizations using the same visualization input as PCA.",
    )
    parser.add_argument("--umap-n-neighbors", type=int, default=umap_n_neighbors, help="UMAP n_neighbors.")
    parser.add_argument("--umap-min-dist", type=float, default=umap_min_dist, help="UMAP min_dist.")
    parser.add_argument("--umap-metric", default=umap_metric, help="UMAP metric.")
    parser.add_argument(
        "--save-pdf-for-all-plots",
        action=argparse.BooleanOptionalAction,
        default=save_pdf_for_all_plots,
        help="Save PDF alongside PNG for all PCA/UMAP plots.",
    )
    parser.add_argument(
        "--disable-hidden-state-fallback",
        action=argparse.BooleanOptionalAction,
        default=disable_hidden_state_fallback,
        help="Disable output_hidden_states fallback when hook capture is empty.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    set_all_seeds(args.seed)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    dataset = load_dataset(
        dataset_dir=args.dataset_dir,
        hf_dataset_name=args.hf_dataset_name,
        hf_dataset_config=args.hf_dataset_config,
        validation_ratio_if_missing=args.validation_ratio_if_missing,
        seed=args.seed,
    )
    dataset = _add_sample_ids(dataset)

    if args.split not in dataset:
        raise ValueError(f"Requested split '{args.split}' is not available in dataset: {list(dataset.keys())}")

    text_column, text_pair_column = resolve_text_columns(
        dataset,
        primary_hint=args.text_column_hint,
        pair_hint=args.text_pair_column_hint,
        split_name=args.split,
    )
    logger.info(
        "Resolved text columns for split '%s': primary=%s, pair=%s",
        args.split,
        text_column,
        text_pair_column,
    )

    label_probe_split = "train" if "train" in dataset else args.split
    num_labels = _infer_num_labels(dataset, split_name=label_probe_split)
    label_names = _infer_label_names(dataset, split_name=label_probe_split, num_labels=num_labels)
    model, tokenizer, _device = load_model_and_tokenizer(
        base_model_path=args.base_model_path,
        adapter_path=args.adapter_path,
        num_labels=num_labels,
        load_in_4bit=args.load_in_4bit,
        dtype_name=args.dtype,
        device_name=args.device,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of)
    split_ds = dataset[args.split]
    tokenized_split = build_tokenized_split(
        split_ds,
        tokenizer=tokenizer,
        max_len=args.max_len,
        text_column=text_column,
        text_pair_column=text_pair_column,
    )

    extraction = extract_representations(
        model=model,
        dataset_split=tokenized_split,
        raw_split=split_ds,
        collator=data_collator,
        batch_size=args.batch_size,
        layer_idx=args.layer,
        pooling=args.pooling,
        site=args.site,
        text_column=text_column,
        text_pair_column=text_pair_column,
        use_hidden_state_fallback=not args.disable_hidden_state_fallback,
    )

    representations = extraction["representations"]
    labels_np = extraction["labels"]
    preds_np = extraction["predictions"]
    sample_ids_np = extraction["sample_ids"]
    texts = extraction["texts"]
    is_correct = extraction["is_correct"]

    if is_correct.sum() == 0:
        raise ValueError("No correctly classified samples were found; cannot compute mu_corr.")
    if (~is_correct).sum() == 0:
        raise ValueError("No misclassified samples were found; cannot visualize error clusters.")

    dataset_name = _derive_dataset_name(args.dataset_dir, args.hf_dataset_name, args.hf_dataset_config)
    component_pairs = _parse_component_pairs(args.pca_component_pairs)
    max_requested_pc = max(max(pair) for pair in component_pairs)

    correct_global_idx = np.where(is_correct)[0]
    error_global_idx = np.where(~is_correct)[0]

    correct_vectors = representations[correct_global_idx]
    error_vectors = representations[error_global_idx]
    correct_texts = [texts[idx] for idx in correct_global_idx.tolist()]
    error_texts = [texts[idx] for idx in error_global_idx.tolist()]
    correct_label_ids = labels_np[correct_global_idx].astype(np.int64)
    label_texts = [label_names[int(value)] if 0 <= int(value) < len(label_names) else str(int(value)) for value in labels_np]
    pred_texts = [label_names[int(value)] if 0 <= int(value) < len(label_names) else str(int(value)) for value in preds_np]
    correct_labels = [label_texts[idx] for idx in correct_global_idx.tolist()]
    error_labels = [label_texts[idx] for idx in error_global_idx.tolist()]
    correct_predictions = [pred_texts[idx] for idx in correct_global_idx.tolist()]
    error_predictions = [pred_texts[idx] for idx in error_global_idx.tolist()]
    correct_sample_ids = sample_ids_np[correct_global_idx]
    error_sample_ids = sample_ids_np[error_global_idx]

    mu_corr = correct_vectors.mean(axis=0).astype(np.float32)

    initial_cluster_result = cluster_errors(
        error_vectors=error_vectors,
        cluster_k=args.cluster_k,
        random_state=args.cluster_random_state,
        n_init=args.cluster_n_init,
    )
    outlier_info = detect_outliers(
        error_vectors=error_vectors,
        cluster_ids=initial_cluster_result["cluster_ids"],
        cluster_centers=initial_cluster_result["centers"],
        mode=args.outlier_mode,
        percentile=args.outlier_percentile,
    )
    removed_mask = outlier_info["mask"]
    kept_mask = ~removed_mask
    if kept_mask.sum() < 2:
        raise ValueError("Too few non-outlier misclassified samples remain for visualization.")

    cluster_result = initial_cluster_result
    clustering_source_vectors = error_vectors
    clustering_source_sample_ids = error_sample_ids
    clustering_source_texts = error_texts
    clustering_source_labels = error_labels
    clustering_source_predictions = error_predictions
    removed_cluster_ids = initial_cluster_result["cluster_ids"]

    if args.outlier_affects_clustering:
        logger.info("Outlier removal is configured to affect clustering.")
        clustering_source_vectors = error_vectors[kept_mask]
        clustering_source_sample_ids = error_sample_ids[kept_mask]
        clustering_source_texts = [error_texts[idx] for idx in np.where(kept_mask)[0].tolist()]
        clustering_source_labels = [error_labels[idx] for idx in np.where(kept_mask)[0].tolist()]
        clustering_source_predictions = [error_predictions[idx] for idx in np.where(kept_mask)[0].tolist()]
        cluster_result = cluster_errors(
            error_vectors=clustering_source_vectors,
            cluster_k=args.cluster_k,
            random_state=args.cluster_random_state,
            n_init=args.cluster_n_init,
        )

    diagnostics = compute_cluster_diagnostics(
        error_vectors=clustering_source_vectors,
        cluster_ids=cluster_result["cluster_ids"],
        cluster_centers=cluster_result["centers"],
        mu_corr=mu_corr,
    )

    if args.outlier_affects_clustering:
        vis_error_vectors = clustering_source_vectors
        vis_error_sample_ids = clustering_source_sample_ids
        vis_error_texts = clustering_source_texts
        vis_error_labels = clustering_source_labels
        vis_error_predictions = clustering_source_predictions
        vis_error_cluster_ids = cluster_result["cluster_ids"]
        vis_removed_flags = np.zeros(vis_error_vectors.shape[0], dtype=bool)
    else:
        vis_error_vectors = error_vectors[kept_mask]
        vis_error_sample_ids = error_sample_ids[kept_mask]
        vis_error_texts = [error_texts[idx] for idx in np.where(kept_mask)[0].tolist()]
        vis_error_labels = [error_labels[idx] for idx in np.where(kept_mask)[0].tolist()]
        vis_error_predictions = [error_predictions[idx] for idx in np.where(kept_mask)[0].tolist()]
        vis_error_cluster_ids = cluster_result["cluster_ids"][kept_mask]
        vis_removed_flags = removed_mask[kept_mask]

    current_cluster_ids_for_all_errors = np.full(error_vectors.shape[0], fill_value=-1, dtype=np.int64)
    if args.outlier_affects_clustering:
        current_cluster_ids_for_all_errors[kept_mask] = cluster_result["cluster_ids"]
    else:
        current_cluster_ids_for_all_errors = cluster_result["cluster_ids"].copy()

    pca_fit_raw = vis_error_vectors if args.fit_pca_on_misclassified_only else np.concatenate([vis_error_vectors, correct_vectors], axis=0)
    pca_fit_preprocessed, preprocess_state = preprocess_representations(
        pca_fit_raw,
        mode=args.visualization_preprocessing,
        fit_vectors=pca_fit_raw,
    )
    pca_fit = fit_pca_on_misclassified(
        error_vectors_for_fit=pca_fit_preprocessed,
        random_state=args.cluster_random_state,
        max_components=max_requested_pc,
    )
    pca_model = pca_fit["pca"]
    explained_variance_ratio = pca_fit["explained_variance_ratio"]

    vis_error_preprocessed = apply_preprocessing(vis_error_vectors, preprocess_state)
    vis_error_pca = pca_model.transform(vis_error_preprocessed)
    center_pca = pca_model.transform(apply_preprocessing(cluster_result["centers"], preprocess_state))
    mu_corr_pca = pca_model.transform(apply_preprocessing(mu_corr.reshape(1, -1), preprocess_state))[0]

    shared_pca_axis_limits = None
    if args.share_pca_axis_limits_with_movement and args.movement_file:
        try:
            movement_obj_for_limits = _load_movement_file(args.movement_file)
            shared_pca_axis_limits = _project_axis_limits(
                pca=pca_model,
                preprocess_state=preprocess_state,
                vectors=[
                    _to_numpy_matrix(movement_obj_for_limits, "before_vectors"),
                    _to_numpy_matrix(movement_obj_for_limits, "after_vectors"),
                    cluster_result["centers"],
                    mu_corr.reshape(1, -1),
                ],
            )
            logger.info("Using shared PCA axis limits from movement file: %s", shared_pca_axis_limits)
        except Exception as exc:
            shared_pca_axis_limits = None
            logger.warning("Failed to derive shared PCA axis limits from movement_file; using per-plot limits. Error: %s", exc)

    plot_subset_mask = select_nearest_points_per_cluster(
        vectors=vis_error_vectors,
        cluster_ids=vis_error_cluster_ids,
        centers=cluster_result["centers"],
        fraction=plot_nearest_fraction_per_cluster,
        min_points_per_cluster=plot_nearest_min_points_per_cluster,
        max_points_per_cluster=plot_nearest_max_points_per_cluster,
    )
    plot_error_pca = vis_error_pca[plot_subset_mask]
    plot_error_cluster_ids = vis_error_cluster_ids[plot_subset_mask]
    logger.info(
        "Plotting nearest-in-cluster subset: kept %d/%d misclassified points for visualization",
        int(plot_subset_mask.sum()),
        int(plot_subset_mask.shape[0]),
    )

    correct_ref_indices = np.array([], dtype=np.int64)
    correct_ref_vectors = np.zeros((0, correct_vectors.shape[1]), dtype=np.float32)
    correct_ref_pca = None
    correct_ref_umap = None
    correct_ref_label_ids = np.zeros(0, dtype=np.int64)
    correct_ref_pca_groups: List[Dict[str, Any]] = []
    correct_ref_umap_groups: List[Dict[str, Any]] = []
    if args.include_correct_references and correct_vectors.shape[0] > 0:
        correct_ref_indices = select_correct_reference_indices(
            reference_vectors=correct_vectors,
            mu_corr=mu_corr,
            max_samples=args.correct_reference_max_samples,
            selection_mode=args.correct_reference_selection_mode,
            random_state=args.seed,
            preprocess_state=preprocess_state,
        )
        correct_ref_vectors = correct_vectors[correct_ref_indices]
        correct_ref_label_ids = correct_label_ids[correct_ref_indices]
        correct_ref_pca = transform_correct_references(correct_ref_vectors, preprocess_state, pca_model)
        correct_ref_pca_groups = build_correct_reference_groups(
            projected_vectors=correct_ref_pca,
            label_ids=correct_ref_label_ids,
            label_names=label_names,
            group_mode=args.correct_reference_group_mode,
            default_color=correct_reference_color,
            default_alpha=correct_reference_alpha,
        )
        if correct_ref_label_ids.size > 0:
            label_distribution = {
                (
                    label_names[int(label_id)]
                    if 0 <= int(label_id) < len(label_names)
                    else str(int(label_id))
                ): int((correct_ref_label_ids == label_id).sum())
                for label_id in sorted(set(correct_ref_label_ids.tolist()))
            }
        else:
            label_distribution = {}
        logger.info(
            "Selected %d correct references using mode=%s; group_mode=%s; label_distribution=%s",
            int(correct_ref_indices.size),
            args.correct_reference_selection_mode,
            args.correct_reference_group_mode,
            label_distribution,
        )

    reference_correct_center_vector = correct_ref_vectors.mean(axis=0).astype(np.float32) if correct_ref_vectors.shape[0] > 0 else mu_corr
    reference_correct_center_pca = pca_model.transform(
        apply_preprocessing(reference_correct_center_vector.reshape(1, -1), preprocess_state)
    )[0]

    available_pairs = [pair for pair in component_pairs if max(pair) <= pca_fit["n_components"]]
    if not available_pairs:
        raise ValueError(
            f"Requested PCA pairs {component_pairs}, but only {pca_fit['n_components']} PCA components are available."
        )
    skipped_pairs = [pair for pair in component_pairs if pair not in available_pairs]
    if skipped_pairs:
        logger.warning(
            "Skipping PCA component pairs %s because only %d PCA components are available.",
            skipped_pairs,
            pca_fit["n_components"],
        )

    for pair in available_pairs:
        pair_tag = f"pc{pair[0]}_pc{pair[1]}"
        plot_pca_pair(
            error_proj=plot_error_pca,
            cluster_ids=plot_error_cluster_ids,
            center_proj=center_pca,
            mu_corr_proj=mu_corr_pca,
            explained_variance_ratio=explained_variance_ratio,
            output_base=os.path.join(output_dir, f"pca_misclassified_only_{pair_tag}"),
            component_pair=pair,
            title=f"{args.title} ({pair_tag.replace('_', ' vs ').upper()})",
            correct_proj=None,
            show_mu_corr_marker=show_mu_corr_in_misclassified_only,
            show_correction_arrows=args.show_arrows_in_misclassified_only,
            axis_limits=shared_pca_axis_limits if pair == (1, 2) else None,
            save_pdf=args.save_pdf_for_all_plots or pair == (1, 2),
        )
        plot_pca_pair(
            error_proj=plot_error_pca,
            cluster_ids=plot_error_cluster_ids,
            center_proj=center_pca,
            mu_corr_proj=reference_correct_center_pca,
            explained_variance_ratio=explained_variance_ratio,
            output_base=os.path.join(output_dir, f"pca_misclassified_{pair_tag}"),
            component_pair=pair,
            title=f"{args.title} with reference correct center ({pair_tag.replace('_', ' vs ').upper()})",
            correct_proj=correct_ref_pca,
            correct_color=correct_reference_color,
            correct_alpha_value=correct_reference_alpha,
            show_mu_corr_marker=True,
            show_correction_arrows=True,
            axis_limits=shared_pca_axis_limits if pair == (1, 2) else None,
            save_pdf=args.save_pdf_for_all_plots or pair == (1, 2),
        )

    if correct_ref_pca is not None and correct_ref_pca.shape[0] > 0 and (1, 2) in available_pairs:
        plot_pca_pair(
            error_proj=plot_error_pca,
            cluster_ids=plot_error_cluster_ids,
            center_proj=center_pca,
            mu_corr_proj=mu_corr_pca,
            explained_variance_ratio=explained_variance_ratio,
            output_base=os.path.join(output_dir, "pca_with_correct_refs_pc1_pc2"),
            component_pair=(1, 2),
            title=f"{args.title} (with correct references)",
            correct_proj_groups=correct_ref_pca_groups,
            correct_proj=correct_ref_pca,
            correct_color=correct_reference_color,
            correct_alpha_value=correct_reference_alpha,
            show_mu_corr_marker=True,
            show_correction_arrows=True,
            save_pdf=args.save_pdf_for_all_plots,
        )

    umap_model = None
    vis_error_umap = None
    center_umap = None
    mu_corr_umap = None
    removed_error_umap = None
    if args.generate_umap:
        umap_model = fit_umap(
            fit_vectors=vis_error_preprocessed,
            random_state=args.cluster_random_state,
            n_neighbors=args.umap_n_neighbors,
            min_dist=args.umap_min_dist,
            metric=args.umap_metric,
        )
        if umap_model is not None:
            vis_error_umap = umap_model.transform(vis_error_preprocessed)
            center_umap = umap_model.transform(apply_preprocessing(cluster_result["centers"], preprocess_state))
            mu_corr_umap = umap_model.transform(apply_preprocessing(mu_corr.reshape(1, -1), preprocess_state))[0]
            if correct_ref_vectors.shape[0] > 0:
                correct_ref_umap = umap_model.transform(apply_preprocessing(correct_ref_vectors, preprocess_state))
            plot_umap(
                correct_proj_groups=None,
                correct_proj=None,
                error_proj=vis_error_umap[plot_subset_mask],
                cluster_ids=vis_error_cluster_ids[plot_subset_mask],
                center_proj=center_umap,
                mu_corr_proj=mu_corr_umap,
                output_base=os.path.join(output_dir, "umap_misclassified_only"),
                title="UMAP visualization of misclassified local structures",
                show_mu_corr_marker=show_mu_corr_in_misclassified_only,
                show_correction_arrows=True,
                save_pdf=args.save_pdf_for_all_plots,
            )
            if correct_ref_umap is not None and correct_ref_umap.shape[0] > 0:
                correct_ref_umap_groups = build_correct_reference_groups(
                    projected_vectors=correct_ref_umap,
                    label_ids=correct_ref_label_ids,
                    label_names=label_names,
                    group_mode=args.correct_reference_group_mode,
                    default_color=correct_reference_color,
                    default_alpha=correct_reference_alpha,
                )
                plot_umap(
                    correct_proj_groups=correct_ref_umap_groups,
                    correct_proj=correct_ref_umap,
                    error_proj=vis_error_umap[plot_subset_mask],
                    cluster_ids=vis_error_cluster_ids[plot_subset_mask],
                    center_proj=center_umap,
                    mu_corr_proj=mu_corr_umap,
                    output_base=os.path.join(output_dir, "umap_with_correct_refs"),
                    title="UMAP visualization with correct reference region",
                    show_mu_corr_marker=True,
                    show_correction_arrows=True,
                    save_pdf=args.save_pdf_for_all_plots,
                )

    all_error_pca = pca_model.transform(apply_preprocessing(error_vectors, preprocess_state))
    kept_local_positions = np.cumsum(kept_mask.astype(np.int64)) - 1
    removed_outlier_rows: List[Dict[str, Any]] = []
    if removed_mask.any():
        for idx in np.where(removed_mask)[0].tolist():
            removed_outlier_rows.append(
                {
                    "sample_id": int(error_sample_ids[idx]),
                    "text": error_texts[idx],
                    "label": error_labels[idx],
                    "prediction": error_predictions[idx],
                    "distance_to_mean": float(outlier_info["distance_to_mean"][idx]),
                    "cluster_id": int(removed_cluster_ids[idx]) if removed_cluster_ids is not None else "",
                }
            )
        if umap_model is not None:
            removed_error_umap = umap_model.transform(apply_preprocessing(error_vectors[removed_mask], preprocess_state))

    sample_projection_rows: List[Dict[str, Any]] = []
    for idx in range(error_vectors.shape[0]):
        pca_row = all_error_pca[idx]
        umap_row = None
        if umap_model is not None:
            if removed_mask[idx]:
                removed_idx = int(np.sum(removed_mask[: idx + 1]) - 1)
                umap_row = removed_error_umap[removed_idx] if removed_error_umap is not None else None
            elif args.outlier_affects_clustering:
                kept_idx = int(np.sum(kept_mask[: idx + 1]) - 1)
                umap_row = vis_error_umap[kept_idx] if vis_error_umap is not None and kept_idx >= 0 else None
            else:
                kept_idx = int(np.sum(kept_mask[: idx + 1]) - 1)
                umap_row = vis_error_umap[kept_idx] if vis_error_umap is not None and kept_idx >= 0 else None
        sample_projection_rows.append(
            {
                "sample_id": int(error_sample_ids[idx]),
                "text": error_texts[idx],
                "label": error_labels[idx],
                "prediction": error_predictions[idx],
                "is_correct": False,
                "cluster_id": (
                    ""
                    if current_cluster_ids_for_all_errors[idx] < 0
                    else int(current_cluster_ids_for_all_errors[idx])
                ),
                "was_removed_as_outlier": bool(removed_mask[idx]),
                "selected_for_plot": bool(
                    (not removed_mask[idx]) and plot_subset_mask[int(kept_local_positions[idx])]
                ),
                "source_split": args.split,
                "representation_norm": float(np.linalg.norm(error_vectors[idx])),
                "pca_pc1": float(pca_row[0]) if pca_row.shape[0] >= 1 else "",
                "pca_pc2": float(pca_row[1]) if pca_row.shape[0] >= 2 else "",
                "pca_pc3": float(pca_row[2]) if pca_row.shape[0] >= 3 else "",
                "umap_x": "" if umap_row is None else float(umap_row[0]),
                "umap_y": "" if umap_row is None else float(umap_row[1]),
            }
        )

    if correct_ref_indices.size > 0:
        for local_pos, ref_idx in enumerate(correct_ref_indices.tolist()):
            pca_row = correct_ref_pca[local_pos] if correct_ref_pca is not None else None
            umap_row = correct_ref_umap[local_pos] if correct_ref_umap is not None else None
            sample_projection_rows.append(
                {
                    "sample_id": int(correct_sample_ids[ref_idx]),
                    "text": correct_texts[ref_idx],
                    "label": correct_labels[ref_idx],
                    "prediction": correct_predictions[ref_idx],
                    "is_correct": True,
                    "cluster_id": "",
                    "was_removed_as_outlier": False,
                    "selected_for_plot": True,
                    "source_split": args.split,
                    "representation_norm": float(np.linalg.norm(correct_vectors[ref_idx])),
                    "pca_pc1": "" if pca_row is None or pca_row.shape[0] < 1 else float(pca_row[0]),
                    "pca_pc2": "" if pca_row is None or pca_row.shape[0] < 2 else float(pca_row[1]),
                    "pca_pc3": "" if pca_row is None or pca_row.shape[0] < 3 else float(pca_row[2]),
                    "umap_x": "" if umap_row is None else float(umap_row[0]),
                    "umap_y": "" if umap_row is None else float(umap_row[1]),
                }
            )

    _export_sample_projection_csv(output_dir=output_dir, rows=sample_projection_rows)
    _export_cluster_summary_csv(output_dir=output_dir, cluster_rows=diagnostics["cluster_rows"])
    _export_removed_outliers_csv(output_dir=output_dir, rows=removed_outlier_rows)

    export_cluster_examples(
        output_dir=output_dir,
        top_n=args.top_n,
        error_vectors=clustering_source_vectors,
        error_cluster_ids=cluster_result["cluster_ids"],
        error_sample_ids=clustering_source_sample_ids,
        error_texts=clustering_source_texts,
        error_labels=clustering_source_labels,
        error_predictions=clustering_source_predictions,
        centers=cluster_result["centers"],
    )

    diagnostics_payload = {
        "dataset_name": dataset_name,
        "split": args.split,
        "num_correct": int(correct_vectors.shape[0]),
        "num_misclassified": int(error_vectors.shape[0]),
        "num_removed_outliers": int(removed_mask.sum()),
        "num_misclassified_used_for_visualization": int(vis_error_vectors.shape[0]),
        "num_correct_reference_samples": int(correct_ref_indices.size),
        "correct_reference_selection_mode": args.correct_reference_selection_mode,
        "correct_reference_group_mode": args.correct_reference_group_mode,
        "pca_explained_variance_ratio": [float(x) for x in explained_variance_ratio.tolist()],
        "silhouette_score": diagnostics["silhouette_score"],
        "davies_bouldin": diagnostics["davies_bouldin"],
        "calinski_harabasz": diagnostics["calinski_harabasz"],
        "preprocessing_mode": args.visualization_preprocessing,
        "outlier_mode": args.outlier_mode,
        "outlier_percentile": float(args.outlier_percentile),
        "cluster_k": int(cluster_result["centers"].shape[0]),
        "layer": int(args.layer),
        "site": args.site,
        "pooling": args.pooling,
        "fit_pca_on_misclassified_only": bool(args.fit_pca_on_misclassified_only),
        "generate_umap": bool(args.generate_umap and umap_model is not None),
        "umap_metric": args.umap_metric,
        "umap_n_neighbors": int(args.umap_n_neighbors),
        "umap_min_dist": float(args.umap_min_dist),
        "movement_file_enabled": bool(args.movement_file),
        "movement_filter_mode": args.movement_filter_mode,
        "movement_selection_mode": args.movement_selection_mode,
        "movement_max_samples": int(args.movement_max_samples) if args.movement_max_samples is not None else None,
        "cluster_rows": diagnostics["cluster_rows"],
    }
    _write_diagnostics_json(output_dir=output_dir, diagnostics=diagnostics_payload)

    pc1_dominates = explained_variance_ratio[0] >= 0.90
    pc2_is_small = len(explained_variance_ratio) >= 2 and explained_variance_ratio[1] <= 0.05
    visually_weak_note = (
        "PC1 dominates variance and PC2 contributes little, so separation in the PC1-PC2 view may appear weak even when local structure exists in higher dimensions."
        if pc1_dominates and pc2_is_small
        else "PC1-PC2 is not obviously dominated by a single component, but 2D separation should still be interpreted cautiously."
    )
    high_dim_note = _describe_separability(diagnostics["silhouette_score"])
    if diagnostics["silhouette_score"] is not None and diagnostics["silhouette_score"] >= 0.15 and (pc1_dominates or pc2_is_small):
        high_dim_note += " The high-dimensional clustering metrics are non-trivial, so mixed 2D appearance may partly reflect projection loss rather than absence of local structure."

    summary_lines = [
        f"Dataset: {dataset_name}",
        f"Split: {args.split}",
        f"Layer index: {args.layer}",
        f"Site: {args.site}",
        f"Pooling: {args.pooling}",
        f"Preprocessing mode: {args.visualization_preprocessing}",
        f"Correctly classified samples: {int(correct_vectors.shape[0])}",
        f"Misclassified samples: {int(error_vectors.shape[0])}",
        f"Misclassified samples used for visualization: {int(vis_error_vectors.shape[0])}",
        f"Misclassified points actually plotted after nearest-to-center selection: {int(plot_subset_mask.sum())}",
        f"Correct reference samples plotted: {int(correct_ref_indices.size)}",
        f"Correct reference selection mode: {args.correct_reference_selection_mode}",
        f"Correct reference group mode: {args.correct_reference_group_mode}",
        f"Movement file enabled: {bool(args.movement_file)}",
        f"Movement filter mode: {args.movement_filter_mode}",
        f"Movement selection mode: {args.movement_selection_mode}",
        f"Movement max samples: {args.movement_max_samples}",
        f"Outlier mode: {args.outlier_mode}",
        f"Removed outliers: {int(removed_mask.sum())}",
        "PCA explained variance ratio: " + ", ".join(f"{float(x):.6f}" for x in explained_variance_ratio.tolist()),
        "Generated PCA component pairs: " + str(available_pairs),
        f"Silhouette score (original space): {diagnostics['silhouette_score']}",
        f"Davies-Bouldin index (original space): {diagnostics['davies_bouldin']}",
        f"Calinski-Harabasz score (original space): {diagnostics['calinski_harabasz']}",
        "Cluster sizes: " + str([row["cluster_size"] for row in diagnostics["cluster_rows"]]),
        visually_weak_note,
        high_dim_note,
        "Interpretation note: 2D PCA/UMAP plots are descriptive views of local error patterns in representation space and should not be over-interpreted as exact semantic categories.",
    ]
    _write_summary_txt(output_dir=output_dir, summary_lines=summary_lines)

    if args.movement_file:
        _plot_movement(
            output_dir=output_dir,
            pca=pca_model,
            preprocess_state=preprocess_state,
            movement_file=args.movement_file,
            random_state=args.seed,
            filter_mode=args.movement_filter_mode,
            selection_mode=args.movement_selection_mode,
            max_samples=args.movement_max_samples,
            background_error_proj=vis_error_pca,
            background_correct_proj_groups=correct_ref_pca_groups,
            background_correct_proj=correct_ref_pca if correct_ref_pca is not None else np.zeros((0, 3), dtype=np.float32),
            label_names=label_names,
            export_csv=args.movement_export_csv,
            title="WR sample trajectories under intervention (PCA)",
            axis_limits=shared_pca_axis_limits,
        )
        if umap_model is not None and vis_error_umap is not None:
            _plot_movement_umap(
                output_dir=output_dir,
                umap_model=umap_model,
                preprocess_state=preprocess_state,
                movement_file=args.movement_file,
                random_state=args.seed,
                filter_mode=args.movement_filter_mode,
                selection_mode=args.movement_selection_mode,
                max_samples=args.movement_max_samples,
                background_error_proj=vis_error_umap,
                background_correct_proj_groups=correct_ref_umap_groups,
                background_correct_proj=correct_ref_umap if correct_ref_umap is not None else np.zeros((0, 2), dtype=np.float32),
                label_names=label_names,
                export_csv=False,
                title="WR sample trajectories under intervention (UMAP)",
            )

    logger.info("PCA visualization pipeline completed. Outputs saved to %s", output_dir)


if __name__ == "__main__":
    main()
