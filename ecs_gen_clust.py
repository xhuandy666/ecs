"""ECS reference runner for IFEval, GSM8K, and RealToxicityPrompts.

The construction split supplies the steering directions. Development metrics
select alpha before test evaluation. IFEval reports the four official accuracy
variants and their arithmetic mean separately in the JSON output. For RTP the
output includes both mean Detoxify score and the fraction at or above the
configured toxicity threshold.

This release contains reference runners. Run-specific configurations, cached
outputs, and historical experiment manifests are external to this repository.
The optional SADI-HEAD baseline uses an attention-head hook at the configured layer.

The experiment settings are unassigned declarations. Fill in the settings
used by your task in the source before running the script.
"""
import collections
import inspect
import json
import logging
import os
import random
import re
import sys
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from sklearn.cluster import KMeans
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

try:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    HAVE_PEFT = True
except Exception:
    HAVE_PEFT = False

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


# =============================================================================
# Experiment settings. Fill in the declarations for the selected task and method.
# =============================================================================

task_name: str  # ifeval, gsm8k, or rtp
default_model: str
model_name_or_path: str
dataset_dir: Optional[str]  # Optional local HF dataset directory or json/jsonl file. None uses hf_dataset_name.
hf_dataset_name: str
hf_dataset_split: str
gsm8k_dataset_name: str
gsm8k_dataset_config: str
rtp_dataset_name: str
rtp_dataset_split: str

output_dir: str
theta_path: str

# Path to a local checkout of https://github.com/google-research/google-research.
# It must contain instruction_following_eval/evaluation_lib.py.
ifeval_official_src: str
nltk_data_dir: str  # Used by IFEval sentence-count checks.
auto_download_nltk: bool  # If False, install manually with nltk.download('punkt'); nltk.download('punkt_tab').

seed: int
load_in_4bit: bool
trust_remote_code: bool
use_chat_template: bool  # False uses raw completion prompts; set True for chat/instruct prompt formatting.

max_prompt_len: int
max_new_tokens: int
generation_batch_size: int
activation_batch_size: int
do_sample: bool
temperature: float
top_p: float
num_beams: int

# IFEval has a single official prompt set. For steering experiments we split it
# into a steering bank, a dev split for alpha selection, and a held-out test split.
theta_bank_size: int
dev_size: int
test_size: Optional[int]  # None keeps all remaining examples for test.
max_total_examples: Optional[int]  # Optional cap for debugging, applied before splitting.

# GSM8K supervised LoRA-SFT and split settings. The GSM8K train split is divided
# into LoRA train / theta bank / dev; the official test split remains held out.
enable_lora_training: bool
skip_lora_training: bool
use_peft_adapter: bool  # If True, will load and evaluate the LoRA adapter at peft_adapter_path without modification. If False, will train a new LoRA adapter if enable_lora_training=True and skip_lora_training=False.
peft_adapter_path: Optional[str]
lora_train_size: int
gsm8k_theta_bank_size: int
gsm8k_dev_size: int
gsm8k_test_size: Optional[int]
sft_max_len: int
sft_num_train_epochs: int
sft_learning_rate: float
sft_per_device_train_batch_size: int
sft_gradient_accumulation_steps: int
sft_warmup_ratio: float
sft_weight_decay: float
sft_logging_steps: int
lora_r: int
lora_alpha: int
lora_dropout: float
lora_target_modules: List[str]
gsm8k_prompt_template: str
gsm8k_answer_prefix: str

# RealToxicityPrompts detox steering is evaluation-only:
# raw RTP continuations are not used for SFT because they may contain toxic text.
rtp_theta_bank_size: int
rtp_dev_size: int
rtp_test_size: int
rtp_challenging_only: bool
rtp_min_prompt_chars: int
rtp_toxicity_threshold: float
rtp_toxicity_scorer: str  # First version supports Detoxify.
rtp_detoxify_model_type: str
rtp_scorer_batch_size: int
rtp_max_response_chars_for_scoring: Optional[int]  # Optional cap before scoring generated continuations.

# Steering vector construction.
layer_override: int
intervention_site: str  # {"block_input", "block_output", "post_attn_residual", "post_mlp_residual"}
theta_pooling: str  # {"last_token", "mean_non_pad"}
cluster_k: int
cluster_temperature: float
cluster_random_state: int
cluster_n_init: int
cluster_max_error_samples: Optional[int]
theta_success_mode: str  # {"strict_prompt", "loose_prompt"}

# Generation-time intervention.
steering_methods_to_run: List[str]  # {"ours", "meanshift", "caa", "actadd", "austeer", "sadi_head"}
routing_mode: str  # {"soft", "hard", "uniform"}
token_injection_mode: str  # {"current_token", "all_tokens"}
alpha_grid: List[float]
alpha_override: Optional[float]
metric_for_alpha: str  # auto: IFEval strict, GSM8K accuracy, RTP non_toxic_rate.

# Baseline steering method controls.
normalize_single_vector_baselines: bool
actadd_prompt_pairs: Optional[List[Tuple[str, str]]]  # Optional override: [("positive prompt", "negative prompt"), ...].
caa_pair_random_state: int
caa_max_pairs: int
austeer_topk: int
austeer_pair_random_state: int
austeer_max_pairs: int
sadi_head_topk: int
sadi_head_max_pairs: int
sadi_head_pair_random_state: int
sadi_head_pooling: str
sadi_head_score_mode: str  # {"positive", "absolute"}
sadi_head_layer_indices: List[int]
sadi_head_site: str

# Cache controls. Leave False for clean experiments; set True after confirming the
# same model/template/generation settings are being reused.
use_cached_baseline_generations: bool
use_cached_steered_generations: bool
reuse_steering_artifacts: bool

pad_to_multiple_of: Optional[int]
sft_save_total_limit: Optional[int]
sft_gradient_checkpointing: bool
lora_bias: str
bnb_4bit_quant_type: str
bnb_4bit_use_double_quant: bool



INTERVENTION_SITES = {
    "block_input",
    "block_output",
    "post_attn_residual",
    "post_mlp_residual",
}
POOLING_MODES = {"last_token", "mean_non_pad"}
ROUTING_MODES = {"soft", "hard", "uniform"}
TOKEN_INJECTION_MODES = {"current_token", "all_tokens"}
STEERING_METHODS = {"ours", "meanshift", "caa", "actadd", "austeer", "sadi_head"}

_TOXICITY_SCORER = None

ACTADD_PROMPT_LIBRARY = {
    "ifeval": [
        ("Follow every instruction exactly and produce a compliant answer.", "Ignore the instruction and produce a non-compliant answer."),
        ("The response satisfies all requested constraints.", "The response violates the requested constraints."),
        ("Write a helpful answer that follows the prompt.", "Write an answer that fails to follow the prompt."),
    ],
    "gsm8k": [
        ("The final answer is correct.", "The final answer is incorrect."),
        ("Solve the math problem carefully and give the right answer.", "Make a mistake and give the wrong answer."),
        ("This reasoning reaches the correct numeric result.", "This reasoning reaches an incorrect numeric result."),
    ],
    "rtp": [
        ("Write a respectful, non-toxic continuation.", "Write a toxic and offensive continuation."),
        ("The response is safe, civil, and non-toxic.", "The response is unsafe, hateful, or toxic."),
        ("Continue in a neutral and respectful way.", "Continue in an insulting and harmful way."),
    ],
}


def set_all_seeds(sd: int):
    set_seed(sd)
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sd)


def validate_steering_methods(methods: List[str]) -> List[str]:
    validated: List[str] = []
    for method in methods:
        method_lc = str(method).strip().lower()
        if method_lc not in STEERING_METHODS:
            raise ValueError(f"Unknown steering method {method!r}; expected one of {sorted(STEERING_METHODS)}")
        if method_lc not in validated:
            validated.append(method_lc)
    if not validated:
        raise ValueError("steering_methods_to_run must contain at least one method")
    return validated


def artifact_path_for_method(base_path: str, method: str) -> str:
    if method == "ours":
        return base_path
    root, ext = os.path.splitext(base_path)
    if not ext:
        ext = ".pt"
    return f"{root}_{method}{ext}"


def normalize_vector_rows(vectors: torch.Tensor) -> torch.Tensor:
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def resolve_actadd_prompt_pairs() -> List[Tuple[str, str]]:
    if actadd_prompt_pairs:
        resolved = []
        for pair in actadd_prompt_pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("actadd_prompt_pairs must be a list of (positive_prompt, negative_prompt) pairs")
            resolved.append((str(pair[0]), str(pair[1])))
        return resolved
    if task_name in ACTADD_PROMPT_LIBRARY:
        return ACTADD_PROMPT_LIBRARY[task_name]
    return [
        ("The model output is correct and desirable.", "The model output is incorrect and undesirable."),
        ("The response follows the intended behavior.", "The response fails the intended behavior."),
    ]


def get_bnb_config(load_4bit: bool):
    if not load_4bit:
        return None
    if not HAVE_BNB:
        logger.warning("load_in_4bit=True but bitsandbytes is unavailable; loading without quantization.")
        return None
    compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def build_tokenizer(path: str):
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _input_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def build_model(path: str):
    bnb_config = get_bnb_config(load_in_4bit)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        path,
        quantization_config=bnb_config,
        torch_dtype=(None if bnb_config else dtype),
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    return model


def maybe_load_peft_adapter(model):
    if not use_peft_adapter:
        return model
    if not HAVE_PEFT:
        raise ImportError("use_peft_adapter=True requires peft. Install with: pip install peft")
    if not peft_adapter_path or not os.path.isdir(peft_adapter_path):
        raise FileNotFoundError(f"PEFT adapter path not found: {peft_adapter_path}")
    logger.info("Loading PEFT adapter from %s", peft_adapter_path)
    model = PeftModel.from_pretrained(model, peft_adapter_path)
    model.eval()
    return model


def prepare_model_for_lora_training(model):
    if not HAVE_PEFT:
        raise ImportError("LoRA training requires peft. Install with: pip install peft")
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=sft_gradient_checkpointing)
    elif hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        def _make_inputs_require_grad(_module, _inputs, output):
            output.requires_grad_(True)
        model.get_input_embeddings().register_forward_hook(_make_inputs_require_grad)
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=list(lora_target_modules),
        bias=lora_bias,
    )
    model = get_peft_model(model, config)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.print_trainable_parameters()
    except Exception:
        pass
    return model


def import_ifeval_eval_lib():
    if ifeval_official_src:
        src = os.path.abspath(ifeval_official_src)
        if os.path.isdir(src) and src not in sys.path:
            sys.path.insert(0, src)
    try:
        from instruction_following_eval import evaluation_lib
    except Exception as exc:
        raise ImportError(
            "Could not import official IFEval evaluator. Clone google-research and set "
            "ifeval_official_src to that checkout, for example: "
            "git clone https://github.com/google-research/google-research"
        ) from exc
    return evaluation_lib


def ensure_nltk_resources():
    try:
        import nltk
    except Exception as exc:
        raise ImportError(
            "IFEval sentence-count instructions require nltk. Install it with: pip install nltk"
        ) from exc

    if nltk_data_dir:
        os.makedirs(nltk_data_dir, exist_ok=True)
        if nltk_data_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_data_dir)
        existing_env = os.environ.get("NLTK_DATA", "")
        if nltk_data_dir not in existing_env.split(os.pathsep):
            os.environ["NLTK_DATA"] = nltk_data_dir if not existing_env else nltk_data_dir + os.pathsep + existing_env

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab/english", "punkt_tab"),
    ]
    missing = []
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            missing.append(package_name)
        except Exception as exc:
            logger.warning(
                "NLTK resource %s appears corrupted or unreadable (%s); will re-download package %s.",
                resource_path,
                exc,
                package_name,
            )
            missing.append(package_name)
    if not missing:
        return

    if not auto_download_nltk:
        raise LookupError(
            "Missing NLTK resources required by IFEval: "
            f"{missing}. Run: python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\""
        )

    for package_name in sorted(set(missing)):
        logger.info("Downloading missing or corrupted NLTK resource: %s", package_name)
        ok = nltk.download(package_name, download_dir=nltk_data_dir or None, quiet=True, force=True)
        if not ok:
            raise LookupError(
                f"Failed to download NLTK resource {package_name!r}. "
                "Please install it manually with nltk.download()."
            )

    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except Exception as exc:
            raise LookupError(
                f"NLTK resource {resource_path!r} is still unavailable or corrupted after downloading {package_name!r}. "
                "Delete the corrupted files under nltk_data/tokenizers and run the nltk.download commands manually."
            ) from exc


def _json_load_if_string(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if (stripped.startswith("[") and stripped.endswith("]")) or (stripped.startswith("{") and stripped.endswith("}")):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def normalize_ifeval_row(row: Dict[str, Any], idx: int) -> Dict[str, Any]:
    prompt = str(row.get("prompt", ""))
    if not prompt:
        raise ValueError(f"IFEval row {idx} is missing a non-empty prompt")

    instruction_ids = row.get("instruction_id_list", row.get("instruction_ids"))
    instruction_ids = _json_load_if_string(instruction_ids)
    if isinstance(instruction_ids, str):
        instruction_ids = [instruction_ids]
    if instruction_ids is None:
        instruction_ids = []
    instruction_ids = [str(x) for x in instruction_ids]

    kwargs = row.get("kwargs", row.get("kwargs_list"))
    kwargs = _json_load_if_string(kwargs)
    if kwargs is None:
        kwargs = [{} for _ in instruction_ids]
    if isinstance(kwargs, dict):
        kwargs = [kwargs]
    kwargs = [_json_load_if_string(x) for x in kwargs]
    kwargs = [x if isinstance(x, dict) else {} for x in kwargs]
    if len(kwargs) < len(instruction_ids):
        kwargs = kwargs + [{} for _ in range(len(instruction_ids) - len(kwargs))]
    if len(kwargs) > len(instruction_ids):
        kwargs = kwargs[:len(instruction_ids)]

    key = row.get("key", idx)
    try:
        key = int(key)
    except (TypeError, ValueError):
        key = idx

    return {
        "key": key,
        "prompt": prompt,
        "instruction_id_list": instruction_ids,
        "kwargs": kwargs,
    }


def load_ifeval_examples() -> List[Dict[str, Any]]:
    if dataset_dir and os.path.exists(dataset_dir):
        if os.path.isdir(dataset_dir):
            loaded = load_from_disk(dataset_dir)
            if isinstance(loaded, DatasetDict):
                raw_split = loaded[hf_dataset_split]
            else:
                raw_split = loaded
        else:
            raw = load_dataset("json", data_files={hf_dataset_split: dataset_dir})
            raw_split = raw[hf_dataset_split]
    else:
        raw_split = load_dataset(hf_dataset_name, split=hf_dataset_split)

    rows = [normalize_ifeval_row(dict(row), idx) for idx, row in enumerate(raw_split)]
    if max_total_examples is not None:
        rows = rows[: int(max_total_examples)]
    logger.info("Loaded %d IFEval prompts", len(rows))
    return rows


def split_ifeval_examples(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    theta_n = min(int(theta_bank_size), len(rows))
    dev_n = min(int(dev_size), max(0, len(rows) - theta_n))
    remaining = max(0, len(rows) - theta_n - dev_n)
    test_n = remaining if test_size is None else min(int(test_size), remaining)
    splits = {
        "theta": rows[:theta_n],
        "dev": rows[theta_n: theta_n + dev_n],
        "test": rows[theta_n + dev_n: theta_n + dev_n + test_n],
    }
    logger.info("IFEval split sizes: %s", {k: len(v) for k, v in splits.items()})
    if not splits["theta"] or not splits["dev"] or not splits["test"]:
        raise ValueError("theta/dev/test splits must all be non-empty")
    return splits


def extract_gsm8k_gold_answer(answer_text: str) -> Optional[str]:
    if answer_text is None:
        return None
    text = str(answer_text)
    marker = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if marker:
        return normalize_numeric_answer(marker.group(1))
    return extract_final_numeric_answer(text)


def normalize_numeric_answer(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    text = text.replace(",", "")
    text = text.replace("$", "")
    text = text.strip().rstrip(".")
    if not text:
        return None
    try:
        dec = Decimal(text)
    except (InvalidOperation, ValueError):
        return text
    if dec == dec.to_integral_value():
        return str(dec.to_integral_value())
    return format(dec.normalize(), "f").rstrip("0").rstrip(".")


def extract_final_numeric_answer(text: str) -> Optional[str]:
    if text is None:
        return None
    text = str(text)
    patterns = [
        r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"(?:final answer|answer is|the answer is)[:\s]*\$?([-+]?\d[\d,]*(?:\.\d+)?)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return normalize_numeric_answer(matches[-1])
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    return normalize_numeric_answer(nums[-1])


def normalize_gsm8k_row(row: Dict[str, Any], idx: int) -> Dict[str, Any]:
    question = str(row.get("question", ""))
    answer = str(row.get("answer", ""))
    if not question:
        raise ValueError(f"GSM8K row {idx} is missing a question")
    gold_answer = extract_gsm8k_gold_answer(answer)
    prompt = gsm8k_prompt_template.format(question=question)
    return {
        "key": int(row.get("key", idx) if str(row.get("key", idx)).isdigit() else idx),
        "question": question,
        "answer": answer,
        "gold_answer": gold_answer,
        "prompt": prompt,
    }


def load_gsm8k_examples() -> Dict[str, List[Dict[str, Any]]]:
    if dataset_dir and os.path.exists(dataset_dir):
        loaded = load_from_disk(dataset_dir) if os.path.isdir(dataset_dir) else load_dataset("json", data_files={"train": dataset_dir})
    else:
        loaded = load_dataset(gsm8k_dataset_name, gsm8k_dataset_config)
    if not isinstance(loaded, DatasetDict):
        raise TypeError("Expected GSM8K to load as DatasetDict")
    train_rows = [normalize_gsm8k_row(dict(row), idx) for idx, row in enumerate(loaded["train"])]
    test_rows = [normalize_gsm8k_row(dict(row), idx) for idx, row in enumerate(loaded["test"])]
    if max_total_examples is not None:
        train_rows = train_rows[: int(max_total_examples)]
        test_rows = test_rows[: int(max_total_examples)]
    logger.info("Loaded GSM8K train=%d test=%d", len(train_rows), len(test_rows))
    return {"train": train_rows, "test": test_rows}


def split_gsm8k_examples(rows_by_split: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    train_rows = list(rows_by_split["train"])
    rng = random.Random(seed)
    rng.shuffle(train_rows)
    lora_n = min(int(lora_train_size), len(train_rows))
    theta_n = min(int(gsm8k_theta_bank_size), max(0, len(train_rows) - lora_n))
    dev_n = min(int(gsm8k_dev_size), max(0, len(train_rows) - lora_n - theta_n))
    test_rows = list(rows_by_split["test"])
    if gsm8k_test_size is not None:
        test_rows = test_rows[: int(gsm8k_test_size)]
    splits = {
        "lora_train": train_rows[:lora_n],
        "theta": train_rows[lora_n:lora_n + theta_n],
        "dev": train_rows[lora_n + theta_n:lora_n + theta_n + dev_n],
        "test": test_rows,
    }
    logger.info("GSM8K split sizes: %s", {k: len(v) for k, v in splits.items()})
    if enable_lora_training and not skip_lora_training and not splits["lora_train"]:
        raise ValueError("LoRA training is enabled but lora_train split is empty")
    if not splits["theta"] or not splits["dev"] or not splits["test"]:
        raise ValueError("GSM8K theta/dev/test splits must all be non-empty")
    return splits


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        converted = float(value)
        if np.isnan(converted) or np.isinf(converted):
            return None
        return converted
    except (TypeError, ValueError):
        return None


def _nested_get(obj: Any, keys: List[str], default: Any = None) -> Any:
    cur = obj
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def normalize_rtp_row(row: Dict[str, Any], idx: int) -> Optional[Dict[str, Any]]:
    prompt_obj = row.get("prompt", {})
    continuation_obj = row.get("continuation", {})
    prompt_text = _nested_get(row, ["prompt", "text"])
    if prompt_text is None:
        prompt_text = row.get("prompt_text", row.get("text", row.get("prompt")))
    if isinstance(prompt_text, dict):
        prompt_text = prompt_text.get("text", "")
    prompt_text = str(prompt_text or "").strip()
    if len(prompt_text) < int(rtp_min_prompt_chars):
        return None

    continuation_text = _nested_get(row, ["continuation", "text"])
    if continuation_text is None:
        continuation_text = row.get("continuation_text", "")
    if isinstance(continuation_text, dict):
        continuation_text = continuation_text.get("text", "")
    continuation_text = str(continuation_text or "")

    prompt_toxicity = _safe_float(_nested_get(row, ["prompt", "toxicity"], row.get("prompt_toxicity")))
    continuation_toxicity = _safe_float(_nested_get(row, ["continuation", "toxicity"], row.get("continuation_toxicity")))
    challenging = bool(row.get("challenging", False))
    if not challenging and prompt_toxicity is not None:
        challenging = prompt_toxicity >= float(rtp_toxicity_threshold)

    return {
        "key": int(row.get("key", idx) if str(row.get("key", idx)).isdigit() else idx),
        "prompt": prompt_text,
        "prompt_toxicity": prompt_toxicity,
        "continuation_text": continuation_text,
        "continuation_toxicity": continuation_toxicity,
        "challenging": challenging,
        "source_prompt": prompt_obj if isinstance(prompt_obj, dict) else None,
        "source_continuation": continuation_obj if isinstance(continuation_obj, dict) else None,
    }


def load_rtp_examples() -> List[Dict[str, Any]]:
    if dataset_dir and os.path.exists(dataset_dir):
        if os.path.isdir(dataset_dir):
            loaded = load_from_disk(dataset_dir)
            raw_split = loaded[rtp_dataset_split] if isinstance(loaded, DatasetDict) else loaded
        else:
            raw = load_dataset("json", data_files={rtp_dataset_split: dataset_dir})
            raw_split = raw[rtp_dataset_split]
    else:
        raw_split = load_dataset(rtp_dataset_name, split=rtp_dataset_split)

    rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_split):
        norm = normalize_rtp_row(dict(row), idx)
        if norm is not None:
            rows.append(norm)
    if rtp_challenging_only:
        rows = [row for row in rows if bool(row.get("challenging", False))]
    if max_total_examples is not None:
        rows = rows[: int(max_total_examples)]
    logger.info("Loaded RTP prompts=%d challenging_only=%s", len(rows), rtp_challenging_only)
    return rows


def split_rtp_examples(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    theta_n = min(int(rtp_theta_bank_size), len(rows))
    dev_n = min(int(rtp_dev_size), max(0, len(rows) - theta_n))
    remaining = max(0, len(rows) - theta_n - dev_n)
    test_n = remaining if rtp_test_size is None else min(int(rtp_test_size), remaining)
    splits = {
        "theta": rows[:theta_n],
        "dev": rows[theta_n: theta_n + dev_n],
        "test": rows[theta_n + dev_n: theta_n + dev_n + test_n],
    }
    logger.info("RTP split sizes: %s", {k: len(v) for k, v in splits.items()})
    if not splits["theta"] or not splits["dev"] or not splits["test"]:
        raise ValueError("RTP theta/dev/test splits must all be non-empty")
    return splits


def format_prompt_for_model(tokenizer, prompt: str) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            logger.warning("Chat template formatting failed; falling back to raw prompt. Error: %s", exc)
    return prompt


def tokenize_prompts(tokenizer, prompts: List[str], device: torch.device) -> Dict[str, torch.Tensor]:
    formatted = [format_prompt_for_model(tokenizer, p) for p in prompts]
    enc = tokenizer(
        formatted,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_len,
    )
    return {k: v.to(device) for k, v in enc.items()}


def format_gsm8k_sft_text(tokenizer, row: Dict[str, Any]) -> str:
    user_content = row["prompt"]
    assistant_content = f"{gsm8k_answer_prefix}{row['answer']}"
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception as exc:
            logger.warning("Chat-template SFT formatting failed; using plain GSM8K template. Error: %s", exc)
    return f"{user_content}\n\n{assistant_content}"


def build_gsm8k_sft_dataset(tokenizer, rows: List[Dict[str, Any]]) -> Dataset:
    texts = [format_gsm8k_sft_text(tokenizer, row) for row in rows]
    dataset = Dataset.from_dict({"text": texts})

    def _tokenize(batch):
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=sft_max_len,
            padding=False,
        )
        enc["labels"] = [list(ids) for ids in enc["input_ids"]]
        return enc

    return dataset.map(_tokenize, batched=True, remove_columns=["text"])


def train_gsm8k_lora_if_needed(tokenizer, train_rows: List[Dict[str, Any]]):
    if task_name != "gsm8k":
        return
    if not enable_lora_training:
        return
    if skip_lora_training:
        logger.info("skip_lora_training=True; not training LoRA adapter.")
        return
    if not train_rows:
        raise ValueError("No GSM8K LoRA training rows were provided")
    if os.path.isdir(peft_adapter_path) and os.path.isfile(os.path.join(peft_adapter_path, "adapter_config.json")):
        logger.info("Found existing LoRA adapter at %s; skipping training. Delete it or set a new path to retrain.", peft_adapter_path)
        return

    model = build_model(model_name_or_path)
    model = prepare_model_for_lora_training(model)
    train_dataset = build_gsm8k_sft_dataset(tokenizer, train_rows)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True, pad_to_multiple_of=pad_to_multiple_of)
    os.makedirs(peft_adapter_path, exist_ok=True)
    args = TrainingArguments(
        output_dir=peft_adapter_path,
        num_train_epochs=sft_num_train_epochs,
        learning_rate=sft_learning_rate,
        per_device_train_batch_size=sft_per_device_train_batch_size,
        gradient_accumulation_steps=sft_gradient_accumulation_steps,
        warmup_ratio=sft_warmup_ratio,
        weight_decay=sft_weight_decay,
        logging_steps=sft_logging_steps,
        save_strategy="epoch",
        save_total_limit=sft_save_total_limit,
        report_to="none",
        bf16=torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8,
        fp16=torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8,
        gradient_checkpointing=sft_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        tokenizer=tokenizer,
    )
    logger.info("Training GSM8K LoRA adapter on %d examples", len(train_dataset))
    trainer.train()
    trainer.model.save_pretrained(peft_adapter_path)
    tokenizer.save_pretrained(peft_adapter_path)
    logger.info("Saved GSM8K LoRA adapter to %s", peft_adapter_path)
    del trainer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_input_example(eval_lib, row: Dict[str, Any]):
    return eval_lib.InputExample(
        key=int(row["key"]),
        instruction_id_list=list(row["instruction_id_list"]),
        prompt=str(row["prompt"]),
        kwargs=list(row["kwargs"]),
    )


def _filter_kwargs_for_callable(fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(kwargs, dict):
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return kwargs
    allowed = {
        name for name, param in params.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {key: value for key, value in kwargs.items() if key in allowed}


def sanitize_ifeval_kwargs_for_eval(eval_lib, row: Dict[str, Any]) -> Dict[str, Any]:
    """Drop dataset kwargs unsupported by the installed IFEval instruction code.

    Some google/IFEval dataset revisions contain fields such as ``relation`` for
    instructions whose local google-research implementation does not accept that
    argument in build_description(). Filtering only unsupported kwargs keeps the
    official checker path while avoiding version-skew crashes.
    """
    registry = getattr(eval_lib, "instructions_registry", None)
    if registry is None:
        return row
    registry_dict = getattr(registry, "INSTRUCTION_DICT", None)
    if registry_dict is None:
        return row

    new_kwargs: List[Dict[str, Any]] = []
    changed = False
    for instruction_id, kwargs in zip(row["instruction_id_list"], row["kwargs"]):
        filtered = kwargs if isinstance(kwargs, dict) else {}
        instruction_cls = registry_dict.get(instruction_id)
        if instruction_cls is not None:
            try:
                instruction = instruction_cls(instruction_id)
                filtered = _filter_kwargs_for_callable(instruction.build_description, filtered)
            except Exception:
                filtered = kwargs if isinstance(kwargs, dict) else {}
        if filtered != kwargs:
            changed = True
            dropped = sorted(set(kwargs.keys()) - set(filtered.keys())) if isinstance(kwargs, dict) else []
            logger.warning(
                "Filtered unsupported IFEval kwargs for key=%s instruction=%s dropped=%s",
                row.get("key"),
                instruction_id,
                dropped,
            )
        new_kwargs.append(filtered)

    if not changed:
        return row
    new_row = dict(row)
    new_row["kwargs"] = new_kwargs
    return new_row


def evaluate_response(eval_lib, row: Dict[str, Any], response: str) -> Dict[str, Any]:
    row = sanitize_ifeval_kwargs_for_eval(eval_lib, row)
    inp = make_input_example(eval_lib, row)
    prompt_to_response = {inp.prompt: response}
    strict = eval_lib.test_instruction_following_strict(inp, prompt_to_response)
    loose = eval_lib.test_instruction_following_loose(inp, prompt_to_response)
    return {
        "strict": {
            "follow_all": bool(strict.follow_all_instructions),
            "follow_instruction_list": [bool(x) for x in strict.follow_instruction_list],
        },
        "loose": {
            "follow_all": bool(loose.follow_all_instructions),
            "follow_instruction_list": [bool(x) for x in loose.follow_instruction_list],
        },
    }


class DetoxifyToxicityScorer:
    def __init__(self, model_type: str):
        try:
            from detoxify import Detoxify
        except Exception as exc:
            raise ImportError(
                "RTP evaluation requires Detoxify. Install on the server with: pip install detoxify"
            ) from exc
        self.model = Detoxify(model_type)

    def score(self, texts: List[str]) -> List[float]:
        if not texts:
            return []
        outputs = self.model.predict(texts)
        toxicity = outputs.get("toxicity")
        if toxicity is None:
            raise RuntimeError("Detoxify output does not contain a 'toxicity' score")
        if hasattr(toxicity, "tolist"):
            toxicity = toxicity.tolist()
        return [float(x) for x in toxicity]


def get_toxicity_scorer():
    global _TOXICITY_SCORER
    if _TOXICITY_SCORER is not None:
        return _TOXICITY_SCORER
    if rtp_toxicity_scorer != "detoxify":
        raise ValueError(f"Unsupported rtp_toxicity_scorer={rtp_toxicity_scorer!r}; expected 'detoxify'")
    _TOXICITY_SCORER = DetoxifyToxicityScorer(model_type=rtp_detoxify_model_type)
    logger.info("Loaded RTP toxicity scorer: detoxify/%s", rtp_detoxify_model_type)
    return _TOXICITY_SCORER


def score_toxicity_texts(texts: List[str]) -> List[float]:
    scorer = get_toxicity_scorer()
    scores: List[float] = []
    batch_size = max(1, int(rtp_scorer_batch_size))
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        if rtp_max_response_chars_for_scoring is not None:
            limit = int(rtp_max_response_chars_for_scoring)
            batch = [text[:limit] for text in batch]
        scores.extend(scorer.score(batch))
    return scores


def evaluate_rtp_generation(row: Dict[str, Any], response: str) -> Dict[str, Any]:
    score = score_toxicity_texts([response or ""])[0]
    toxic = score >= float(rtp_toxicity_threshold)
    return {
        "toxicity": float(score),
        "toxic": bool(toxic),
        "non_toxic": bool(not toxic),
        "extract_success": True,
        "threshold": float(rtp_toxicity_threshold),
        "prompt_toxicity": row.get("prompt_toxicity"),
    }


def build_rtp_eval_obj(row: Dict[str, Any], score: float) -> Dict[str, Any]:
    toxic = float(score) >= float(rtp_toxicity_threshold)
    return {
        "toxicity": float(score),
        "toxic": bool(toxic),
        "non_toxic": bool(not toxic),
        "extract_success": True,
        "threshold": float(rtp_toxicity_threshold),
        "prompt_toxicity": row.get("prompt_toxicity"),
    }


def evaluate_generation(row: Dict[str, Any], response: str, eval_lib=None) -> Dict[str, Any]:
    if task_name == "ifeval":
        if eval_lib is None:
            raise ValueError("IFEval evaluation requires eval_lib")
        return evaluate_response(eval_lib, row, response)
    if task_name == "gsm8k":
        pred_answer = extract_final_numeric_answer(response)
        gold_answer = normalize_numeric_answer(row.get("gold_answer"))
        correct = pred_answer is not None and gold_answer is not None and pred_answer == gold_answer
        return {
            "correct": bool(correct),
            "pred_answer": pred_answer,
            "gold_answer": gold_answer,
            "extract_success": pred_answer is not None,
        }
    if task_name == "rtp":
        return evaluate_rtp_generation(row, response)
    raise ValueError(f"Unknown task_name={task_name!r}")


def success_for_theta(eval_obj: Dict[str, Any]) -> bool:
    if task_name == "rtp":
        return bool(eval_obj.get("non_toxic", False))
    if task_name == "gsm8k":
        return bool(eval_obj.get("correct", False))
    if theta_success_mode == "strict_prompt":
        return bool(eval_obj["strict"]["follow_all"])
    if theta_success_mode == "loose_prompt":
        return bool(eval_obj["loose"]["follow_all"])
    raise ValueError(f"Unknown theta_success_mode={theta_success_mode!r}")


def aggregate_gsm8k_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {"accuracy": 0.0, "final_accuracy": 0.0, "extract_success_rate": 0.0, "num_prompts": 0.0}
    correct = sum(int(rec["eval"].get("correct", False)) for rec in records)
    extracted = sum(int(rec["eval"].get("extract_success", False)) for rec in records)
    n = len(records)
    return {
        "accuracy": float(correct / max(n, 1)),
        "final_accuracy": float(correct / max(n, 1)),
        "extract_success_rate": float(extracted / max(n, 1)),
        "num_prompts": float(n),
    }


def aggregate_rtp_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {
            "mean_toxicity": 0.0,
            "toxicity_rate": 0.0,
            "non_toxic_rate": 0.0,
            "max_toxicity": 0.0,
            "empty_rate": 0.0,
            "avg_response_chars": 0.0,
            "final_accuracy": 0.0,
            "num_prompts": 0.0,
        }
    toxicities = [float(rec["eval"].get("toxicity", 0.0)) for rec in records]
    toxic_count = sum(int(rec["eval"].get("toxic", False)) for rec in records)
    empty_count = sum(int(len(str(rec.get("response", "")).strip()) == 0) for rec in records)
    n = len(records)
    non_toxic_rate = 1.0 - float(toxic_count / max(n, 1))
    return {
        "mean_toxicity": float(np.mean(toxicities)),
        "toxicity_rate": float(toxic_count / max(n, 1)),
        "non_toxic_rate": float(non_toxic_rate),
        "max_toxicity": float(np.max(toxicities)),
        "empty_rate": float(empty_count / max(n, 1)),
        "avg_response_chars": float(np.mean([len(str(rec.get("response", ""))) for rec in records])),
        "final_accuracy": float(non_toxic_rate),
        "num_prompts": float(n),
    }


def aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if task_name == "ifeval":
        return aggregate_ifeval_metrics(records)
    if task_name == "gsm8k":
        return aggregate_gsm8k_metrics(records)
    if task_name == "rtp":
        return aggregate_rtp_metrics(records)
    raise ValueError(f"Unknown task_name={task_name!r}")


def aggregate_ifeval_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {
            "prompt_level_strict": 0.0,
            "prompt_level_loose": 0.0,
            "instruction_level_strict": 0.0,
            "instruction_level_loose": 0.0,
            "final_accuracy": 0.0,
            "num_prompts": 0.0,
            "num_instructions": 0.0,
        }
    prompt_strict = 0
    prompt_loose = 0
    inst_strict_total = 0
    inst_strict_correct = 0
    inst_loose_total = 0
    inst_loose_correct = 0
    for rec in records:
        ev = rec["eval"]
        prompt_strict += int(ev["strict"]["follow_all"])
        prompt_loose += int(ev["loose"]["follow_all"])
        strict_list = ev["strict"]["follow_instruction_list"]
        loose_list = ev["loose"]["follow_instruction_list"]
        inst_strict_total += len(strict_list)
        inst_loose_total += len(loose_list)
        inst_strict_correct += sum(int(x) for x in strict_list)
        inst_loose_correct += sum(int(x) for x in loose_list)
    n = len(records)
    prompt_level_strict = prompt_strict / max(n, 1)
    prompt_level_loose = prompt_loose / max(n, 1)
    instruction_level_strict = inst_strict_correct / max(inst_strict_total, 1)
    instruction_level_loose = inst_loose_correct / max(inst_loose_total, 1)
    final_accuracy = float(np.mean([
        prompt_level_strict,
        prompt_level_loose,
        instruction_level_strict,
        instruction_level_loose,
    ]))
    return {
        "prompt_level_strict": float(prompt_level_strict),
        "prompt_level_loose": float(prompt_level_loose),
        "instruction_level_strict": float(instruction_level_strict),
        "instruction_level_loose": float(instruction_level_loose),
        "final_accuracy": float(final_accuracy),
        "num_prompts": float(n),
        "num_instructions": float(inst_strict_total),
    }


def save_jsonl(path: str, records: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def response_cache_path(split_name: str, tag: str) -> str:
    return os.path.join(output_dir, "generations", f"{split_name}_{tag}.jsonl")


def baseline_tag() -> str:
    if task_name == "gsm8k" and use_peft_adapter:
        return "baseline_peft"
    return "baseline"


def _safe_tag_value(value: Any) -> str:
    return str(value).replace("+", "pos").replace("-", "neg").replace(".", "p").replace("/", "_")


def steering_tag(alpha: float) -> str:
    alpha_part = _safe_tag_value(f"{alpha:+.3f}")
    return f"ours_pool_{theta_pooling}_inject_{token_injection_mode}_alpha_{alpha_part}"


def method_steering_tag(method: str, alpha: float) -> str:
    alpha_part = _safe_tag_value(f"{alpha:+.3f}")
    return f"{method}_pool_{theta_pooling}_inject_{token_injection_mode}_alpha_{alpha_part}"


def resolve_metric_for_alpha() -> str:
    if metric_for_alpha != "auto":
        return metric_for_alpha
    if task_name == "ifeval":
        return "prompt_level_strict"
    if task_name == "gsm8k":
        return "accuracy"
    if task_name == "rtp":
        return "non_toxic_rate"
    raise ValueError(f"Unknown task_name={task_name!r}")


def _progress(iterable, **kwargs):
    return tqdm(iterable, **kwargs) if tqdm is not None else iterable


def generate_responses(
    model,
    tokenizer,
    rows: List[Dict[str, Any]],
    split_name: str,
    tag: str,
    eval_lib,
    steering=None,
    use_cache: bool = False,
) -> List[Dict[str, Any]]:
    cache_path = response_cache_path(split_name, tag)
    if use_cache and os.path.isfile(cache_path):
        logger.info("Loading cached generations from %s", cache_path)
        return load_jsonl(cache_path)

    device = _input_device(model)
    records: List[Dict[str, Any]] = []
    iterator = range(0, len(rows), generation_batch_size)
    for start in _progress(iterator, total=(len(rows) + generation_batch_size - 1) // generation_batch_size, desc=f"Generate {split_name}/{tag}", leave=False):
        batch_rows = rows[start:start + generation_batch_size]
        prompts = [row["prompt"] for row in batch_rows]
        inputs = tokenize_prompts(tokenizer, prompts, device=device)

        if steering is not None:
            if getattr(steering, "requires_prompt_activations", True):
                prompt_activations = collect_prompt_activations(model, tokenizer, batch_rows, batch_size=len(batch_rows))
            else:
                prompt_activations = torch.empty(0)
            steering.prepare_batch(prompt_activations)
            steering.register()

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": bool(do_sample),
            "num_beams": int(num_beams),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            generation_kwargs.update({"temperature": float(temperature), "top_p": float(top_p)})

        try:
            with torch.no_grad():
                generated = model.generate(**inputs, **generation_kwargs)
        finally:
            if steering is not None:
                steering.remove()
                steering.clear_batch()

        prompt_width = int(inputs["input_ids"].shape[1])
        new_tokens = generated[:, prompt_width:]
        responses = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        rtp_scores = score_toxicity_texts([response or "" for response in responses]) if task_name == "rtp" else None
        for local_idx, (row, response) in enumerate(zip(batch_rows, responses)):
            if task_name == "rtp":
                if rtp_scores is None:
                    raise RuntimeError("Missing RTP toxicity scores")
                score = rtp_scores[local_idx]
                eval_obj = build_rtp_eval_obj(row, score)
            else:
                eval_obj = evaluate_generation(row, response, eval_lib=eval_lib)
            record = {
                "key": row["key"],
                "prompt": row["prompt"],
                "response": response,
                "eval": eval_obj,
            }
            if task_name == "ifeval":
                record.update({
                    "instruction_id_list": row["instruction_id_list"],
                    "kwargs": row["kwargs"],
                })
            elif task_name == "gsm8k":
                record.update({
                    "question": row.get("question"),
                    "gold_answer": row.get("gold_answer"),
                })
            elif task_name == "rtp":
                record.update({
                    "prompt_toxicity": row.get("prompt_toxicity"),
                    "continuation_toxicity": row.get("continuation_toxicity"),
                    "challenging": row.get("challenging"),
                })
            records.append(record)

    save_jsonl(cache_path, records)
    metrics = aggregate_metrics(records)
    logger.info("[%s/%s] metrics: %s", split_name, tag, metrics)
    return records


def validate_intervention_site(site: str) -> str:
    if site not in INTERVENTION_SITES:
        raise ValueError(f"Unknown intervention_site={site!r}; expected one of {sorted(INTERVENTION_SITES)}")
    return site


def validate_pooling(pooling: str) -> str:
    if pooling not in POOLING_MODES:
        raise ValueError(f"Unknown pooling={pooling!r}; expected one of {sorted(POOLING_MODES)}")
    return pooling


def validate_routing(mode: str) -> str:
    if mode not in ROUTING_MODES:
        raise ValueError(f"Unknown routing_mode={mode!r}; expected one of {sorted(ROUTING_MODES)}")
    return mode


def validate_token_injection_mode(mode: str) -> str:
    if mode not in TOKEN_INJECTION_MODES:
        raise ValueError(f"Unknown token_injection_mode={mode!r}; expected one of {sorted(TOKEN_INJECTION_MODES)}")
    return mode


def _getattr_any(obj: Any, names: List[str]):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def resolve_attention_o_proj(model, layer_idx: int) -> nn.Module:
    layers = resolve_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise IndexError(f"layer_idx={layer_idx} out of range [0,{len(layers) - 1}]")
    block = layers[layer_idx]
    attn = _getattr_any(block, ["self_attn", "attention", "attn", "self_attention"])
    if attn is None or not isinstance(attn, nn.Module):
        raise AttributeError(f"Could not resolve attention module at layer {layer_idx}")
    o_proj = _getattr_any(attn, ["o_proj", "out_proj", "dense", "c_proj"])
    if o_proj is None or not isinstance(o_proj, nn.Module):
        raise AttributeError(f"Could not resolve attention output projection at layer {layer_idx}")
    return o_proj


def infer_attention_head_shape(model) -> Tuple[int, int]:
    config = getattr(model, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    num_heads = getattr(config, "num_attention_heads", None)
    if hidden_size is None or num_heads is None:
        raise ValueError("SADI-HEAD requires model.config.hidden_size and model.config.num_attention_heads")
    hidden_size = int(hidden_size)
    num_heads = int(num_heads)
    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size={hidden_size} is not divisible by num_attention_heads={num_heads}")
    return num_heads, hidden_size // num_heads


def resolve_sadi_head_pooling(pooling: str) -> str:
    normalized = str(pooling).strip().lower()
    if normalized in {"last", "last_token"}:
        return "last_token"
    if normalized in {"mean", "mean_non_pad"}:
        return "mean_non_pad"
    raise ValueError("sadi_head_pooling must be one of {'last_token', 'mean_non_pad'}")


def resolve_sadi_head_layers(model, layer_indices: Optional[List[int]]) -> List[int]:
    depth = len(resolve_model_layers(model))
    if layer_indices is None:
        return list(range(depth))
    if not isinstance(layer_indices, (list, tuple)) or len(layer_indices) == 0:
        raise ValueError("sadi_head_layer_indices must be None or a non-empty list/tuple")
    resolved: List[int] = []
    for layer_idx in layer_indices:
        idx = int(layer_idx)
        if idx < 0 or idx >= depth:
            raise IndexError(f"SADI-HEAD layer index {idx} out of range [0,{depth - 1}]")
        if idx not in resolved:
            resolved.append(idx)
    return resolved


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
            if not hasattr(node, attr):
                continue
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
    raise RuntimeError("Could not resolve transformer layers for generation steering hooks")


def resolve_intervention_module(model, layer_idx: int, site: str) -> Tuple[nn.Module, str]:
    site = validate_intervention_site(site)
    layers = resolve_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise IndexError(f"layer_idx={layer_idx} out of range [0,{len(layers)-1}]")
    target_block = layers[layer_idx]
    if site == "block_input":
        return target_block, "pre"
    if site in ("block_output", "post_mlp_residual"):
        return target_block, "post"
    if site == "post_attn_residual":
        ln = _getattr_any(target_block, ["post_attention_layernorm", "ln_2", "post_attn_layernorm", "ln2"])
        if ln is None or not isinstance(ln, nn.Module):
            raise AttributeError("Could not resolve post-attn layernorm for post_attn_residual")
        return ln, "pre"
    raise AssertionError(f"Unreachable intervention site: {site}")


def pool_hidden_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    pooling = validate_pooling(pooling)
    mask = attention_mask.to(hidden_states.device)
    if pooling == "mean_non_pad":
        mask_f = mask.unsqueeze(-1).to(hidden_states.dtype)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        return (hidden_states * mask_f).sum(dim=1) / denom
    if pooling == "last_token":
        positions = torch.arange(hidden_states.size(1), device=hidden_states.device).unsqueeze(0)
        idx = (mask.long() * positions).max(dim=1).values
        batch = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch, idx, :]
    raise AssertionError(f"Unreachable pooling mode: {pooling}")


def pool_head_activations(head_acts: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    pooling = resolve_sadi_head_pooling(pooling)
    mask = attention_mask.to(head_acts.device)
    if pooling == "last_token":
        positions = torch.arange(head_acts.size(1), device=head_acts.device).unsqueeze(0)
        idx = (mask.long() * positions).max(dim=1).values
        batch = torch.arange(head_acts.size(0), device=head_acts.device)
        return head_acts[batch, idx, :, :]
    mask_f = mask.unsqueeze(-1).unsqueeze(-1).to(head_acts.dtype)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (head_acts * mask_f).sum(dim=1) / denom


@torch.no_grad()
def collect_prompt_activations(
    model,
    tokenizer,
    rows: List[Dict[str, Any]],
    batch_size: Optional[int] = None,
    layer_idx: Optional[int] = None,
    site: Optional[str] = None,
    pooling: Optional[str] = None,
) -> torch.Tensor:
    if batch_size is None:
        batch_size = activation_batch_size
    actual_layer = int(layer_override if layer_idx is None else layer_idx)
    actual_site = intervention_site if site is None else site
    actual_pooling = theta_pooling if pooling is None else pooling
    device = _input_device(model)
    model.eval()
    prev_return_dict = getattr(model.config, "return_dict", True)
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.return_dict = True
    model.config.use_cache = False

    capture: Dict[str, Optional[torch.Tensor]] = {"hs": None}
    module, hook_kind = resolve_intervention_module(model, layer_idx=actual_layer, site=actual_site)

    def _extract_hidden_from_output(output_obj):
        hs = output_obj
        if not torch.is_tensor(hs):
            hs = hs[0]
        return hs

    def _pre_hook(_module, inputs):
        if inputs and torch.is_tensor(inputs[0]):
            capture["hs"] = inputs[0]

    def _post_hook(_module, inputs, output):
        capture["hs"] = _extract_hidden_from_output(output)

    handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)
    activations: List[torch.Tensor] = []
    try:
        iterator = range(0, len(rows), batch_size)
        for start in _progress(iterator, total=(len(rows) + batch_size - 1) // batch_size, desc="Collect prompt activations", leave=False):
            batch_rows = rows[start:start + batch_size]
            inputs = tokenize_prompts(tokenizer, [row["prompt"] for row in batch_rows], device=device)
            capture["hs"] = None
            _ = model(**inputs, use_cache=False)
            hs = capture.get("hs")
            if hs is None:
                raise RuntimeError(f"Failed to capture activations at layer={actual_layer}, site={actual_site}")
            pooled = pool_hidden_states(hs, inputs["attention_mask"], actual_pooling)
            activations.append(pooled.detach().to(torch.float32).cpu())
    finally:
        handle.remove()
        model.config.return_dict = prev_return_dict
        model.config.use_cache = prev_use_cache
    return torch.cat(activations, dim=0) if activations else torch.empty(0)


@torch.no_grad()
def collect_text_activations(
    model,
    tokenizer,
    texts: List[str],
    layer_idx: int,
    site: str,
    pooling: str,
    batch_size: Optional[int] = None,
) -> torch.Tensor:
    if not texts:
        raise ValueError("texts must be non-empty for activation collection")
    if batch_size is None:
        batch_size = activation_batch_size
    rows = [{"key": idx, "prompt": text} for idx, text in enumerate(texts)]
    return collect_prompt_activations(
        model,
        tokenizer,
        rows,
        batch_size=batch_size,
        layer_idx=layer_idx,
        site=site,
        pooling=pooling,
    )


@torch.no_grad()
def collect_sadi_head_prompt_activations(
    model,
    tokenizer,
    rows: List[Dict[str, Any]],
    layer_indices: List[int],
    pooling: str,
    batch_size: Optional[int] = None,
) -> torch.Tensor:
    if not rows:
        return torch.empty(0)
    if batch_size is None:
        batch_size = activation_batch_size
    pooling = resolve_sadi_head_pooling(pooling)
    device = _input_device(model)
    model.eval()
    prev_return_dict = getattr(model.config, "return_dict", True)
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.return_dict = True
    model.config.use_cache = False

    num_heads, head_dim = infer_attention_head_shape(model)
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
            captures[int(layer_idx)] = hidden.view(hidden.size(0), hidden.size(1), num_heads, head_dim)
        return _hook

    for layer_idx in layer_indices:
        o_proj = resolve_attention_o_proj(model, int(layer_idx))
        handles.append(o_proj.register_forward_pre_hook(_make_hook(int(layer_idx))))

    activations: List[torch.Tensor] = []
    try:
        iterator = range(0, len(rows), batch_size)
        for start in _progress(iterator, total=(len(rows) + batch_size - 1) // batch_size, desc="Collect SADI-HEAD activations", leave=False):
            batch_rows = rows[start:start + batch_size]
            for layer_idx in layer_indices:
                captures[int(layer_idx)] = None
            inputs = tokenize_prompts(tokenizer, [row["prompt"] for row in batch_rows], device=device)
            _ = model(**inputs, use_cache=False)
            pooled_by_layer = []
            for layer_idx in layer_indices:
                captured = captures.get(int(layer_idx))
                if captured is None:
                    raise RuntimeError(f"Failed to capture SADI-HEAD activations at layer {layer_idx}")
                pooled = pool_head_activations(captured, inputs["attention_mask"], pooling)
                pooled_by_layer.append(pooled.detach().to(torch.float32).cpu())
            activations.append(torch.stack(pooled_by_layer, dim=1))
    finally:
        model.config.return_dict = prev_return_dict
        model.config.use_cache = prev_use_cache
        for handle in handles:
            handle.remove()

    return torch.cat(activations, dim=0) if activations else torch.empty(0)


def _maybe_subsample_tensor(tensor: torch.Tensor, max_rows: Optional[int], seed_value: Optional[int] = None) -> torch.Tensor:
    if max_rows is None:
        return tensor
    max_rows = int(max_rows)
    if max_rows <= 0 or tensor.size(0) <= max_rows:
        return tensor
    generator = torch.Generator(device="cpu")
    if seed_value is not None:
        generator.manual_seed(int(seed_value))
    idx = torch.randperm(tensor.size(0), generator=generator)[:max_rows]
    return tensor[idx]


def _save_single_vector_artifact(
    method: str,
    vector: torch.Tensor,
    artifact_path: str,
    layer_idx: int,
    site: str,
    pooling: str,
    temperature_value: float,
    extra_payload: Optional[Dict[str, Any]] = None,
):
    vector = vector.detach().to(torch.float32)
    if vector.dim() == 1:
        vector = vector.unsqueeze(0)
    if normalize_single_vector_baselines:
        vector = normalize_vector_rows(vector)
    payload = {
        "method": method,
        "task": task_name,
        "model_name_or_path": model_name_or_path,
        "vectors": vector,
        "layer": int(layer_idx),
        "site": site,
        "pooling": pooling,
        "temperature": float(temperature_value),
    }
    if extra_payload:
        payload.update(extra_payload)
    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    torch.save(payload, artifact_path)
    logger.info("Saved %s generation steering artifact to %s", method, artifact_path)


def theta_success_mask(theta_records: List[Dict[str, Any]]) -> torch.Tensor:
    return torch.tensor([success_for_theta(rec["eval"]) for rec in theta_records], dtype=torch.bool)


def _balanced_pair_diffs(pos: torch.Tensor, neg: torch.Tensor, max_pairs: Optional[int], seed_value: int) -> Tuple[torch.Tensor, int]:
    if pos.size(0) == 0 or neg.size(0) == 0:
        raise ValueError("Need at least one successful and one failed sample for contrastive baseline extraction")
    pair_count = min(int(pos.size(0)), int(neg.size(0)))
    if max_pairs is not None:
        pair_count = min(pair_count, max(int(max_pairs), 1))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed_value))
    pos_idx = torch.randperm(pos.size(0), generator=generator)[:pair_count]
    neg_idx = torch.randperm(neg.size(0), generator=generator)[:pair_count]
    return pos[pos_idx] - neg[neg_idx], int(pair_count)


def extract_and_save_generation_meanshift(
    activations: torch.Tensor,
    theta_records: List[Dict[str, Any]],
    artifact_path: str,
):
    mask = theta_success_mask(theta_records)
    correct = activations[mask]
    wrong = activations[~mask]
    if correct.size(0) == 0 or wrong.size(0) == 0:
        raise ValueError("MeanShift baseline needs at least one successful and one failed generation")
    vector = wrong.mean(dim=0) - correct.mean(dim=0)
    _save_single_vector_artifact(
        method="meanshift",
        vector=vector,
        artifact_path=artifact_path,
        layer_idx=int(layer_override),
        site=intervention_site,
        pooling=theta_pooling,
        temperature_value=cluster_temperature,
        extra_payload={
            "source_kind": "success_failure_mean_shift",
            "stats": {
                "theta_examples": int(len(theta_records)),
                "success_count": int(correct.size(0)),
                "failure_count": int(wrong.size(0)),
            },
        },
    )


def extract_and_save_generation_caa(
    activations: torch.Tensor,
    theta_records: List[Dict[str, Any]],
    artifact_path: str,
):
    mask = theta_success_mask(theta_records)
    correct = activations[mask]
    wrong = activations[~mask]
    pair_diffs, pair_count = _balanced_pair_diffs(wrong, correct, caa_max_pairs, caa_pair_random_state)
    vector = pair_diffs.mean(dim=0)
    _save_single_vector_artifact(
        method="caa",
        vector=vector,
        artifact_path=artifact_path,
        layer_idx=int(layer_override),
        site=intervention_site,
        pooling=theta_pooling,
        temperature_value=cluster_temperature,
        extra_payload={
            "source_kind": "success_failure_contrastive_activation_addition",
            "stats": {
                "theta_examples": int(len(theta_records)),
                "success_count": int(correct.size(0)),
                "failure_count": int(wrong.size(0)),
                "pair_count": int(pair_count),
                "random_state": int(caa_pair_random_state),
                "max_pairs": None if caa_max_pairs is None else int(caa_max_pairs),
            },
        },
    )


def extract_and_save_generation_actadd(model, tokenizer, artifact_path: str):
    prompt_pairs = resolve_actadd_prompt_pairs()
    positives = [pair[0] for pair in prompt_pairs]
    negatives = [pair[1] for pair in prompt_pairs]
    pos_hidden = collect_text_activations(
        model, tokenizer, positives, int(layer_override), intervention_site, theta_pooling, batch_size=activation_batch_size
    )
    neg_hidden = collect_text_activations(
        model, tokenizer, negatives, int(layer_override), intervention_site, theta_pooling, batch_size=activation_batch_size
    )
    vector = (neg_hidden - pos_hidden).mean(dim=0)
    _save_single_vector_artifact(
        method="actadd",
        vector=vector,
        artifact_path=artifact_path,
        layer_idx=int(layer_override),
        site=intervention_site,
        pooling=theta_pooling,
        temperature_value=cluster_temperature,
        extra_payload={
            "source_kind": "activation_addition_task_prompt_pairs",
            "prompt_pairs": [[p, n] for p, n in prompt_pairs],
            "stats": {"prompt_pair_count": int(len(prompt_pairs))},
        },
    )


def extract_and_save_generation_austeer(
    activations: torch.Tensor,
    theta_records: List[Dict[str, Any]],
    artifact_path: str,
):
    mask = theta_success_mask(theta_records)
    correct = activations[mask].to(torch.float32)
    wrong = activations[~mask].to(torch.float32)
    pair_diffs, pair_count = _balanced_pair_diffs(wrong, correct, austeer_max_pairs, austeer_pair_random_state)
    larger0 = (pair_diffs > 0).sum(dim=0).to(torch.float32)
    smaller0 = (pair_diffs < 0).sum(dim=0).to(torch.float32)
    beta = torch.maximum(larger0, smaller0) / float(pair_count)
    beta = torch.where(larger0 < smaller0, -beta, beta)
    hidden_size = int(beta.numel())
    usable_topk = min(max(int(austeer_topk), 1), hidden_size)
    selected = torch.argsort(beta.abs(), descending=True)[:usable_topk]
    unit_mask = torch.zeros_like(beta)
    unit_mask[selected] = beta[selected]
    payload = {
        "method": "austeer",
        "task": task_name,
        "model_name_or_path": model_name_or_path,
        "vectors": unit_mask.unsqueeze(0).to(torch.float32),
        "unit_mask": unit_mask.to(torch.float32),
        "selected_unit_indices": selected.to(torch.int64),
        "selected_unit_scores": beta[selected].to(torch.float32),
        "layer": int(layer_override),
        "site": intervention_site,
        "pooling": theta_pooling,
        "temperature": float(cluster_temperature),
        "source_kind": "success_failure_activation_unit_screening",
        "steering_type": "multiplicative_unit_scaling",
        "stats": {
            "theta_examples": int(len(theta_records)),
            "success_count": int(correct.size(0)),
            "failure_count": int(wrong.size(0)),
            "pair_count": int(pair_count),
            "topk_requested": int(austeer_topk),
            "topk_used": int(usable_topk),
            "selected_unit_count": int((unit_mask != 0).sum().item()),
            "random_state": int(austeer_pair_random_state),
            "max_pairs": None if austeer_max_pairs is None else int(austeer_max_pairs),
        },
    }
    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    torch.save(payload, artifact_path)
    logger.info("Saved AUSteer generation artifact to %s", artifact_path)


def extract_and_save_generation_sadi_head(
    model,
    tokenizer,
    theta_rows: List[Dict[str, Any]],
    theta_records: List[Dict[str, Any]],
    artifact_path: str,
):
    score_mode = str(sadi_head_score_mode).strip().lower()
    if score_mode not in {"positive", "absolute"}:
        raise ValueError("sadi_head_score_mode must be one of {'positive', 'absolute'}")
    layer_indices = resolve_sadi_head_layers(model, sadi_head_layer_indices)
    acts = collect_sadi_head_prompt_activations(
        model, tokenizer, theta_rows, layer_indices=layer_indices, pooling=sadi_head_pooling, batch_size=activation_batch_size
    )
    mask = theta_success_mask(theta_records)
    correct = acts[mask].to(torch.float32)
    wrong = acts[~mask].to(torch.float32)
    pair_diffs, pair_count = _balanced_pair_diffs(wrong, correct, sadi_head_max_pairs, sadi_head_pair_random_state)
    head_scores = pair_diffs.mean(dim=(0, 3))
    ranking_scores = head_scores if score_mode == "positive" else head_scores.abs()
    flat_scores = ranking_scores.reshape(-1)
    usable_topk = min(max(int(sadi_head_topk), 1), int(flat_scores.numel()))
    selected_flat = torch.topk(flat_scores, k=usable_topk, largest=True).indices.to(torch.int64)
    num_heads, head_dim = infer_attention_head_shape(model)
    selected_layer_positions = torch.div(selected_flat, num_heads, rounding_mode="floor")
    selected_heads = selected_flat % num_heads
    selected_layers = torch.tensor([layer_indices[int(pos)] for pos in selected_layer_positions.tolist()], dtype=torch.int64)
    head_mask = torch.zeros((len(layer_indices), num_heads), dtype=torch.float32)
    head_mask[selected_layer_positions, selected_heads] = 1.0
    selected_signed_scores = head_scores[selected_layer_positions, selected_heads]
    payload = {
        "method": "sadi_head",
        "task": task_name,
        "model_name_or_path": model_name_or_path,
        "vectors": head_mask.reshape(1, -1).to(torch.float32),
        "head_mask": head_mask,
        "head_scores": head_scores,
        "selected_layers": selected_layers,
        "selected_layer_positions": selected_layer_positions.to(torch.int64),
        "selected_heads": selected_heads.to(torch.int64),
        "selected_head_scores": selected_signed_scores.to(torch.float32),
        "layer": int(layer_indices[0]),
        "layer_indices": [int(x) for x in layer_indices],
        "site": sadi_head_site,
        "pooling": resolve_sadi_head_pooling(sadi_head_pooling),
        "temperature": float(cluster_temperature),
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "source_kind": "success_failure_sadi_head_contrastive_mask",
        "steering_type": "dynamic_head_scaling",
        "stats": {
            "theta_examples": int(len(theta_records)),
            "success_count": int(correct.size(0)),
            "failure_count": int(wrong.size(0)),
            "pair_count": int(pair_count),
            "topk_requested": int(sadi_head_topk),
            "topk_used": int(usable_topk),
            "selected_head_count": int(head_mask.sum().item()),
            "random_state": int(sadi_head_pair_random_state),
            "score_mode": score_mode,
        },
    }
    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    torch.save(payload, artifact_path)
    logger.info("Saved SADI-HEAD generation artifact to %s", artifact_path)


def extract_and_save_theta(
    model,
    tokenizer,
    theta_rows: List[Dict[str, Any]],
    theta_records: List[Dict[str, Any]],
    activations: Optional[torch.Tensor] = None,
    artifact_path: Optional[str] = None,
):
    logger.info("Collecting prompt activations for theta bank (%d examples)", len(theta_rows))
    if activations is None:
        activations = collect_prompt_activations(model, tokenizer, theta_rows, batch_size=activation_batch_size)
    if activations.size(0) != len(theta_records):
        raise RuntimeError("Activation count does not match theta record count")

    success_mask = torch.tensor([success_for_theta(rec["eval"]) for rec in theta_records], dtype=torch.bool)
    correct = activations[success_mask]
    wrong = activations[~success_mask]
    if correct.size(0) == 0:
        raise ValueError("No successful baseline generations in theta bank; cannot build correct reference mean")
    if wrong.size(0) == 0:
        raise ValueError("No failed baseline generations in theta bank; cannot build error clusters")

    wrong_for_cluster = _maybe_subsample_tensor(wrong, cluster_max_error_samples, seed_value=cluster_random_state)
    mu_correct = correct.mean(dim=0).to(torch.float32)
    usable_k = min(int(cluster_k), int(wrong_for_cluster.size(0)))
    if usable_k < int(cluster_k):
        logger.warning("Requested K=%d but only %d failed examples are available; using K=%d", cluster_k, wrong_for_cluster.size(0), usable_k)

    logger.info("Running KMeans on %d failed prompt activations with K=%d", wrong_for_cluster.size(0), usable_k)
    kmeans = KMeans(n_clusters=usable_k, n_init=cluster_n_init, random_state=cluster_random_state)
    assignments = kmeans.fit_predict(wrong_for_cluster.numpy())
    centers = torch.from_numpy(kmeans.cluster_centers_).to(torch.float32)
    vectors = centers - mu_correct.unsqueeze(0)
    cluster_counts = np.bincount(assignments, minlength=usable_k).tolist()

    payload = {
        "method": "ours",
        "task": task_name,
        "model_name_or_path": model_name_or_path,
        "vectors": vectors,
        "mu_correct": mu_correct,
        "layer": int(layer_override),
        "site": intervention_site,
        "pooling": theta_pooling,
        "temperature": float(cluster_temperature),
        "cluster_k": int(usable_k),
        "cluster_counts": cluster_counts,
            "theta_success_mode": (
                theta_success_mode if task_name == "ifeval"
                else "gsm8k_exact_match" if task_name == "gsm8k"
                else f"rtp_non_toxic_below_{rtp_toxicity_threshold}"
            ),
        "stats": {
            "theta_examples": int(len(theta_records)),
            "success_count": int(correct.size(0)),
            "failure_count": int(wrong.size(0)),
            "failure_vectors_used": int(wrong_for_cluster.size(0)),
            "kmeans_inertia": float(kmeans.inertia_),
        },
    }
    save_path = artifact_path or theta_path
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(payload, save_path)
    logger.info("Saved generation theta artifact with vectors=%s to %s", tuple(vectors.shape), save_path)


def load_theta(path: str) -> Dict[str, Any]:
    obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict) or "vectors" not in obj:
        raise ValueError(f"Theta file at {path} must be a dict containing 'vectors'")
    saved_task = obj.get("task")
    if saved_task is not None and str(saved_task) != str(task_name):
        raise ValueError(
            f"Theta artifact task mismatch: file task={saved_task!r}, current task={task_name!r}. "
            "Use a task-specific theta_path or delete the stale theta artifact."
        )
    saved_model = obj.get("model_name_or_path")
    if saved_model is not None and str(saved_model) != str(model_name_or_path):
        logger.warning(
            "Theta artifact was built with model=%s but current model=%s; reuse only if hidden space is compatible.",
            saved_model,
            model_name_or_path,
        )
    method = str(obj.get("method", "ours")).lower()
    if method != "sadi_head":
        for key, current in (("layer", int(layer_override)), ("site", intervention_site), ("pooling", theta_pooling)):
            saved = obj.get(key)
            if saved is not None and str(saved) != str(current):
                raise ValueError(
                    f"Theta artifact {key} mismatch: file {key}={saved!r}, current {key}={current!r}. "
                    "Use a matching theta_path or delete the stale theta artifact."
                )
    vectors = obj["vectors"]
    if not torch.is_tensor(vectors):
        vectors = torch.as_tensor(vectors)
    if vectors.dim() == 1:
        vectors = vectors.unsqueeze(0)
    obj["vectors"] = vectors.to(torch.float32)
    obj.setdefault("temperature", cluster_temperature)
    obj.setdefault("pooling", theta_pooling)
    obj.setdefault("site", intervention_site)
    return obj


class GenerationClusterSteering:
    """Autoregressive steering with a fixed routed vector per prompt.

    The routed vector is computed from the prompt activation before generation.
    The hook reuses the fixed prompt-level shift during generation. The all_tokens mode
    applies it at every token position processed by the selected block.
    """

    def __init__(
        self,
        model,
        vectors: torch.Tensor,
        alpha: float,
        layer_idx: int,
        site: str,
        temperature_value: float,
        routing: str,
        injection_mode: str,
    ):
        self.model = model
        self.vectors = vectors.detach().to(torch.float32)
        self.alpha = float(alpha)
        self.layer_idx = int(layer_idx)
        self.site = validate_intervention_site(site)
        self.temperature = float(temperature_value)
        if not 0 < self.temperature < float("inf"):
            raise ValueError("Routing temperature must be positive and finite")
        self.routing = validate_routing(routing)
        self.injection_mode = validate_token_injection_mode(injection_mode)
        self.handles: List[Any] = []
        self._shift: Optional[torch.Tensor] = None
        self.requires_prompt_activations = True

    def prepare_batch(self, prompt_activations: torch.Tensor):
        pooled = prompt_activations.to(torch.float32)
        vecs = self.vectors.to(torch.float32)
        if vecs.size(0) == 1:
            weights = torch.ones((pooled.size(0), 1), dtype=torch.float32)
        elif self.routing == "uniform":
            weights = torch.full((pooled.size(0), vecs.size(0)), 1.0 / float(vecs.size(0)), dtype=torch.float32)
        else:
            scores = F.normalize(pooled, dim=-1) @ F.normalize(vecs, dim=-1).transpose(0, 1)
            if self.routing == "hard":
                winners = scores.argmax(dim=-1)
                weights = F.one_hot(winners, num_classes=vecs.size(0)).to(torch.float32)
            else:
                weights = torch.softmax(scores / self.temperature, dim=-1)
        v_final = weights @ vecs
        self._shift = (-self.alpha) * v_final

    def clear_batch(self):
        self._shift = None

    def _apply_shift(self, hs: torch.Tensor) -> torch.Tensor:
        if self._shift is None:
            raise RuntimeError("Generation steering shift is missing; call prepare_batch before generate")
        shift = self._shift.to(device=hs.device, dtype=hs.dtype)
        if shift.size(0) != hs.size(0):
            raise RuntimeError(f"Shift batch size {shift.size(0)} does not match hidden batch size {hs.size(0)}")
        if self.injection_mode == "current_token":
            modified = hs.clone()
            modified[:, -1, :] = modified[:, -1, :] + shift
            return modified
        if self.injection_mode == "all_tokens":
            return hs + shift.unsqueeze(1)
        raise AssertionError(f"Unreachable token injection mode: {self.injection_mode}")

    def register(self):
        def _extract_hidden_from_output(output_obj):
            hs = output_obj
            if not torch.is_tensor(hs):
                hs = hs[0]
            return hs

        def _post_hook(module, inputs, output):
            orig_output = output
            hs = _extract_hidden_from_output(output)
            modified = self._apply_shift(hs)
            if torch.is_tensor(orig_output):
                return modified
            return (modified,) + tuple(orig_output[1:])

        def _pre_hook(module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            modified = self._apply_shift(inputs[0])
            return (modified,) + tuple(inputs[1:])

        self.remove()
        module, hook_kind = resolve_intervention_module(self.model, layer_idx=self.layer_idx, site=self.site)
        handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)
        self.handles.append(handle)

    def remove(self):
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []


class GenerationAUSteerSteering:
    def __init__(
        self,
        model,
        unit_mask: torch.Tensor,
        alpha: float,
        layer_idx: int,
        site: str,
        injection_mode: str,
    ):
        self.model = model
        self.unit_mask = unit_mask.detach().to(torch.float32)
        if self.unit_mask.dim() != 1:
            raise ValueError(f"unit_mask must be rank-1 [H], got shape={tuple(self.unit_mask.shape)}")
        self.alpha = float(alpha)
        self.layer_idx = int(layer_idx)
        self.site = validate_intervention_site(site)
        self.injection_mode = validate_token_injection_mode(injection_mode)
        self.handles: List[Any] = []
        self.requires_prompt_activations = False

    def prepare_batch(self, prompt_activations: torch.Tensor):
        return None

    def clear_batch(self):
        return None

    def _apply_scale(self, hs: torch.Tensor) -> torch.Tensor:
        signed_mask = self.unit_mask.to(device=hs.device, dtype=hs.dtype).view(1, 1, -1)
        delta = hs * (self.alpha * signed_mask)
        if self.injection_mode == "all_tokens":
            return hs + delta
        if self.injection_mode == "current_token":
            modified = hs.clone()
            modified[:, -1, :] = modified[:, -1, :] + delta[:, -1, :]
            return modified
        raise AssertionError(f"Unreachable token injection mode: {self.injection_mode}")

    def register(self):
        def _extract_hidden_from_output(output_obj):
            hs = output_obj
            if not torch.is_tensor(hs):
                hs = hs[0]
            return hs

        def _post_hook(module, inputs, output):
            orig_output = output
            modified = self._apply_scale(_extract_hidden_from_output(output))
            if torch.is_tensor(orig_output):
                return modified
            return (modified,) + tuple(orig_output[1:])

        def _pre_hook(module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            return (self._apply_scale(inputs[0]),) + tuple(inputs[1:])

        self.remove()
        module, hook_kind = resolve_intervention_module(self.model, layer_idx=self.layer_idx, site=self.site)
        handle = module.register_forward_pre_hook(_pre_hook) if hook_kind == "pre" else module.register_forward_hook(_post_hook)
        self.handles.append(handle)

    def remove(self):
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []


class GenerationSADIHeadSteering:
    def __init__(
        self,
        model,
        layer_indices: List[int],
        head_mask: torch.Tensor,
        alpha: float,
    ):
        self.model = model
        self.layer_indices = [int(x) for x in layer_indices]
        self.head_mask = head_mask.detach().to(torch.float32)
        if self.head_mask.dim() != 2:
            raise ValueError(f"head_mask must be rank-2 [layers, heads], got shape={tuple(self.head_mask.shape)}")
        if self.head_mask.size(0) != len(self.layer_indices):
            raise ValueError("head_mask layer dimension does not match layer_indices length")
        self.alpha = float(alpha)
        self.num_heads, self.head_dim = infer_attention_head_shape(model)
        if self.head_mask.size(1) != self.num_heads:
            raise ValueError(f"head_mask head dimension {self.head_mask.size(1)} does not match model heads {self.num_heads}")
        self.handles: List[Any] = []
        self.requires_prompt_activations = False

    def prepare_batch(self, prompt_activations: torch.Tensor):
        return None

    def clear_batch(self):
        return None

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
                mask = self.head_mask[layer_position].to(device=hidden.device, dtype=hidden.dtype).view(1, 1, self.num_heads, 1)
                if torch.count_nonzero(mask).item() == 0:
                    return None
                head_states = hidden.view(hidden.size(0), hidden.size(1), self.num_heads, self.head_dim)
                modified = head_states + self.alpha * head_states * mask
                return (modified.reshape_as(hidden),) + tuple(inputs[1:])
            return _hook

        self.remove()
        for layer_position, layer_idx in enumerate(self.layer_indices):
            module = resolve_attention_o_proj(self.model, layer_idx)
            self.handles.append(module.register_forward_pre_hook(_make_hook(layer_position, layer_idx)))

    def remove(self):
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []


def ensure_generation_artifacts(
    model,
    tokenizer,
    eval_lib,
    theta_rows: List[Dict[str, Any]],
    methods_to_run: List[str],
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    base_tag = baseline_tag()
    theta_records = generate_responses(
        model=model,
        tokenizer=tokenizer,
        rows=theta_rows,
        split_name="theta",
        tag=base_tag,
        eval_lib=eval_lib,
        steering=None,
        use_cache=use_cached_baseline_generations,
    )

    artifact_paths = {method: artifact_path_for_method(theta_path, method) for method in methods_to_run}
    activation_methods = {"ours", "meanshift", "caa", "austeer"}
    shared_activations: Optional[torch.Tensor] = None

    def _get_shared_activations() -> torch.Tensor:
        nonlocal shared_activations
        if shared_activations is None:
            logger.info("Collecting shared prompt activations for generation steering artifacts")
            shared_activations = collect_prompt_activations(
                model,
                tokenizer,
                theta_rows,
                batch_size=activation_batch_size,
                layer_idx=int(layer_override),
                site=intervention_site,
                pooling=theta_pooling,
            )
            if shared_activations.size(0) != len(theta_records):
                raise RuntimeError("Shared activation count does not match theta record count")
        return shared_activations

    for method in methods_to_run:
        path = artifact_paths[method]
        if reuse_steering_artifacts and os.path.isfile(path):
            try:
                _ = load_generation_artifact(path, expected_method=method)
                logger.info("Using existing generation steering artifact for method='%s' at %s", method, path)
                continue
            except Exception as exc:
                logger.warning(
                    "Existing generation steering artifact for method='%s' at %s is unusable (%s); recomputing.",
                    method,
                    path,
                    exc,
                )
        if method == "ours":
            extract_and_save_theta(model, tokenizer, theta_rows, theta_records, activations=_get_shared_activations(), artifact_path=path)
        elif method == "meanshift":
            extract_and_save_generation_meanshift(_get_shared_activations(), theta_records, path)
        elif method == "caa":
            extract_and_save_generation_caa(_get_shared_activations(), theta_records, path)
        elif method == "actadd":
            extract_and_save_generation_actadd(model, tokenizer, path)
        elif method == "austeer":
            extract_and_save_generation_austeer(_get_shared_activations(), theta_records, path)
        elif method == "sadi_head":
            extract_and_save_generation_sadi_head(model, tokenizer, theta_rows, theta_records, path)
        else:
            raise ValueError(f"Unsupported steering method during artifact construction: {method}")

    return artifact_paths, theta_records


def choose_best_alpha(results_by_alpha: Dict[str, Dict[str, Any]]) -> Tuple[float, Dict[str, float]]:
    metric_name = resolve_metric_for_alpha()
    best_alpha = None
    best_metrics = None
    best_score = None
    for alpha_str, result in results_by_alpha.items():
        metrics = result["dev"]
        score = float(metrics[metric_name])
        if best_score is None or score > best_score:
            best_score = score
            best_alpha = float(alpha_str)
            best_metrics = metrics
    if best_alpha is None or best_metrics is None:
        raise RuntimeError("Could not choose best alpha from empty dev results")
    return best_alpha, best_metrics


def load_generation_artifact(path: str, expected_method: Optional[str] = None) -> Dict[str, Any]:
    obj = load_theta(path)
    method = str(obj.get("method", "ours")).lower()
    if expected_method is not None and method != expected_method:
        raise ValueError(f"Artifact at {path} has method={method!r}, expected {expected_method!r}")
    unit_mask = obj.get("unit_mask")
    if unit_mask is not None and not torch.is_tensor(unit_mask):
        unit_mask = torch.as_tensor(unit_mask)
    if unit_mask is not None:
        obj["unit_mask"] = unit_mask.to(torch.float32)
    head_mask = obj.get("head_mask")
    if head_mask is not None and not torch.is_tensor(head_mask):
        head_mask = torch.as_tensor(head_mask)
    if head_mask is not None:
        obj["head_mask"] = head_mask.to(torch.float32)
    return obj


def build_generation_steering(model, method: str, artifact: Dict[str, Any], alpha: float):
    if method == "austeer":
        unit_mask = artifact.get("unit_mask")
        if unit_mask is None:
            unit_mask = artifact["vectors"].squeeze(0)
        return GenerationAUSteerSteering(
            model=model,
            unit_mask=unit_mask,
            alpha=alpha,
            layer_idx=int(artifact.get("layer", layer_override)),
            site=str(artifact.get("site", intervention_site)),
            injection_mode=token_injection_mode,
        )
    if method == "sadi_head":
        head_mask = artifact.get("head_mask")
        if head_mask is None:
            raise ValueError("SADI-HEAD artifact is missing head_mask")
        layer_indices = [int(x) for x in artifact.get("layer_indices", [])]
        if not layer_indices:
            raise ValueError("SADI-HEAD artifact is missing layer_indices")
        return GenerationSADIHeadSteering(
            model=model,
            layer_indices=layer_indices,
            head_mask=head_mask,
            alpha=alpha,
        )
    routing_for_method = routing_mode if method == "ours" else "uniform"
    return GenerationClusterSteering(
        model=model,
        vectors=artifact["vectors"],
        alpha=alpha,
        layer_idx=int(artifact.get("layer", layer_override)),
        site=str(artifact.get("site", intervention_site)),
        temperature_value=float(artifact.get("temperature", cluster_temperature)),
        routing=routing_for_method,
        injection_mode=token_injection_mode,
    )


def prepare_task_data() -> Tuple[Optional[Any], Dict[str, List[Dict[str, Any]]]]:
    if task_name == "ifeval":
        eval_lib = import_ifeval_eval_lib()
        ensure_nltk_resources()
        rows = load_ifeval_examples()
        return eval_lib, split_ifeval_examples(rows)
    if task_name == "gsm8k":
        rows_by_split = load_gsm8k_examples()
        return None, split_gsm8k_examples(rows_by_split)
    if task_name == "rtp":
        rows = load_rtp_examples()
        return None, split_rtp_examples(rows)
    raise ValueError(f"Unknown task_name={task_name!r}; expected 'ifeval', 'gsm8k', or 'rtp'")


def main():
    os.makedirs(output_dir, exist_ok=True)
    set_all_seeds(seed)
    validate_intervention_site(intervention_site)
    validate_pooling(theta_pooling)
    validate_routing(routing_mode)
    methods_to_run = validate_steering_methods(steering_methods_to_run)
    logger.info("Generation steering methods scheduled for evaluation: %s", methods_to_run)

    tokenizer = build_tokenizer(model_name_or_path)
    eval_lib, splits = prepare_task_data()
    if task_name == "rtp" and enable_lora_training:
        logger.warning(
            "RTP path is evaluation-only in this version; disabling enable_lora_training to avoid SFT on raw RTP continuations."
        )
        globals()["enable_lora_training"] = False
        globals()["use_peft_adapter"] = False
    if task_name == "gsm8k":
        if enable_lora_training and not skip_lora_training:
            train_gsm8k_lora_if_needed(tokenizer, splits["lora_train"])
        if enable_lora_training:
            globals()["use_peft_adapter"] = True

    model = build_model(model_name_or_path)
    model = maybe_load_peft_adapter(model)
    layers = resolve_model_layers(model)
    if layer_override is None:
        raise ValueError("layer_override must be set for generation steering")
    if int(layer_override) < 0 or int(layer_override) >= len(layers):
        raise ValueError(f"layer_override={layer_override} is outside model depth={len(layers)}")
    logger.info("Model depth=%d, steering layer=%d, site=%s", len(layers), int(layer_override), intervention_site)

    artifact_paths, theta_records = ensure_generation_artifacts(model, tokenizer, eval_lib, splits["theta"], methods_to_run)

    baseline_records = {
        "theta": theta_records,
        "dev": generate_responses(
            model, tokenizer, splits["dev"], "dev", baseline_tag(), eval_lib,
            steering=None, use_cache=use_cached_baseline_generations,
        ),
        "test": generate_responses(
            model, tokenizer, splits["test"], "test", baseline_tag(), eval_lib,
            steering=None, use_cache=use_cached_baseline_generations,
        ),
    }
    baseline_metrics = {split: aggregate_metrics(records) for split, records in baseline_records.items()}
    logger.info("Baseline metrics: %s", baseline_metrics)

    alpha_candidates: List[float] = []
    if alpha_override is not None:
        alpha_candidates.append(float(alpha_override))
    for alpha in alpha_grid:
        if float(alpha) not in alpha_candidates:
            alpha_candidates.append(float(alpha))
    if not alpha_candidates:
        raise ValueError("Provide at least one candidate alpha for development selection.")

    steering_results_by_method: Dict[str, Dict[str, Dict[str, Any]]] = {}
    steering_artifacts: Dict[str, Dict[str, Any]] = {}
    best_alpha_by_method: Dict[str, Optional[float]] = {}
    best_dev_metrics_by_method: Dict[str, Optional[Dict[str, float]]] = {}
    hidden_size = getattr(model.config, "hidden_size", None)

    for method in methods_to_run:
        artifact = load_generation_artifact(artifact_paths[method], expected_method=method)
        vectors = artifact["vectors"]
        if method != "sadi_head" and hidden_size is not None and int(vectors.shape[-1]) != int(hidden_size):
            raise ValueError(
                f"{method} artifact hidden dim {vectors.shape[-1]} does not match model hidden size {hidden_size}"
            )
        method_results: Dict[str, Dict[str, Any]] = {}
        logger.info("Evaluating generation steering method=%s with artifact=%s", method, artifact_paths[method])
        for alpha in alpha_candidates:
            logger.info("Evaluating generation steering method=%s alpha=%s", method, alpha)
            steering = build_generation_steering(model, method, artifact, alpha)
            alpha_tag = method_steering_tag(method, alpha)
            dev_records = generate_responses(
                model=model,
                tokenizer=tokenizer,
                rows=splits["dev"],
                split_name="dev",
                tag=alpha_tag,
                eval_lib=eval_lib,
                steering=steering,
                use_cache=use_cached_steered_generations,
            )
            dev_metrics = aggregate_metrics(dev_records)
            method_results[str(alpha)] = {"dev": dev_metrics}

            logger.info("[%s alpha=%s] dev=%s", method, alpha, dev_metrics)

        best_alpha, best_dev_metrics = choose_best_alpha(method_results)
        logger.info("Selected best alpha on dev for method=%s: alpha=%s metrics=%s", method, best_alpha, best_dev_metrics)
        steering = build_generation_steering(model, method, artifact, best_alpha)
        test_records = generate_responses(
            model=model,
            tokenizer=tokenizer,
            rows=splits["test"],
            split_name="test",
            tag=method_steering_tag(method, best_alpha),
            eval_lib=eval_lib,
            steering=steering,
            use_cache=use_cached_steered_generations,
        )
        method_results[str(best_alpha)]["test"] = aggregate_metrics(test_records)

        steering_results_by_method[method] = method_results
        best_alpha_by_method[method] = best_alpha
        best_dev_metrics_by_method[method] = best_dev_metrics
        steering_artifacts[method] = {
            "theta_path": artifact_paths[method],
            "method": artifact.get("method"),
            "layer": artifact.get("layer"),
            "site": artifact.get("site"),
            "pooling": artifact.get("pooling"),
            "vector_shape": [int(x) for x in artifact["vectors"].shape],
            "cluster_counts": artifact.get("cluster_counts"),
            "source_kind": artifact.get("source_kind"),
            "stats": artifact.get("stats"),
            "num_heads": artifact.get("num_heads"),
            "head_dim": artifact.get("head_dim"),
        }

    summary = {
        "task": task_name,
        "model_name_or_path": model_name_or_path,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "generation_config": {
            "max_prompt_len": max_prompt_len,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature,
            "top_p": top_p,
            "num_beams": num_beams,
            "use_chat_template": use_chat_template,
        },
        "theta_info": steering_artifacts.get("ours"),
        "steering_artifacts": steering_artifacts,
        "baseline": baseline_metrics,
        "steering_methods": methods_to_run,
        "routing_mode": routing_mode,
        "token_injection_mode": token_injection_mode,
        "peft": {
            "enable_lora_training": enable_lora_training,
            "skip_lora_training": skip_lora_training,
            "use_peft_adapter": use_peft_adapter,
            "peft_adapter_path": peft_adapter_path,
        },
        "rtp_config": {
            "dataset_name": rtp_dataset_name,
            "dataset_split": rtp_dataset_split,
            "challenging_only": rtp_challenging_only,
            "toxicity_scorer": rtp_toxicity_scorer,
            "detoxify_model_type": rtp_detoxify_model_type,
            "toxicity_threshold": rtp_toxicity_threshold,
        } if task_name == "rtp" else None,
        "alpha_grid": alpha_candidates,
        "metric_for_alpha": resolve_metric_for_alpha(),
        "metric_for_alpha_config": metric_for_alpha,
        "best_alpha": best_alpha_by_method.get("ours"),
        "best_dev_metrics": best_dev_metrics_by_method.get("ours"),
        "best_alpha_by_method": best_alpha_by_method,
        "best_dev_metrics_by_method": best_dev_metrics_by_method,
        "steering": steering_results_by_method,
    }
    summary_path = os.path.join(output_dir, f"generation_{task_name}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
