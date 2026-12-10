"""Experimental class-conditional ECS variant for multiclass classification.

This variant builds separate prototype banks indexed by the base model's
predicted class. The shared reference and cluster bank in Section 3 of the
paper are implemented by ecs_lora_clust.py. This variant uses validation for
construction and macro-F1 selection, then evaluates the selected alpha on test.

The experiment settings are unassigned declarations. Fill in the settings
used by your task in the source before running the script.
"""
import os
import glob
import json
import random
import logging
from typing import Optional, Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader

from datasets import load_dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from sklearn.cluster import KMeans

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed,
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
    prepare_model_for_kbit_training,
)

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


# ============================================================================
# Experiment settings. Fill in the declarations before running.
# ============================================================================

# Base model & paths
model_name_or_path: str
dataset_dir: Optional[str]
output_dir: str
theta_store_path: str

# Task information
num_labels: int
text_column: str
label_column: str

# Random seed
seed: int

# Data & dataloader
max_len: int
train_batch_size: int
eval_batch_size: int
num_workers: int
validation_ratio_if_missing: float

# LoRA / training
skip_training: bool
resume_checkpoint: Optional[str]
num_train_epochs: int
learning_rate: float
gradient_accum_steps: int
weight_decay: float
warmup_ratio: float
logging_steps: int
load_in_4bit: bool
gradient_checkpoint: bool
target_modules_lora: List[str]
lora_r: int
lora_alpha: int
lora_dropout: float

# Theta-store configuration (Scheme 1)
theta_split: str  # Split used to build theta store
theta_batch_size: int
theta_layer_idx: int
activation_pooling_mode: str  # unified pooling for extraction/intervention
theta_cluster_k: int
theta_cluster_n_init: int
theta_cluster_random_state: int
theta_temperature: float
theta_min_errors_per_class: int
theta_max_error_vectors_per_class: Optional[int]
theta_apply_mode: str  # {"last_token","all_tokens","cls_token","mean_masked"}
theta_max_batches: Optional[int]

# Evaluation settings
eval_split: str
test_after: bool
alpha_grid: List[float]

lora_bias: str
pad_to_multiple_of: Optional[int]
save_total_limit: Optional[int]
optimizer: str
group_by_length: bool
bnb_4bit_quant_type: str
bnb_4bit_use_double_quant: bool

# ============================================================================


# ============================================================================
#                           1. Utility helpers
# ============================================================================

def set_all_seeds(sd: int):
    set_seed(sd)
    random.seed(sd)
    np.random.seed(sd)
    torch.manual_seed(sd)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sd)


def get_bnb_config(load_4bit: bool):
    if not HAVE_BNB:
        return None
    if not load_4bit:
        return None
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=(
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
            else torch.float16
        ),
    )
    return bnb_cfg


def build_tokenizer(model_path: str) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def glob_arrow_files(root_dir: str, keywords: List[str]) -> List[str]:
    out = []
    for kw in keywords:
        out.extend(glob.glob(os.path.join(root_dir, f"*{kw}*.arrow")))
    # Deduplicate and sort
    out = sorted(list(set(out)))
    return out


def load_local_arrow_dataset(
    dataset_dir: str,
    validation_ratio: float,
    seed_for_split: int,
    text_col: str,
    label_col: str,
) -> DatasetDict:
    """
    Load a DatasetDict from local Arrow files.
    Searches for train / validation|dev / test splits.
    If no validation/dev split is present, split validation_ratio from train.
    Require text_col and label_col columns to exist in each split.
    """

    data_files: Dict[str, List[str]] = {}

    # train
    train_matches = glob_arrow_files(dataset_dir, ["train"])
    if train_matches:
        data_files["train"] = train_matches

    # validation / dev
    valid_matches = glob_arrow_files(dataset_dir, ["validation","valid","dev"])
    if valid_matches:
        data_files["validation"] = valid_matches

    # test
    test_matches = glob_arrow_files(dataset_dir, ["test"])
    if test_matches:
        data_files["test"] = test_matches

    if "train" not in data_files:
        raise FileNotFoundError(
            f"Directory {dataset_dir} does not contain any '*train*.arrow' files."
        )

    ds = load_dataset("arrow", data_files=data_files)

    # If validation is missing, split it from train
    if "validation" not in ds:
        logger.info("Validation split not found; sampling a portion of train as validation.")
        split_obj = ds["train"].train_test_split(
            test_size=validation_ratio, seed=seed_for_split
        )
        train_new = split_obj["train"]
        valid_new = split_obj["test"]
        if "test" in ds:
            ds = DatasetDict({"train": train_new, "validation": valid_new, "test": ds["test"]})
        else:
            ds = DatasetDict({"train": train_new, "validation": valid_new})

    # Validate required columns
    for split_name in ds:
        cols = ds[split_name].column_names
        if text_col not in cols or label_col not in cols:
            raise ValueError(
                f"split={split_name} is missing required columns {text_col} / {label_col}; found {cols}"
            )

    return ds


def tokenize_dataset(
    ds: DatasetDict,
    tokenizer,
    text_col: str,
    label_col: str,
    max_len: int,
) -> DatasetDict:
    """
    Return dataset with columns:
      input_ids, attention_mask, labels
    Remove original columns so Trainer can consume it directly.
    """
    def _tok(batch):
        out = tokenizer(
            batch[text_col],
            truncation=True,
            max_length=max_len,
        )
        out["labels"] = batch[label_col]  # Trainer expects a 'labels' column
        return out

    cols_to_remove = ds["train"].column_names
    return ds.map(_tok, batched=True, remove_columns=cols_to_remove)


def make_dataloader(split_dataset, batch_size: int, tokenizer, num_workers: int):
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of)
    dl = DataLoader(
        split_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    return dl, collator


def compute_metrics_fn(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1": f1}


def resolve_llama_layers_for_hook(model) -> nn.ModuleList:
    """
    Locate the sequence of LLaMA decoder blocks (ModuleList) so that we can hook into them.
    定位模型中的 LLaMA 解码层 ModuleList，方便后续注册前向 Hook。
    该过程兼容被 LoRA/PEFT 等方式封装后的层级结构，避免因属性嵌套差异导致失败。
    """
    # 预设常见的属性路径，优先尝试在不同封装模型上定位到 decoder layers
    candidates = [
        ("base_model","model","layers"),
        ("model","layers"),
        ("base_model","model","model","layers"),  # 某些 wrapper 可能多套一层 .model
    ]
    for path in candidates:
        cur = model
        ok  = True
        for p in path:
            if hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            # 找到的列表通常由若干 LlamaDecoderLayer 组成，直接返回供 Hook 使用
            return cur

    # 如果预设路径均未命中，则遍历所有模块，寻找名字以 layers 结尾且形态符合 decoder block 的模块
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, (nn.ModuleList, list, tuple)) and len(mod)>0:
            first = mod[0]
            if "DecoderLayer" in first.__class__.__name__ or "LlamaDecoderLayer" in first.__class__.__name__:
                return mod

    raise RuntimeError("Unable to resolve decoder layers; cannot register hook.")


# ============================================================================
# ============================================================================
#                           2. Train / Load LoRA model
# ============================================================================
def build_model_and_trainer(
    ds_tok: DatasetDict,
    tokenizer,
    output_dir: str,
    skip_training: bool,
    resume_checkpoint: Optional[str],
    num_labels: int,
    train_batch_size: int,
    eval_batch_size: int,
    gradient_accum_steps: int,
    num_train_epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    logging_steps: int,
    load_in_4bit: bool,
    gradient_checkpoint: bool,
):
    """
    Return the model, trainer, and collator.
    The trainer can handle training and baseline evaluation.
    构建 LoRA 训练所需的模型、Trainer 以及批处理整理器，并兼顾训练/推理两种流程。
    """
    # === 量化与精度配置：优先尝试 4bit 量化，结合设备算力决定使用 bf16 或 fp16 ===
    bnb_cfg = get_bnb_config(load_in_4bit)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    # === 构建基础模型配置并加载权重 ===
    config = AutoConfig.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
    )
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        config=config,
        quantization_config=bnb_cfg,
        torch_dtype=(None if bnb_cfg else dtype),
        low_cpu_mem_usage=True,
    )

    # 让基础模型与 tokenizer 的 PAD 信息对齐，并明确当前任务类型
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.config.problem_type = "single_label_classification"

    # === 解析 LoRA 适配器路径 ===
    if resume_checkpoint is not None:
        adapter_path = (
            resume_checkpoint if os.path.isabs(resume_checkpoint)
            else os.path.join(output_dir, resume_checkpoint)
        )
    else:
        adapter_path = output_dir

    # === 根据是否训练选择加载已有 LoRA 还是注入新的 LoRA 层 ===
    if skip_training:
        if not os.path.isdir(adapter_path):
            raise FileNotFoundError(
                f"skip_training=True but LoRA adapter directory not found: {adapter_path}"
            )
        logger.info(f"[LoRA] Skipping training; loading adapter from {adapter_path}.")
        model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            is_trainable=False,
        )
        model = model.eval()
    else:
        # 将基础模型处理为可进行 k-bit 训练的形态，并注入 LoRA Adapter
        if load_in_4bit:
            base_model = prepare_model_for_kbit_training(
                base_model, use_gradient_checkpointing=gradient_checkpoint
            )

        lora_cfg = LoraConfig(
            r               = lora_r,
            lora_alpha      = lora_alpha,
            lora_dropout    = lora_dropout,
            target_modules  = target_modules_lora,
            task_type       = TaskType.SEQ_CLS,
            bias            = lora_bias,
        )
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()  # 打印参数数量，便于确认仅 LoRA 权重需要训练

    # Collator 负责在 DataLoader 中进行 padding，对齐至 8 以配合 TensorRT kernels
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of)

    # === HuggingFace Trainer 的训练参数 ===
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accum_steps,
        logging_steps=logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        bf16=(dtype==torch.bfloat16),
        fp16=(dtype==torch.float16),
        group_by_length=group_by_length,
        optim=optimizer,
        gradient_checkpointing=(not skip_training and gradient_checkpoint),
        dataloader_num_workers=num_workers,
        report_to="none",
    )

    def _metrics(eval_pred):
        # 统一通过 compute_metrics_fn 计算 accuracy / macro F1
        return compute_metrics_fn(eval_pred)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=_metrics,
    )

    return model, trainer, collator


def maybe_train_and_save(trainer, tokenizer, output_dir: str, actually_train: bool):
    """
    Conditionally train the model and save artifacts.
    根据 actually_train 标志决定是否执行训练并保存 LoRA 权重。
    """
    if actually_train:
        # 触发 LoRA 训练流程，并在完成后保存适配器和 tokenizer
        logger.info("Starting LoRA training...")
        trainer.train()
        logger.info("Training complete; saving the LoRA adapter and tokenizer...")
        trainer.save_model()
        tokenizer.save_pretrained(output_dir)
    else:
        # 当 skip_training=True 时，仅复用已有适配器，提示并跳过训练阶段
        logger.info("skip_training=True, skipping training stage. | 跳过训练阶段，直接使用现有模型")


# ============================================================================
#            3. Theta-store extraction helpers
# ============================================================================

def pool_hidden_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """
    Pool hidden states according to the specified strategy.
    对隐藏层状态进行池化，抽取句级向量，供路由或干预逻辑使用。
    """
    if pooling == "mean_non_pad":
        # 对非 padding 的 token 进行平均池化，attention_mask=1 的位置才参与累积
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (hidden_states * mask).sum(dim=1) / denom
    if pooling == "last":
        # 通过 attention_mask 计算最后一个有效 token 的索引，抽取对应隐藏状态
        lengths = attention_mask.sum(dim=1).long().clamp(min=1)
        idx = lengths - 1
        return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), idx, :]
    if pooling == "cls_token":
        # 大部分 LLaMA 模型以第一个 token 作为全局表示 (BOS/CLS)
        return hidden_states[:, 0, :]
    raise ValueError(f"Unsupported pooling mode: {pooling}")


def _maybe_subsample_tensor(tensor: torch.Tensor, max_samples: Optional[int]) -> torch.Tensor:
    """
    对错误样本向量进行随机下采样，避免聚类阶段显存/时间过高。
    """
    if max_samples is None or tensor.size(0) <= max_samples:
        return tensor
    perm = torch.randperm(tensor.size(0))[:max_samples]  # 随机打乱并截取前 max_samples 个索引
    return tensor[perm]


@torch.no_grad()
def collect_class_conditional_vectors(
    model,
    dataloader: DataLoader,
    layer_idx: int,
    num_labels: int,
    pooling: str,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Collect hidden vectors bucketed by the model's *predicted* class.
    Follows the strategy requirements:
      1. Run the PEFT model once with no intervention.
      2. For each sample, extract pooled hidden states from layer ``layer_idx``.
      3. Group the vectors by predicted class ``y_hat`` and split into correct / wrong buckets.
      4. Aggregate per-class means for correctly predicted samples and store raw wrong vectors
         for later clustering.
    """
    device = next(model.parameters()).device
    prev_output_hidden_states = getattr(model.config, "output_hidden_states", False)
    prev_return_dict = getattr(model.config, "return_dict", True)
    model.config.output_hidden_states = True
    model.config.return_dict = True

    correct_sums: List[Optional[torch.Tensor]] = [None for _ in range(num_labels)]
    correct_counts = [0 for _ in range(num_labels)]
    wrong_vectors: List[List[torch.Tensor]] = [[] for _ in range(num_labels)]
    wrong_counts = [0 for _ in range(num_labels)]
    total_samples = 0
    total_wrong_preds = 0
    hidden_dim = None

    progress = None
    if tqdm is not None:
        total_batches = len(dataloader) if hasattr(dataloader, "__len__") else None
        if max_batches is not None and total_batches is not None:
            total_batches = min(total_batches, max_batches)
        progress = tqdm(
            total=total_batches,
            desc=f"Collect theta store (layer {layer_idx})",
            leave=False,
            dynamic_ncols=True,
        )

    try:
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            if progress is not None:
                progress.update(1)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            hidden_states = outputs.hidden_states[layer_idx + 1]
            pooled = pool_hidden_states(hidden_states, attention_mask, pooling)
            logits = outputs.logits.detach()
            preds = logits.argmax(dim=-1)

            pooled_cpu = pooled.detach().to(torch.float32).cpu()
            labels_cpu = labels.detach().cpu()
            preds_cpu = preds.detach().cpu()

            total_samples += labels_cpu.numel()
            total_wrong_preds += int((preds_cpu != labels_cpu).sum().item())
            if hidden_dim is None:
                hidden_dim = pooled_cpu.size(-1)

            for c in range(num_labels):
                mask_pred = preds_cpu == c
                if not mask_pred.any():
                    continue
                mask_correct = mask_pred & (labels_cpu == c)
                mask_wrong = mask_pred & (labels_cpu != c)
                if mask_correct.any():
                    vecs = pooled_cpu[mask_correct]
                    sum_vec = vecs.sum(dim=0)
                    correct_sums[c] = sum_vec if correct_sums[c] is None else correct_sums[c] + sum_vec
                    correct_counts[c] += vecs.size(0)
                if mask_wrong.any():
                    vecs = pooled_cpu[mask_wrong]
                    wrong_vectors[c].append(vecs)
                    wrong_counts[c] += vecs.size(0)
    finally:
        if progress is not None:
            progress.close()
        model.config.output_hidden_states = prev_output_hidden_states
        model.config.return_dict = prev_return_dict

    if hidden_dim is None:
        raise RuntimeError("No hidden states were collected for theta store construction")

    mu_list: List[torch.Tensor] = []
    wrong_tensors: List[torch.Tensor] = []
    per_class_stats: List[Dict[str, Any]] = []
    for c in range(num_labels):
        if correct_counts[c] == 0:
            logger.warning(f"Class {c} has no correctly predicted samples; using zeros for its mean.")
            mu_c = torch.zeros(hidden_dim, dtype=torch.float32)
        else:
            mu_c = correct_sums[c] / max(float(correct_counts[c]), 1.0)
        mu_list.append(mu_c.to(torch.float32))

        if wrong_counts[c] > 0:
            wrong_matrix = torch.cat(wrong_vectors[c], dim=0)
        else:
            wrong_matrix = torch.zeros(0, hidden_dim, dtype=torch.float32)
        wrong_tensors.append(wrong_matrix)

        per_class_stats.append(
            {
                "class": c,
                "correct_pred_count": correct_counts[c],
                "wrong_pred_count": wrong_counts[c],
            }
        )

    stats = {
        "total_samples": total_samples,
        "total_wrong_preds": total_wrong_preds,
        "per_class": per_class_stats,
    }
    return {
        "mu_list": mu_list,
        "wrong_tensors": wrong_tensors,
        "stats": stats,
    }


def _theta_stats_sufficient(stats: Dict[str, Any], min_errors_per_class: int) -> bool:
    """Check whether collected stats have enough wrong-prediction coverage per class."""
    total_wrong = stats.get("total_wrong_preds", 0)
    if total_wrong <= 0:
        return False
    min_needed = max(min_errors_per_class, 0)
    if min_needed == 0:
        return True
    for entry in stats.get("per_class", []):
        if entry.get("wrong_pred_count", 0) < min_needed:
            return False
    return True


def build_theta_store(
    class_vectors: Dict[str, Any],
    num_labels: int,
    layer_idx: int,
    pooling: str,
    cluster_k: int,
    cluster_n_init: int,
    cluster_random_state: int,
    temperature: float,
    min_errors_per_class: int,
    max_error_vectors_per_class: Optional[int],
) -> Dict[str, Any]:
    """Convert predicted-class buckets into a theta store used for steering."""
    mu_tensor = torch.stack(class_vectors["mu_list"], dim=0).to(torch.float32)
    wrong_tensors = class_vectors["wrong_tensors"]
    hidden_dim = mu_tensor.size(-1)

    per_class_stats = class_vectors["stats"].get("per_class", [])
    stats = dict(class_vectors["stats"])

    thetas = torch.zeros(num_labels, cluster_k, hidden_dim, dtype=torch.float32)
    mask = torch.zeros(num_labels, cluster_k, dtype=torch.bool)
    cluster_details: List[Dict[str, Any]] = []

    for idx in range(num_labels):
        wrong_matrix = wrong_tensors[idx]
        wrong_matrix = _maybe_subsample_tensor(wrong_matrix, max_error_vectors_per_class)
        wrong_count = wrong_matrix.size(0)
        stats_entry = per_class_stats[idx] if idx < len(per_class_stats) else {}
        class_meta = {
            "class": idx,
            "wrong_count": int(stats_entry.get("wrong_pred_count", wrong_count)),
            "correct_pred_count": int(stats_entry.get("correct_pred_count", 0)),
            "clusters": 0,
        }
        usable = min(cluster_k, wrong_count) if wrong_count > 0 else 0
        if usable > 0:
            kmeans = KMeans(
                n_clusters=usable,
                n_init=cluster_n_init,
                random_state=cluster_random_state,
            )
            assignments = kmeans.fit_predict(wrong_matrix.numpy())
            centers = torch.from_numpy(kmeans.cluster_centers_).to(torch.float32)
            theta_vecs = centers - mu_tensor[idx].unsqueeze(0)
            thetas[idx, :usable, :] = theta_vecs
            mask[idx, :usable] = True
            class_meta.update(
                {
                    "clusters": usable,
                    "cluster_counts": np.bincount(assignments, minlength=usable).tolist(),
                    "inertia": float(kmeans.inertia_),
                }
            )
        else:
            class_meta["note"] = class_meta.get("note", "insufficient_wrong_samples")
        cluster_details.append(class_meta)

    stats["cluster_details"] = cluster_details

    return {
        "mus": mu_tensor,
        "thetas": thetas,
        "mask": mask,
        "layer": layer_idx,
        "pooling": pooling,
        "temperature": temperature,
        "cluster_k": cluster_k,
        "stats": stats,
    }


class ClassConditionalMultiHeadSteering:
    """
    Multi-head steering module implementing the predicted-class bucket strategy.
    Each batch first records the model's baseline predicted class. During the
    steered pass we only look up prototypes for that predicted class bucket,
    compute cosine-similarity routing weights, and subtract the resulting
    residual vector from the pooled hidden state.
    """

    def __init__(
        self,
        model,
        layer_idx: int,
        theta_store: Dict[str, Any],
        alpha: float,
        activation_pooling: str,
        apply_mode: str,
        temperature: Optional[float] = None,
    ):
        self.model_ref = model
        self.layer_idx = layer_idx
        self.layers_list: Optional[nn.ModuleList] = None
        self._refresh_layers_list()
        self.alpha = float(alpha)
        self.activation_pooling = activation_pooling
        self.apply_mode = apply_mode
        self.temperature = float(temperature if temperature is not None else theta_store["temperature"])
        if not 0 < self.temperature < float("inf"):
            raise ValueError("Routing temperature must be positive and finite")
        self.thetas = theta_store["thetas"].detach()
        self.mask = theta_store["mask"].bool()
        if not bool(self.mask.any().item() if self.mask.numel() > 0 else False):
            logger.warning("Theta store mask has no active clusters; steering will behave as a no-op.")
        self._tensor_cache: Dict[Any, Any] = {}
        self.handle = None
        self._attention_mask: Optional[torch.Tensor] = None
        self._predicted_classes: Optional[torch.Tensor] = None

    def prepare_batch(self, attention_mask: torch.Tensor, predicted_classes: torch.Tensor):
        """Cache the batch-specific context needed by the hook."""
        self._attention_mask = attention_mask
        self._predicted_classes = predicted_classes.detach()

    def clear_batch(self):
        """Remove cached batch context after the steered pass has finished."""
        self._attention_mask = None
        self._predicted_classes = None

    def register(self):
        """Attach the forward hook to the selected LLaMA block."""
        target_block = self._get_target_block()

        def _hook(module, inputs, output):
            attention_mask = self._attention_mask
            predicted_classes = self._predicted_classes
            if attention_mask is None or predicted_classes is None:
                raise RuntimeError("Steering batch context missing attention mask or predicted classes")
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            pooled = pool_hidden_states(hidden, attention_mask, self.activation_pooling)
            shift = self._compute_shift(pooled, predicted_classes)
            modified = self._apply_shift(hidden, shift, attention_mask)
            if torch.is_tensor(output):
                return modified
            return (modified,) + tuple(output[1:])

        self.handle = target_block.register_forward_hook(_hook)

    def remove(self):
        """Detach the forward hook."""
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def _compute_shift(self, pooled: torch.Tensor, predicted_classes: torch.Tensor) -> torch.Tensor:
        """Compute the bucketed residual to subtract from each pooled hidden state."""
        device = pooled.device
        dtype = pooled.dtype
        vecs, mask = self._get_projected_tensors(device, dtype)
        preds = predicted_classes.to(device=device)
        selected_vecs = vecs[preds]
        selected_mask = mask[preds]

        norm_hidden = F.normalize(pooled, dim=-1)
        norm_vecs = F.normalize(selected_vecs, dim=-1)
        sims = torch.einsum('bd,bkd->bk', norm_hidden, norm_vecs)
        sims = sims / self.temperature

        shift = torch.zeros_like(pooled)
        has_proto = selected_mask.any(dim=-1)
        if has_proto.any():
            idx = has_proto.nonzero(as_tuple=False).squeeze(-1)
            sims_selected = sims[idx]
            mask_selected = selected_mask[idx]
            sims_selected = sims_selected.masked_fill(~mask_selected, float('-inf'))
            weights = torch.softmax(sims_selected, dim=-1)
            weights = weights * mask_selected.to(weights.dtype)
            denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            weights = weights / denom
            vecs_selected = selected_vecs[idx]
            v_final = (weights.unsqueeze(-1) * vecs_selected).sum(dim=-2)
            shift[idx] = (-self.alpha) * v_final
        return shift

    def _apply_shift(self, hidden_states: torch.Tensor, shift: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.apply_mode == "all_tokens":
            return hidden_states + shift.unsqueeze(1)

        if attention_mask is None:
            raise RuntimeError("Attention mask is required for targeted application modes")

        if self.apply_mode == "mean_masked":
            mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            return hidden_states + shift.unsqueeze(1) * mask

        hs_out = hidden_states.clone()
        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        if self.apply_mode == "cls_token":
            token_idx = torch.zeros_like(batch_indices)
        elif self.apply_mode in ("last_token", "last"):
            lengths = attention_mask.sum(dim=1).long().clamp(min=1)
            token_idx = lengths - 1
        else:
            raise ValueError(f"Unknown apply_mode: {self.apply_mode}")
        hs_out[batch_indices, token_idx, :] = hs_out[batch_indices, token_idx, :] + shift
        return hs_out

    def _get_target_block(self) -> nn.Module:
        layers = self.layers_list
        if layers is None or self.layer_idx >= len(layers):
            layers = self._refresh_layers_list()
        return layers[self.layer_idx]

    def _refresh_layers_list(self) -> nn.ModuleList:
        model = self.model_ref
        while hasattr(model, "module"):
            model = model.module
        layers = resolve_llama_layers_for_hook(model)
        if self.layer_idx >= len(layers):
            raise IndexError(
                f"Requested layer_idx={self.layer_idx} but model only has {len(layers)} layers"
            )
        self.layers_list = layers
        return layers

    def _get_projected_tensors(self, device: torch.device, dtype: torch.dtype):
        key = (device, dtype)
        cached = self._tensor_cache.get(key)
        if cached is None:
            vecs = self.thetas.to(device=device, dtype=dtype)
            mask = self.mask.to(device)
            cached = (vecs, mask)
            self._tensor_cache[key] = cached
        return cached



# ============================================================================
#            5. Main routine
# ============================================================================



def evaluate_model(
    model,
    dataloader: DataLoader,
    device: torch.device,
    steering: Optional[ClassConditionalMultiHeadSteering] = None,
) -> Dict[str, float]:
    """
    Evaluate the model and (optionally) report flip statistics for interventions.
    When ``steering`` is provided each batch runs a baseline forward pass to
    capture predicted-class buckets, followed by a steered pass with the hook.
    """
    logits_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    flip_wr = 0  # wrong -> right
    flip_rw = 0  # right -> wrong

    prev_output_hidden_states = getattr(model.config, "output_hidden_states", False)
    model.config.output_hidden_states = False
    try:
        for batch in dataloader:
            batch_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            labels = batch_dev['labels']
            inputs = {k: v for k, v in batch_dev.items() if k != 'labels'}

            if steering is None:
                outputs = model(**inputs)
                logits_all.append(outputs.logits.detach().float().cpu())
                labels_all.append(labels.detach().cpu())
                continue

            base_outputs = model(**inputs)
            base_logits = base_outputs.logits.detach()
            base_preds = base_logits.argmax(dim=-1)
            base_correct = base_preds == labels

            steer_inputs = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            attention_mask = steer_inputs.get('attention_mask')
            if attention_mask is None:
                attention_mask = inputs.get('attention_mask')
            if attention_mask is None:
                raise RuntimeError('Attention mask required for steering')
            steering.prepare_batch(attention_mask, base_preds)
            steering.register()
            try:
                outputs = model(**steer_inputs)
            finally:
                steering.remove()
            steering.clear_batch()

            steered_logits = outputs.logits.detach()
            steered_preds = steered_logits.argmax(dim=-1)
            wrong_to_right = (~base_correct) & (steered_preds == labels)
            right_to_wrong = base_correct & (steered_preds != labels)
            flip_wr += int(wrong_to_right.sum().item())
            flip_rw += int(right_to_wrong.sum().item())

            logits_all.append(steered_logits.float().cpu())
            labels_all.append(labels.detach().cpu())
    finally:
        model.config.output_hidden_states = prev_output_hidden_states

    logits_np = torch.cat(logits_all, dim=0).numpy()
    labels_np = torch.cat(labels_all, dim=0).numpy()
    metrics = compute_metrics_fn((logits_np, labels_np))
    result = {k: float(v) for k, v in metrics.items()}
    if steering is not None:
        result.update(
            {
                "flip_wr": float(flip_wr),
                "flip_rw": float(flip_rw),
                "flip_net": float(flip_wr - flip_rw),
            }
        )
    return result
def main():
    if theta_split != "validation" or eval_split != "validation":
        raise ValueError("Construct directions and select alpha on validation data.")

    # 1) 固定随机种子，保证数据切分和聚类结果可复现
    set_all_seeds(seed)

    # 2) 读取本地 arrow 数据集，如缺少 validation split 则按给定比例划分
    ds_raw = load_local_arrow_dataset(
        dataset_dir=dataset_dir,
        validation_ratio=validation_ratio_if_missing,
        seed_for_split=seed,
        text_col=text_column,
        label_col=label_column,
    )

    # 3) 构建 tokenizer 并将数据集 token 化
    tokenizer = build_tokenizer(model_name_or_path)
    ds_tok = tokenize_dataset(
        ds_raw,
        tokenizer=tokenizer,
        text_col=text_column,
        label_col=label_column,
        max_len=max_len,
    )

    # 4) 初始化/加载 LoRA 模型与 Trainer；可选择跳过训练直接加载 checkpoint
    model, trainer, _ = build_model_and_trainer(
        ds_tok=ds_tok,
        tokenizer=tokenizer,
        output_dir=output_dir,
        skip_training=skip_training,
        resume_checkpoint=resume_checkpoint,
        num_labels=num_labels,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        gradient_accum_steps=gradient_accum_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        load_in_4bit=load_in_4bit,
        gradient_checkpoint=gradient_checkpoint,
    )

    # 5) 视配置决定是否执行 LoRA 微调，并持久化产物
    maybe_train_and_save(
        trainer=trainer,
        tokenizer=tokenizer,
        output_dir=output_dir,
        actually_train=not skip_training,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    model.config.return_dict = True

    # 6) 构建不同 split 的 DataLoader：theta 构造、验证、测试
    if theta_split not in ds_tok:
        raise KeyError(f"Split '{theta_split}' not available for theta extraction")
    dl_theta, _ = make_dataloader(
        ds_tok[theta_split],
        batch_size=theta_batch_size,
        tokenizer=tokenizer,
        num_workers=num_workers,
    )
    dl_eval, _ = make_dataloader(
        ds_tok[eval_split],
        batch_size=eval_batch_size,
        tokenizer=tokenizer,
        num_workers=num_workers,
    )
    dl_test = None
    if test_after and "test" in ds_tok:
        dl_test, _ = make_dataloader(
            ds_tok["test"],
            batch_size=eval_batch_size,
            tokenizer=tokenizer,
            num_workers=num_workers,
        )

    # 7) 评估未加干预时的基线表现，后续比较使用
    baseline_eval = evaluate_model(model, dl_eval, device)
    logger.info(
        "[BASELINE] %s: acc=%.4f f1=%.4f",
        eval_split,
        baseline_eval["accuracy"],
        baseline_eval["f1"],
    )
    baseline_test = None
    if dl_test is not None:
        baseline_test = evaluate_model(model, dl_test, device)
        logger.info(
            "[BASELINE] test: acc=%.4f f1=%.4f",
            baseline_test["accuracy"],
            baseline_test["f1"],
        )

    # 8) 收集分类条件隐藏向量，构建 theta store（均值 + 错误簇中心）
    def _collect_with_logging(split_name: str, dataloader: DataLoader):
        logger.info("Collecting theta vectors from split=%s", split_name)
        vectors = collect_class_conditional_vectors(
            model=model,
            dataloader=dataloader,
            layer_idx=theta_layer_idx,
            num_labels=num_labels,
            pooling=activation_pooling_mode,
            max_batches=theta_max_batches,
        )
        vectors["stats"]["split"] = split_name
        return vectors

    class_vectors = _collect_with_logging(theta_split, dl_theta)
    theta_source_split = theta_split
    if not _theta_stats_sufficient(class_vectors["stats"], theta_min_errors_per_class):
        logger.warning(
            "Some classes have fewer than %d validation errors. Building only the prototypes supported by validation data.",
            theta_min_errors_per_class,
        )
    theta_store = build_theta_store(
        class_vectors=class_vectors,
        num_labels=num_labels,
        layer_idx=theta_layer_idx,
        pooling=activation_pooling_mode,
        cluster_k=theta_cluster_k,
        cluster_n_init=theta_cluster_n_init,
        cluster_random_state=theta_cluster_random_state,
        temperature=theta_temperature,
        min_errors_per_class=theta_min_errors_per_class,
        max_error_vectors_per_class=theta_max_error_vectors_per_class,
    )
    logger.info(
        "Built theta store: mus=%s thetas=%s",
        tuple(theta_store["mus"].shape),
        tuple(theta_store["thetas"].shape),
    )

    scan_results = []
    best_alpha = None
    best_metrics_eval = None
    best_score = -float("inf")

    # 9) 在验证集上网格搜索 alpha，寻找最佳干预强度
    for alpha in alpha_grid:
        steering = ClassConditionalMultiHeadSteering(
            model=model,
            layer_idx=theta_layer_idx,
            theta_store=theta_store,
            alpha=alpha,
            activation_pooling=activation_pooling_mode,
            apply_mode=theta_apply_mode,
            temperature=theta_temperature,
        )
        metrics = evaluate_model(model, dl_eval, device, steering=steering)
        logger.info(
            "[STEER] alpha=%+.3f %s: acc=%.4f f1=%.4f W->R=%.0f R->W=%.0f net=%+.0f",
            alpha,
            eval_split,
            metrics["accuracy"],
            metrics["f1"],
            metrics.get("flip_wr", 0.0),
            metrics.get("flip_rw", 0.0),
            metrics.get("flip_net", 0.0),
        )
        scan_results.append({"alpha": alpha, "metrics": metrics, "split": eval_split})
        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            best_alpha = alpha
            best_metrics_eval = metrics

    if best_alpha is None:
        raise RuntimeError("Alpha grid search failed to produce a result")

    # 10) 使用最优 alpha 在测试集上验证，以评估泛化效果
    best_metrics_test = None
    if dl_test is not None:
        best_steering = ClassConditionalMultiHeadSteering(
            model=model,
            layer_idx=theta_layer_idx,
            theta_store=theta_store,
            alpha=best_alpha,
            activation_pooling=activation_pooling_mode,
            apply_mode=theta_apply_mode,
            temperature=theta_temperature,
        )
        best_metrics_test = evaluate_model(model, dl_test, device, steering=best_steering)
        logger.info(
            "[BEST] alpha=%+.3f test: acc=%.4f f1=%.4f W->R=%.0f R->W=%.0f net=%+.0f",
            best_alpha,
            best_metrics_test["accuracy"],
            best_metrics_test["f1"],
            best_metrics_test.get("flip_wr", 0.0),
            best_metrics_test.get("flip_rw", 0.0),
            best_metrics_test.get("flip_net", 0.0),
        )

    # 11) 持久化 theta store 以及超参搜索的汇总信息，便于复现/部署
    os.makedirs(os.path.dirname(theta_store_path) or ".", exist_ok=True)
    payload = {
        "mus": theta_store["mus"].cpu(),
        "thetas": theta_store["thetas"].cpu(),
        "mask": theta_store["mask"].cpu(),
        "layer": theta_store["layer"],
        "pooling": theta_store["pooling"],
        "temperature": theta_store["temperature"],
        "cluster_k": theta_store["cluster_k"],
        "stats": theta_store["stats"],
        "theta_source_split": theta_source_split,
        "alpha_grid": alpha_grid,
        "baseline_eval": baseline_eval,
        "baseline_test": baseline_test,
        "scan_results": scan_results,
        "best_alpha": best_alpha,
        "best_eval": best_metrics_eval,
        "best_test": best_metrics_test,
        "apply_mode": theta_apply_mode,
    }
    torch.save(payload, theta_store_path)
    logger.info("[SAVE] theta_store %s", theta_store_path)

    summary_path = os.path.splitext(theta_store_path)[0] + "_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "baseline_eval": baseline_eval,
                "baseline_test": baseline_test,
                "scan_results": scan_results,
                "best_alpha": best_alpha,
                "best_eval": best_metrics_eval,
                "best_test": best_metrics_test,
                "theta_stats": theta_store["stats"],
                "theta_source_split": theta_source_split,
            },
            f,
            indent=2,
        )
    logger.info("[SAVE] %s", summary_path)


if __name__ == "__main__":
    main()
