"""训练村上译文体判别器。

基座：chinese-roberta-wwm-ext（102M），全参微调，8GB 显存足够。
损失：带样本权重的 BCE（gold 1.0 / silver 0.6 / secondary 0.8）。

注意：不依赖 HuggingFace `datasets` 库——它在 Windows 上经 pandas 导入时
会与 torch 的 OpenMP runtime 冲突（段错误），这里用原生 torch Dataset。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

import config


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """初始化时一次性 tokenize，训练时零开销（实测比逐条快两个数量级）。"""

    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.items: list[dict[str, torch.Tensor]] = []
        for r in rows:
            enc = tokenizer(r["text"], truncation=True, max_length=max_len)
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": float(r["label"]),
                    "weights": float(r.get("weight", 1.0)),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return self.items[i]


def make_collator(tokenizer):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        feats = tokenizer.pad(
            [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch],
            return_tensors="pt",
        )
        feats["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.float)
        feats["weights"] = torch.tensor([b["weights"] for b in batch], dtype=torch.float)
        return feats

    return collate


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class WeightedTrainer(Trainer):
    """BCE + 逐样本权重，避免 silver 组和赖译组稀释 gold 信号。"""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        weights = inputs.pop("weights", None)
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        loss = (loss * weights).mean() if weights is not None else loss.mean()
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    probs = 1.0 / (1.0 + np.exp(-logits.squeeze(-1)))
    auc = roc_auc_score(labels, probs) if len(set(labels.tolist())) > 1 else float("nan")
    acc = float(((probs >= 0.5).astype(int) == labels).mean())
    return {"auc": auc, "acc": acc}


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    # 4060 支持 TF32，矩阵乘走 TF32 约快 2 倍，精度足够分类任务
    torch.set_float32_matmul_precision("high")

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL, num_labels=1, problem_type="regression"
    )

    train_ds = TextDataset(load_rows(config.DATA_DIR / "train.jsonl"), tokenizer, config.MAX_LEN)
    val_ds = TextDataset(load_rows(config.DATA_DIR / "val.jsonl"), tokenizer, config.MAX_LEN)
    print(f"train={len(train_ds)}  val={len(val_ds)}")

    steps_per_epoch = max(1, len(train_ds) // (config.BATCH_SIZE * config.GRAD_ACCUM))
    warmup_steps = int(steps_per_epoch * config.EPOCHS * config.WARMUP_RATIO)

    args = TrainingArguments(
        output_dir=str(config.MODEL_DIR / "checkpoints"),
        num_train_epochs=config.EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM,
        learning_rate=config.LR,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        save_total_limit=2,
        fp16=config.FP16 and torch.cuda.is_available(),
        logging_steps=50,
        report_to=[],
        seed=config.SEED,
        remove_unused_columns=False,
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_collator(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(config.MODEL_DIR))
    tokenizer.save_pretrained(str(config.MODEL_DIR))
    print(f"[done] 模型已保存到 {config.MODEL_DIR}")


if __name__ == "__main__":
    main()
