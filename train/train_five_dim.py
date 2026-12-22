"""训练五维多任务判别器。

编码器 chinese-roberta-wwm-ext + 5 个回归输出（0-5），MSE loss。
数据：data/out/five_dim_labels.jsonl（2200 条人工五维标注）。

评估：每维 MAE + Spearman（与标注的一致性），以及各组的五维均值画像。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

import config

LABEL_PATH = config.DATA_DIR / "five_dim_labels.jsonl"
OUT_DIR = config.ROOT / "models" / "roberta-five-dim"
DIMS = ["句式", "用词", "叙事", "翻译腔", "意象"]


class FiveDimDataset(Dataset):
    """预 tokenize；label 是 5 维 0-5 浮点。"""

    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.items = []
        for r in rows:
            enc = tokenizer(r["text"], truncation=True, max_length=max_len)
            self.items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": [float(x) for x in r["scores"]],
                }
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(tok):
    def collate(batch):
        feats = tok.pad(
            [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch],
            return_tensors="pt",
        )
        feats["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.float)
        return feats

    return collate


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.clip(preds, 0, 5)
    out = {}
    maes = []
    for i, name in enumerate(DIMS):
        mae = mean_absolute_error(labels[:, i], preds[:, i])
        out[f"mae_{name}"] = round(float(mae), 3)
        maes.append(mae)
    out["mae_avg"] = round(float(np.mean(maes)), 3)
    # Spearman 用 scipy 实现，若不可用则跳过
    try:
        from scipy.stats import spearmanr

        rhos = []
        for i, name in enumerate(DIMS):
            rho = spearmanr(labels[:, i], preds[:, i]).statistic
            out[f"rho_{name}"] = round(float(rho), 3)
            rhos.append(rho)
        out["rho_avg"] = round(float(np.mean(rhos)), 3)
    except ImportError:
        pass
    return out


def main() -> None:
    torch.set_float32_matmul_precision("high")
    rng = random.Random(42)

    rows = [json.loads(l) for l in LABEL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(rows)
    n_val = int(len(rows) * 0.2)
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    print(f"train={len(train_rows)} val={len(val_rows)}")

    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL, num_labels=5, problem_type="regression"
    )

    train_ds = FiveDimDataset(train_rows, tok, config.MAX_LEN)
    val_ds = FiveDimDataset(val_rows, tok, config.MAX_LEN)

    steps = max(1, len(train_ds) // (config.BATCH_SIZE * config.GRAD_ACCUM))
    args = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        num_train_epochs=6,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM,
        learning_rate=config.LR,
        warmup_steps=int(steps * 6 * config.WARMUP_RATIO),
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="mae_avg",
        greater_is_better=False,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        report_to=[],
        seed=config.SEED,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_collator(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(OUT_DIR))
    tok.save_pretrained(str(OUT_DIR))

    result = trainer.evaluate()
    print("\n=== 验证集 ===")
    for k, v in result.items():
        if k.startswith("eval_"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
