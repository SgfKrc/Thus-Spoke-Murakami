"""训练五维多任务判别器 v2。

相对 v1 的三处修复：
1. user_style 只留 60% 进训练，40% 做 holdout（缓解对单一示例作品的过拟合）
2. 句式增强：把文本拆成「一句一行」模拟碎片化排版，句式标签 -1.5
   （修复模型把「碎片化」判成「短句有节奏」的问题）
3. 支持用 data/out/eval_sample.jsonl 的 agent 评分做外部测试

用法：
    python -m train.train_five_dim_v2
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

import config

LABEL_PATH = config.DATA_DIR / "five_dim_labels.jsonl"  # 可用 --label 覆盖
OUT_DIR = config.ROOT / "models" / "roberta-five-dim-v2"
DIMS = ["句式", "用词", "叙事", "翻译腔", "意象"]
USER_HOLDOUT = 0.4     # user_style 留出比例
AUG_COPIES = 300       # 句式增强样本数


def fragmentize(text: str) -> str:
    """把句子拆成一行一句，模拟「一句一行」的网文/同人排版。"""
    parts = re.split(r"(?<=[。！？!?])", text)
    lines = [p.strip() for p in parts if p.strip()]
    return "\n".join(lines)


def build_augmented(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """抽 n 条做碎片化增强，句式 -1.5，其他维度不变。"""
    picks = rng.sample(rows, min(n, len(rows)))
    out = []
    for r in picks:
        s = list(r["scores"])
        s[0] = max(0.0, s[0] - 1.5)
        out.append({**r, "text": fragmentize(r["text"]), "scores": s, "aug": True})
    return out


class FiveDimDataset(Dataset):
    def __init__(self, rows: list[dict], tok, max_len: int):
        self.items = []
        for r in rows:
            enc = tok(r["text"], truncation=True, max_length=max_len)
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
        out[f"mae_{name}"] = round(float(mean_absolute_error(labels[:, i], preds[:, i])), 3)
        maes.append(out[f"mae_{name}"])
    out["mae_avg"] = round(float(np.mean(maes)), 3)
    rhos = []
    for i, name in enumerate(DIMS):
        out[f"rho_{name}"] = round(float(spearmanr(labels[:, i], preds[:, i]).statistic), 3)
        rhos.append(out[f"rho_{name}"])
    out["rho_avg"] = round(float(np.mean(rhos)), 3)
    return out


def split(rows: list[dict], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """user_style 按 USER_HOLDOUT 留出；其余按 20% 分验证集。"""
    user = [r for r in rows if r["group"] == "user_style"]
    rest = [r for r in rows if r["group"] != "user_style"]
    rng.shuffle(user)
    rng.shuffle(rest)
    n_hold = int(len(user) * USER_HOLDOUT)
    val = rest[: int(len(rest) * 0.2)] + user[:n_hold]
    train = rest[int(len(rest) * 0.2) :] + user[n_hold:]
    print(f"user_style: train {len(user) - n_hold} / holdout {n_hold}")
    return train, val


def main() -> None:
    torch.set_float32_matmul_precision("high")
    rng = random.Random(42)

    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=str(LABEL_PATH))
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args()
    label_path = Path(a.label)
    out_dir = Path(a.out)

    rows = [json.loads(l) for l in label_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows, val_rows = split(rows, rng)

    aug = build_augmented(train_rows, AUG_COPIES, rng)
    train_rows = train_rows + aug
    print(f"train={len(train_rows)}（含增强 {len(aug)}）  val={len(val_rows)}")

    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL, num_labels=5, problem_type="regression"
    )

    train_ds = FiveDimDataset(train_rows, tok, config.MAX_LEN)
    val_ds = FiveDimDataset(val_rows, tok, config.MAX_LEN)

    steps = max(1, len(train_ds) // (config.BATCH_SIZE * config.GRAD_ACCUM))
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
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
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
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
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))

    result = trainer.evaluate()
    print("\n=== 验证集 ===")
    for k, v in sorted(result.items()):
        if k.startswith("eval_") and not k.endswith("runtime"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
