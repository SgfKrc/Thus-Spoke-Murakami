"""冒烟测试：小样本 1 epoch，验证 数据→训练→评估 全链路可跑。

不追求效果，只验证代码无 API 错误、显存不爆。
用法：python -m scripts.smoke
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments

import config
from train.train_classifier import TextDataset, WeightedTrainer, make_collator


def load_head(path: Path, n: int) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()[:n]
    return [json.loads(line) for line in lines if line.strip()]


def metrics(eval_pred):
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits.squeeze(-1)))
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(labels, probs) if len(set(labels.tolist())) > 1 else float("nan")
    return {"auc": auc}


def main() -> int:
    if not (config.DATA_DIR / "train.jsonl").exists():
        print("先跑 python -m data.build_dataset")
        return 1

    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL, num_labels=1, problem_type="regression"
    )

    train_ds = TextDataset(load_head(config.DATA_DIR / "train.jsonl", 256), tok, 256)
    val_ds = TextDataset(load_head(config.DATA_DIR / "val.jsonl", 128), tok, 256)

    args = TrainingArguments(
        output_dir=str(config.ROOT / "_smoke"),
        num_train_epochs=1,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        logging_steps=16,
        report_to=[],
        seed=config.SEED,
        remove_unused_columns=False,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_collator(tok),
        compute_metrics=metrics,
    )
    trainer.train()
    result = trainer.evaluate()
    print(f"[smoke] eval AUC={result.get('eval_auc'):.4f}  （只验证链路，不代表效果）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
