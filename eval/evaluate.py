"""评估：留出作品 / 跨译者一致性 / 三档难负样本。

输出 report.json 并打印摘要。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config


def load_model(device: str):
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_DIR, problem_type="regression").eval().to(device)
    return model, tokenizer


@torch.no_grad()
def score_texts(
    model, tokenizer, texts: list[str], device: str, batch_size: int = 64
) -> np.ndarray:
    """返回 0–100 的分数。"""
    out: list[float] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch, truncation=True, max_length=config.MAX_LEN, padding=True, return_tensors="pt"
        ).to(device)
        logits = model(**enc).logits.squeeze(-1)
        out.extend(torch.sigmoid(logits).float().cpu().tolist())
    return np.array(out) * 100.0


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    auc = (
        float(roc_auc_score(labels, scores / 100.0))
        if len(set(labels.tolist())) > 1
        else float("nan")
    )
    return {
        "n": int(len(scores)),
        "mean": round(float(scores.mean()), 2),
        "std": round(float(scores.std()), 2),
        "min": round(float(scores.min()), 2),
        "max": round(float(scores.max()), 2),
        "auc": round(auc, 4),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(device)

    rows = load_rows(config.DATA_DIR / "test.jsonl")
    texts = [r["text"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    scores = score_texts(model, tokenizer, texts, device)

    # --- 按组统计 ---
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[str(r["group"])].append(i)

    report: dict[str, object] = {"overall": summarize(scores, labels), "groups": {}}
    for g, idx in sorted(groups.items()):
        idx_arr = np.array(idx)
        report["groups"][g] = summarize(scores[idx_arr], labels[idx_arr])

    # --- 跨译者一致性：所有译本组的平均分差距 ---
    tr_groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r["label"] == 1 and r.get("translator"):
            tr_groups[str(r["translator"])].append(i)
    if len(tr_groups) >= 2:
        means = {tr: float(scores[np.array(idx)].mean()) for tr, idx in tr_groups.items()}
        gap = max(means.values()) - min(means.values())
        report["translator_consistency"] = {
            "means": {k: round(v, 2) for k, v in means.items()},
            "gap": round(gap, 2),
            "pass": gap < 15,
        }

    # --- 硬性验收项 ---
    def group_mean(g: str) -> float | None:
        return report["groups"].get(g, {}).get("mean")  # type: ignore[union-attr]

    checks = {
        "网文 easy < 20": (group_mean("easy") is not None and group_mean("easy") < 20),
        "日轻/科幻 medium < 20": (group_mean("medium") is not None and group_mean("medium") < 20),
        "异作者中译 hard < 50": (group_mean("hard") is not None and group_mean("hard") < 50),
        "留出作品 gold ≥ 75": (
            group_mean("gold") is not None and group_mean("gold") >= 75
        ),
    }
    report["checks"] = checks

    out = config.REPORT_DIR / "report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 评估摘要 ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告：{out}")


if __name__ == "__main__":
    main()
