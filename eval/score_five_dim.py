"""五维模型打分：对任意文本输出五维分数，并生成分组画像。

用法：
    python -m eval.score_five_dim --file example/sample.txt
    python -m eval.score_five_dim --groups          # 对 test.jsonl 各组打分
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from data.ingest import clean_text, read_text, split_blocks

FIVE_DIR = config.ROOT / "models" / "roberta-five-dim-v4"  # 4882 条标注版
BASELINE_PATH = config.DATA_DIR / "baselines.json"
DIMS = ["句式", "用词", "叙事", "翻译腔", "意象"]


def load_baselines() -> dict:
    if not BASELINE_PATH.exists():
        return {}
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def fmt_profile(mean: np.ndarray, baselines: dict) -> str:
    """输出五维表 + 相对基准的差值。"""
    mur = baselines.get("murakami", {}).get("mean")
    usr = baselines.get("user", {}).get("mean")
    lines = [f"{'维度':8s} {'得分':>6s}  {'vs 村上':>8s}  {'vs 你的风格':>10s}"]
    for i, d in enumerate(DIMS):
        s = float(mean[i])
        dm = f"{s - mur[i]:+.2f}" if mur else "  -"
        du = f"{s - usr[i]:+.2f}" if usr else "  -"
        lines.append(f"{d:8s} {s:6.2f}  {dm:>8s}  {du:>10s}")
    return "\n".join(lines)


def load(device: str):
    tok = AutoTokenizer.from_pretrained(FIVE_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(FIVE_DIR).eval().to(device)
    return model, tok


@torch.no_grad()
def score(model, tok, texts: list[str], device: str, bs: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(
            texts[i : i + bs], truncation=True, max_length=config.MAX_LEN, padding=True, return_tensors="pt"
        ).to(device)
        out.append(model(**enc).logits.float().cpu().numpy())
    arr = np.concatenate(out, 0) if out else np.zeros((0, 5))
    return np.clip(arr, 0, 5)


def fmt(row: np.ndarray) -> str:
    return "  ".join(f"{DIMS[i]} {row[i]:.2f}" for i in range(5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="", help="单文件打分")
    ap.add_argument("--dir", default="", help="批量：目录下所有 .txt")
    ap.add_argument("--groups", action="store_true", help="对 test.jsonl 各组打分")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load(device)
    baselines = load_baselines()

    if args.dir:
        files = sorted(Path(args.dir).glob("*.txt"))
        if not files:
            print(f"{args.dir} 下没有 .txt")
            return
        mur = baselines.get("murakami", {}).get("mean")
        head = f"{'文件':34s} {'块数':>4}  " + "  ".join(f"{d:>5s}" for d in DIMS)
        if mur:
            head += "   " + "  ".join(f"Δ{d:>3s}" for d in DIMS)
        print(head)
        for p in files:
            blocks = split_blocks(clean_text(read_text(p)))
            if not blocks:
                continue
            sc = score(model, tok, blocks, device)
            m = sc.mean(0)
            name = p.stem if len(p.stem) <= 32 else p.stem[:31] + "…"
            line = f"{name:34s} {len(blocks):>4}  " + "  ".join(f"{x:5.2f}" for x in m)
            if mur:
                line += "   " + "  ".join(f"{m[i] - mur[i]:+5.2f}" for i in range(5))
            print(line)
        return

    if args.file:
        text = clean_text(read_text(Path(args.file)))
        blocks = split_blocks(text)
        sc = score(model, tok, blocks, device)
        print(f"文件：{args.file}")
        print(f"块数：{len(blocks)}\n")
        print(fmt_profile(sc.mean(0), baselines))
        print(f"\n块间标准差：{'  '.join(f'{x:.2f}' for x in sc.std(0))}")
        return

    if args.groups:
        rows = [
            json.loads(l)
            for l in (config.DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        sc = score(model, tok, [r["text"] for r in rows], device)
        groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            groups[str(r["group"])].append(i)
        mur = baselines.get("murakami", {}).get("mean")
        head = f"{'group':10s} {'n':>4}  " + "  ".join(f"{d:>5s}" for d in DIMS)
        if mur:
            head += "   " + "  ".join(f"Δ{d:>3s}" for d in DIMS)
        print(head)
        for g in ["gold", "silver", "lai", "tw", "shi", "user_style", "hard", "medium", "easy"]:
            if g not in groups:
                continue
            idx = np.array(groups[g])
            m = sc[idx].mean(0)
            line = f"{g:10s} {len(idx):>4}  " + "  ".join(f"{x:5.2f}" for x in m)
            if mur:
                line += "   " + "  ".join(f"{m[i] - mur[i]:+5.2f}" for i in range(5))
            print(line)
        return

    print("用 --file 或 --groups")


if __name__ == "__main__":
    main()
