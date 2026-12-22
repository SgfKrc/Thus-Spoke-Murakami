"""解耦测试：内容换、风格换，看 judge 抓的是哪一边。

自动从 test.jsonl 取 gold 正样本，施加三种变换后对比打分：
  - 原文（对照）
  - 内容替换：猫→狗、井→电梯、雨→雪、酒→茶、烟→糖
  - 标点破坏：逗号改句号，制造机械短句（风格破坏）
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import config
from eval.evaluate import load_model, score_texts

CONTENT_SWAPS = [
    ("猫", "狗"),
    ("井", "电梯"),
    ("雨", "雪"),
    ("酒", "茶"),
    ("烟", "糖"),
    ("海", "湖"),
    ("森林", "沙漠"),
]


def swap_content(text: str) -> str:
    for a, b in CONTENT_SWAPS:
        text = text.replace(a, b)
    return text


def break_style(text: str) -> str:
    """句号改逗号，把短句粘成长句——破坏村上/林译的短句节奏。"""
    text = re.sub(r"。\s*", "，", text)
    text = re.sub(r"[，]{2,}", "，", text)
    return text.rstrip("，") + "。"


def load_gold(limit: int = 8) -> list[str]:
    rows = [
        json.loads(line)
        for line in (config.DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    gold = [r["text"] for r in rows if r["label"] == 1 and r.get("group") == "gold"]
    return gold[:limit]


def main() -> None:
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model, tokenizer = load_model(device)

    originals = load_gold()
    if not originals:
        print("test.jsonl 里没有 gold 正样本，先跑 build_dataset.py")
        return

    swapped = [swap_content(t) for t in originals]
    broken = [break_style(t) for t in originals]

    s_orig = score_texts(model, tokenizer, originals, device)
    s_swap = score_texts(model, tokenizer, swapped, device)
    s_broke = score_texts(model, tokenizer, broken, device)

    print(f"{'原文':>8} {'换内容':>8} {'换风格':>8}  差值(内容)  差值(风格)")
    for a, b, c in zip(s_orig, s_swap, s_broke):
        print(f"{a:8.1f} {b:8.1f} {c:8.1f}   {b - a:+6.1f}    {c - a:+6.1f}")

    print("\n均值：")
    print(f"  原文       {s_orig.mean():.1f}")
    print(f"  换内容     {s_swap.mean():.1f}  (差 {s_swap.mean() - s_orig.mean():+.1f}，期望 <10)")
    print(f"  换风格     {s_broke.mean():.1f}  (差 {s_broke.mean() - s_orig.mean():+.1f}，期望显著为负)")

    passed = (
        abs(s_swap.mean() - s_orig.mean()) < 10
        and s_broke.mean() < s_orig.mean() - 10
    )
    print(f"\n解耦测试：{'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
