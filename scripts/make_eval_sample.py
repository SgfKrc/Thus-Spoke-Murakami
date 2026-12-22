"""为「模型 vs LLM 打分」对比生成采样：每个文件均匀抽 15 块，算好模型分数。

输出 data/eval_sample.jsonl，每行：
  {"id","file","text","model":[5]}
agent 只看 text，盲打分，输出 {"id","scores":[5]}。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import config
from data.ingest import clean_text, read_text, split_blocks
from eval.score_five_dim import load, score

EXAMPLE = config.EXAMPLE_DIR
OUT = config.DATA_DIR / "eval_sample.jsonl"
PER_FILE = 15


def pick_blocks(blocks: list[str], n: int) -> list[str]:
    if len(blocks) <= n:
        return blocks
    idx = np.linspace(0, len(blocks) - 1, n).round().astype(int)
    return [blocks[i] for i in idx]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load(device)

    files = sorted(EXAMPLE.glob("*.txt"))
    rows: list[dict] = []
    for fi, p in enumerate(files):
        blocks = split_blocks(clean_text(read_text(p)))
        if not blocks:
            continue
        picks = pick_blocks(blocks, PER_FILE)
        sc = score(model, tok, picks, device)
        for j, (b, s) in enumerate(zip(picks, sc)):
            rows.append(
                {
                    "id": f"f{fi:02d}-{j:02d}",
                    "file": p.name,
                    "text": b,
                    "model": [round(float(x), 2) for x in s],
                }
            )
        print(f"{p.name[:30]:30s} {len(blocks):4d} 块 → 抽 {len(picks)}  模型均值 {np.round(sc.mean(0), 2)}")

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\n{len(rows)} 条 → {OUT}")


if __name__ == "__main__":
    main()
