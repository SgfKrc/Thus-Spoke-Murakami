"""对比「LLM 盲评」与「五维模型」的分数差异。

输入：
  data/out/eval_sample.jsonl       含 model 分数
  data/annotate/out/eval_{a,b,c}.jsonl  agent 分数
输出：
  每文件的模型均值 vs agent 均值、逐块 MAE、整体 Spearman
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import config

SAMPLE = config.DATA_DIR / "eval_sample.jsonl"
AGENT_DIR = config.ROOT / "data" / "annotate" / "out"
DIMS = ["句式", "用词", "叙事", "翻译腔", "意象"]


def load_agent() -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for name in ("eval_a", "eval_b", "eval_c"):
        p = AGENT_DIR / f"{name}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = [float(x) for x in r["scores"]]
    return out


def main() -> None:
    rows = [json.loads(l) for l in SAMPLE.read_text(encoding="utf-8").splitlines() if l.strip()]
    agent = load_agent()
    print(f"采样 {len(rows)} 条，agent 已标 {len(agent)} 条\n")

    by_file: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["id"] in agent:
            by_file[r["file"]].append({"model": r["model"], "agent": agent[r["id"]]})

    print(f"{'文件':32s} {'n':>3}  " + "  ".join(f"模型{d}" for d in DIMS) + "   " + "  ".join(f"评{d}" for d in DIMS) + "   MAE")
    all_m, all_a = [], []
    for f, items in by_file.items():
        m = np.array([x["model"] for x in items])
        a = np.array([x["agent"] for x in items])
        all_m.append(m)
        all_a.append(a)
        mae = np.abs(m - a).mean()
        name = f[:30] + ("…" if len(f) > 30 else "")
        print(
            f"{name:32s} {len(items):>3}  "
            + "  ".join(f"{x:4.1f}" for x in m.mean(0))
            + "   "
            + "  ".join(f"{x:4.1f}" for x in a.mean(0))
            + f"   {mae:4.2f}"
        )

    M = np.concatenate(all_m)
    A = np.concatenate(all_a)
    print(f"\n整体 MAE: {np.abs(M - A).mean():.3f}  （5 分制）")
    print("逐维 MAE: " + "  ".join(f"{DIMS[i]} {np.abs(M[:,i]-A[:,i]).mean():.2f}" for i in range(5)))
    try:
        from scipy.stats import spearmanr

        rhos = [spearmanr(M[:, i], A[:, i]).statistic for i in range(5)]
        print("逐维 Spearman: " + "  ".join(f"{DIMS[i]} {r:.2f}" for i, r in enumerate(rhos)))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
