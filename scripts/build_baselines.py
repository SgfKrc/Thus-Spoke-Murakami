"""从人工标注计算五维基准分，写入 data/out/baselines.json。

基准 = 各组的五维人工标注均值（真值，不是模型预测）。
默认输出：
  murakami  村上系合并（gold+silver+lai+tw+shi）——「像不像村上译文」的参照
  user      示例作品（user_style）—— 风格基准组
  以及各组单独均值，供细分对比。
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import config

LABEL_PATH = config.DATA_DIR / "five_dim_labels.jsonl"
OUT_PATH = config.DATA_DIR / "baselines.json"
DIMS = ["句式", "用词", "叙事", "翻译腔", "意象"]

# 哪些组算「村上系」
MURAKAMI_GROUPS = ["gold", "silver", "lai", "tw", "shi"]


def main() -> None:
    groups: dict[str, list[list[float]]] = defaultdict(list)
    for line in LABEL_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        groups[r["group"]].append([float(x) for x in r["scores"]])

    def mean_of(names: list[str]) -> dict:
        arr = np.array([s for n in names for s in groups.get(n, [])])
        m = arr.mean(0)
        return {
            "mean": [round(float(x), 2) for x in m],
            "std": [round(float(x), 2) for x in arr.std(0)],
            "n": int(len(arr)),
        }

    baselines = {
        "murakami": mean_of(MURAKAMI_GROUPS),
        "user": mean_of(["user_style"]),
    }
    for g in ["gold", "silver", "lai", "tw", "shi", "user_style", "hard", "medium", "easy"]:
        if groups.get(g):
            baselines[g] = mean_of([g])

    OUT_PATH.write_text(json.dumps(baselines, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"基准已写入 {OUT_PATH}\n")
    print(f"{'基准':12s} {'n':>5}  " + "  ".join(f"{d:>5s}" for d in DIMS))
    for name in ["murakami", "user", "gold", "tw", "hard", "easy"]:
        b = baselines[name]
        print(f"{name:12s} {b['n']:>5}  " + "  ".join(f"{x:5.2f}" for x in b["mean"]))


if __name__ == "__main__":
    main()
