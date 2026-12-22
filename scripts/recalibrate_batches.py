"""校准新批次标注：按「批次 × 组」做均值对齐，消除批次间的系统性口径差。

背景：batch_045-080 由 4 个 agent 标注，阅读长度和评分尺度不一致——
a 批 gold 句式比基准高 0.87，c 批 easy 翻译腔低 0.99。直接合并会让模型学到
「批次特征」而不是「文本特征」。

做法：每批每组减去 (批次均值 − 基准均值)，再 clip 到 0-5。
     旧批次（001-044）不处理（基准就是从它们算的）。

输出：data/annotate/out_recal/batch_NNN.jsonl（不覆盖原文件）
"""

from __future__ import annotations

import json

import numpy as np

import config

ANN = config.ROOT / "data" / "annotate"
OUT_RECAL = ANN / "out_recal"
NEW_RANGE = range(45, 113)
BASE = json.loads((config.DATA_DIR / "baselines.json").read_text(encoding="utf-8"))


def main() -> None:
    OUT_RECAL.mkdir(parents=True, exist_ok=True)
    total = 0
    for no in NEW_RANGE:
        src = ANN / f"batch_{no:03d}.jsonl"
        out = ANN / "out" / f"batch_{no:03d}.jsonl"
        if not src.exists() or not out.exists():
            continue

        groups = {}
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                groups[r["id"]] = r["group"]

        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]

        # 按组算 offset
        by_group: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            by_group.setdefault(groups.get(r["id"], "?"), []).append(i)

        offsets: dict[str, np.ndarray] = {}
        for g, idx in by_group.items():
            if g not in BASE or len(idx) < 3:
                offsets[g] = np.zeros(5)
                continue
            m = np.array([rows[i]["scores"] for i in idx], dtype=float).mean(0)
            b = np.array(BASE[g]["mean"], dtype=float)
            offsets[g] = m - b

        # 应用
        new_rows = []
        for r in rows:
            g = groups.get(r["id"], "?")
            off = offsets.get(g, np.zeros(5))
            s = np.array(r["scores"], dtype=float) - off
            s = np.clip(np.round(s), 0, 5).astype(int)
            new_rows.append({**r, "scores": [int(x) for x in s], "recal": True})

        with (OUT_RECAL / f"batch_{no:03d}.jsonl").open("w", encoding="utf-8") as f:
            for r in new_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        total += len(new_rows)

        if no <= 48 or no >= 78:
            desc = "  ".join(
                f"{g}:Δ{np.round(offsets[g], 2).tolist()}" for g in sorted(offsets) if len(by_group[g]) >= 3
            )
            print(f"batch_{no:03d}  n={len(new_rows)}  {desc}")

    print(f"\n校准 {total} 条 → {OUT_RECAL}")


if __name__ == "__main__":
    main()
