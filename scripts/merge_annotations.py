"""合并子 agent 的五维标注结果。

子 agent 输出：data/annotate/out/*.jsonl，每行 {"id","scores":[5],"reasons":[5]}
合并后：data/out/five_dim_labels.jsonl，每行 {"id","group","src","text","scores","reasons"}
"""

from __future__ import annotations

import json
from pathlib import Path

import config

ANNOTATE_DIR = config.ROOT / "data" / "annotate"
OUT_DIR = ANNOTATE_DIR / "out"
MERGED = config.DATA_DIR / "five_dim_labels.jsonl"


def load_batches() -> dict[str, dict]:
    """id → 原始样本。"""
    index: dict[str, dict] = {}
    for path in sorted(ANNOTATE_DIR.glob("batch_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                index[row["id"]] = row
    return index


def main() -> None:
    index = load_batches()
    if not index:
        print("没有批次文件，先跑 python -m scripts.make_annotation_batches")
        return

    merged: list[dict] = []
    seen: set[str] = set()
    missing = 0
    for path in sorted(OUT_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ann = json.loads(line)
            aid = str(ann.get("id", ""))
            src = index.get(aid)
            if src is None:
                missing += 1
                continue
            scores = ann.get("scores", [])
            if len(scores) != 5:
                missing += 1
                continue
            merged.append(
                {
                    "id": aid,
                    "group": src["group"],
                    "src": src.get("src", ""),
                    "text": src["text"],
                    "scores": [int(s) for s in scores],
                    "reasons": ann.get("reasons", [])[:5],
                }
            )
            seen.add(aid)

    with MERGED.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    groups: dict[str, int] = {}
    for row in merged:
        groups[row["group"]] = groups.get(row["group"], 0) + 1
    print(f"合并 {len(merged)} 条 → {MERGED}")
    print(f"未匹配 {missing} 条；批次总数 {len(index)}，已标 {len(seen)}")
    print("分组：", groups)


if __name__ == "__main__":
    main()
