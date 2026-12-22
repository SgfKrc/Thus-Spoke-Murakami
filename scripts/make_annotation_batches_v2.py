"""补充标注批次：从 train/test 抽未标注样本，扩到总量 ~5000。

排除已标注（按 text md5），批次号从 045 起，不覆盖已有 batch_001-044。

用法：python -m scripts.make_annotation_batches_v2
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import config
from data.ingest import clean_text, read_text, split_blocks

ANN = config.ROOT / "data" / "annotate"
LABELED = config.DATA_DIR / "five_dim_labels.jsonl"
OLD_BATCHES = ANN
OUT_DIR = ANN
BATCH_SIZE = 40
START_NO = 45

# 各组补多少（合计 2800）
PLAN = {
    "gold": 200,
    "silver": 350,
    "lai": 80,
    "tw": 350,
    "shi": 120,
    "hard": 420,
    "medium": 420,
    "easy": 760,
    "user_style": 100,
}


def h(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    labeled: set[str] = set()
    if LABELED.exists():
        for line in LABELED.read_text(encoding="utf-8").splitlines():
            if line.strip():
                labeled.add(h(json.loads(line)["text"]))
    # 也排除已生成批次（哪怕还没标完）
    for p in OLD_BATCHES.glob("batch_*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                labeled.add(h(json.loads(line)["text"]))
    print(f"已排除 {len(labeled)} 条")

    rows: list[dict] = []
    for name in ("train.jsonl", "test.jsonl"):
        for line in (config.DATA_DIR / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    # 示例作品（不在 train.jsonl 里）
    for path in sorted(config.EXAMPLE_DIR.glob("*.txt")):
        text = clean_text(read_text(path))
        for block in split_blocks(text):
            rows.append({"text": block, "label": 1, "group": "user_style", "work": path.name})

    by_group: dict[str, list[dict]] = {}
    for r in rows:
        if h(r["text"]) in labeled:
            continue
        by_group.setdefault(str(r["group"]), []).append(r)

    rng = random.Random(20261130)
    picks: list[dict] = []
    for g, need in PLAN.items():
        pool = by_group.get(g, [])
        take = min(need, len(pool))
        picks += rng.sample(pool, take)
        print(f"[plan] {g:10s} 补 {take:3d} / 可用 {len(pool)}")

    rng.shuffle(picks)
    n_batches = 0
    for i in range(0, len(picks), BATCH_SIZE):
        chunk = picks[i : i + BATCH_SIZE]
        no = START_NO + i // BATCH_SIZE
        with (OUT_DIR / f"batch_{no:03d}.jsonl").open("w", encoding="utf-8") as f:
            for j, r in enumerate(chunk):
                f.write(
                    json.dumps(
                        {
                            "id": f"{no:03d}-{j:02d}",
                            "group": r["group"],
                            "src": r.get("work") or r.get("source", ""),
                            "text": r["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        n_batches += 1

    print(f"\n新增 {len(picks)} 条 / {n_batches} 批（batch_{START_NO:03d} 起）")


if __name__ == "__main__":
    main()
