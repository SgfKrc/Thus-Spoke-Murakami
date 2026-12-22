"""生成标注批次：分层抽样，每批 50 条，供子 agent 做五维语义标注。

用法：python -m scripts.make_annotation_batches
输出：data/annotate/batch_001.jsonl ...（每条含 id/group/src/text）

含 user_style 组：示例作品，作为「混合风」参照样本。
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import config
from data.ingest import clean_text, read_text, split_blocks

# 示例作品（本地自备）：默认读取 EXAMPLE_DIR 下全部 .txt；
# 也可用环境变量 USER_STYLE_FILES 指定文件名（逗号分隔）

def _user_style_paths() -> list[Path]:
    spec = os.environ.get("USER_STYLE_FILES", "").strip()
    if spec:
        return [config.EXAMPLE_DIR / n.strip() for n in spec.split(",") if n.strip()]
    return sorted(config.EXAMPLE_DIR.glob("*.txt"))


USER_STYLE_PATHS = _user_style_paths()

# 每组的抽样条数（总量 2200）
PLAN = {
    "gold": 150,
    "silver": 350,
    "lai": 80,
    "tw": 350,
    "shi": 80,
    "hard": 350,
    "medium": 250,
    "easy": 390,
    "user_style": 200,
}
BATCH_SIZE = 50


def load_user_style(n: int, rng: random.Random) -> list[dict]:
    """示例作品切块后抽样。"""
    pool: list[dict] = []
    for path in USER_STYLE_PATHS:
        if not path.exists():
            print(f"[warn] 示例作品缺失：{path}")
            continue
        text = clean_text(read_text(path))
        for block in split_blocks(text):
            pool.append(
                {
                    "text": block,
                    "label": 1,
                    "group": "user_style",
                    "work": path.name,
                    "translator": "user",
                    "weight": 1.0,
                }
            )
    print(f"[plan] user_style 池 {len(pool)}")
    return rng.sample(pool, min(n, len(pool)))


def main() -> None:
    rows: list[dict] = []
    for name in ("train.jsonl", "test.jsonl"):
        path = config.DATA_DIR / name
        rows += [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    rng = random.Random(2026)
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(str(r["group"]), []).append(r)

    picks: list[dict] = []
    for group, n in PLAN.items():
        if group == "user_style":
            picks += load_user_style(n, rng)
            continue
        pool = by_group.get(group, [])
        take = min(n, len(pool))
        picks += rng.sample(pool, take)
        print(f"[plan] {group:7s} 抽 {take:3d} / 池 {len(pool)}")

    rng.shuffle(picks)

    out = config.ROOT / "data" / "annotate"
    out.mkdir(parents=True, exist_ok=True)
    n_batches = 0
    for start in range(0, len(picks), BATCH_SIZE):
        chunk = picks[start : start + BATCH_SIZE]
        batch_no = start // BATCH_SIZE + 1
        path = out / f"batch_{batch_no:03d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for j, r in enumerate(chunk):
                f.write(
                    json.dumps(
                        {
                            "id": f"{batch_no:03d}-{j:02d}",
                            "group": r["group"],
                            "src": r.get("work") or r.get("source", ""),
                            "text": r["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        n_batches += 1

    print(f"\n生成 {n_batches} 个批次，共 {len(picks)} 条 → {out}")


if __name__ == "__main__":
    main()
