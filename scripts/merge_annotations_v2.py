"""合并标注 v2：旧批次（001-044 原始）+ 新批次（045+ 已校准）。

输出：data/out/five_dim_labels.jsonl（覆盖）
"""

from __future__ import annotations

import json

import config

ANN = config.ROOT / "data" / "annotate"
OUT = config.DATA_DIR / "five_dim_labels.jsonl"
OLD_END = 44


def load_batch(no: int, d: "Path") -> list[dict]:
    from pathlib import Path  # noqa

    p = d / f"batch_{no:03d}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    from pathlib import Path

    src_dir = ANN
    out_dir = ANN / "out"
    recal_dir = ANN / "out_recal"

    rows: list[dict] = []
    missing = 0
    for no in range(1, 113):
        src = load_batch(no, src_dir)
        if not src:
            continue
        out = load_batch(no, recal_dir) if no > OLD_END else load_batch(no, out_dir)
        if not out:
            missing += 1
            continue
        meta = {r["id"]: r for r in src}
        for o in out:
            s = meta.get(o.get("id", ""))
            if not s:
                continue
            rows.append(
                {
                    "id": o["id"],
                    "group": s["group"],
                    "src": s.get("src", ""),
                    "text": s["text"],
                    "scores": o["scores"],
                    "reasons": o["reasons"],
                    "batch": no,
                    "recal": o.get("recal", False),
                }
            )

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    from collections import Counter

    print(f"合并 {len(rows)} 条（缺批次 {missing}）")
    print("分组:", dict(Counter(r["group"] for r in rows)))
    print("来源:", dict(Counter("new" if r["batch"] > OLD_END else "old" for r in rows)))


if __name__ == "__main__":
    main()
