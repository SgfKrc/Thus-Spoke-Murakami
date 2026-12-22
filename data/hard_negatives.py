"""难负样本专项抽取：按作者分组，供评估细分「judge 对日本文学中译的区分度」。

不参与训练集构造（build_dataset.py 已按难度档统一处理），只生成评估用的
按作者分组的测试块，避免训练/评估口径混淆。
"""

from __future__ import annotations

import json
from pathlib import Path

import config
from data.build_dataset import _iter_blocks, write_jsonl


def main() -> None:
    out = config.DATA_DIR / "hard_by_author.jsonl"
    rows: list[dict[str, object]] = []
    for d in config.NEGATIVE_DIRS["hard"]:
        root = config.NOVEL_ROOT / d
        if not root.exists():
            print(f"[skip] {root}")
            continue
        author = Path(d).name
        n = 0
        for f in sorted(root.rglob("*.txt")):
            for block in _iter_blocks(f):
                rows.append(
                    {
                        "text": block,
                        "label": 0,
                        "group": "hard",
                        "author": author,
                        "source": str(f.relative_to(config.NOVEL_ROOT)),
                    }
                )
                n += 1
        print(f"[hard] {author:12s} {n:5d} 块")
    write_jsonl(out, rows)


if __name__ == "__main__":
    main()
