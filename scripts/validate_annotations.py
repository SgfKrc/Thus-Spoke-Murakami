"""校验标注输出：行数、id、scores、reasons。

用法：python -m scripts.validate_annotations [--start 1 --end 44]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import config

ANN = config.ROOT / "data" / "annotate"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=44)
    args = ap.parse_args()

    total_in = total_out = bad = 0
    problems: list[str] = []

    for no in range(args.start, args.end + 1):
        src = ANN / f"batch_{no:03d}.jsonl"
        out = ANN / "out" / f"batch_{no:03d}.jsonl"
        if not src.exists():
            continue
        rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
        total_in += len(rows)
        if not out.exists():
            problems.append(f"batch_{no:03d}: 输出缺失")
            continue
        outs = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
        total_out += len(outs)
        if len(outs) != len(rows):
            problems.append(f"batch_{no:03d}: 行数 {len(outs)} != {len(rows)}")
            bad += 1
            continue
        id_map = {r["id"]: r for r in rows}
        for o in outs:
            oid = o.get("id")
            if oid not in id_map:
                problems.append(f"batch_{no:03d}: 未知 id {oid}")
                bad += 1
                continue
            sc = o.get("scores", [])
            if len(sc) != 5 or not all(isinstance(x, int) and 0 <= x <= 5 for x in sc):
                problems.append(f"batch_{no:03d}: {oid} scores 非法 {sc}")
                bad += 1
            rs = o.get("reasons", [])
            if len(rs) != 5:
                problems.append(f"batch_{no:03d}: {oid} reasons 数量 {len(rs)}")
                bad += 1

    print(f"输入 {total_in} 条，输出 {total_out} 条，问题 {bad} 处")
    for p in problems[:30]:
        print("  ", p)
    if len(problems) > 30:
        print(f"  ... 另有 {len(problems) - 30} 处")


if __name__ == "__main__":
    main()
