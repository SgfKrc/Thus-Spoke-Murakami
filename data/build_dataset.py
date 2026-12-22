"""构造 train / val / test 三份 jsonl。

正样本 = 村上中文译文（林译 + 赖译），负样本 = 本机其他小说（三档难度）。
验证集按作品留出，避免同书句子泄漏。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import config
from data.ingest import iter_file_blocks

Row = dict[str, object]


def _iter_blocks(
    path: Path,
    *,
    head_anchor: str = "",
    tail_anchor: str = "",
    head_chars: int = 0,
    tail_chars: int = 0,
    traditional: bool = False,
):
    try:
        yield from iter_file_blocks(
            path,
            trim_head_anchor=head_anchor,
            trim_tail_anchor=tail_anchor,
            trim_head=head_chars,
            trim_tail=tail_chars,
            traditional=traditional,
        )
    except OSError as exc:  # 单个文件损坏不阻塞整体
        print(f"[warn] 读取失败 {path}: {exc}")


def build_positive(rng: random.Random) -> list[Row]:
    rows: list[Row] = []
    for rel, group, translator, weight, traditional in config.MURAKAMI_WORKS:
        path = config.MURAKAMI_DIR / rel
        if not path.exists():
            print(f"[skip] 缺失：{path}")
            continue
        n = 0
        for block in _iter_blocks(
            path,
            head_anchor=config.TRIM_HEAD_ANCHORS.get(rel, ""),
            tail_anchor=config.TRIM_TAIL_ANCHORS.get(rel, ""),
            head_chars=config.TRIM_HEAD_CHARS.get(rel, 0),
            tail_chars=config.TRIM_TAIL_CHARS.get(rel, 0),
            traditional=traditional,
        ):
            rows.append(
                {
                    "text": block,
                    "label": 1,
                    "group": group,
                    "work": rel,
                    "translator": translator,
                    "weight": weight,
                }
            )
            n += 1
        print(f"[pos] {group:9s} {rel[:32]:32s} {n:5d} 块")
    return rows


def build_negative(rng: random.Random) -> list[Row]:
    """遍历负样本目录切块；结果缓存到 neg_pool.jsonl，第二次起直接读。"""
    cache = config.DATA_DIR / "neg_pool.jsonl"
    if cache.exists():
        print(f"[cache] 读负样本池 {cache}")
        return [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows: list[Row] = []
    for difficulty, dirs in config.NEGATIVE_DIRS.items():
        max_per_file = config.MAX_BLOCKS_PER_FILE.get(difficulty, 20)
        for d in dirs:
            root = config.NOVEL_ROOT / d
            if not root.exists():
                print(f"[skip] 负样本目录缺失：{root}")
                continue
            files = sorted(root.rglob("*.txt"))
            rng.shuffle(files)
            before = len(rows)
            for f in files:
                blocks = list(_iter_blocks(f))
                if not blocks:
                    continue
                rng.shuffle(blocks)
                for b in blocks[:max_per_file]:
                    rows.append(
                        {
                            "text": b,
                            "label": 0,
                            "group": difficulty,
                            "source": str(f.relative_to(config.NOVEL_ROOT)),
                            "weight": 1.0,
                        }
                    )
            print(f"[neg] {difficulty:7s} {d:28s} {len(rows) - before:6d} 块")

    write_jsonl(cache, rows)
    print(f"[cache] 负样本池已写入 {cache}")
    return rows
    return rows


def split_positive(
    rows: list[Row], rng: random.Random
) -> tuple[list[Row], list[Row], list[Row]]:
    """整本留出林译一部 + 台版一部；赖译/施译各只有一本，抽部分进测试。"""
    holdouts = {config.HOLDOUT_WORK, config.TW_HOLDOUT_WORK}
    test = [r for r in rows if r["work"] in holdouts]
    rest = [r for r in rows if r["work"] not in holdouts]

    # 赖译只有一本，抽 40%；施译抽 20%，保证测试集覆盖多种译本
    for translator, frac in (("lai", 0.4), ("shi", 0.2)):
        group = [r for r in rest if r.get("translator") == translator]
        if not group:
            continue
        n = max(1, int(len(group) * frac))
        sampled = rng.sample(group, n)
        sampled_ids = {id(r) for r in sampled}
        test.extend(sampled)
        rest = [r for r in rest if id(r) not in sampled_ids]

    works = sorted({r["work"] for r in rest})
    val_works = set(works[::10]) or ({works[0]} if works else set())
    val = [r for r in rest if r["work"] in val_works]
    train = [r for r in rest if r["work"] not in val_works]
    print(
        f"[split] 正样本 train={len(train)} val={len(val)} "
        f"test(整本留出 {config.HOLDOUT_WORK} + {config.TW_HOLDOUT_WORK} + 赖/施抽样)={len(test)}"
    )
    return train, val, test


def split_negative(rows: list[Row], rng: random.Random) -> tuple[list[Row], list[Row], list[Row]]:
    rng.shuffle(rows)
    n_val = int(len(rows) * 0.1)
    n_test = int(len(rows) * 0.1)
    val = rows[:n_val]
    test = rows[n_val : n_val + n_test]
    train = rows[n_val + n_test :]
    print(f"[split] 负样本 train={len(train)} val={len(val)} test={len(test)}")
    return train, val, test


def balance(pos: list[Row], neg: list[Row], neg_per_pos: float, rng: random.Random) -> list[Row]:
    """按 NEG_PER_POS 采样负样本，保持正样本全量。"""
    want_neg = int(len(pos) * neg_per_pos)
    if want_neg < len(neg):
        neg = rng.sample(neg, want_neg)
        print(f"[balance] 负样本降到 {len(neg)}（正样本 {len(pos)}，目标 {neg_per_pos}:1）")
    else:
        print(f"[balance] 负样本不足，全用 {len(neg)}（正样本 {len(pos)}）")
    return pos + neg


def write_jsonl(path: Path, rows: list[Row]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[out] {path}  {len(rows)} 行")


def main() -> None:
    rng = random.Random(config.SEED)

    print("=== 正样本 ===")
    pos = build_positive(rng)
    pos_train, pos_val, pos_test = split_positive(pos, rng)

    print("=== 负样本 ===")
    neg = build_negative(rng)
    neg_train, neg_val, neg_test = split_negative(neg, rng)

    # train：按比例平衡
    train = balance(pos_train, neg_train, config.NEG_PER_POS, rng)
    rng.shuffle(train)

    # val / test：保留各自全部（评估时分组统计）
    val = pos_val + neg_val
    test = pos_test + neg_test
    rng.shuffle(val)
    rng.shuffle(test)

    out = config.DATA_DIR
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "test.jsonl", test)

    # hard-only 测试集：正样本 + 只有 hard 负样本，用于看「难负样本命中」
    hard_test = [r for r in test if r["label"] == 1 or r["group"] == "hard"]
    write_jsonl(out / "test_hard.jsonl", hard_test)

    meta = {
        "pos_total": len(pos),
        "pos_train": len(pos_train),
        "pos_val": len(pos_val),
        "pos_test": len(pos_test),
        "neg_total": len(neg),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "holdout": config.HOLDOUT_WORK,
    }
    (out / "stats.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[stats] {meta}")


if __name__ == "__main__":
    main()
