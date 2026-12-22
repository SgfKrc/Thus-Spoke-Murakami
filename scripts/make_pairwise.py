"""构造块级 pairwise 标注数据。

两种对比：
  强对比（hard）：村上（gold/tw/shi/lai）vs 非村上（hard/medium/easy）
  弱对比（soft）：村上内部，标注总分高 vs 低（学「程度的细微差别」）

输出 data/annotate/pair/pair_NNN.jsonl，每行：
  {"id","kind":"hard|soft","a":{"text","src"},"b":{"text","src"}}

agent 判断哪个更像林少华译村上，输出 {"id","winner":"a|b|tie","reason"}。
"""

from __future__ import annotations

import json
import random

import config

LABEL_PATH = config.DATA_DIR / "five_dim_labels.jsonl"
OUT_DIR = config.ROOT / "data" / "annotate" / "pair"
BATCH = 40
N_HARD = 400
N_SOFT = 400

MURAKAMI = {"gold", "silver", "lai", "tw", "shi"}
NON_MURAKAMI = {"hard", "medium", "easy"}


def total(scores: list[float]) -> float:
    return sum(scores) / 25 * 100


def main() -> None:
    rows = [json.loads(l) for l in LABEL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
        r["_total"] = total(r["scores"])

    rng = random.Random(20261128)
    mura = [r for g in MURAKAMI for r in by_group.get(g, [])]
    non = [r for g in NON_MURAKAMI for r in by_group.get(g, [])]
    print(f"村上池 {len(mura)}  非村上池 {len(non)}")

    pairs: list[dict] = []
    seen: set[tuple[str, str]] = set()

    # 强对比：村上 vs 非村上
    tries = 0
    while len([p for p in pairs if p["kind"] == "hard"]) < N_HARD and tries < N_HARD * 20:
        tries += 1
        a = rng.choice(mura)
        b = rng.choice(non)
        if a["id"] == b["id"]:
            continue
        key = (a["id"], b["id"])
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"kind": "hard", "a": a, "b": b})

    # 弱对比：村上内部，高分 vs 低分（从 gold 和 tw 里取，跨度大）
    pool = by_group.get("gold", []) + by_group.get("tw", [])
    pool.sort(key=lambda r: r["_total"])
    lo = pool[: len(pool) // 4]
    hi = pool[-len(pool) // 4 :]
    tries = 0
    while len([p for p in pairs if p["kind"] == "soft"]) < N_SOFT and tries < N_SOFT * 20:
        tries += 1
        a = rng.choice(hi)
        b = rng.choice(lo)
        if a["id"] == b["id"]:
            continue
        key = (a["id"], b["id"])
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"kind": "soft", "a": a, "b": b})

    rng.shuffle(pairs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n_batches = 0
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i : i + BATCH]
        no = i // BATCH + 1
        with (OUT_DIR / f"pair_{no:03d}.jsonl").open("w", encoding="utf-8") as f:
            for j, p in enumerate(chunk):
                f.write(
                    json.dumps(
                        {
                            "id": f"p{no:03d}-{j:02d}",
                            "kind": p["kind"],
                            "a": p["a"]["text"],
                            "b": p["b"]["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        n_batches += 1

    print(f"生成 {len(pairs)} 对（hard {N_HARD} / soft {N_SOFT}）→ {n_batches} 批")


if __name__ == "__main__":
    main()
