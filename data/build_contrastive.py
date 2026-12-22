"""构造对比学习数据 v2：跨作品正对 / 跨类负对 / 难负对。

相对 v1 的关键改动：正对必须是**不同作品**（src 不同），且 70% 跨组
（gold vs tw，学「跨译者、同风格」），只留 30% 同组不同书。
理由：v1 用同组正对，同书样本太容易，对比学习学不到东西。

来源：data/out/five_dim_labels.jsonl（2200 条，带 group / src / 五维标注）
输出：data/out/contrastive_pairs.jsonl
"""

from __future__ import annotations

import json
import math
import random

import config

LABEL_PATH = config.DATA_DIR / "five_dim_labels.jsonl"
OUT = config.DATA_DIR / "contrastive_pairs.jsonl"

MURAKAMI = ["gold", "silver", "lai", "tw", "shi"]
NON = ["hard", "medium", "easy"]

N_POS = 1600
N_NEG = 1000
N_HARD_NEG = 400
N_CROSS_NEG = 500   # 非村上内部跨档（easy vs hard 等），学「东野 ≠ 网文」


def dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main() -> None:
    rows = [json.loads(l) for l in LABEL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)

    mura = [r for g in MURAKAMI for r in by_group.get(g, [])]
    non = [r for g in NON for r in by_group.get(g, [])]
    print(f"村上 {len(mura)} / 非村上 {len(non)}")

    rng = random.Random(20261129)
    pairs: list[dict] = []
    seen: set[tuple[str, str]] = set()

    # --- 正对：跨作品，70% 跨组 ---
    n = 0
    tries = 0
    while n < N_POS and tries < N_POS * 50:
        tries += 1
        if rng.random() < 0.7:
            g1, g2 = rng.sample([g for g in MURAKAMI if len(by_group.get(g, [])) >= 2], 2)
            a, b = rng.choice(by_group[g1]), rng.choice(by_group[g2])
        else:
            g = rng.choice([g for g in MURAKAMI if len(by_group.get(g, [])) >= 2])
            a, b = rng.sample(by_group[g], 2)
        if a["src"] == b["src"]:
            continue
        key = tuple(sorted((a["id"], b["id"])))
        if key in seen:
            continue
        seen.add(key)
        pairs.append(
            {
                "a": a["text"],
                "b": b["text"],
                "label": 1,
                "kind": "pos",
                "cross": a["group"] != b["group"],
                "dist": round(dist(a["scores"], b["scores"]), 2),
            }
        )
        n += 1
    print(f"正对 {n}（跨组 {sum(1 for p in pairs if p.get('cross'))}）")

    # --- 负对：村上 vs 非村上 ---
    n = 0
    while n < N_NEG:
        a, b = rng.choice(mura), rng.choice(non)
        key = tuple(sorted((a["id"], b["id"])))
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"a": a["text"], "b": b["text"], "label": 0, "kind": "neg", "dist": round(dist(a["scores"], b["scores"]), 2)})
        n += 1
    print(f"负对 {n}")

    # --- 难负对：hard 里五维最接近村上均值的 vs 村上系里五维最偏的 ---
    hard = by_group.get("hard", [])
    if hard:
        mura_mean = [sum(r["scores"][i] for r in mura) / len(mura) for i in range(5)]
        hard_close = sorted(hard, key=lambda r: dist(r["scores"], mura_mean))[: max(1, len(hard) // 4)]
        mura_far = sorted(mura, key=lambda r: -dist(r["scores"], mura_mean))[: max(1, len(mura) // 4)]
        n = 0
        tries = 0
        while n < N_HARD_NEG and tries < N_HARD_NEG * 50:
            tries += 1
            a, b = rng.choice(hard_close), rng.choice(mura_far)
            key = tuple(sorted((a["id"], b["id"])))
            if key in seen:
                continue
            seen.add(key)
            pairs.append({"a": a["text"], "b": b["text"], "label": 0, "kind": "hard_neg", "dist": round(dist(a["scores"], b["scores"]), 2)})
            n += 1
        print(f"难负对 {n}")

    # --- 非村上内部跨档负对：easy↔hard / easy↔medium / medium↔hard ---
    # 目的：让「东野的中译」和「中文网文」在向量空间里也分开
    n = 0
    tries = 0
    combos = [("easy", "hard"), ("easy", "medium"), ("medium", "hard")]
    while n < N_CROSS_NEG and tries < N_CROSS_NEG * 50:
        tries += 1
        g1, g2 = rng.choice(combos)
        p1, p2 = by_group.get(g1, []), by_group.get(g2, [])
        if not p1 or not p2:
            continue
        a, b = rng.choice(p1), rng.choice(p2)
        key = tuple(sorted((a["id"], b["id"])))
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"a": a["text"], "b": b["text"], "label": 0, "kind": "cross_neg", "dist": round(dist(a["scores"], b["scores"]), 2)})
        n += 1
    print(f"非村上跨档负对 {n}")

    rng.shuffle(pairs)
    with OUT.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\n总计 {len(pairs)} 对 → {OUT}")


if __name__ == "__main__":
    main()
