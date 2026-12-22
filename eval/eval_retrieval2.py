"""检索评估 v2：村上系内部跨作品检索。

关键改动：ground truth 不再是「同组」，而是「同为村上系但不同作品」。
即：给一段林译（gold），能否检索到台版/施译里风格相近的段落？
同作品的段落被排除（它们是「容易的答案」）。

另外报告「村上 vs 非村上」的检索区分度（AUC）。

用法：python -m eval.eval_retrieval2
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import config

DIR = config.ROOT / "models" / "roberta-retrieval"
MAX_LEN = 384
MURAKAMI = {"gold", "silver", "lai", "tw", "shi"}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(DIR)
    enc = AutoModel.from_pretrained(DIR).eval().to(device)
    proj = torch.nn.Linear(enc.config.hidden_size, 256).to(device)
    proj.load_state_dict(torch.load(DIR / "proj.pt", map_location=device))
    proj.eval()

    rows = [
        json.loads(l)
        for l in (config.DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    rng = np.random.default_rng(42)
    picks: list[dict] = []
    for g, rs in by.items():
        if len(rs) > 120:
            rs = [rs[i] for i in rng.choice(len(rs), 120, replace=False)]
        picks += rs

    @torch.no_grad()
    def embed(texts):
        out = []
        for i in range(0, len(texts), 64):
            b = tok(texts[i : i + 64], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            out.append(F.normalize(proj(enc(**b).last_hidden_state[:, 0]), dim=-1).cpu().numpy())
        return np.concatenate(out, 0)

    Z = embed([r["text"] for r in picks])
    groups = np.array([r["group"] for r in picks])
    srcs = np.array([r.get("work") or r.get("source", "") for r in picks])
    is_mura = np.array([g in MURAKAMI for g in groups])

    sim = Z @ Z.T
    np.fill_diagonal(sim, -1)

    # 任务 1：村上系内部跨作品检索
    idx = np.where(is_mura)[0]
    hit = 0
    rr = 0.0
    n = 0
    for i in idx:
        # 相关 = 村上系 且 不同作品
        rel = (is_mura) & (srcs != srcs[i])
        order = np.argsort(-sim[i])
        rel_sorted = rel[order]
        if rel_sorted[:10].any():
            hit += 1
        first = int(np.argmax(rel_sorted)) + 1
        rr += 1.0 / first
        n += 1
    print(f"村上系内部跨作品：n={n}  Recall@10={hit / n:.3f}  MRR={rr / n:.3f}")

    # 任务 2：村上 vs 非村上 检索区分度
    scores = []
    labels = []
    for i in range(len(picks)):
        for j in range(len(picks)):
            if i == j:
                continue
            scores.append(float(sim[i, j]))
            labels.append(1 if (is_mura[i] and is_mura[j]) else 0)
    from sklearn.metrics import roc_auc_score

    print(f"村上 vs 非村上 分离 AUC = {roc_auc_score(labels, scores):.3f}")

    # 组中心两两相似度
    gs = sorted(set(groups))
    centers = {g: Z[groups == g].mean(0) for g in gs}
    print("\n组中心余弦：")
    print("        " + "  ".join(f"{g[:6]:>6s}" for g in gs))
    for a in gs:
        print(f"{a[:6]:>6s}  " + "  ".join(f"{float(centers[a] @ centers[b]):6.2f}" for b in gs))


if __name__ == "__main__":
    main()
