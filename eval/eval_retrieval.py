"""检索评估：Recall@K / MRR / 跨组分离度。

用 data/out/test.jsonl 的样本（带 group），编码后按最近邻检索，
同组视为相关。

用法：python -m eval.eval_retrieval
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
    # 每类最多取 150 条，控制矩阵大小
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    rng = np.random.default_rng(42)
    picks: list[dict] = []
    for g, rs in by.items():
        if len(rs) > 150:
            rs = [rs[i] for i in rng.choice(len(rs), 150, replace=False)]
        picks += rs
    print(f"评估样本 {len(picks)} 条，组：{ {g: len(v) for g, v in by.items()} }")

    @torch.no_grad()
    def embed(texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 64):
            enc_in = tok(texts[i : i + 64], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            cls = enc(**enc_in).last_hidden_state[:, 0]
            out.append(F.normalize(proj(cls), dim=-1).cpu().numpy())
        return np.concatenate(out, 0)

    Z = embed([r["text"] for r in picks])
    labels = np.array([r["group"] for r in picks])
    sim = Z @ Z.T
    np.fill_diagonal(sim, -1)

    # Recall@K / MRR：同组视为相关
    K = 10
    hits = 0
    rr = 0.0
    n = len(picks)
    for i in range(n):
        order = np.argsort(-sim[i])
        rel = labels[order] == labels[i]
        if rel[:K].any():
            hits += 1
        first = np.argmax(rel) + 1
        rr += 1.0 / first
    print(f"Recall@{K} = {hits / n:.3f}")
    print(f"MRR       = {rr / n:.3f}")

    # 组中心分离度
    groups = sorted(set(labels))
    centers = {g: Z[labels == g].mean(0) for g in groups}
    print("\n组中心余弦相似度：")
    print("        " + "  ".join(f"{g[:6]:>6s}" for g in groups))
    for a in groups:
        line = f"{a[:6]:>6s}  " + "  ".join(f"{float(centers[a] @ centers[b]):6.2f}" for b in groups)
        print(line)


if __name__ == "__main__":
    main()
