"""风格检索：路径 A —— 解冻编码器，联合训练投影头。

相对 v1（冻结编码器）的改动：
  - 编码器解冻，lr 2e-5（比投影头小 5 倍）
  - batch 40（更大 in-batch negatives）
  - 正对跨作品（build_contrastive v2 保证 src 不同）

损失：正对 InfoNCE（对角线为正）+ 负对 margin hinge。
产出：models/roberta-retrieval/（encoder + proj.pt）
用法：python -m train.train_retrieval
"""

from __future__ import annotations

import json
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

import config

PAIRS = config.DATA_DIR / "contrastive_pairs.jsonl"
ENCODER_DIR = config.ROOT / "models" / "roberta-pairwise"
OUT_DIR = config.ROOT / "models" / "roberta-retrieval"
MAX_LEN = 384
TAU = 0.07
BATCH = 24
NEG_MARGIN = 0.3
EPOCHS = 6


class PairDataset(Dataset):
    def __init__(self, rows, tok):
        self.items = []
        for r in rows:
            ea = tok(r["a"], truncation=True, max_length=MAX_LEN)
            eb = tok(r["b"], truncation=True, max_length=MAX_LEN)
            self.items.append(
                (ea["input_ids"], ea["attention_mask"], eb["input_ids"], eb["attention_mask"], r["label"])
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, tok):
    a = tok.pad([{"input_ids": b[0], "attention_mask": b[1]} for b in batch], return_tensors="pt")
    b_ = tok.pad([{"input_ids": b[2], "attention_mask": b[3]} for b in batch], return_tensors="pt")
    y = torch.tensor([b[4] for b in batch], dtype=torch.float)
    return a, b_, y


class RetrievalModel(torch.nn.Module):
    def __init__(self, enc_dir):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(enc_dir)
        self.proj = torch.nn.Linear(self.encoder.config.hidden_size, 256)

    def embed(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return F.normalize(self.proj(cls), dim=-1)


def main() -> None:
    torch.manual_seed(config.SEED)
    random.seed(config.SEED)
    rows = [json.loads(l) for l in PAIRS.read_text(encoding="utf-8").splitlines() if l.strip()]
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    print(f"正对 {len(pos)} / 负对 {len(neg)}")

    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = RetrievalModel(str(ENCODER_DIR))
    model.encoder.gradient_checkpointing_enable()  # 8GB 卡上必需
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    pos_dl = DataLoader(
        PairDataset(pos, tok), batch_size=BATCH, shuffle=True, collate_fn=lambda b: collate(b, tok)
    )
    neg_dl = DataLoader(
        PairDataset(neg, tok), batch_size=BATCH, shuffle=True, collate_fn=lambda b: collate(b, tok)
    )

    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": model.proj.parameters(), "lr": 1e-4},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    for ep in range(EPOCHS):
        model.train()
        tot_pos = tot_neg = 0.0
        neg_iter = iter(neg_dl)
        for a, b, _ in pos_dl:
            a = {k: v.to(dev) for k, v in a.items()}
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.amp.autocast(device_type=dev, enabled=dev == "cuda"):
                za = model.embed(a["input_ids"], a["attention_mask"])
                zb = model.embed(b["input_ids"], b["attention_mask"])
                logits = za @ zb.T / TAU
                labels = torch.arange(len(za), device=dev)
                loss_pos = F.cross_entropy(logits, labels)

                try:
                    na, nb, _ = next(neg_iter)
                except StopIteration:
                    neg_iter = iter(neg_dl)
                    na, nb, _ = next(neg_iter)
                na = {k: v.to(dev) for k, v in na.items()}
                nb = {k: v.to(dev) for k, v in nb.items()}
                zna = model.embed(na["input_ids"], na["attention_mask"])
                znb = model.embed(nb["input_ids"], nb["attention_mask"])
                loss_neg = F.relu((zna * znb).sum(-1) - NEG_MARGIN).mean()

                loss = loss_pos + 0.5 * loss_neg

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_pos += loss_pos.item()
            tot_neg += loss_neg.item()
        print(f"epoch {ep + 1}: info_nce={tot_pos / len(pos_dl):.4f}  neg_hinge={tot_neg / len(pos_dl):.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(str(OUT_DIR))
    tok.save_pretrained(str(OUT_DIR))
    torch.save(model.proj.state_dict(), OUT_DIR / "proj.pt")
    print(f"[done] → {OUT_DIR}")


if __name__ == "__main__":
    main()
