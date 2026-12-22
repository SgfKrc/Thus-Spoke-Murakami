"""用 pairwise 标注训练「村上度」排序模型。

数据实况（2026-11-28 标注 800 对）：
  hard 400 对：100% 判 a（村上 vs 非村上，完全可分，信息量低）
  soft 400 对：a 311 / b 85 / tie 4（村上内部程度差异，核心信号）
  801 个段落里 338 个被复用 → 必须按段落分组划分，否则 train/val 泄漏

训练策略：
  - 损失按 kind 加权：soft 1.0 / hard 0.2
  - 按段落 hash 分组划分 train/val（同一段不跨集）
  - 随机交换 a/b 并翻转标签（消除位置偏置，hard 组 88.9% 判 a）

产出 models/roberta-pairwise/：encoder（HF 格式）+ head.pt（768→1 线性头）
用法：python -m train.train_pairwise
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config

PAIR_DIR = config.ROOT / "data" / "annotate" / "pair"
OUT_DIR = config.ROOT / "models" / "roberta-pairwise"
MAX_LEN = 384
KIND_WEIGHT = {"soft": 1.0, "hard": 0.2}
VAL_GROUP_RATIO = 0.2


def seg_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def load_pairs() -> list[dict]:
    src: dict[str, dict] = {}
    for p in sorted(PAIR_DIR.glob("pair_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                src[r["id"]] = r

    rows: list[dict] = []
    out_dir = config.ROOT / "data" / "annotate" / "out"
    for p in sorted(out_dir.glob("pair_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ann = json.loads(line)
            base = src.get(ann.get("id", ""))
            w = ann.get("winner")
            if not base or w not in ("a", "b", "tie"):
                continue
            rows.append(
                {
                    "a": base["a"],
                    "b": base["b"],
                    "winner": w,
                    "kind": base.get("kind", "soft"),
                }
            )
    return rows


def split_by_segment(rows: list[dict], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """按段落 hash 分组：同一段落只落在一侧，避免泄漏。"""
    segs = sorted({seg_id(r["a"]) for r in rows} | {seg_id(r["b"]) for r in rows})
    rng.shuffle(segs)
    val_segs = set(segs[: int(len(segs) * VAL_GROUP_RATIO)])
    train, val = [], []
    for r in rows:
        if seg_id(r["a"]) in val_segs or seg_id(r["b"]) in val_segs:
            val.append(r)
        else:
            train.append(r)
    return train, val


class PairDataset(Dataset):
    def __init__(self, rows, tok, max_len, augment: bool):
        self.items = []
        rng = random.Random(1234)
        for r in rows:
            a, b, w = r["a"], r["b"], r["winner"]
            if augment and rng.random() < 0.5:
                a, b = b, a
                w = {"a": "b", "b": "a", "tie": "tie"}[w]
            ea = tok(a, truncation=True, max_length=max_len)
            eb = tok(b, truncation=True, max_length=max_len)
            self.items.append(
                (
                    ea["input_ids"], ea["attention_mask"],
                    eb["input_ids"], eb["attention_mask"],
                    w, KIND_WEIGHT.get(r["kind"], 1.0),
                )
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, tok):
    a = tok.pad([{"input_ids": b[0], "attention_mask": b[1]} for b in batch], return_tensors="pt")
    b_ = tok.pad([{"input_ids": b[2], "attention_mask": b[3]} for b in batch], return_tensors="pt")
    labels = torch.tensor([{"a": 1.0, "b": 0.0, "tie": 0.5}[x[4]] for x in batch], dtype=torch.float)
    weights = torch.tensor([x[5] for x in batch], dtype=torch.float)
    return a, b_, labels, weights


class PairModel(torch.nn.Module):
    def __init__(self, base: str):
        super().__init__()
        enc = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, problem_type="regression")
        self.encoder = enc.bert
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, 1)
        torch.nn.init.normal_(self.head.weight, std=0.02)
        torch.nn.init.zeros_(self.head.bias)

    def score(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(cls).squeeze(-1)


def main() -> None:
    torch.manual_seed(config.SEED)
    random.seed(config.SEED)
    rows = load_pairs()
    if not rows:
        print("没有标注：先跑 scripts/make_pairwise.py，再派 agent 标注到 data/annotate/out/pair_*.jsonl")
        return

    rng = random.Random(config.SEED)
    rng.shuffle(rows)
    train_rows, val_rows = split_by_segment(rows, rng)
    print(f"总 {len(rows)} 对 → train {len(train_rows)} / val {len(val_rows)}（按段落分组）")

    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = PairModel(config.BASE_MODEL)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    train_dl = DataLoader(
        PairDataset(train_rows, tok, MAX_LEN, augment=True),
        batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate(b, tok),
    )
    val_dl = DataLoader(
        PairDataset(val_rows, tok, MAX_LEN, augment=False),
        batch_size=config.BATCH_SIZE, collate_fn=lambda b: collate(b, tok),
    )

    epochs = 5
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=0.01)
    total = len(train_dl) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * config.WARMUP_RATIO), total)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    for ep in range(epochs):
        model.train()
        tot = 0.0
        for a, b, y, w in train_dl:
            a = {k: v.to(dev) for k, v in a.items()}
            b = {k: v.to(dev) for k, v in b.items()}
            y, w = y.to(dev), w.to(dev)
            opt.zero_grad()
            with torch.amp.autocast(device_type=dev, enabled=dev == "cuda"):
                sa, sb = model.score(a["input_ids"], a["attention_mask"]), model.score(
                    b["input_ids"], b["attention_mask"]
                )
                per = F.binary_cross_entropy_with_logits(sa - sb, y, reduction="none")
                loss = (per * w).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()

        model.eval()
        correct = n = 0
        with torch.no_grad():
            for a, b, y, _ in val_dl:
                a = {k: v.to(dev) for k, v in a.items()}
                b = {k: v.to(dev) for k, v in b.items()}
                sa, sb = model.score(a["input_ids"], a["attention_mask"]), model.score(
                    b["input_ids"], b["attention_mask"]
                )
                pred = (sa > sb).float()
                acc = torch.where(y.to(dev) == 0.5, torch.full_like(pred, 0.5), (pred == y.to(dev)).float())
                correct += acc.sum().item()
                n += len(y)
        print(f"epoch {ep + 1}: loss={tot / len(train_dl):.4f}  val_acc={correct / n:.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(str(OUT_DIR))
    tok.save_pretrained(str(OUT_DIR))
    torch.save(model.head.state_dict(), OUT_DIR / "head.pt")
    print(f"[done] → {OUT_DIR}")


if __name__ == "__main__":
    main()
