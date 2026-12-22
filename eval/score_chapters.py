"""章级打分：把作品按章节切开，每章聚合五维分数，输出章级表格。

用法：
    python -m eval.score_chapters --file example/sample.txt
    python -m eval.score_chapters --dir example --out chapters.md

输出每章：块数 / 五维均值 / 村上度（五维总分）/ 与基准的差值。
短章（块数 < 3）标注为统计不稳。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

config_mod = __import__("config")
from data.ingest import clean_text, read_text, split_blocks
from eval.score_five_dim import load, score

DIMS = ["句式", "用词", "叙事", "翻译腔", "意象"]
CHAPTER_RE = re.compile(r"^(第[一二三四五六七八九十百千零〇0-9]+[章节卷回篇部])\s*.{0,40}$")


def split_chapters(text: str) -> list[tuple[str, str]]:
    """按「第X章/卷」切分；无标记时整篇作为一章。"""
    lines = text.splitlines()
    chapters: list[tuple[str, list[str]]] = []
    cur_title = "（开篇）"
    cur: list[str] = []
    for line in lines:
        s = line.strip()
        if CHAPTER_RE.match(s) and len(s) <= 50:
            if cur:
                chapters.append((cur_title, cur))
            cur_title, cur = s, []
        else:
            cur.append(line)
    if cur:
        chapters.append((cur_title, cur))
    return [(t, "\n".join(ls)) for t, ls in chapters if "\n".join(ls).strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="")
    ap.add_argument("--dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-blocks", type=int, default=1, help="块数少于此的章节标不稳")
    args = ap.parse_args()

    files: list[Path] = []
    if args.file:
        files = [Path(args.file)]
    elif args.dir:
        files = sorted(Path(args.dir).glob("*.txt"))
    if not files:
        print("用 --file 或 --dir")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load(device)
    baselines = json.loads((config_mod.DATA_DIR / "baselines.json").read_text(encoding="utf-8"))
    mur = baselines.get("murakami", {}).get("mean")

    lines_out: list[str] = []
    for path in files:
        text = clean_text(read_text(path))
        chapters = split_chapters(text)
        if not chapters:
            continue
        rows: list[tuple[str, int, np.ndarray, float]] = []
        for title, body in chapters:
            blocks = split_blocks(body)
            if not blocks:
                continue
            sc = score(model, tok, blocks, device)
            rows.append((title, len(blocks), sc.mean(0), float(np.clip(sc, 0, 5).mean())))

        lines_out.append(f"\n## {path.stem}\n")
        head = f"{'章节':42s} {'块':>3}  " + "  ".join(f"{d:>5s}" for d in DIMS) + "   村上度"
        if mur:
            head += "  Δ村上度"
        lines_out.append(head)
        lines_out.append("-" * len(head))
        for title, n, m, _ in rows:
            total = float(m.sum() / 25 * 100)
            flag = " ⚠" if n < args.min_blocks else ""
            line = f"{title[:40]:42s} {n:>3}  " + "  ".join(f"{x:5.2f}" for x in m) + f"   {total:5.1f}{flag}"
            if mur:
                base_total = sum(mur) / 25 * 100
                line += f"   {total - base_total:+6.1f}"
            lines_out.append(line)

    out = "\n".join(lines_out)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
        print(f"写入 {args.out}")
    else:
        print(out)


if __name__ == "__main__":
    main()
