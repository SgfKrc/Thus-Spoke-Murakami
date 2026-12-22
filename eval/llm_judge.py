"""LLM judge：5 维评分卡 + 理由。

对任意文本判断「像不像村上春树作品的中文译本」，输出 5 维 0-5 分与理由。
支持本地 Qwen3.5-4B（4-bit，8GB 可跑）作为后端；也可改成调用外部 API。

用法：
    python -m eval.llm_judge --sample data/out/llm_judge_sample.json --out data/out/llm_judge_result.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DIMENSIONS = [
    "句式节奏",   # 短句密度、断句干脆程度
    "用词",       # 口语/书面、翻译腔词汇（固然/委实/晓得/罢）
    "叙事语气",   # 疏离感、第一人称、内心独白、冷静旁白
    "翻译腔",     # 日式句法残留（"固然…却…""较之…""是…的"）
    "意象处理",   # 日常物象的具体程度（咖啡/香烟/音乐/猫/雨）
]

PROMPT = """你是文体评判员。判断下面这段中文是否像「村上春树作品的中文译本」（林少华、赖明珠等译本都可以）。

按 5 个维度各打 0-5 分（0=完全不像，5=非常像）：
1. 句式节奏：短句密度、断句是否干脆
2. 用词：口语还是书面、是否带翻译腔词汇（固然/委实/晓得/罢/哪）
3. 叙事语气：是否有疏离感、第一人称、内心独白
4. 翻译腔：是否有日式句法残留（「固然…却…」「较之…」「是…的」「…的关系」）
5. 意象处理：日常物象（咖啡、香烟、音乐、猫、雨）是否具体、不空泛

只输出 JSON，不要其他文字：
{"scores": [s1, s2, s3, s4, s5], "reasons": ["一句话理由1", "一句话理由2", "一句话理由3", "一句话理由4", "一句话理由5"]}

文本：
{text}
"""


def build_prompt(text: str) -> str:
    return PROMPT.replace("{text}", text)


def parse_output(raw: str) -> dict:
    """从模型输出里抠出 JSON；失败时返回空分。"""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return {"scores": [], "reasons": [], "raw": raw[:200]}
    try:
        d = json.loads(m.group(0))
        scores = [max(0, min(5, int(s))) for s in d.get("scores", [])][:5]
        return {"scores": scores, "reasons": d.get("reasons", [])[:5]}
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"scores": [], "reasons": [], "raw": raw[:200]}


def judge_local(texts: list[str], model_name: str = "Qwen/Qwen3.5-4B") -> list[dict]:
    """本地 4B 推理（4-bit）。返回每条的结果。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,
        device_map="cuda",
        load_in_4bit=True,
    ).eval()

    results: list[dict] = []
    for text in texts:
        messages = [{"role": "user", "content": build_prompt(text)}]
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        raw = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        results.append(parse_output(raw))
    return results


def total_score(scores: list[int]) -> float:
    """5 维折算成 0-100。"""
    return round(sum(scores) / 25 * 100, 1) if len(scores) == 5 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="data/out/llm_judge_sample.json")
    ap.add_argument("--out", default="data/out/llm_judge_result.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    args = ap.parse_args()

    rows = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    texts = [r["text"] for r in rows]
    results = judge_local(texts, args.model)

    with open(args.out, "w", encoding="utf-8") as f:
        for r, res in zip(rows, results):
            item = {**r, **res, "total": total_score(res.get("scores", []))}
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"[{r['i']}] {r['group']:7s} total={item['total']:5.1f} scores={res.get('scores')}")

    print(f"\n结果：{args.out}")


if __name__ == "__main__":
    main()
