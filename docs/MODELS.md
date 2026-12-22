# 模型权重

四个模型共享同一个 backbone：`hfl/chinese-roberta-wwm-ext`（12 层，768 维，102M 参数）。
所有模型输出的是**判别结果**，不生成文本。

权重以 zip 形式发布在 [Releases](https://github.com/SgfKrc/Thus-Spoke-Murakami/releases)（单个模型约 410 MB）。
每个压缩包内附 `LICENSE`（MIT + NO CLAUDE License, MITNC-1.0），解压后目录结构即下文的 `MODEL_DIR`。

| 发布包 | 目录名 | 任务 | 输出 | 指标 |
|---|---|---|---|---|
| `roberta-murakami.zip` | `roberta-murakami` | 二分类 | 0–100 的「村上译文浓度」 | AUC 0.9951 |
| `roberta-five-dim-v4.zip` | `roberta-five-dim-v4` | 五维画像 | 5 个 0–5 连续分 | MAE 0.483 / Spearman 0.830 |
| `roberta-pairwise.zip` | `roberta-pairwise` | 块级排序 | 1 个「村上度」标量 | pairwise accuracy 0.842 |
| `roberta-retrieval.zip` | `roberta-retrieval` | 风格检索 | 256 维归一化向量 | Recall@10 0.977 / 分离 AUC 0.972 |

## 加载与使用

```python
# 二分类：0-100 分（sigmoid 后 × 100），>=50 判「像」
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

d = "models/roberta-murakami"
tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForSequenceClassification.from_pretrained(d).eval()
x = tok("文本段落", truncation=True, max_length=384, return_tensors="pt")
score = torch.sigmoid(model(**x).logits.float()).item() * 100

# 五维：输出顺序 = 句式节奏 / 用词 / 叙事语气 / 翻译腔 / 意象处理（0-5）
d = "models/roberta-five-dim-v4"
tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForSequenceClassification.from_pretrained(d).eval()
x = tok("文本段落", truncation=True, max_length=384, return_tensors="pt")
scores = model(**x).logits.float().clamp(0, 5).tolist()[0]
```

排序与检索模型没有 `classifier` 头，需要自己接线性层：

```python
# pairwise：encoder + head.pt（Linear 768 -> 1）
from transformers import AutoTokenizer, AutoModel
import torch

d = "models/roberta-pairwise"
tok = AutoTokenizer.from_pretrained(d)
enc = AutoModel.from_pretrained(d).eval()
head = torch.nn.Linear(enc.config.hidden_size, 1)
head.load_state_dict(torch.load(f"{d}/head.pt", map_location="cpu"))
head.eval()

def rank_score(text):
    x = tok(text, truncation=True, max_length=384, return_tensors="pt")
    cls = enc(**x).last_hidden_state[:, 0]
    return head(cls).item()

# retrieval：encoder + proj.pt（Linear 768 -> 256），L2 归一化后做余弦检索
d = "models/roberta-retrieval"
tok = AutoTokenizer.from_pretrained(d)
enc = AutoModel.from_pretrained(d).eval()
proj = torch.nn.Linear(enc.config.hidden_size, 256)
proj.load_state_dict(torch.load(f"{d}/proj.pt", map_location="cpu"))
proj.eval()

def embed(text):
    x = tok(text, truncation=True, max_length=384, return_tensors="pt")
    cls = enc(**x).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(proj(cls), dim=-1)
```

仓库里的脚本（`eval/score_five_dim.py`、`eval/eval_retrieval2.py` 等）给出了完整用法；
五维基准在 `data/out/baselines.json`，可计算「距村上基准 ±x.xx」。

## 训练了什么

| 数据 | 规模 | 说明 |
|---|---|---|
| 村上中译正样本 | 5,632 块 | 林少华（gold 署名铁证 1,125 / silver 推断 2,001）、赖明珠 292、台湾版 1,801、施小炜 413 |
| 非村上负样本 | 23,604 块 | easy 中文网文 / medium 日轻科幻 / hard 川端、太宰、东野中译 |
| 五维人工标注 | 4,882 条 | 6 个 agent 并行标注；按「批次 × 组」均值对齐消除口径差 |
| pairwise 对比对 | 800 对 | soft（村上内部程度差）400 / hard（村上 vs 非村上）400 |
| 检索对比对 | 3,500 对 | 正对 1,600（跨作品，70% 跨译者）/ 负对 1,900（含 500 非村上跨档） |

## 已知局限

- 只判别**风格**，不判内容是否像村上（猫、井、爵士乐这些主题不在判别范围）
- 训练语料以长篇叙事为主；短篇集、随笔风格覆盖不足
- 五维的块级排序相关性不高（逐块 Spearman≈0.19），模型更擅长整部作品的均值画像；
  需要块级排序时用 `roberta-pairwise`
- 五维标签由 LLM agent 标注，绝对分存在 ±0.5 的系统性口径差（已做批次校准，但仍有噪声）
- 「村上感」基准以林少华、赖明珠、施小炜、台版合并计算；跨译者存在真实口味差异，不是 bug

## 许可

权重是 MITNC-1.0 定义的 Work 的一部分，分发、再分发或衍生作品必须保留
[MIT + NO CLAUDE License](../LICENSE)（含 Section 2 的 No Claude Exclusion）。
