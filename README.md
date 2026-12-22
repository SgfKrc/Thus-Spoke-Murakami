<p align="center">
  <img src="assets/cover.svg" width="400" alt="村上春树如是说 — 封面" />
</p>

<h1 align="center">村上春树如是说</h1>

<p align="center"><em>Thus Spoke Murakami</em><br/>
村上春树中译本 · 五维风格判别器（五维画像 / 块级排序 / 风格检索）</p>

---

一个只做判别、不做生成的文体模型：给它一段中文，它回答两件事——**有多像村上春树作品的中文译本**，以及**五个维度里哪一维像、哪一维不像**。

名字借自尼采的《查拉图斯特拉如是说》（*Also sprach Zarathustra*）：只不过这一次「如是说」的不是先知，而是一个只会打分、不会写作的判别模型。封面参考了村上作品中文版的日式书封，用构成主义的语言重画。

## 它解决什么问题

单一分数只能说「像 / 不像」，说不出混合风里**哪一部分**像。比如「叙事语气像村上、用词更口语、翻译腔很淡」——这种判断需要五个维度才能表达：

| 维度 | 在看什么 | 高分的样子 | 低分的样子 |
|---|---|---|---|
| 句式节奏 | 断句是否干脆、句长有没有呼吸感 | 短句多、长短交错 | 长句堆砌、碎片化短段 |
| 用词 | 口语与书面是否混得自然 | 带适度翻译腔词（固然/委实/晓得），不拗口 | 网文腔、公文腔 |
| 叙事语气 | 叙述者的位置 | 第一人称内省、疏离、冷静旁白 | 情节推进、爽感、说教 |
| 翻译腔 | 日式句法残留的浓度 | 固然…却…/较之…/是…的，但流畅 | 纯中文口语；或生硬到读不懂 |
| 意象处理 | 物象是否具体且带着情绪 | 咖啡、香烟、雨、海、猫 | 空泛抽象、功能性道具 |

## 四个模型

都是 12 层 768 维的 `chinese-roberta-wwm-ext`，同一个 backbone、四种用途：

| 模型 | 用途 | 关键指标 |
|---|---|---|
| `roberta-murakami` | 二分类：是不是村上译文 | AUC **0.9951** |
| `roberta-five-dim-v4` | 五维画像（0–5 分） | MAE **0.483** / Spearman **0.830** |
| `roberta-pairwise` | 块级「村上度」排序 | pairwise acc **0.842** |
| `roberta-retrieval` | 风格向量检索（跨作品） | Recall@10 **0.977** / 分离 AUC **0.972** |

## 快速开始

```bash
python -m pip install -r requirements.txt

# 模型权重从 Releases 下载解压到 models/；训练数据不随仓库分发（见「数据边界」）
python -m eval.score_five_dim --file your_text.txt
python -m eval.score_five_dim --dir example          # 整个目录
python -m eval.score_five_dim --groups               # 各类基准的画像
```

输出长这样（`--file`，下面这段是一段 318 块的现代小说）：

```text
文件：your_text.txt
块数：318

维度           得分     vs 村上     vs 你的风格
句式         2.51     -0.87       -0.23
用词         3.54     -0.50       -0.09
叙事         3.81     -0.13       -0.16
翻译腔        3.21     -1.02       +0.14
意象         4.45     +0.64       -0.05
```

「vs 村上」是相对 1,992 块村上译本基准（林少华、赖明珠、施小炜、台版）的差值；「vs 你的风格」是相对 300 块示例旧作基准（`user` 组）的差值。这些基准由 `scripts/build_baselines.py` 从标注数据算出，不是模型预测。

五维的区分度长这样（`--groups`，测试集样本）：

| 组 | 句式 | 用词 | 叙事 | 翻译腔 | 意象 |
|---|---|---|---|---|---|
| 村上译本（murakami） | 3.38 | 4.04 | 3.94 | **4.23** | 3.81 |
| 东野/川端等中译（hard） | 3.15 | 3.12 | **2.07** | 3.06 | 2.28 |
| 中文网文（easy） | 1.70 | 1.54 | 1.06 | 1.09 | 1.11 |

东野和村上共享翻译腔层（3.06 vs 4.23），差异主要在叙事（2.07 vs 3.94）——这个观察是项目主要的判别依据之一。

## 目录

```
├── assets/cover.svg        封面（构成主义 × 日式书封）
├── config.py               路径、语料分组与权重、超参
├── data/                   清洗、切块、建数据集、对比对构造
├── train/                  二分类 / 五维 / 排序 / 检索的训练脚本
├── eval/                   评估、五维打分、章级打分、检索评估
├── scripts/                标注批次、校准、合并、基准
├── example/                示例文本（本地，不入库）
├── models/                 已训模型（解压 Release 包，不入库）
└── docs/
    ├── MODELS.md           模型卡：加载方式、训练数据、已知局限
    ├── RETRIEVAL_DESIGN.md 排序 + 检索联合训练设计
    └── ANNOTATE_PROMPT.md  五维标注指令
```

`docs/RETRIEVAL_DESIGN.md` 与 `docs/ANNOTATE_PROMPT.md` 记录了检索训练方案与五维标注口径。

## 数据边界

仓库只包含**代码与文档**。以下内容因为体积或版权原因留在本地、不入 git：

- `models/`：约 2.9 GB 的模型权重——发布在 [Releases](https://github.com/SgfKrc/Thus-Spoke-Murakami/releases)（4 个包各约 410 MB），加载方式与已知局限见 [`docs/MODELS.md`](docs/MODELS.md)
- `data/out/`：训练 / 验证 / 测试集、五维标注（4,882 条）、对比对——都含原文节选
- `data/annotate/`：标注批次及其输出
- `example/`：示例作品原文

原始语料来自本地书库（约 1,461 个文件 / 5.5 GB；路径由环境变量 `NOVEL_ROOT` 指定，默认 `data/novels`，不入库）：村上中译按译者分 `gold / silver / lai / tw / shi` 五组，负样本按难度分 `easy / medium / hard` 三档。语料与译文版权属于原作者与译者，本项目仅作个人研究用途，不分发任何原文。

## 怎么训

先让 `NOVEL_ROOT` 指向本地书库（默认 `data/novels`），把示例文本放进 `example/`：

```bash
export NOVEL_ROOT=/path/to/novels        # PowerShell: $env:NOVEL_ROOT="D:\novels"
python -m data.build_dataset                       # 建二分类数据集（负样本池会缓存）
python -m train.train_classifier                   # 二分类
python -m train.train_five_dim_v2 --out models/roberta-five-dim-v4
python -m train.train_pairwise                     # 排序（800 对）
python -m data.build_contrastive                   # 构造对比对（3,500 对）
python -m train.train_retrieval                    # 风格检索
python -m eval.score_chapters --dir example --out chapters_v4.md
```

## License

本项目采用 **MIT + NO CLAUDE License（MITNC-1.0）**，全文见 [LICENSE](LICENSE)，模板来自 [the-shop/mitnc](https://github.com/the-shop/mitnc)。

- 对 **Excluded Party 之外**的任何人，条款与 MIT 同样宽松：可自由使用、复制、修改、合并、发布、分发、再许可和销售
- **Excluded Party 指 Anthropic, PBC** 及其关联方、代理与任何代表其行事的自动化系统；本许可不授予 Anthropic 使用本项目（含权重、数据集、基准等）的任何权利
- 再分发或衍生作品必须保留本许可与 Section 2（No Claude Exclusion）
- 由于排除了特定实体，这不是 OSI 定义下的开源许可证，属于 source-available 许可
