"""五维弱标签：用可解释的规则给文本打 0-5 分。

维度（与 LLM judge 评分卡一致）：
  1 句式节奏   短句密度、断句干脆
  2 用词       翻译腔词汇（固然/委实/晓得/罢/哪/较之）
  3 叙事语气   第一人称内心独白（我+心理动词）为主，而非情节对话
  4 翻译腔     日式句法（是…的 / …的关系 / 固然…却 / 较之 / 在…上）
  5 意象处理   日常具象物象（咖啡/烟/酒/音乐/猫/雨/海）

规则标签有噪声，但方向对、可解释、全量秒级；用于训练多任务判别器，
再用 LLM judge 抽样校准。分数 0-5，保留一位小数。
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# 词表
# ---------------------------------------------------------------------------
TRANSLATION_WORDS = [
    "固然", "委实", "晓得", "较之", "或许", "似乎", "某种", "相当",
    "总之", "于是", "然而", "可是", "只是", "不过", "既然", "岂", "哉",
    "罢", "嘛", "呢", "吧",
]

# 日式句法模式：(正则, 权重)
JAPANESE_PATTERNS: list[tuple[str, float]] = [
    (r"固然[^。！？]{1,20}却", 2.0),
    (r"是[^。！？]{1,10}的[。！？]", 1.0),
    (r"[^。！？]{1,8}的关系", 1.5),
    (r"较之", 1.5),
    (r"在[^。！？]{1,8}上", 0.5),
    (r"[^。！？]{1,6}之中", 0.8),
    (r"所谓[^。！？]{1,10}", 0.8),
    (r"作为[^。！？]{1,10}", 0.5),
    (r"不仅[^。！？]{1,20}而且", 0.8),
]

# 内心独白标志（村上：我 + 心理/感知动词）
INNER_MONOLOGUE = [
    "我想", "我觉得", "我感到", "我大概", "我似乎", "我忽然", "我一边",
    "我知道", "我明白", "我意识到", "我记起", "我以为", "我不明白",
    "说不定", "大概", "也许", "似乎", "好像",
]

# 情节推进标志（东野/网文：动作 + 对话驱动）
PLOT_DRIVEN = [
    "说道", "问道", "喊道", "回答", "走", "跑", "冲", "拿", "抓", "看",
    "望", "听", "转身", "点头", "摇头", "伸手", "站起", "坐下",
]

CONCRETE_NOUNS = [
    "咖啡", "烟", "香烟", "酒", "威士忌", "啤酒", "音乐", "唱片", "爵士",
    "猫", "狗", "雨", "雪", "海", "河", "井", "树", "森林", "城市", "街道",
    "房间", "窗", "门", "床", "电话", "电视", "收音机", "书", "书架", "车",
    "车站", "天空", "月亮", "星星", "风", "夏天", "冬天", "夜",
]

SENT_SPLIT = re.compile(r"[。！？!?…”」』]+")
QOUTE = re.compile(r"[「『“\"]([^」』”\"]{0,2000})[」』”\"]")


def _clamp(x: float) -> float:
    return max(0.0, min(5.0, x))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]


def dim_pacing(text: str) -> float:
    """句式节奏：短句密度（平均句长 10–20 字、短句占比高 → 高分）。"""
    sents = _sentences(text)
    if not sents:
        return 0.0
    avg_len = sum(len(s) for s in sents) / len(sents)
    short_ratio = sum(1 for s in sents if len(s) <= 15) / len(sents)
    len_score = _clamp(5 - abs(avg_len - 15) / 6)
    return round(len_score * 0.4 + short_ratio * 5 * 0.6, 1)


def dim_diction(text: str) -> float:
    """用词：翻译腔词汇密度（每千字命中）。"""
    n = len(text)
    if n == 0:
        return 0.0
    hits = sum(text.count(w) for w in TRANSLATION_WORDS)
    return round(_clamp(hits / n * 1000 / 2.5), 1)


def dim_narration(text: str) -> float:
    """叙事语气：内心独白密度 vs 情节推进密度。"""
    n = len(text)
    if n == 0:
        return 0.0
    inner = sum(text.count(w) for w in INNER_MONOLOGUE) / n * 1000
    plot = sum(text.count(w) for w in PLOT_DRIVEN) / n * 1000
    # 内心独白多、情节动作少 → 高分
    score = inner / 4 - plot / 12
    return round(_clamp(score + 1.5), 1)


def dim_translationese(text: str) -> float:
    """翻译腔：日式句法模式加权命中密度。"""
    n = len(text)
    if n == 0:
        return 0.0
    hits = sum(len(re.findall(p, text)) * w for p, w in JAPANESE_PATTERNS)
    return round(_clamp(hits / n * 1000 / 1.5), 1)


def dim_imagery(text: str) -> float:
    """意象处理：日常具象名词密度。"""
    n = len(text)
    if n == 0:
        return 0.0
    hits = sum(text.count(w) for w in CONCRETE_NOUNS)
    return round(_clamp(hits / n * 1000 / 6), 1)


def label_five(text: str) -> list[float]:
    """返回五维分数 [节奏, 用词, 叙事, 翻译腔, 意象]。"""
    return [
        dim_pacing(text),
        dim_diction(text),
        dim_narration(text),
        dim_translationese(text),
        dim_imagery(text),
    ]


def total(scores: list[float]) -> float:
    """五维折 0–100。"""
    return round(sum(scores) / 25 * 100, 1)
