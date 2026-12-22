"""文本摄取：编码识别、清洗、切块。

只依赖标准库，便于在无 GPU 环境下先跑数据管线。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

# ---------------------------------------------------------------------------
# 编码
# ---------------------------------------------------------------------------

def _looks_like_utf16le(raw: bytes) -> bool:
    """无 BOM 的 UTF-16LE：奇数位大量 0x00。"""
    sample = raw[:4000]
    if len(sample) < 8:
        return False
    odd_zero = sum(1 for i in range(1, len(sample), 2) if sample[i] == 0)
    return odd_zero > len(sample) // 4


def read_text(path: Path) -> str:
    """按 BOM / UTF-8 / GB18030 顺序尝试解码，失败时替换而非抛错。"""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if _looks_like_utf16le(raw):
        return raw.decode("utf-16-le", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace")


# ---------------------------------------------------------------------------
# 清洗
# ---------------------------------------------------------------------------

_AD_PATTERNS = [
    re.compile(r"\[txt80\.com\]", re.IGNORECASE),
    re.compile(r"txt80\.com", re.IGNORECASE),
    re.compile(r"「铅笔小说」"),
    re.compile(r"最新章节[^\n]{0,40}"),
    re.compile(r"手机阅读[^\n]{0,40}"),
    re.compile(r"<[a-zA-Z/][^>]{0,60}>"),          # 保守的 HTML 标签
    re.compile(r"&(?:nbsp|amp|lt|gt|quot);"),
]

# "爱下电子书"（ixdzs8）盗版站的模板：开头的 『书名/状态/简介』 与尾部广告
_IXDZS_HEAD_LINE = re.compile(r"^『[^\n]*』\s*$", re.MULTILINE)
_IXDZS_INTRO = re.compile(r"『\s*(?:內容簡介|内容简介)[:：].*?』", re.DOTALL)
_IXDZS_AD = re.compile(
    r"(?:更多電子書請訪問|更多电子书请访问|愛下電子書|爱下电子书|ixdzs8\.(?:tw|com)|=已完結=|=已完结=)[^\n]*",
    re.IGNORECASE,
)
# 站点占位/状态标记（这些文件是一行一段的网文格式，段落结构靠单换行）
_IXDZS_PLACEHOLDER = re.compile(
    r"-{4,}\s*(?:章節內容開始|章节内容开始)\s*-{4,}"
    r"|(?:內容還在處理中|内容还在处理中)[，,]?\s*(?:請|请)?\s*(?:稍後重|稍后重)?"
    r"|^\s*正文\s*$",
    re.MULTILINE,
)

# 版权页字段（施小炜版开头混入）
_BOOKINFO_LINE = re.compile(
    r"^(?:书名|書名|作者|出版社|出版时间|出版時間|ISBN|页数|頁數|定价|定價|装帧|裝幀|"
    r"开本|開本|字数|字數|版次|印次|印刷时间|印刷時間|版权|版權|出品方|责任编辑|責任編輯)"
    r"[：:][^\n]*$",
    re.MULTILINE,
)
_HTML_ENTITIES = {
    "&mdash;": "—",
    "&ldquo;": "“",
    "&rdquo;": "”",
    "&lsquo;": "‘",
    "&rsquo;": "’",
    "&middot;": "·",
    "&rarr;": "→",
    "&hellip;": "…",
    "&nbsp;": " ",
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
}


def _strip_ebook_template(text: str) -> str:
    """去掉盗版站模板、HTML 实体、站点广告、占位文本与版权页字段。"""
    text = _IXDZS_INTRO.sub("", text)
    text = _IXDZS_HEAD_LINE.sub("", text)
    for ent, ch in _HTML_ENTITIES.items():
        text = text.replace(ent, ch)
    text = _IXDZS_AD.sub("", text)
    text = _IXDZS_PLACEHOLDER.sub("", text)
    text = _BOOKINFO_LINE.sub("", text)
    return text


# 繁体 → 简体（台湾版入库前统一字形，避免模型把"繁简"当成风格特征）
try:
    import opencc as _opencc

    _CC = _opencc.OpenCC("t2s")
except ImportError:  # 未安装时退化为不转换，并在调用侧打印提示
    _CC = None


def to_simplified(text: str) -> str:
    if _CC is None:
        return text
    return _CC.convert(text)


def has_opencc() -> bool:
    return _CC is not None


def clean_text(text: str) -> str:
    """去站点广告、HTML 残片、盗版站模板，统一空白。"""
    text = _strip_ebook_template(text)
    for pat in _AD_PATTERNS:
        text = pat.sub("", text)
    text = text.replace("\u3000", " ")          # 全角空格
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 段落 / 标题 / 对话
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十百千零〇0-9]{1,8}[章节回卷篇部]"
    r"|Chapter\s*\d+"
    r"|\d{1,3}"
    r"|【[^】]{1,30}】"
    r"|《[^》]{1,30}》"
    r"|(?:序|前言|后记|译序|译者的话|译后记|尾声|附录)"
    r")\s*$"
)

_DIALOG_RE = re.compile(r"[「『“\"]([^」』”\"]{0,2000})[」』”\"]")


def dialog_ratio(text: str) -> float:
    """引号内文本占全文的比例。"""
    total = len(text)
    if total == 0:
        return 0.0
    inside = sum(len(m) for m in _DIALOG_RE.findall(text))
    return inside / total


def _paragraphs(text: str) -> list[str]:
    """按空行切段；大段再按单换行细分（兼容网文单换行格式）。"""
    blocks = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(blocks) <= 1:
        return [p.strip() for p in text.splitlines() if p.strip()]
    out: list[str] = []
    for b in blocks:
        if len(b) > 1200:  # 单个"段落"过长，说明它其实是多行正文
            out.extend(p.strip() for p in b.splitlines() if p.strip())
        else:
            out.append(b)
    return out


def _is_heading(para: str) -> bool:
    return bool(_HEADING_RE.match(para)) or len(para) <= 6


def _accept_block(block: str) -> bool:
    n = len(block)
    if n < 200 or n > 1200:
        return False
    if dialog_ratio(block) > 0.70:
        return False
    return True


# ---------------------------------------------------------------------------
# 切块
# ---------------------------------------------------------------------------

def split_blocks(
    text: str,
    *,
    min_chars: int = 200,
    max_chars: int = 800,
    target_lo: int = 300,
    target_hi: int = 500,
    max_dialog_ratio: float = 0.70,
) -> list[str]:
    """按段落累积成 300–500 字的块，丢弃过短/过长/对话过密的块。"""
    blocks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for para in _paragraphs(text):
        if _is_heading(para):
            continue
        if len(para) > max_chars:
            para = para[:max_chars]
        buf.append(para)
        buf_len += len(para)
        if buf_len >= target_hi:
            cand = "\n".join(buf)
            if _accept_block(cand) and dialog_ratio(cand) <= max_dialog_ratio:
                blocks.append(cand)
            buf, buf_len = [], 0

    if buf:
        cand = "\n".join(buf)
        if _accept_block(cand) and dialog_ratio(cand) <= max_dialog_ratio:
            blocks.append(cand)

    return blocks


def iter_file_blocks(
    path: Path,
    *,
    trim_head_anchor: str = "",
    trim_tail_anchor: str = "",
    trim_head: int = 0,
    trim_tail: int = 0,
    traditional: bool = False,
) -> Iterator[str]:
    """读完一个文件、切掉首尾非正文、产出块。

    锚点优先于字符数：head 锚点取第一次出现处及其后，tail 锚点取最后一次出现处之前。
    锚点找不到时回退到 trim_head / trim_tail 字符数。
    traditional=True 时先做繁转简（统一字形，避免模型把繁简当成风格信号）。
    """
    text = clean_text(read_text(path))
    if traditional:
        text = to_simplified(text)

    if trim_head_anchor:
        pos = text.find(trim_head_anchor)
        if pos >= 0:
            text = text[pos:]
        elif trim_head:
            text = text[trim_head:]
    elif trim_head:
        text = text[trim_head:]

    if trim_tail_anchor:
        pos = text.rfind(trim_tail_anchor)
        if pos >= 0:
            text = text[:pos]
        elif trim_tail:
            text = text[:-trim_tail] if trim_tail < len(text) else ""
    elif trim_tail:
        text = text[:-trim_tail] if trim_tail < len(text) else ""

    yield from split_blocks(text)


# ---------------------------------------------------------------------------
# 统计辅助
# ---------------------------------------------------------------------------

def text_stats(path: Path) -> dict[str, int | float]:
    """单个文件的字符/块统计，供盘点脚本使用。"""
    text = clean_text(read_text(path))
    blocks = split_blocks(text)
    return {
        "chars": len(text),
        "blocks": len(blocks),
        "avg_block": round(sum(map(len, blocks)) / len(blocks), 1) if blocks else 0.0,
    }
