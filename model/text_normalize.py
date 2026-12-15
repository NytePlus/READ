"""Text normalization interface and CosyVoice2 text frontend for READ scoring.

Two-stage text preparation before CosyVoice2 tokenization:
1. Pre-normalization hook (`text_normalizer`): placeholder interface for
   dataset/ASR-level `*_prenormed` rules (defaults to identity until defined).
2. CosyVoice2 `text_frontend=True`: mirrors official CosyVoice2
   `CosyVoiceFrontEnd.text_normalize(..., text_frontend=True)` without using
   Whisper text normalizers.
"""

from __future__ import annotations

import re
from collections.abc import Callable

TextNormalizer = Callable[[str], str]

_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]+")
_ZH_TRAILING_COMMA_RE = re.compile(r"[，,、]+$")
_ZH_TERMINAL_PUNCT = frozenset(("。", "？", "！", "；", "：", "、", ".", "?", "!", ";"))
_EN_TERMINAL_PUNCT = frozenset((".", "?", "!", ";", ":"))


def identity_normalizer(text: str) -> str:
    """Default no-op pre-normalizer hook (to be replaced with `*_prenormed` rules)."""
    return text


def contains_chinese(text: str) -> bool:
    return bool(_CHINESE_CHAR_RE.search(text))


def replace_corner_mark(text: str) -> str:
    return text.replace("²", "平方").replace("³", "立方")


def remove_bracket(text: str) -> str:
    return (
        text.replace("（", "")
        .replace("）", "")
        .replace("【", "")
        .replace("】", "")
        .replace("`", "")
        .replace("——", " ")
    )


def replace_blank(text: str) -> str:
    """Remove spaces adjacent to non-ASCII characters (CosyVoice2 frontend rule)."""
    out: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch == " ":
            if (
                0 < i < n - 1
                and text[i - 1].isascii()
                and text[i - 1] != " "
                and text[i + 1].isascii()
                and text[i + 1] != " "
            ):
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def spell_out_number(text: str, inflect_parser) -> str:
    if inflect_parser is None:
        return text
    out: list[str] = []
    start: int | None = None
    for i, ch in enumerate(text):
        if not ch.isdigit():
            if start is not None:
                out.append(inflect_parser.number_to_words(text[start:i]))
                start = None
            out.append(ch)
        elif start is None:
            start = i
    if start is not None:
        out.append(inflect_parser.number_to_words(text[start:]))
    return "".join(out)


class CosyVoiceTextFrontend:
    """Official CosyVoice2 text frontend (`text_frontend=True`) normalization.

    Uses optional `wetext` / `tn` / `inflect` backends when installed, and
    always applies CosyVoice2's official punctuation/whitespace rules.
    """

    def __init__(self) -> None:
        self._zh_tn = None
        self._en_tn = None
        self._inflect = None

        try:
            from wetext import Normalizer as ZhNormalizer  # type: ignore

            self._zh_tn = ZhNormalizer(remove_erhua=False)
        except Exception:
            try:
                from tn.chinese.normalizer import Normalizer as ZhNormalizer  # type: ignore

                self._zh_tn = ZhNormalizer(remove_erhua=False)
            except Exception:
                self._zh_tn = None

        try:
            from tn.english.normalizer import Normalizer as EnNormalizer  # type: ignore

            self._en_tn = EnNormalizer()
        except Exception:
            self._en_tn = None

        try:
            import inflect  # type: ignore

            self._inflect = inflect.engine()
        except Exception:
            self._inflect = None

    def normalize(self, text: str) -> str:
        """Apply CosyVoice2 frontend text normalization without splitting."""
        text = text.strip()
        if not text:
            return ""
        if contains_chinese(text):
            if self._zh_tn is not None:
                text = self._zh_tn.normalize(text)
            text = text.replace("\n", "")
            text = replace_blank(text)
            text = replace_corner_mark(text)
            text = text.replace(".", "。")
            text = text.replace(" - ", "，")
            text = remove_bracket(text)
            text = _ZH_TRAILING_COMMA_RE.sub("。", text)
            if text and text[-1] not in _ZH_TERMINAL_PUNCT:
                text += "。"
        else:
            if self._en_tn is not None:
                text = self._en_tn.normalize(text)
            text = spell_out_number(text, self._inflect)
            if text and text[-1] not in _EN_TERMINAL_PUNCT:
                text += "."
        return text
