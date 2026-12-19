"""Stage-specific text normalization for READ and REFLECT.

Candidate deduplication, acoustic scoring, LM scoring and evaluation use
different text conventions. Keep optional model and language dependencies lazy.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable
from functools import lru_cache


def nbest_candidates(text: str) -> str:
    """Build a Whisper deduplication key without changing the returned transcript."""
    text = re.sub(r"<\|\d+(?:\.\d+)?\|>", "", text)
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(char for char in text if not unicodedata.category(char).startswith("P"))
    return " ".join(text.split())


# HyPoradise candidate preprocessing for READ.
_NUMBER = re.compile(r"[-+]?\d*\.?\d+|\d+%?")


@lru_cache(maxsize=1)
def _hyporadise_normalizer():
    from eval.vendor.hyporadise_normalizers.english import EnglishTextNormalizer

    return EnglishTextNormalizer()


def lm(text: str, lang: str = "en") -> str:
    """Normalize ASR style (casing/punctuation) so Whisper & NeMo/Omni are scored fairly by LM."""
    if not text:
        return ""
    if lang == "zh-en":
        # Keep Chinese chars, ASCII alphanumerics, apostrophes, and single spaces
        cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9'\s]", " ", text)
        return re.sub(r"\s+", " ", cleaned).strip().lower()
    # English: lowercase, keep letters/digits/apostrophes
    cleaned = re.sub(r"[^A-Za-z0-9'\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


# WER and mixed-language evaluation.
_MER_TOKEN = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+(?:'[a-z0-9]+)*")


def _mer_text(text: str) -> str:
    # Mask unknowns without shifting the character offsets used for alignment.
    return unicodedata.normalize("NFKC", text).replace("<unk>", " " * len("<unk>")).lower()


def alignment_ranges(text: str, language: str) -> list[tuple[int, int]]:
    """Return source character ranges before mapping words to acoustic frames."""
    if language == "en":
        # Whisper can expand or merge words. Keep source boundaries for timing.
        return [m.span() for m in re.finditer(r"\S+", text)]

    cleaned = _mer_text(text)
    matches = _MER_TOKEN.finditer(cleaned)
    if unicodedata.is_normalized("NFKC", text) and len(cleaned) == len(text):
        return [m.span() for m in matches]

    # Prefix lengths account for compatibility expansions and combining marks.
    offsets = [len(_mer_text(text[:i])) for i in range(len(text) + 1)]
    return [
        (bisect_right(offsets, m.start()) - 1, bisect_right(offsets, m.end() - 1))
        for m in matches
    ]


@lru_cache(maxsize=1)
def wer_normalizer():
    """Whisper English normalization used by the WER metric."""
    from whisper.normalizers import EnglishTextNormalizer

    return EnglishTextNormalizer()


@lru_cache(maxsize=16384)
def wer(text: str, language: str = "en") -> tuple[str, ...]:
    """Return English words for WER or Chinese characters and Latin words for MER."""
    if language == "en":
        return tuple(wer_normalizer()(text.replace("<unk>", " ").replace(" '", "'")).split())
    return tuple(_MER_TOKEN.findall(_mer_text(text)))


# CosyVoice2 pre-normalization hook and text frontend.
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

    @staticmethod
    def pre_normalize(text: str, language: str = "en") -> str:
        """Apply optional Table 1 preprocessing before the standard frontend."""
        if language != "en":
            cleaned = " ".join(unicodedata.normalize("NFKC", text).split())
            return cleaned or "<UNK>"
        from num2words import num2words

        normalized = _hyporadise_normalizer()(text)
        try:
            spoken = _NUMBER.sub(lambda match: num2words(match.group()), normalized)
            normalized = spoken.replace("%", " percent")
        except (ArithmeticError, ValueError, TypeError, NotImplementedError):
            pass
        return normalized or "<UNK>"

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
