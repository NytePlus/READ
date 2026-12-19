"""生成同音同调候选，构造替换样本，并统计局部 READ 分数。

同音词候选来自本地的开源中文通用词表，以及 ``pypinyin``、``wordfreq``
和 ``jieba`` 词表；词频来自 ``wordfreq.zipf_frequency(word, "zh")``。
``pypinyin`` 只负责判断逐字拼音和声调是否完全一致，不提供词频。

``tongyin_freq(word, version=1)`` 的定义是：

    zipf_to_freq(zipf_frequency(word, "zh")) / sum(
        zipf_to_freq(zipf_frequency(peer, "zh"))
        for peer in all_same_tone_words
    )

分母包含 ``word`` 自身。候选是否属于真正的语义异类，不能仅凭拼音和
词频自动判断，仍需结合上下文人工复核。

``version=1`` 支持任意长度的中文词，并按词长懒加载同长度词表；这使
候选生成器可以对分词结果中的每个词都实际尝试查询，而非依赖硬编码词对。

``version=2`` 不依赖词表：它只用于二字词，取原词两个位置各自的带调拼音，枚举
``pypinyin`` 单字库中对应读音的全部汉字，并对两个汉字集合做笛卡尔积。
因此分母包含无意义二字串，例如 ``股价`` 的分母也包含 ``古价``、
``古架`` 等。两个版本都通过 OpenCC ``t2s`` 排除繁体形式。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import jieba
import numpy as np
from opencc import OpenCC
from pypinyin import Style, pinyin
from pypinyin.pinyin_dict import pinyin_dict
from pypinyin.phrases_dict import phrases_dict
from scipy import stats
from wordfreq import iter_wordlist, zipf_frequency, zipf_to_freq


_CHINESE_WORD = re.compile(r"^[\u4e00-\u9fff]+$")
_MODERN_CHINESE_WORDS = (
    Path(__file__).with_name("lexicons") / "modern_chinese_dictionary_words.txt"
)
_GENERAL_CHINESE_WORDS = (
    Path(__file__).with_name("lexicons") / "mapull_general_chinese_words.txt"
)
_T2S = OpenCC("t2s")


class Tongyinci(TypedDict):
    """一个同音候选及其 Zipf 排序信息。"""

    word: str
    pinyin_tone: str
    zipf_frequency: float
    tongyin_frequency: float
    cumulative_frequency_ratio: float


@lru_cache(maxsize=None)
def _tone_key(word: str) -> tuple[str, ...]:
    """返回逐字带数字声调的拼音键，例如 ``海报`` -> ``hai3 bao4``。"""

    return tuple(item[0] for item in pinyin(word, style=Style.TONE3, heteronym=False, strict=True, neutral_tone_with_five=True))


@lru_cache(maxsize=None)
def _is_simplified_text(text: str) -> bool:
    """判断文本是否已经处于 OpenCC 的简体输出形式。"""

    return _T2S.convert(text) == text


@lru_cache(maxsize=None)
def _phrase_vocabulary(length: int = 2) -> tuple[str, ...]:
    """合并现代汉语词典、pypinyin、wordfreq 和 jieba 的同长度中文词表。"""

    words = {
        word
        for word in phrases_dict
        if len(word) == length and _CHINESE_WORD.fullmatch(word)
    }
    words.update(
        word
        for word in iter_wordlist("zh")
        if len(word) == length and _CHINESE_WORD.fullmatch(word)
    )
    if _MODERN_CHINESE_WORDS.exists():
        words.update(
            word.strip()
            for word in _MODERN_CHINESE_WORDS.read_text(encoding="utf-8").splitlines()
            if len(word.strip()) == length and _CHINESE_WORD.fullmatch(word.strip())
        )
    if _GENERAL_CHINESE_WORDS.exists():
        words.update(
            word.strip()
            for word in _GENERAL_CHINESE_WORDS.read_text(encoding="utf-8").splitlines()
            if len(word.strip()) == length and _CHINESE_WORD.fullmatch(word.strip())
        )
    jieba.initialize()
    words.update(
        word
        for word in jieba.dt.FREQ
        if len(word) == length and _CHINESE_WORD.fullmatch(word)
    )
    return tuple(sorted(word for word in words if _is_simplified_text(word)))


def _validate_word(word: str) -> None:
    if not isinstance(word, str) or not _CHINESE_WORD.fullmatch(word):
        raise ValueError("word 必须是只含中文字符的词")
    if not _is_simplified_text(word):
        raise ValueError("word 必须是简体中文；繁体字不属于当前 ASR 输出空间")


@lru_cache(maxsize=None)
def _tone_index(length: int = 2) -> dict[tuple[str, ...], tuple[str, ...]]:
    """一次性建立拼音键到词语的索引，避免查询时反复扫描全词表。"""

    groups: defaultdict[tuple[str, ...], list[str]] = defaultdict(list)
    for word in _phrase_vocabulary(length):
        groups[_tone_key(word)].append(word)
    return {key: tuple(sorted(words)) for key, words in groups.items()}


@lru_cache(maxsize=None)
def _same_tone_words(origin_word: str) -> tuple[str, ...]:
    """返回包含原词在内的全部严格同音同调词。"""

    origin_key = _tone_key(origin_word)
    words = set(_tone_index(len(origin_word)).get(origin_key, ()))
    words.add(origin_word)
    return tuple(sorted(words))


def _zipf(word: str) -> float:
    """返回中文 Zipf 频率，保留浮点值以避免丢失排序信息。"""

    return float(zipf_frequency(word, "zh"))


def _absolute_frequency(word: str) -> float:
    """把 Zipf 对数分数还原成线性频率比例。"""

    return float(zipf_to_freq(_zipf(word)))


@lru_cache(maxsize=1)
def _character_tone_index() -> dict[str, tuple[str, ...]]:
    """建立默认单字读音到全部汉字的索引。

    使用默认单字读音而不是把多音字的所有异读都展开。否则例如 ``家``
    会因为存在罕见的 ``jia4`` 异读而进入 ``gu3 jia4`` 组合，但 ``古家``
    通常实际读作 ``gu3 jia1``，不满足“逐字拼音、声调完全一致”。
    """

    groups: defaultdict[str, set[str]] = defaultdict(set)
    for codepoint in pinyin_dict:
        character = chr(codepoint)
        if not _CHINESE_WORD.fullmatch(character) or not _is_simplified_text(character):
            continue
        syllable = pinyin(
            character,
            style=Style.TONE3,
            heteronym=False,
            strict=True,
            neutral_tone_with_five=True,
        )[0][0]
        if syllable != character:
            groups[syllable].add(character)
    return {key: tuple(sorted(characters)) for key, characters in groups.items()}


@lru_cache(maxsize=None)
def _same_tone_bigrams(origin_word: str) -> tuple[str, ...]:
    """枚举与原词同音同调的全部汉字二元组合，包括无意义组合。"""

    if len(origin_word) != 2:
        raise ValueError("version=2 只支持二字词")
    first_tone, second_tone = _tone_key(origin_word)
    index = _character_tone_index()
    combinations = {
        first + second
        for first in index.get(first_tone, ())
        for second in index.get(second_tone, ())
    }
    # A character combination may acquire a different phrase pronunciation.
    combinations = {word for word in combinations if _tone_key(word) == _tone_key(origin_word)}
    combinations.add(origin_word)
    return tuple(sorted(combinations))


def _frequency_group(word: str, version: int) -> tuple[str, ...]:
    if version == 1:
        return _same_tone_words(word)
    if version == 2:
        if len(word) != 2:
            raise ValueError("version=2 只支持二字词")
        return _same_tone_bigrams(word)
    raise ValueError("version 只能是 1 或 2")


@lru_cache(maxsize=None)
def _group_total_frequency(word: str, version: int) -> float:
    return sum(_absolute_frequency(peer) for peer in _frequency_group(word, version))


def tongyin_freq(word: str, version: int = 1) -> float:
    """计算 ``word`` 在指定同音同调集合中的线性频率占比。

    版本 1 的分母是合并词表中的全部严格同音词；版本 2 的分母是两个
    同音汉字集合的全部笛卡尔积，即使组合不是有意义的词。分子始终是
    ``word`` 自身由 Zipf 分数还原后的线性频率。Zipf 分数是对数值，
    不能直接相加。
    """

    _validate_word(word)
    total_frequency = _group_total_frequency(word, version)
    if total_frequency <= 0:
        return 0.0
    return _absolute_frequency(word) / total_frequency


def _normalise_top_freq(top_freq: float) -> float:
    """将比例或百分数统一为 0 到 1 之间的累计覆盖率。"""

    if not isinstance(top_freq, (int, float)) or isinstance(top_freq, bool):
        raise TypeError("top_freq 必须是数字")
    if not math.isfinite(top_freq) or top_freq <= 0:
        raise ValueError("top_freq 必须大于 0")
    ratio = top_freq / 100 if top_freq > 1 else float(top_freq)
    if ratio > 1:
        raise ValueError("top_freq 应为 (0, 1] 比例或 (1, 100] 百分数")
    return ratio


def get_tongyinci(
    origin_word: str,
    top_freq: float,
    version: int = 1,
    include_origin: bool = False,
) -> list[Tongyinci]:
    """返回按 Zipf 频率排序的严格同音同调候选词。

    ``top_freq`` 表示返回集合累计线性频率覆盖率，可传 ``0.8`` 或 ``80``。
    ``version=1`` 从合并词表取候选；``version=2`` 从全部同音汉字二元组合
    取候选。默认不返回原词；实验需要完整分布时可传 ``include_origin=True``。
    """

    _validate_word(origin_word)
    coverage = _normalise_top_freq(top_freq)
    origin_key = _tone_key(origin_word)
    all_items = _frequency_group(origin_word, version)
    candidates = [
        word for word in all_items if include_origin or word != origin_word
    ]
    candidates.sort(key=lambda word: (-_zipf(word), word))
    if not candidates:
        return []

    candidate_total_frequency = sum(_absolute_frequency(word) for word in candidates)
    cutoff = candidate_total_frequency * coverage
    cumulative = 0.0
    results: list[Tongyinci] = []
    for word in candidates:
        score = _zipf(word)
        frequency = _absolute_frequency(word)
        cumulative += frequency
        results.append(
            {
                "word": word,
                "pinyin_tone": " ".join(origin_key),
                "zipf_frequency": score,
                "tongyin_frequency": (
                    frequency / _group_total_frequency(origin_word, version)
                    if _group_total_frequency(origin_word, version) > 0
                    else 0.0
                ),
                "cumulative_frequency_ratio": (
                    cumulative / candidate_total_frequency
                    if candidate_total_frequency > 0
                    else 0.0
                ),
            }
        )
        if cumulative >= cutoff:
            break
    return results


@dataclass(frozen=True)
class HomophonePair:
    correct_text: str
    incorrect_text: str
    start: int
    end: int
    correct_word: str
    incorrect_word: str
    pinyin_tone: str
    zipf_frequency: float
    tongyin_frequency: float


def make_homophone_pairs(
    text: str, start: int, end: int, *, top_freq: float = 0.8, version: int = 1
) -> list[HomophonePair]:
    """Replace one character span; verify the entire sentence keeps its tones."""
    if not 0 <= start < end <= len(text):
        raise ValueError('Expected a nonempty character interval')
    word = text[start:end]
    original_tones = _tone_key(text)
    pairs = []
    for candidate in get_tongyinci(word, top_freq, version=version):
        replacement = candidate['word']
        if len(replacement) != len(word):
            continue
        changed = text[:start] + replacement + text[end:]
        if _tone_key(changed) != original_tones:
            continue
        pairs.append(HomophonePair(
            text, changed, start, end, word, replacement,
            candidate['pinyin_tone'], candidate['zipf_frequency'], candidate['tongyin_frequency'],
        ))
    return pairs


def local_frame_span(pieces, attention, start: int, end: int) -> tuple[int, int]:
    """Align a character span once using the reference text, not each candidate."""
    from eval.segments import monotonic_path

    if attention.shape[1] != len(pieces) or not 0 <= start < end <= len(''.join(pieces)):
        raise ValueError('Text offsets and attention columns disagree')
    offsets = np.cumsum([0, *(len(piece) for piece in pieces)])
    first_column = int(offsets.searchsorted(start, side='right') - 1)
    last_column = int(offsets.searchsorted(end, side='right') - 1)
    if offsets[last_column] < end:
        last_column += 1
    path = monotonic_path(attention.detach().float().cpu().numpy())
    first = int(path.searchsorted(first_column))
    last = int(path.searchsorted(last_column))
    if first >= last:
        raise ValueError('Reference alignment assigned no audio frames to this word')
    return first, last


def local_read(nll, start: int, end: int) -> dict:
    """R=sum(NLL); P=exp(-R); q=exp(-R/L) on one fixed audio interval."""
    values = np.asarray(nll, dtype=np.float64)
    if values.ndim != 1 or not 0 <= start < end <= len(values):
        raise ValueError('Expected a nonempty local frame interval')
    selected = values[start:end]
    if not np.isfinite(selected).all() or np.any(selected < 0):
        raise ValueError('Expected finite nonnegative frame NLL')
    raw = float(selected.sum())
    mean = float(selected.mean())
    return {
        'read': raw, 'mean_nll': mean, 'log_probability': -raw,
        'probability': math.exp(-raw), 'log_geometric_probability': -mean,
        'geometric_probability': math.exp(-mean), 'frames': end - start,
    }


def read_cv(scores) -> float:
    """Sample CV of READ scores for the same audio interval."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('CV requires at least two finite READ scores')
    mean = float(values.mean())
    if mean <= 0:
        raise ValueError('Mean READ must be positive')
    return float(values.std(ddof=1) / mean)


def paired_test(differences) -> dict:
    """One independent observation per speaker: d=log(q_correct/q_wrong)."""
    values = np.asarray(differences, dtype=float)
    n = len(values)
    if not n or not np.isfinite(values).all():
        raise ValueError('Expected finite independent paired differences')
    mean = float(values.mean())
    result = {'n': n, 'mean_log_ratio': mean, 'probability_ratio': math.exp(mean)}
    if n < 2:
        return {**result, 'p_correct_greater': None, 'p_wrong_greater': None, 'ci95_log_ratio': None}
    sd = float(values.std(ddof=1))
    if sd == 0:
        p_correct, p_wrong = ((1.0, 1.0) if mean == 0 else (0.0, 1.0) if mean > 0 else (1.0, 0.0))
        radius = 0.0
    else:
        statistic = mean / (sd / math.sqrt(n))
        p_correct, p_wrong = float(stats.t.sf(statistic, n - 1)), float(stats.t.cdf(statistic, n - 1))
        radius = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {**result, 'p_correct_greater': p_correct, 'p_wrong_greater': p_wrong,
            'ci95_log_ratio': [mean - radius, mean + radius]}


if __name__ == "__main__":
    for word in ("海报", "海豹", "肌肉", "鸡肉", "股价", "骨架", "记忆", "技艺"):
        print(word, tongyin_freq(word), get_tongyinci(word, 1.0))
