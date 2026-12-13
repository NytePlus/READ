"""Same-tone substitutions and statistics on a shared local audio interval."""

from dataclasses import dataclass
import math

import numpy as np
from scipy import stats

from eval.tongyinci import _tone_key, get_tongyinci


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

