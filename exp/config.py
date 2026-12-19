"""ASR systems and default locations for REFLECT runs."""

from __future__ import annotations

from pathlib import Path

SYSTEMS = ("large-v3", "medium", "nemo", "omni")

_ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
DEFAULT_DATA_ROOT = _ROOT / "data"
TABLE1_RUN_DIR = _ROOT / "exp/results/reflect-full"
DEFAULT_WHISPER_DIR = str(_ROOT / "weights/whisper")
DEFAULT_COSYVOICE_DIR = str(_ROOT / "weights/CosyVoice2-0.5B")
DEFAULT_QWEN_DIR = (
    f"{_ROOT}/"
    ".worktrees/refine-audio-text-abstractions/.cache/huggingface/hub/"
    "models--Qwen--Qwen2-0.5B/snapshots/91d2aff3f957f99e4c74c962f2f408dcc88a18d8"
)

DEFAULT_PRED_DIR = _ROOT / "exp/results/predictions-selected"
TABLE2_RUN_DIR = _ROOT / "exp/results/reflect-table2"
DEFAULT_TABLE2_LM_STAGE = "lm_qwen25_7b"
TABLE2_LM_DIRS = {
    DEFAULT_TABLE2_LM_STAGE: _ROOT / "weights/Qwen2.5-7B",
    "lm_qwen2_05b": _ROOT / "weights/Qwen2-0.5B",
}
NEMO_CHECKPOINT = str(_ROOT / "weights/nemo/stt_en_fastconformer_transducer_large.nemo")
OMNI_CHECKPOINT = str(_ROOT / "weights/qwen-omni-7b")


def aligned_read_stage(stage: str) -> str:
    """Keep aligned READ scores separate from legacy SDPA shards."""
    return {"read": "read_aligned", "read_norm": "read_norm_aligned"}.get(stage, stage)


def context_lm_stage(dataset: str, stage: str) -> str:
    """Keep ASRU scores separate from the old corpus-wide history."""
    return f"{stage}_isolated" if dataset == "ASRU-test" else stage


def table2_lm_stage(stage: str) -> str:
    """Do not resume or evaluate Table 2 shards that included the EOS term."""
    return stage if stage.endswith("_noeos") else f"{stage}_noeos"
