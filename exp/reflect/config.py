"""Dataset splits and default locations for REFLECT runs."""

from __future__ import annotations

from pathlib import Path

DEV_DATASETS = ("LS-dev-clean", "LS-dev-other", "TEDLIUM3-dev")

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
NEMO_CHECKPOINT = str(_ROOT / "weights/nemo/stt_en_fastconformer_transducer_large.nemo")
OMNI_CHECKPOINT = str(_ROOT / "weights/qwen-omni-7b")
