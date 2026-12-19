"""
实验目的：在随机抽取的 500 条 ASRU-test（seed=42）上测试 NVIDIA 中文模型 stt_zh_conformer_transducer_large.nemo，验证误用纯英文 NeMo 是否为 Table 2 ASRU-test NeMo MER 偏高的根因。

原始实验结果（audit_results/exp4b_asru_zh_nemo.log 与 exp4b_asru_zh_nemo_500.jsonl，配对 n=500，seed=42）：
| 模型 | 样本数 | MER (%) |
| --- | ---: | ---: |
| stt_en_fastconformer_transducer_large.nemo（原英文模型配对基线） | 500 | 95.81 |
| stt_zh_conformer_transducer_large.nemo（中文 NeMo） | 500 | 21.38 |
"""

import json, random, sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from data.corpora import load_corpus
from model.backends.asr import NeMoASR

def main():
    manifest_ids = [json.loads(l)["id"] for l in (ROOT / "data/ASRU-test.jsonl").open()]
    rng = random.Random(42)
    picked = set(rng.sample(manifest_ids, 500))
    exclude = set(manifest_ids) - picked
    model = NeMoASR("weights/nemo/stt_zh_conformer_transducer_large.nemo", device="cuda")
    out = ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results/exp4b_asru_zh_nemo_500.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for idx, (uid, audio, sr, ref) in enumerate(load_corpus("ASRU-test", ROOT / "data", exclude_ids=exclude), 1):
            hyp = model.asr(audio, sample_rate=sr, n_best=1)[0]
            fh.write(json.dumps({"id": uid, "reference": ref, "texts": [hyp]}, ensure_ascii=False) + "\n")
            if idx % 100 == 0:
                print(f"  asru_zh_nemo: {idx}/500", flush=True)
    print("DONE ASRU ZH NEMO", flush=True)

if __name__ == "__main__":
    main()
