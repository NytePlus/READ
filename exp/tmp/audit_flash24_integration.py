# 实验目的：用已保存的 24 句验证生产入口能将 DeepSeek 转写送入真实声学分段和语言打分，全程禁用 API。
# 检查项             | LS-clean | LS-other | SPGI-val | 合计
# 五路接口通过的句数 | 12       | 10       | 2        | 24
# 有分歧的片段       | 19       | 17       | 2        | 38
"""GPU integration test of the public READ and REFLECT entry points. No new model requests."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from audit_flash24_generate import RUN, cohort, line
from eval.postedit import stage_name
from exp import reproduce, reflect_table2


def run(module, args):
    original = sys.argv
    try:
        sys.argv = [module.__name__, *map(str, args)]
        module.main()
    finally:
        sys.argv = original


def rows(path, ids):
    with path.open() as stream:
        values = [r for r in map(json.loads, stream) if r["id"] in ids]
    assert len(values) == len(ids)
    return {r["id"]: r for r in values}


def main():
    assert RUN.name == "deepseek24plain"
    assert "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ
    root = Path(os.environ["R"])
    work = RUN / "runtime/source-smoke"
    manifest = work / "data"
    manifest.mkdir(parents=True, exist_ok=True)
    llm = RUN / "candidates"
    datasets = cohort()
    common = ["--data", manifest, "--run-dir", work, "--llm-dir", llm]
    for ds, ids in datasets.items():
        common.extend(["--dataset", ds])
        parent = work / ds
        parent.mkdir(exist_ok=True)
        file = ds + ".jsonl"
        base = rows(RUN / "base" / file, ids)
        refs = rows(root / "data" / file, ids)
        for row in refs.values():
            row["audio"] = str(root / "data" / row["audio"])
        (manifest / file).write_text("".join(line(row) + "\n" for row in refs.values()))
        for i, name in enumerate(reproduce.SYSTEMS):
            (parent / (name + ".0-of-1.jsonl")).write_text(
                "".join(
                    line(dict(id=u, reference=refs[u]["text"], texts=[base[u]["sources"][i]])) + "\n"
                    for u in refs
                )
            )
    acoustic = ["--cosyvoice-dir", root / "weights/CosyVoice2-0.5B"]
    run(reproduce, [*common, "read", "table2", *acoustic])
    run(reflect_table2, [*common, "segments", *acoustic])
    run(
        reflect_table2,
        [
            *common,
            "lm",
            "--no-context",
            "--qwen-dir",
            root / ".worktrees/table2-unordered/weights/Qwen2-0.5B",
        ],
    )
    for ds, ids in datasets.items():

        def read(stage, dataset=ds):
            return reproduce.rows_at(work, dataset, stage_name(stage, llm, dataset))

        read_rows, segs, priors = read("table2"), read("segments"), read("lm_qwen2_05b")
        assert read_rows.keys() == segs.keys() == priors.keys() == ids
        for uid in ids:
            assert len(read_rows[uid]["totals"]) == len(segs[uid]["totals"]) == 5
            assert len(read_rows[uid]["combined"]) == 4
            assert all(len(s["texts"]) == len(s["reads"]) == 5 for s in segs[uid]["segments"])
            assert priors[uid]["context_mode"] == "none" and 0 <= priors[uid]["base"] < 4
            for s in priors[uid]["seg_scores"].values():
                assert len(s["nll_seg"]) == len(s["nll_from_seg"]) == len(s["nll_full"]) == 5
        _, counts = reproduce.table2_cells(work, ds, len(ids), llm_dir=llm)
        assert counts == (len(ids),) * 6
        print(
            "verified",
            ds,
            len(ids),
            "utterances",
            sum(len(r["seg_scores"]) for r in priors.values()),
            "disputes",
        )
    print("complete 24")


if __name__ == "__main__":
    os.umask(0o077)
    main()
