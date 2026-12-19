"""Regression tests for the shared REFLECT experiment data loaders."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from data.corpora import ALL_DATASETS, DATASET_LANGUAGES, DEV_DATASETS, TEST_DATASETS
from exp import reflect_table1, reflect_table2
from exp.data import iter_corpus, load_nbest_bundle, rows_at, shard_writer


class ReflectDataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "dev.jsonl"

    def test_shared_splits_and_language_coverage(self):
        self.assertIs(reflect_table1.TEST_DATASETS, TEST_DATASETS)
        self.assertIs(reflect_table2.TEST_DATASETS, TEST_DATASETS)
        self.assertEqual(set(ALL_DATASETS), set(DATASET_LANGUAGES))
        self.assertTrue(all(DATASET_LANGUAGES[ds] == "en" for ds in DEV_DATASETS))
        self.assertTrue(set(DEV_DATASETS).isdisjoint(TEST_DATASETS))

    def test_table1_evaluation_defaults_and_explicit_subset(self):
        for options, expected in [([], TEST_DATASETS), (["--dataset", "LS-clean"], ["LS-clean"])]:
            with patch("sys.argv", ["table1", *options, "evaluate"]), patch.object(
                reflect_table1, "run_evaluate"
            ) as evaluate:
                reflect_table1.main()
                self.assertEqual(evaluate.call_args.args[0].datasets, expected)

    def test_asru_has_no_cross_utterance_history(self):
        ids = ["ASRU-CS-TEST-00001", "ASRU-CS-TEST-00002"]
        dataset = "ASRU-test"
        (self.root / f"{dataset}.jsonl").write_text(
            "".join(json.dumps({"id": uid, "text": "first"}) + "\n" for uid in ids)
        )
        self.assertEqual(reflect_table1.build_contexts(dataset, self.root), dict.fromkeys(ids, ""))
        group = reflect_table2._group_and_sort_key
        self.assertNotEqual(group(dataset, ids[0])[0], group(dataset, ids[1])[0])
        self.assertEqual(group("TALCS-test", "210_10987_1")[0], group("TALCS-test", "210_10987_2")[0])

    def test_table2_default_lm_matches_evaluation(self):
        def parse(command, *flags):
            with patch("sys.argv", ["table2", command, *flags]), patch.object(
                reflect_table2, f"run_{command}"
            ) as run:
                reflect_table2.main()
                return run.call_args.args[0]

        lm = parse("lm")
        self.assertEqual(lm.lm_stage, parse("evaluate").lm_stage)
        self.assertEqual(lm.lm_stage, "lm_qwen25_7b")
        self.assertEqual(Path(lm.qwen_dir).name, "Qwen2.5-7B")
        small = parse("lm", "--lm-stage", "lm_qwen2_05b")
        self.assertEqual(Path(small.qwen_dir).name, "Qwen2-0.5B")
        custom = parse("lm", "--lm-stage", "custom", "--qwen-dir", "/weights/custom")
        self.assertEqual(custom.qwen_dir, "/weights/custom")

    def test_mixed_language_context_and_edits(self):
        dataset = "TALCS-test"
        uid = "210_10987_1"
        row = {"id": uid, "text": "你好 READ"}
        (self.root / f"{dataset}.jsonl").write_text(json.dumps(row) + "\n")
        self.assertEqual(reflect_table1.build_contexts(dataset, self.root), {uid: ""})
        stages = {
            "nbest": {"texts": ["你 READ"], "reference": row["text"]},
            "read": {"scores": [10]},
            "lm": {"context_text_nll": [4]},
        }
        for stage, values in stages.items():
            with shard_writer(self.root, dataset, stage, 0, 1) as (_, write):
                write({"id": uid, **values})
        item, = load_nbest_bundle(self.root, dataset, self.root)
        self.assertEqual(item["ref_len"], 3)
        self.assertEqual(item["edits"], [1])

    def test_sharding_precedes_exclusion(self):
        rows = [{"id": str(i), "audio": "clip.wav", "text": "hi"} for i in range(4)]
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with patch("exp.data._decode_audio", return_value=torch.zeros(16)):
            items = list(iter_corpus(
                "dev", self.root, shard_index=1, num_shards=2, exclude_ids={"1"}
            ))
        self.assertEqual([uid for uid, _, _ in items], ["3"])

    def test_resume_discards_partial_record(self):
        with shard_writer(self.root, "dev", "read", 0, 1) as (_, write):
            write({"id": "a"})
        with (self.root / "dev/read.0-of-1.jsonl").open("ab") as stream:
            stream.write(b'{"id":')
        with shard_writer(self.root, "dev", "read", 0, 1) as (seen, write):
            self.assertEqual(seen, {"a"})
            write({"id": "b"})
        self.assertEqual(list(rows_at(self.root, "dev", "read")), ["a", "b"])

    def test_legacy_read_stage_and_top1_weight(self):
        self.manifest.write_text('{"id":"a"}\n')
        stages = {
            "nbest": {"texts": ["one", "two"], "reference": "two"},
            "table1": {"scores": [10, 12]},
            "lm": {"context_text_nll": [4, 2]},
        }
        for stage, values in stages.items():
            with shard_writer(self.root, "dev", stage, 0, 1) as (_, write):
                write({"id": "a", **values})
        item, = load_nbest_bundle(self.root, "dev", self.root, top1_weight=0.95)
        self.assertEqual(item["read"], [9.5, 12])
        self.assertEqual(item["lm"], [4, 2])
        self.assertEqual(item["edits"], [1, 0])
