"""Regression tests for the shared REFLECT experiment data loaders."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from exp.reflect.corpus import iter_corpus
from exp.reflect.nbest import load_nbest_bundle
from exp.reflect.results import rows_at, shard_writer


class ReflectDataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "dev.jsonl"

    def test_sharding_precedes_exclusion(self):
        rows = [{"id": str(i), "audio": "clip.wav", "text": "hi"} for i in range(4)]
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with patch("exp.reflect.corpus._decode_audio", return_value=torch.zeros(16)):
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
