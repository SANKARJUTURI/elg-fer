import csv
import json
import unittest
from pathlib import Path

import numpy as np


class EpochFourTest(unittest.TestCase):
    def test_report_matches_predictions(self):
        root = Path(__file__).resolve().parents[1] / "reports" / "epoch4"
        scores = json.loads((root / "metrics.json").read_text())
        with (root / "metrics.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 20)
        transfer = []
        targets = ["FER", "RAF", "CK"]
        for name in ["full", *targets]:
            raw = json.loads((root / f"{name}.json").read_text())
            self.assertTrue(raw["checkpoint"].endswith(f"/{name}.epoch4.pt"))
            self.assertEqual(len(raw["datasets"]), 3)
            matrices = []
            for target, item in zip(targets, raw["datasets"]):
                self.assertEqual(item["split"], "test")
                matrix = np.array(item["confusion_matrix"])
                self.assertEqual(
                    scores[f"{name} / {target}"]["confusion_matrix"], matrix.tolist()
                )
                matrices.append(matrix)
                if name in targets and name != target:
                    transfer.append(matrix)
            self.assertEqual(
                scores[f"{name} / Pooled"]["confusion_matrix"], sum(matrices).tolist()
            )
        self.assertEqual(
            scores["All six directions / Transfer"]["confusion_matrix"],
            sum(transfer).tolist(),
        )
        for row in rows:
            matrix = np.array(
                scores[f"{row['training']} / {row['test']}"]["confusion_matrix"]
            )
            self.assertEqual(int(row["samples"]), matrix.sum())
            self.assertAlmostEqual(
                float(row["accuracy"]), matrix.trace() / matrix.sum()
            )
            present = matrix.sum(1) > 0
            f1 = (
                2
                * matrix.diagonal()[present]
                / (matrix.sum(0) + matrix.sum(1))[present]
            )
            self.assertAlmostEqual(float(row["macro f1-score"]), f1.mean())
