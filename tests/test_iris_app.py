"""Automated tests for the Iris classification pipeline and Vercel-ready Flask web app."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app
from iris_pipeline import load_artifacts, train_and_evaluate


class IrisPipelineAndWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle, cls.metrics = load_artifacts()
        cls.client = app.test_client()

    def test_metrics_completeness_and_identities(self) -> None:
        agg = self.metrics["selected_model_test_metrics"]["aggregate"]
        expected_keys = {
            "accuracy",
            "balanced_accuracy",
            "top_2_accuracy",
            "precision_macro",
            "precision_micro",
            "precision_weighted",
            "recall_macro",
            "recall_micro",
            "recall_weighted",
            "f1_macro",
            "f1_micro",
            "f1_weighted",
            "jaccard_macro",
            "jaccard_micro",
            "jaccard_weighted",
            "matthews_corrcoef",
            "cohen_kappa",
            "log_loss",
            "hamming_loss",
            "zero_one_loss",
            "roc_auc_ovr_macro",
            "roc_auc_ovr_weighted",
            "roc_auc_ovo_macro",
            "roc_auc_ovo_weighted",
            "pr_auc_macro",
            "pr_auc_weighted",
            "brier_score_macro_ovr",
        }
        self.assertTrue(expected_keys.issubset(agg.keys()))
        self.assertAlmostEqual(agg["accuracy"] + agg["zero_one_loss"], 1.0, places=5)
        self.assertAlmostEqual(agg["accuracy"], 1.0 - agg["hamming_loss"], places=5)

        cm = self.metrics["selected_model_test_metrics"]["confusion_matrix"]
        self.assertEqual(sum(sum(row) for row in cm), self.metrics["dataset"]["n_test"])

    def test_in_memory_fallback_training(self) -> None:
        bundle, metrics = train_and_evaluate(save_artifacts=False)
        self.assertIn("model", bundle)
        self.assertEqual(metrics["selected_model"], bundle["selected_model_name"])

    def test_flask_pages_and_health(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Iris Classification", res.data)

        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")

        metrics_res = self.client.get("/api/metrics?model=Logistic Regression")
        self.assertEqual(metrics_res.status_code, 200)
        self.assertEqual(metrics_res.get_json()["model"], "Logistic Regression")

        missing_res = self.client.get("/api/metrics?model=NonExistent")
        self.assertEqual(missing_res.status_code, 404)

    def test_flask_predict_presets_and_validation(self) -> None:
        presets = self.metrics["dataset"]["sample_presets"]
        for species, vals in presets.items():
            res = self.client.post(
                "/api/predict",
                json={
                    "sepal_length": vals[0],
                    "sepal_width": vals[1],
                    "petal_length": vals[2],
                    "petal_width": vals[3],
                },
            )
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body["predicted_class"], species)
            self.assertTrue(math.isclose(sum(body["probabilities"].values()), 1.0, abs_tol=1e-4))

        bad_res = self.client.post(
            "/api/predict",
            json={"sepal_length": -1, "sepal_width": 3.0, "petal_length": 1.4, "petal_width": 0.2},
        )
        self.assertEqual(bad_res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
