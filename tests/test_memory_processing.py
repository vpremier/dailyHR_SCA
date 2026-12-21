import unittest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from joblib import delayed, parallel_config
from pygam import LogisticGAM, l, s

import gam
import loading
from downscaling import cp_scf
from memory_runtime import iter_parallel_results


def square(value):
    return value * value


class MemoryProcessingTests(unittest.TestCase):
    def test_gam_parallel_output_and_observations(self):
        dates = pd.date_range("2020-01-01", periods=3)
        df = pd.DataFrame(index=dates)
        hr = np.full((2, 2, 3), 205, dtype=np.int16)
        hr[0, 0, :] = [100, 0, 100]
        coarse = np.array([25., 75., 50.]).reshape(1, 1, 3)

        class Model:
            def predict(self, x):
                if len(x) > 2:
                    raise AssertionError("Prediction was not batched")
                return x[:, 0] > 50

        with patch.object(gam, "train_gam", return_value=Model()), \
                patch.object(gam, "load_GMfeatures", return_value={"SCA": None}), \
                parallel_config(backend="threading"):
            actual, actual_scf, table = gam.run_gam(
                "unused", "unused", ["SCA"], None, df, df.copy(), coarse,
                hr, hr.copy(), {}, {}, np.zeros((2, 2), dtype=bool),
                (0, 1, 0, 1), "unused", pixel_ratio=2, N_proc=2,
                prediction_batch_size=2,
            )
        expected = np.zeros_like(hr)
        expected[:, :, 1] = 100
        expected[0, 0, :] = hr[0, 0, :]
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual_scf, expected.mean(axis=(0, 1)).reshape(1, 1, 3))
        np.testing.assert_array_equal(table["SCA final"], [25, 75, 25])
        self.assertEqual(table["valid HR final"].dtype.kind, "i")
        np.testing.assert_array_equal(hr[1, 1, :], [205, 205, 205])

    def test_runner_logs_and_stops_on_failure(self):
        script = Path(__file__).resolve().parents[1] / "run_snowcop_years.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text('{"hy_xxxx": "original"}')
            interpreter = root / "python"
            interpreter.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "if sys.argv[1] == '-':\n"
                "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
                "season = json.load(open(sys.argv[sys.argv.index('--config') + 1]))['hy_xxxx']\n"
                "print('MOCK ' + season, flush=True)\n"
                "sys.exit(137 if season == os.environ.get('FAIL_SEASON') else 0)\n"
            )
            interpreter.chmod(0o755)
            env = dict(os.environ, PYTHON_BIN=str(interpreter),
                       SNOWCOP_CONFIG=str(config), SNOWCOP_LOG_DIR=str(root / "logs"))
            success = subprocess.run(["bash", str(script), "2013", "2014"], env=env,
                                     capture_output=True, text=True)
            self.assertEqual(success.returncode, 0, success.stderr)
            self.assertIn("MOCK hy1314", success.stdout)
            self.assertIn("MOCK hy1415", success.stdout)
            env["FAIL_SEASON"] = "hy1314"
            failed = subprocess.run(["bash", str(script), "2013", "2014"], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(failed.returncode, 137)
            self.assertNotIn("MOCK hy1415", failed.stdout)
            logs = "\n".join(p.read_text() for p in (root / "logs").glob("*.log"))
            self.assertIn("exit 137", logs)
            self.assertEqual(json.loads(config.read_text())["hy_xxxx"], "original")

    def test_parallel_results_keep_original_indices(self):
        with parallel_config(backend="threading"):
            results = dict(iter_parallel_results(
                (delayed(square)(i) for i in range(17)), 3
            ))
        self.assertEqual(results, {i: i * i for i in range(17)})

    def test_backend_without_generators(self):
        with parallel_config(backend="threading") as config:
            with patch.object(type(config["backend"]), "supports_return_generator", False):
                results = dict(iter_parallel_results(
                    (delayed(square)(i) for i in range(17)), 3
                ))
        self.assertEqual(results, {i: i * i for i in range(17)})

    def test_streamed_loading_preserves_maps_and_stats(self):
        df = pd.DataFrame(index=pd.date_range("2020-01-01", periods=7))
        maps = np.arange(42, dtype=np.int16).reshape(7, 2, 3)

        def load_date(_df, i, *_args, **kwargs):
            if kwargs["compute_stats"]:
                return maps[i], {"sca": i * 10}
            return maps[i]

        for stats in (False, True):
            with patch.object(loading, "load_date", load_date), parallel_config(backend="threading"):
                actual, table = loading.load_3Dstack(
                    df, None, None, compute_stats=stats, N_proc=3
                )
            np.testing.assert_array_equal(actual, np.moveaxis(maps, 0, -1))
            self.assertEqual(actual.dtype, maps.dtype)
            if stats:
                np.testing.assert_array_equal(table["sca"], np.arange(7) * 10)

    def test_batched_real_gam_matches_whole_prediction(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(200, 2))
        y = x[:, 0] + x[:, 1] > 0
        model = LogisticGAM(s(0, n_splines=5) + l(1)).fit(x, y)
        test = rng.normal(size=(103, 2))
        test[:, 1] = 0.3
        expected = model.predict(test)
        original = model.predict
        sizes = []

        def predict(batch):
            sizes.append(len(batch))
            return original(batch)

        with patch.object(model, "predict", predict):
            actual = gam.predict_in_batches(
                model, {"a": test[:, 0], "b": 0.3}, ["a", "b"], 103, 17
            )
        np.testing.assert_array_equal(actual, expected)
        self.assertLessEqual(max(sizes), 17)
        self.assertEqual(sum(sizes), 103)
        with self.assertRaises(ValueError):
            gam.predict_in_batches(model, {}, [], 0, 0)

    def test_conditional_probability_uses_only_valid_observations(self):
        rng = np.random.default_rng(17)
        hr = rng.choice([0, 100, 205, 215, 255], size=(8, 6, 19)).astype(np.int16)
        for ratio in (2, (8, 6)):
            ry, rx = (ratio, ratio) if isinstance(ratio, int) else ratio
            coarse = rng.uniform(0, 100, size=(8 // ry, 6 // rx, 19))
            for low, high in ((0, 30), (30, 60), (101, 110)):
                actual, occurrence = cp_scf(hr, coarse, low, high, ratio)
                for j in range(coarse.shape[0]):
                    for i in range(coarse.shape[1]):
                        selected = ((coarse[j, i] >= low) if low == 0 else
                                    (coarse[j, i] > low)) & (coarse[j, i] <= high)
                        block = hr[j*ry:(j+1)*ry, i*rx:(i+1)*rx, :][:, :, selected]
                        with np.errstate(invalid="ignore", divide="ignore"):
                            expected = np.sum(block == 100, axis=2) / np.isin(block, [0, 100]).sum(axis=2)
                        np.testing.assert_array_equal(actual[j*ry:(j+1)*ry, i*rx:(i+1)*rx], expected)
                        self.assertEqual(occurrence[j, i], selected.sum())

    def test_conditional_probability_with_five_dates_and_missing_pixels(self):
        hr = np.array([[[100, 100, 205, 0, 0], [205, 215, 254, 255, np.nan]]])
        coarse = np.full((1, 1, 5), 50)
        probability, occurrence = cp_scf(hr, coarse, 40, 60, pixel_ratio=(1, 2))
        np.testing.assert_array_equal(probability, [[0.5, np.nan]])
        np.testing.assert_array_equal(occurrence, [[5]])


if __name__ == "__main__":
    unittest.main()
