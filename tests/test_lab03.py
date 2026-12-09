"""Check the executable notebook cells and the Chapter 06 figure pipeline."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nbformat
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/lab03-scaling-and-softmax-saturation.ipynb"
FIGURE_DIR = ROOT / "assets/figures/ch06"
FILENAMES = (
    "ch06-02-same-mean-different-variance.png",
    "ch06-03-dot-product-variance-scaling.png",
    "ch06-04-softmax-saturation.png",
    "ch06-05-scores-to-attention-weights.png",
    "ch06-06-single-query-weighted-aggregation.png",
    "ch06-07-attention-weight-heatmap.png",
)


def setUpModule():
    global lab, figures
    if not NOTEBOOK.is_file():
        raise AssertionError(f"Missing Lab 03 notebook: {NOTEBOOK.name}")
    from scripts import generate_ch06_figures as figures
    lab = figures.load_lab_cells("lab-core")


class SoftmaxTests(unittest.TestCase):
    def test_reference_and_uniform(self):
        softmax = lab["softmax"]
        np.testing.assert_allclose(
            softmax([0, 1, 2]), [0.09003057, 0.24472847, 0.66524096],
            atol=5e-9, rtol=0,
        )
        np.testing.assert_allclose(softmax([7, 7, 7]), np.full(3, 1 / 3))

    def test_negative_translation_and_extreme_finite_scores(self):
        softmax = lab["softmax"]
        negative = softmax([-10, -20, -30])
        self.assertTrue(np.all(negative > 0))
        np.testing.assert_allclose(negative, softmax([1000, 990, 980]), atol=1e-14)
        with np.errstate(over="raise", invalid="raise"):
            np.testing.assert_array_equal(softmax([-1e308, 1e308]), [0, 1])

    def test_shape_nonnegative_and_selected_axis(self):
        scores = np.arange(24).reshape(2, 3, 4)
        for axis in (0, 1, -1):
            with self.subTest(axis=axis):
                weights = lab["softmax"](scores, axis)
                self.assertEqual(weights.shape, scores.shape)
                self.assertTrue(np.all(weights >= 0))
                np.testing.assert_allclose(weights.sum(axis=axis), 1.0)

    def test_reject_invalid_logits_or_axes(self):
        for scores, axis in (([], -1), ([np.nan], 0), ([-np.inf, -np.inf], -1),
                             ([1 + 0j], -1), (["1"], -1), (3, 0),
                             ([1, 2], 1), ([1, 2], -2), ([1, 2], 0.0)):
            with self.subTest(scores=scores, axis=axis), self.assertRaises(ValueError):
                lab["softmax"](scores, axis)


class ScalingAndMetricsTests(unittest.TestCase):
    def test_theory_and_rescaling(self):
        scale = lab["scale_scores"]
        scores = np.array([-3., 1., 4., 9.])
        for beta, denominator, variance in ((0, 1, 64), (.5, 8, 1), (1, 64, 1 / 64)):
            with self.subTest(beta=beta):
                scaled = scale(scores, 64, beta)
                self.assertEqual(lab["theoretical_variance"](64, beta), variance)
                np.testing.assert_allclose(scaled, scores / denominator)
                self.assertAlmostEqual(scaled.var(ddof=1), scores.var(ddof=1) / denominator**2)

    def test_sampling_inputs_and_reproducibility(self):
        sample = lab["sample_dot_products"]
        first = sample(4, 17, np.random.default_rng(42), 8)
        np.testing.assert_array_equal(first, sample(4, 17, np.random.default_rng(42), 8))
        self.assertEqual(first.shape, (17,))
        self.assertEqual(first.dtype, np.float64)
        for d_k, trials, chunk in ((0, 10, 4), (4, -1, 4), (4, 1, 0), (4.5, 1, 1)):
            with self.subTest(d_k=d_k, trials=trials, chunk=chunk), self.assertRaises(ValueError):
                sample(d_k, trials, np.random.default_rng(42), chunk)
        with self.assertRaises(ValueError):
            lab["scale_scores"]([1], 0, .5)

    def test_entropy_uniform_one_hot_and_single_candidate(self):
        weights = [[1 / 3, 1 / 3, 1 / 3], [0, 1, 0]]
        with np.errstate(divide="raise", invalid="raise"):
            np.testing.assert_allclose(lab["compute_normalized_entropy"](weights), [1, 0])
            self.assertEqual(lab["compute_entropy"]([1]), 0)
        with self.assertRaises(ValueError):
            lab["compute_normalized_entropy"]([1])

    def test_inclusive_saturation_threshold_and_denominator(self):
        weights = [[.95, .05], [.9, .1], [.99, .01]]
        np.testing.assert_allclose(lab["maximum_weight"](weights), [.95, .9, .99])
        self.assertAlmostEqual(lab["compute_saturation_rate"](weights, .95), 2 / 3)
        self.assertEqual(lab["compute_saturation_rate"](weights, 1), 0)
        for invalid in (-.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                lab["compute_saturation_rate"](weights, invalid)
        for invalid in ([], [1.1, -.1], [.2, .5], [np.inf, 0]):
            with self.assertRaises(ValueError):
                lab["compute_entropy"](invalid)

    def test_multi_key_trials_share_their_query(self):
        rng = np.random.default_rng(42)
        query = rng.standard_normal((2, 3))
        keys = rng.standard_normal((2, 4, 3))
        expected = np.array([[q @ k for k in row] for q, row in zip(query, keys)])
        actual = lab["sample_multi_key_scores"](3, 4, 2, np.random.default_rng(42), 2)
        np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_callback_preserves_samples_and_updates_controls(self):
        scores = np.array([[0., 1., 2., 3.], [0., 0., 0., 0.], [9., 0., 0., 0.]])
        raw = lab["explorer_metrics"](scores, 4, 0, .95, 0)
        scaled = lab["explorer_metrics"](scores, 4, .5, .95, 0)
        stricter = lab["explorer_metrics"](scores, 4, .5, .99, 1)
        np.testing.assert_array_equal(raw["raw_scores"], scaled["raw_scores"])
        np.testing.assert_array_equal(scaled["scaled_logits"], [0, .5, 1, 1.5])
        self.assertLess(scaled["max_weight"], raw["max_weight"])
        self.assertGreater(scaled["normalized_entropy"], raw["normalized_entropy"])
        self.assertEqual(stricter["max_weight"], .25)
        self.assertLess(stricter["saturation_rate"], scaled["saturation_rate"])
        np.testing.assert_array_equal(scores[0], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            lab["explorer_metrics"](scores, 4, .5, .95, 3)

    def test_explorer_cache_and_paired_primary_scores(self):
        registry = lab["ExplorerSamples"]({(4, 4): np.zeros((8, 4))}, num_trials=8)
        original = registry.get(4, 4)
        first = registry.get(16, 8)
        np.testing.assert_array_equal(registry.get(16, 8), first)
        self.assertIs(registry.get(16, 8), first)
        self.assertIs(registry.get(4, 4), original)
        self.assertEqual(first.shape, (8, 8))

    def test_correlated_key_construction_and_bounds(self):
        q = np.array([[-1., 2.]])
        noise = np.array([[3., 4.]])
        build = lab["correlated_keys"]
        np.testing.assert_array_equal(build(q, noise, 0), noise)
        np.testing.assert_array_equal(build(q, noise, 1), q)
        np.testing.assert_allclose(build(q, noise, .6), [[1.8, 4.4]])
        for invalid in (-1.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                build(q, noise, invalid)


class StatisticalTests(unittest.TestCase):
    def test_principal_monte_carlo_and_paired_scaling(self):
        rows, samples = lab["run_dot_product_experiments"]()
        self.assertEqual(len(rows), 18)
        self.assertEqual(set(samples), {1, 4, 16, 64, 256, 1024})
        for row in rows:
            with self.subTest(d_k=row["d_k"], beta=row["beta"]):
                expected = row["d_k"] ** (1 - 2 * row["beta"])
                self.assertEqual(row["num_trials"], 50_000)
                self.assertEqual(row["theoretical_variance"], expected)
                self.assertLessEqual(abs(row["empirical_mean"]), 5 * np.sqrt(expected / 50_000))
                self.assertLessEqual(row["relative_variance_error"], .10)
                expected_sample = samples[row["d_k"]].var(ddof=1) / row["d_k"]**(2 * row["beta"])
                np.testing.assert_allclose(row["empirical_variance"], expected_sample, rtol=1e-12)

    def test_sensitivity_statistics_with_independent_formula(self):
        rows = lab["run_sensitivity_experiments"]()
        self.assertEqual(len(rows), 30)
        for row in rows:
            d_k, beta, rho = row["d_k"], row["beta"], row.get("rho")
            if rho is None:
                mean = 0
                variance = d_k * (row["sigma_q"] * row["sigma_k"])**2
            else:
                mean, variance = rho * d_k, d_k * (1 + rho**2)
            mean /= d_k**beta
            variance /= d_k**(2 * beta)
            with self.subTest(d_k=d_k, beta=beta, rho=rho):
                self.assertEqual(row["theoretical_mean"], mean)
                self.assertEqual(row["theoretical_variance"], variance)
                self.assertLessEqual(abs(row["empirical_mean"] - mean),
                                     5 * np.sqrt(variance / row["num_trials"]))
                self.assertLessEqual(abs(row["empirical_variance"] / variance - 1), .10)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.data = lab["canonical_attention"]()

    def test_canonical_matrices_including_rounded_references(self):
        references = {
            "Q": [[-.2, .8], [.4, .6], [1.1, .3]],
            "K": [[.8, .6], [.6, .2], [.3, .1]],
            "V": [[.9, -.6, .3], [.1, 1, -.1], [1, -.5, .9]],
            "S": [[.32, .04, .02], [.68, .36, .18], [1.06, .72, .36]],
            "L": [[.22627417, .02828427, .01414214], [.48083261, .25455844, .12727922],
                  [.74953319, .50911688, .25455844]],
            "A": [[.38033862, .31202149, .30763989], [.40004994, .31903959, .28091047],
                  [.41738200, .32818765, .25443035]],
            "Z": [[.68114680, -.07000163, .35977534], [.67285937, -.06144560, .34093044],
                  [.66289291, -.04945672, .32138315]],
        }
        for name, expected in references.items():
            with self.subTest(name=name):
                np.testing.assert_allclose(self.data[name], expected, rtol=0, atol=1e-8)
        np.testing.assert_allclose(self.data["A"].sum(axis=1), 1, atol=1e-12)

    def test_single_query_matches_matrix_row(self):
        q, k, v = (self.data[name] for name in ("Q", "K", "V"))
        actual = lab["scaled_dot_product_attention"](q[1:2], k, v)
        for result, name in zip(actual, ("S", "L", "A", "Z")):
            np.testing.assert_allclose(result, self.data[name][1:2], atol=1e-12)

    def test_rectangular_attention_shapes(self):
        output = lab["scaled_dot_product_attention"](
            np.zeros((2, 4)), np.ones((5, 4)), np.arange(15).reshape(5, 3))
        self.assertEqual([x.shape for x in output], [(2, 5)] * 3 + [(2, 3)])
        np.testing.assert_allclose(output[2], np.full((2, 5), .2))
        np.testing.assert_allclose(output[3], [[6, 7, 8], [6, 7, 8]])

    def test_batch_matches_loop_and_preserves_independence(self):
        q, k, v = (self.data[name] for name in ("Q", "K", "V"))
        batch = tuple(np.stack([x, 2 * x]) for x in (q, k, v))
        results = lab["batched_attention"](*batch)
        self.assertEqual([x.shape for x in results], [(2, 3, 3)] * 4)
        for i in range(2):
            single = lab["scaled_dot_product_attention"](*(x[i] for x in batch))
            for batched, expected in zip(results, single):
                np.testing.assert_allclose(batched[i], expected, atol=1e-12)
        batch[2][1] += 2
        modified = lab["batched_attention"](*batch)
        np.testing.assert_array_equal(results[-1][0], modified[-1][0])
        self.assertFalse(np.allclose(results[-1][1], modified[-1][1]))

    def test_rejects_incompatible_and_nonfinite_inputs(self):
        attention = lab["scaled_dot_product_attention"]
        q, k, v = (self.data[name] for name in ("Q", "K", "V"))
        for bad in ((q[:, :1], k, v), (q, k[:2], v), (q[:0], k, v),
                    (q, k, np.full_like(v, np.nan)), (q[0], k, v)):
            with self.subTest(shapes=[x.shape for x in bad]), self.assertRaises(ValueError):
                attention(*bad)
        with self.assertRaises(ValueError):
            lab["batched_attention"](q[None], np.stack([k, k]), v[None])


class ArtifactTests(unittest.TestCase):
    def test_notebook_format(self):
        nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))

    def test_png_metadata_and_reproducible_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/generate_ch06_figures.py"),
                 "--output-dir", tmp], check=True, cwd=tmp, capture_output=True, text=True,
            )
            regenerated = Path(tmp)
            self.assertEqual({p.name for p in regenerated.iterdir()}, set(FILENAMES))
            for name in FILENAMES:
                with self.subTest(name=name), Image.open(FIGURE_DIR / name) as original:
                    self.assertEqual(original.format, "PNG")
                    self.assertEqual(original.size, (4800, 2700))
                    self.assertAlmostEqual(original.info["dpi"][0], 300, places=1)
                    self.assertAlmostEqual(original.info["dpi"][1], 300, places=1)
                    self.assertEqual(original.getpixel((0, 0))[:3], (255, 255, 255))
                    with Image.open(FIGURE_DIR / name) as encoded:
                        encoded.verify()
                    with Image.open(regenerated / name) as result:
                        self.assertEqual(result.size, original.size)
                        result.verify()

    def test_figure_source_data(self):
        data = figures.figure_data(lab)
        np.testing.assert_array_equal(data["outcomes"], [[-1, 1], [-3, 3]])
        np.testing.assert_allclose(data["means"], [0, 0])
        np.testing.assert_allclose(data["variances"], [1, 9])
        np.testing.assert_array_equal(data["dimensions"], [1, 4, 16, 64, 256, 1024])
        np.testing.assert_allclose(data["scaling_curves"][:, -1], [1024, 1, 1 / 1024])
        np.testing.assert_allclose(data["softmax_weights"].max(axis=1),
                                   [1 / 3, .66524096, .86681333, .993262357, .99995460007],
                                   rtol=0, atol=5e-9)
        np.testing.assert_allclose(data["attention"]["S"][1], [.68, .36, .18])
        np.testing.assert_allclose(data["weighted_values"].sum(axis=0),
                                   data["attention"]["Z"][1], atol=1e-12)
        np.testing.assert_allclose(data["attention"]["A"].sum(axis=1), 1, atol=1e-12)

    def test_csv_configuration_and_blank_missing_fields(self):
        with (ROOT / "reports/lab03-monte-carlo-results.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 66)
        self.assertEqual({row["seed"] for row in rows}, {"42"})
        for row in rows:
            if row["experiment_id"] == "04":
                self.assertEqual(row["num_keys"], "32")
                self.assertEqual(row["num_trials"], "2048")
                self.assertEqual(row["sigma_q"], "")
                self.assertTrue(0 <= float(row["saturation_rate"]) <= 1)
            else:
                self.assertEqual(row["saturation_rate"], "")


if __name__ == "__main__":
    unittest.main()
