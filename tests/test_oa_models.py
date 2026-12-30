"""CPU checks with synthetic arrays and a randomly initialized window head.

Run from the project root with the dependencies in requirements.txt.
    python tests/test_oa_models.py [--part trajectory|proxy]
    python -m unittest discover -s tests
"""

import argparse
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


PART = "all"
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "trajectory", "proxy"), default="all")
    PART = parser.parse_args().part

# Match the import order of run_pipeline.py without altering other test suites.
ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="-1"):
    from run_pipeline import SOURCE

    sys.path[:0] = [str(ROOT / "src")] + [str(ROOT / d) for d in SOURCE if "/" not in d]
    if PART in ("trajectory", "all"):
        import motion
        import router
    if PART in ("proxy", "all"):
        import decision
        import sector_head as sh
        import torch


def views(angles, prob):
    """Two views with the mirrored coordinates already mapped back."""
    v = np.zeros((*angles.shape, 5), np.float32)
    v[..., :2] = prob[..., None]
    v[..., 2] = np.cos(np.deg2rad(angles))
    v[..., 3] = np.sin(np.deg2rad(angles))
    v[..., 4] = 2
    return v


class TrajectoryTests(unittest.TestCase):
    def test_routing_and_unmixing(self):
        rng = np.random.default_rng(82)
        on = np.zeros((2, 50, 13), bool)
        for n in range(1, 14):
            on[0, n, :n] = True
        on[1, :, 6] = True
        prior, sub, full = [rng.uniform(.4, 8., on.shape).astype(np.float32) * on for _ in range(3)]
        routes = {"isolated": "subset_energy", "overlap": "teacher_80"}
        first = .5 * prior + .5 * sub
        second = .25 * prior + .75 * full
        out, inv = router.estimators(on, prior, first, second, routes, .5, .75)
        ref = .25 * prior + .75 * np.where(on.sum(2, keepdims=True) == 1, sub, full)
        np.testing.assert_allclose(out, ref, atol=2e-6)
        np.testing.assert_allclose(inv[on], 3 / (1/prior[on] + 1/sub[on] + 1/full[on]), atol=2e-6)
        self.assertFalse(inv[~on].any())
        with self.assertRaises(ValueError):
            router.estimators(on, prior, first * 0, second, routes, .5, .75)

    def test_track_against_scalar_formula(self):
        rng = np.random.default_rng(8)
        on = np.zeros((2, 50, 13), bool)
        on[0, :, 0] = True
        on[0, :4, 3] = on[0, 5:11, 3] = True
        on[1, :9, 0] = on[1, 49, 12] = True
        az = rng.uniform(-32, 32, on.shape).astype(np.float32)
        dist = rng.uniform(.3, 7., on.shape).astype(np.float32)
        a = rng.uniform(-80, 80, (2, 2, 50, 13))
        p = rng.uniform(.05, 1., a.shape)
        v = views(a, p)
        widths = np.linspace(2., 9., 13)
        h, ang, _ = motion.track(on, az, dist, v, widths)
        # Use only neighbours in the same continuous run of this clip and class.
        for b, t, c in zip(*np.nonzero(on)):
            rows = []
            for j in range(max(0, t - 15), min(50, t + 16)):
                if not on[b, min(t, j):max(t, j) + 1, c].all():
                    continue
                gap = a[b, 0, j, c] - a[b, 1, j, c]
                conf = max(.04, p[b, :, j, c].mean() ** 2)
                rel = conf * (.35 + .65 * math.exp(-.5 * (gap / 20) ** 2))
                weight = rel * math.exp(-.5 * ((j - t) / widths[c]) ** 2)
                rows.append((az[b, j, c], dist[b, j, c], weight))
            theta, r, w = np.asarray(rows, dtype=float).T
            start = float(az[b, t, c])
            centre = np.average(theta, weights=w / (1 + ((theta - start) / 20) ** 2))
            w2 = w / (1 + ((theta - centre) / 15) ** 2)
            ref = np.clip(np.average(theta, weights=w2), start - 10, start + 10)
            self.assertAlmostEqual(float(ang[b, t, c]), ref, delta=2e-5)
            self.assertAlmostEqual(float(h[b, t, c]), 1 / np.average(1 / r, weights=w2), delta=3e-6)
        np.testing.assert_array_equal(h[~on], dist[~on])
        np.testing.assert_array_equal(ang[~on], az[~on])
        # OADE changes distances only, even after smoothing.
        _, changed, _ = motion.track(on, az, dist[::-1], v, widths)
        np.testing.assert_array_equal(changed, ang)

    def test_gap_clip_edges_and_silence(self):
        on = np.zeros((2, 50, 13), bool)
        az = np.zeros(on.shape, np.float32)
        dist = np.zeros_like(az)
        a = np.zeros((2, 2, 50, 13))
        v = views(a, a + .8)
        width = np.full(13, 9.)
        for out in motion.track(on, az, dist, v, width):
            self.assertFalse(out.any())
        for b, t, theta, r in [(0, 47, 13, 1.), (0, 49, 7, 4.), (1, 0, 4, 8.)]:
            on[b, t, 0], az[b, t, 0], dist[b, t, 0] = True, theta, r
        h, ang, med = motion.track(on, az, dist, v, width)
        np.testing.assert_array_equal(h, dist)
        np.testing.assert_array_equal(med, dist)
        np.testing.assert_array_equal(ang, az)
        dist[0, 49, 0] = -1.
        with self.assertRaises(ValueError):
            motion.track(on, az, dist, v, width)


def scalar_guide(base, values):
    """Independent, double-precision TAWL peak and interpolation formula."""
    m = float(max(values))
    if m <= .05:
        return base
    score = [.55 * math.exp(-.5 * ((a - base) / 23) ** 2) + .45 * float(q) / (.2 + m)
             for a, q in zip(range(-90, 91, 5), values)]
    p = score.index(max(score))
    peak = 5 * p - 90.
    if 0 < p < 36:
        lo, mid, hi = score[p - 1:p + 2]
        curvature = (mid - lo) + (mid - hi)
        if curvature > 1e-6:
            peak += 5 * max(-.5, min(.5, (hi - lo) / (2 * curvature)))
    step = max(-15., min(15., peak - base))
    return max(-90., min(90., base + m / (.2 + m) * step))


class DecisionTests(unittest.TestCase):
    def test_guide_against_equation_and_angle_bounds(self):
        rng = np.random.default_rng(234)
        # Cross the 32-clip block boundary and exercise both ends of the grid.
        az = rng.uniform(-90, 90, (33, 2, 3)).astype(np.float32)
        q = rng.uniform(0, 1, az.shape + (37,)).astype(np.float16)
        az[0, 0] = [-88, 88, 0]
        q[0, 0] = 0
        q[0, 0, 0, 0] = q[0, 0, 1, -1] = q[0, 0, 2, 23] = 1
        z = decision.guide(az, q)
        ref = [scalar_guide(float(a), row) for a, row in zip(az.flat, q.reshape(-1, 37))]
        np.testing.assert_allclose(z.ravel(), ref, atol=3e-5)
        self.assertAlmostEqual(float(z[0, 0, 2]), 15 / 1.2, delta=2e-5)
        self.assertTrue((np.abs(z) <= 90).all())
        self.assertTrue((np.abs(z - az) <= 12.50001).all())
        np.testing.assert_allclose(decision.guide(-az, q[..., ::-1]), -z, atol=3e-5)

    def test_guide_strict_threshold_and_prior(self):
        base = np.array([[[20., 19., 18.]]], dtype=np.float32)
        q = np.zeros((*base.shape, 37), np.float32)
        q[0, 0, :, 23] = [.049, .05, .051]
        components = np.zeros((*base.shape, 5), np.float32)
        components[..., 3] = 10.
        got = decision.estimate(components, base * 0, q, use_prior=base)
        np.testing.assert_array_equal(got[0, 0], base)
        np.testing.assert_array_equal(got[0, 1][0, 0, :2], base[0, 0, :2])
        self.assertGreater(got[0, 1][0, 0, 2], base[0, 0, 2])
        np.testing.assert_array_equal(got[1, 0], base + 10)
        with self.assertRaises(ValueError):
            decision.guide(base, q[..., :36])

    def test_window_preserves_four_confidence_mask(self):
        rng = np.random.default_rng(2)
        v = rng.uniform(size=(2, 3, 2, 50, 13, 5)).astype(np.float32)
        v[:, 0, :, 0, :, :2] = .5
        v[:, 0, :, 1, :, :2] = .51
        ref = v[:, 0, ..., :2].astype(float).mean((1, 4))
        raw = decision.raw(v)
        np.testing.assert_allclose(raw[..., 0], ref, atol=1e-7)
        config = decision.ABLATIONS["Window"]
        self.assertEqual(tuple(config), (0, 1, 0., .5))
        for confidence in (np.zeros_like(ref), np.ones_like(ref)):
            np.testing.assert_array_equal(decision.activity(raw, confidence, config), ref > .5)
        # Additional gain views must not affect the Window path.
        v[:, 1:, ..., :2] = 0
        other = decision.raw(v)
        np.testing.assert_array_equal(other[..., [0, 2, 4]], raw[..., [0, 2, 4]])


class SectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_target_union_fold_and_inclusive_threshold(self):
        y = torch.zeros((1, 50, 6, 4, 13))
        expected = np.zeros((1, 50, 13, 37), bool)
        grid = np.arange(-90, 91, 5)
        # ADPIT groups use slots 0, 1/2 or 3/4/5. The 155-degree source folds to +25.
        for t, offset, angles in [(0, 0, (25,)), (1, 1, (-55, 155)), (2, 3, (-90, 0, 90))]:
            for slot, theta in enumerate(angles, offset):
                a = math.radians(theta)
                y[0, t, slot, :, 6] = torch.tensor([1., math.cos(a), math.sin(a), 3.])
                expected[0, t, 6] |= np.abs(grid - (25 if theta == 155 else theta)) <= 20
        out = sh._target(y)
        np.testing.assert_array_equal(out.numpy(), expected)
        self.assertEqual(int(out[0, 0, 6].sum()), 9)
        y[:, :, :, 2].neg_()
        self.assertTrue(torch.equal(sh._target(y), out.flip(-1)))

    def test_direction_loss_ignores_absent_and_unsupported_cells(self):
        shape = (1, 50, 13)
        on = torch.zeros((*shape, 37), dtype=torch.bool)
        on[0, 15, 7, 18] = on[0, 15, 11, 18] = True
        supported = torch.ones(13, dtype=torch.bool)
        supported[11] = False

        def loss(loc):
            return float(sh._loss(torch.zeros(shape), loc, on, torch.ones(1, 50),
                                  torch.ones(13), supported))

        z = torch.zeros(on.shape)
        initial = loss(z)
        z[0, 0] = z[0, 15, 11] = 5
        self.assertAlmostEqual(loss(z), initial, delta=1e-7)
        z[0, 15, 7, 18] = 5
        self.assertLess(loss(z), initial)

    def test_alignment_in_time_splice(self):
        ids = torch.arange(4, dtype=torch.float32)
        x = ids[:, None, None, None].expand(4, 7, 251, 64).clone()
        emb = ids[:, None, None].expand(4, 50, 1536).clone()
        y = ids[:, None, None, None].expand(4, 50, 13, 37).clone()
        with patch.object(sh, "SPLICE_PROB", 1.):
            xx, ee, yy, ww = sh._augment(x, emb, y, ids + 1, torch.Generator().manual_seed(92))
        self.assertTrue(torch.equal(xx[:, 2, :250:5, 0], ee[..., 0]))
        self.assertTrue(torch.equal(yy[..., 0, 0], ee[..., 0]))
        self.assertTrue(torch.equal((ee[..., 0] + 1)[ww > 0], ww[ww > 0]))
        self.assertTrue(torch.all((ww == 0).sum(1) == 2))

    def test_untrained_head_forward_and_mirror(self):
        rng = np.random.default_rng(202503)
        x = rng.uniform(0., 1., (2, 7, 251, 64)).astype(np.float32)
        x[:, :4] *= -80
        x[:, 4] = 2 * x[:, 4] - 1
        tokens = rng.normal(size=(2, 50, 1536)).astype(np.float16)
        tx, te = torch.from_numpy(x), torch.from_numpy(tokens).float()
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            head = sh._Head().eval()
            head.supported[-1] = False
            state = head.state_dict()
            mirror = sh._mirror(tx)
            self.assertTrue(torch.equal(tx, sh._mirror(mirror)))
            self.assertTrue(torch.equal(mirror[:, 0], tx[:, 1]))
            self.assertTrue(torch.equal(mirror[:, 4], -tx[:, 4]))
            active, loc = head(tx, te)
            event2, loc2 = head(tx, te * 0)
            self.assertTrue(torch.equal(loc, loc2))
            self.assertFalse(torch.equal(active, event2))
            mirror_active, mirror_loc = head(mirror, te)
            one = active.sigmoid()[..., None] * loc.sigmoid()
            two = mirror_active.sigmoid()[..., None] * mirror_loc.sigmoid().flip(-1)
            expected = (one + two) * .5
            expected[:, :, -1] = 0
            q = sh.predict(state, x, tokens, "cpu")
            self.assertEqual(q.shape, (2, 50, 13, 37))
            self.assertEqual(q.dtype, np.float32)
            self.assertTrue(((q >= 0) & (q <= 1)).all())
            np.testing.assert_allclose(q, expected.numpy(), atol=1e-6)
            np.testing.assert_allclose(sh.predict(state, mirror.numpy(), tokens, "cpu"), q[..., ::-1], atol=1e-6)
            np.testing.assert_allclose(sh.predict(state, x[:1], tokens[:1], "cpu"), q[:1], atol=1e-6)
            # The extra 5.0 s STFT centre has no corresponding label.
            x[:, :, 250] += 3.
            np.testing.assert_array_equal(sh.predict(state, x, tokens, "cpu"), q)
            x[0, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                sh.predict(state, x, tokens, "cpu")


if __name__ == "__main__":
    names = {"trajectory": ["TrajectoryTests"], "proxy": ["DecisionTests", "SectorTests"], "all": []}
    unittest.main(argv=[sys.argv[0], *names[PART]], verbosity=2)
