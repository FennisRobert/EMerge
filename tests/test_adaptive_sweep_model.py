# [Written by Claude] All code in this file was written by Claude (AI).
import numpy as np


def test_model_on_support_points():
    """The S-parameter model is finite everywhere when evaluated on its own samples. The 1/0 of a support point made
    the BLAS of macOS return NaN for all higher frequencies as well, so the curve stopped halfway the plot."""
    from emerge._emerge.physics.microwave.adaptive_sweep import AAAModel

    rng = np.random.default_rng(0)
    x = np.linspace(-1, 1, 1001)
    for _ in range(500):
        m = rng.integers(3, 22)
        hits = rng.choice(len(x), 2, replace=False)
        support = rng.permutation(np.r_[x[hits], rng.uniform(-1, 1, m - 2)])
        values, weights = rng.normal(size=(2, m, 2)) @ np.array([1, 1j])
        model = AAAModel(support, values[:, None], weights, 0.0)
        result = model(x)[:, 0]
        assert np.all(np.isfinite(result))
        for h in hits:
            assert result[h] == values[support == x[h]][0]
        # Next to the samples: the same as the formula, point by point
        for i in np.setdiff1d(rng.integers(0, len(x), 5), hits):
            c = weights / (x[i] - support)
            assert np.isclose(result[i], np.sum(c * values) / np.sum(c), rtol=1e-9)
