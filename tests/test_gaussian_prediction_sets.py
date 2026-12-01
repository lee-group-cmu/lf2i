import numpy as np
from scipy.stats import norm

from lf2i.utils.other_methods import LOG_VARIANCE_BIAS_CORRECTION, gaussian_prediction_sets


class Constant:
    """Stub estimator whose predict() returns the same value for every sample."""
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_log_variance_uses_bias_corrected_variance():
    # mean 0, predicted log-variance 0 -> variance 2 e^gamma ~ 3.56, so the half-width is z * 1.887
    bounds = gaussian_prediction_sets(Constant(0.0), Constant(0.0), np.zeros((3, 1)), confidence_level=0.95, param_dim=1)
    z = norm.ppf(0.975)
    assert np.isclose(LOG_VARIANCE_BIAS_CORRECTION, 2 * np.exp(np.euler_gamma))
    assert np.allclose(bounds, [[-z * np.sqrt(LOG_VARIANCE_BIAS_CORRECTION), z * np.sqrt(LOG_VARIANCE_BIAS_CORRECTION)]] * 3)


def test_linear_variance_is_used_as_is():
    # mean 1, predicted variance 4 -> 1 +/- 2z
    bounds = gaussian_prediction_sets(Constant(1.0), Constant(4.0), np.zeros((2, 1)), confidence_level=0.95, param_dim=1,
                                      log_variance=False)
    z = norm.ppf(0.975)
    assert np.allclose(bounds, [[1 - 2 * z, 1 + 2 * z]] * 2)
