import numpy as np

from lf2i.utils.other_methods import split_conformal_prediction_sets


class Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_split_conformal_toy_interval():
    # mean 0 and log-variance 0 (variance 1): calibration scores are theta^2 = [1, 4, 9, 16].
    # At level 0.5 with n = 4, the quantile level is ceil(5 * 0.5) / 4 = 0.75; np.quantile(..., 0.75, method="higher")
    # takes position 0.75 * (n - 1) = 2.25 rounded up to index 3 -> score 16, so the set is |theta| <= 4.
    T_prime = (np.array([1.0, 2.0, 3.0, 4.0]), np.zeros((4, 1)))
    grid = np.arange(-5.0, 6.0)
    bounds = split_conformal_prediction_sets(Constant(0.0), Constant(0.0), np.zeros((2, 1)), grid,
                                             confidence_level=0.5, param_dim=1, T_prime=T_prime)
    assert np.array_equal(bounds, [[-4.0, 4.0], [-4.0, 4.0]])
