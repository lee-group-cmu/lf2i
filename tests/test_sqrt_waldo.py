import numpy as np
from sklearn.linear_model import LinearRegression

from lf2i.test_statistics import SqrtWaldo, Waldo


def test_sqrt_waldo_is_square_root_of_waldo():
    rng = np.random.default_rng(0)
    theta = rng.uniform(-1, 1, size=(500, 1))
    x = theta + rng.normal(0, 0.1, size=(500, 1))
    kwargs = dict(estimator=LinearRegression(), poi_dim=1, estimation_method='prediction',
                  cond_variance_estimator=LinearRegression())
    waldo, sqrt_waldo = Waldo(**kwargs), SqrtWaldo(**kwargs)
    waldo.estimate(parameters=theta, samples=x)
    sqrt_waldo.estimate(parameters=theta, samples=x)

    w = waldo.evaluate(parameters=theta[:10], samples=x[:10], mode='critical_values')
    s = sqrt_waldo.evaluate(parameters=theta[:10], samples=x[:10], mode='critical_values')
    assert np.allclose(s, np.sqrt(w))
