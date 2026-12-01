import torch

from lf2i.estimators.torch_utils.quantile_regressor import ScaledQuantileRegressor


def test_predictions_are_flat_outside_the_clamp_range():
    torch.manual_seed(0)
    X = torch.linspace(0, 1, 200).reshape(-1, 1)
    y = 2 * X.reshape(-1)
    qr = ScaledQuantileRegressor(quantiles=(0.5,), epochs=2, clamp_lo=0.2, clamp_hi=0.8).fit(X, y)

    at = lambda v: qr.predict(torch.tensor([[v]])).item()
    assert at(-5.0) == at(0.2)
    assert at(5.0) == at(0.8)
