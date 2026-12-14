import numpy as np
import pandas as pd
import pytest

from monte_carlo_portfolio_lab.metrics import summarize_simulation
from monte_carlo_portfolio_lab.portfolio import Portfolio
from monte_carlo_portfolio_lab.simulation import (
    HistoricalBootstrapEngine,
    ParametricMonteCarloEngine,
    SimulationConfig,
    SimulationResult,
)


@pytest.mark.parametrize(
    "engine", [HistoricalBootstrapEngine(), ParametricMonteCarloEngine()]
)
def test_rebalance_in_simple_returns(engine):
    history = np.log(pd.DataFrame({"A": [2.0, 2.0], "B": [0.5, 0.5]}))
    portfolio = Portfolio.from_mapping({"A": 0.5, "B": 0.5}, 100)
    result = engine.run(history, portfolio, SimulationConfig(2, 3))
    np.testing.assert_allclose(result.terminal_values, 156.25)


def test_first_loss_and_downside_rms():
    daily = pd.DataFrame({0: [-0.1, -0.1, 0.2]})
    result = SimulationResult(
        100 * (1 + daily).cumprod(), daily, "fixture", SimulationConfig(3, 1), 100
    )
    metrics = summarize_simulation(result, 0, risk_free_rate=0)
    assert metrics["maximum_drawdown"] == pytest.approx(-0.19)
    assert metrics["downside_volatility"] == pytest.approx(np.sqrt(0.02 * 252 / 3))
    assert metrics["sharpe_ratio"] == pytest.approx(0)


def test_fractional_tail_with_ties():
    daily = pd.DataFrame([[-0.4] + [-0.1] * 29])
    result = SimulationResult(
        100 * (1 + daily), daily, "fixture", SimulationConfig(1, 30), 100
    )
    metrics = summarize_simulation(result, 0)
    assert metrics["conditional_value_at_risk_95"] == pytest.approx(-0.3)
    assert np.isnan(metrics["sharpe_ratio"])


def test_constant_returns_have_no_sharpe():
    daily = pd.DataFrame({0: [0.01] * 10})
    result = SimulationResult(
        100 * (1 + daily).cumprod(), daily, "fixture", SimulationConfig(10, 1), 100
    )
    assert np.isnan(summarize_simulation(result, 0)["sharpe_ratio"])
