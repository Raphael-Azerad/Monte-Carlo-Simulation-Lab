"""Monte Carlo simulation engines."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
import pandas as pd

from monte_carlo_portfolio_lab.exceptions import SimulationError
from monte_carlo_portfolio_lab.portfolio import Portfolio
from monte_carlo_portfolio_lab.scenarios import (
    apply_parametric_scenario,
    apply_return_scenario,
)


@dataclass(frozen=True)
class SimulationConfig:
    """Simulation inputs shared by all engines."""

    horizon_days: int
    simulations: int
    seed: int = 42
    volatility_multiplier: float = 1.0
    mean_shift: float = 0.0
    correlation_stress: float = 0.0

    def __post_init__(self) -> None:
        if self.horizon_days < 1 or self.simulations < 1:
            raise SimulationError("Horizon and simulation count must be positive.")
        if not 0 <= self.correlation_stress <= 1 or self.volatility_multiplier < 0:
            raise SimulationError(
                "Invalid correlation stress or volatility multiplier."
            )
        if not np.isfinite([self.mean_shift, self.volatility_multiplier]).all():
            raise SimulationError("Scenario inputs must be finite.")


@dataclass(frozen=True)
class SimulationResult:
    """Container for simulated portfolio paths."""

    paths: pd.DataFrame
    daily_returns: pd.DataFrame
    engine_name: str
    config: SimulationConfig
    initial_capital: float
    pairing: object | None = None

    @property
    def terminal_values(self) -> pd.Series:
        """Final simulated portfolio values."""

        return self.paths.iloc[-1]


class SimulationEngine(Protocol):
    """Protocol for portfolio simulation engines."""

    name: str

    def run(
        self, returns: pd.DataFrame, portfolio: Portfolio, config: SimulationConfig
    ) -> SimulationResult:
        """Run a simulation and return portfolio paths."""


def simulate_pair(
    engine: SimulationEngine,
    returns: pd.DataFrame,
    portfolio: Portfolio,
    benchmark: Portfolio,
    config: SimulationConfig,
) -> tuple[SimulationResult, SimulationResult]:
    """Replay identical seeded market draws with different allocation vectors."""
    universe = sorted(set(portfolio.tickers) | set(benchmark.tickers))
    pairing = object()

    def replay(allocation: Portfolio) -> SimulationResult:
        weights = allocation.weights.reindex(universe, fill_value=0.0)
        result = engine.run(returns, replace(allocation, weights=weights), config)
        return replace(result, pairing=pairing)

    return replay(portfolio), replay(benchmark)


class ParametricMonteCarloEngine:
    """Monte Carlo engine using correlated multivariate normal log returns."""

    name = "Parametric Monte Carlo"

    def run(
        self, returns: pd.DataFrame, portfolio: Portfolio, config: SimulationConfig
    ) -> SimulationResult:
        """Simulate future portfolio values from mean and covariance estimates."""

        aligned = returns.reindex(columns=portfolio.tickers).dropna(how="any")
        if len(aligned) < 2 or not np.isfinite(aligned.to_numpy()).all():
            raise SimulationError("Need at least two complete, finite return rows.")
        mean_returns, cov = apply_parametric_scenario(
            aligned.mean(),
            aligned.cov(),
            config.volatility_multiplier,
            config.mean_shift,
            config.correlation_stress,
        )
        rng = np.random.default_rng(config.seed)
        # Bound temporary asset draws independently of the simulation count.
        daily = np.empty((config.horizon_days, config.simulations))
        batch = max(1, 500_000 // (config.simulations * len(portfolio.tickers)))
        try:
            for start in range(0, config.horizon_days, batch):
                block = daily[start : start + batch]
                samples = rng.multivariate_normal(
                    mean_returns.to_numpy(),
                    cov.to_numpy(),
                    size=block.shape,
                    check_valid="raise",
                )
                np.expm1(samples, out=samples)
                block[:] = samples @ portfolio.weights.to_numpy()
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise SimulationError(
                "Covariance matrix is not usable for simulation."
            ) from exc
        return _build_result(daily, portfolio, config, self.name)


class HistoricalBootstrapEngine:
    """Monte Carlo engine using resampled historical asset returns."""

    name = "Historical Bootstrap"

    def run(
        self, returns: pd.DataFrame, portfolio: Portfolio, config: SimulationConfig
    ) -> SimulationResult:
        """Simulate future values by resampling historical return rows."""

        aligned = returns.reindex(columns=portfolio.tickers).dropna(how="any")
        if len(aligned) < 2 or not np.isfinite(aligned.to_numpy()).all():
            raise SimulationError("Need at least two complete, finite return rows.")
        stressed = apply_return_scenario(
            aligned,
            config.volatility_multiplier,
            config.mean_shift,
        )
        rng = np.random.default_rng(config.seed)
        row_index = rng.integers(
            0, len(stressed), size=(config.horizon_days, config.simulations)
        )
        # Only one portfolio return is needed per historical observation.
        daily = np.expm1(stressed.to_numpy()) @ portfolio.weights.to_numpy()
        return _build_result(daily[row_index], portfolio, config, self.name)


def _build_result(
    daily: np.ndarray,
    portfolio: Portfolio,
    config: SimulationConfig,
    engine_name: str,
) -> SimulationResult:
    """Convert simulated daily simple returns into value paths."""

    growth = np.cumprod(1 + daily, axis=0)
    values = portfolio.initial_capital * growth
    if not np.isfinite(values).all() or (values <= 0).any():
        raise SimulationError("Simulated wealth exceeded numeric limits.")
    index = pd.RangeIndex(1, config.horizon_days + 1, name="day")
    columns = pd.RangeIndex(1, config.simulations + 1, name="simulation")
    return SimulationResult(
        paths=pd.DataFrame(values, index=index, columns=columns),
        daily_returns=pd.DataFrame(daily, index=index, columns=columns),
        engine_name=engine_name,
        config=config,
        initial_capital=portfolio.initial_capital,
    )
