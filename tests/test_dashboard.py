"""Exercise the dashboard without external data or credentials."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest


def test_dashboard(monkeypatch):
    def download(tickers, **kwargs):
        symbols = [tickers] if isinstance(tickers, str) else tickers
        days = pd.bdate_range("2022-01-01", periods=550)
        rng = np.random.default_rng(32)
        prices = pd.DataFrame(
            {
                symbol: 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, len(days))))
                for symbol in symbols
            },
            index=days,
        )
        if symbols == ["^IRX"]:
            prices.iloc[:, 0] = 4.0
        return pd.concat({"Close": prices}, axis=1)

    monkeypatch.setattr("yfinance.download", download)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45
    ).run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert len(app.get("plotly_chart")) > 0

    app.text_input[0].set_value("SPY, SPY").run()
    assert not app.exception
    assert "only once" in app.error[0].value
