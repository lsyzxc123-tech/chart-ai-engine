"""조건 계산이 예시 값으로 끝까지 도는지 (가짜 가격, 네트워크 없음)"""
import os
import sys

import numpy as np
import pandas as pd

os.environ.pop("CORE_DIR", None)
os.environ["CORE_SAMPLE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import conditions as K  # noqa: E402


def panel(n=400, m=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    cols = [f"T{i}" for i in range(m)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, (n, m)), axis=0)), index=idx, columns=cols)
    P = {"Close": close, "Open": close.shift(1).fillna(close), "High": close * 1.01, "Low": close * 0.99,
         "Volume": pd.DataFrame(rng.integers(1e6, 5e6, (n, m)).astype(float), index=idx, columns=cols)}
    return P, close["T0"]


def test_signals_run_on_fake_prices():
    P, spy = panel()
    ind = K.indicators(P, spy)
    sigs = K.signals(ind, P["Close"])
    assert set(sigs) == set(K.CONDITIONS)
    for sig, score in sigs.values():
        assert sig.shape == P["Close"].shape and score.shape == P["Close"].shape
    assert set(K.market_regime(spy, P["Close"].index).unique()) <= set(K.MARKET)
