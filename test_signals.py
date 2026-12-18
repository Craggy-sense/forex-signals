import numpy as np
import pandas as pd
import pytest

from backtest import run_backtest
from signals import add_indicators, add_votes, rsi


def make_prices(values):
    idx = pd.date_range("2020-01-01", periods=len(values), freq="B")
    close = pd.Series(values, index=idx, dtype=float)
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close})


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    down = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert rsi(up).iloc[-1] == pytest.approx(100.0)
    assert rsi(down).iloc[-1] == pytest.approx(0.0)


def test_steady_uptrend_votes_bullish_trend_and_bearish_rsi():
    df = add_votes(add_indicators(make_prices(np.linspace(1.0, 2.0, 300))))
    last = df.iloc[-1]
    assert last["vote_trend"] == 1
    assert last["vote_rsi"] == -1  # overbought after a straight-line rise


def test_no_signal_before_indicators_ready():
    df = add_votes(add_indicators(make_prices(np.linspace(1.0, 2.0, 300))))
    assert (df.loc[~df["ready"], "signal"] == "WAIT").all()


def test_backtest_has_no_lookahead():
    # Price jumps on one day; a signal formed on that same day must not capture the jump.
    values = [1.0] * 250 + [1.1] + [1.1] * 20
    df = add_votes(add_indicators(make_prices(values)))
    df["signal"] = "WAIT"
    jump_day = df.index[250]
    df.loc[jump_day, "signal"] = "BUY"
    data, _ = run_backtest(df, cost=0.0)
    assert data.loc[jump_day, "position"] == 0
    assert data.loc[jump_day, "strategy_ret"] == 0


def test_stop_loss_exits_at_stop_price():
    from backtest import run_backtest_sltp, trade_list
    df = add_votes(add_indicators(make_prices([1.0] * 260)))
    df["ATR"] = 0.01
    df["High"], df["Low"] = df["Close"] + 0.002, df["Close"] - 0.002
    df["signal"] = "WAIT"
    df.loc[df.index[230]:, "signal"] = "BUY"
    df.loc[df.index[240], "Low"] = 0.9  # falls through the 1.5 x ATR stop (entry 1.0 -> stop 0.985)
    data, _ = run_backtest_sltp(df, sl_atr=1.5, tp_atr=3.0, cost=0.0)
    trades = trade_list(data)
    assert trades.iloc[0]["exit_reason"] == "stop-loss"
    assert trades.iloc[0]["return"] == pytest.approx(-0.015)


def test_costs_reduce_returns():
    df = add_votes(add_indicators(make_prices(1 + 0.05 * np.sin(np.arange(600) / 10))))
    _, free = run_backtest(df, cost=0.0)
    _, costly = run_backtest(df, cost=0.001)
    assert costly["total_return"] < free["total_return"]


def test_paper_trading_subtracts_costs_and_compounds():
    import setups
    base = {"sym": "EURUSD", "code": "RSI", "side": 1, "bar": "2026-12-02T10:00:00+00:00",
            "entry": 1.1000, "sl": 1.0985, "tp": 1.1030, "trend": 1}
    state = {"alerts": {"a": {**base, "result": 2.0}, "b": {**base, "result": -1.0}, "c": {**base, "result": None}}}
    df = setups.finished(state)  # 15-pip stop, 1.5 pips of cost -> 0.1R per trade
    assert list(df["net"]) == pytest.approx([1.9, -1.1])
    balance, drawdown = setups.paper_account(df["net"])
    assert balance == pytest.approx(1000 * 1.019 * 0.989)
    assert drawdown == pytest.approx(-0.011)
    assert "Paper account" in setups.scorecard(state)
    assert "no finished" in setups.scorecard({"alerts": {}})
