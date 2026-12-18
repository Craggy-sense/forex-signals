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


def test_lead_big_move_follow_enters_after_13h_and_exits_at_20h():
    import datetime as dt
    import leads
    idx = pd.date_range("2026-01-05", "2026-02-06 23:00", freq="h", tz="UTC")  # London = UTC in winter
    d = pd.DataFrame({"Open": 100.0, "High": 100.5, "Low": 99.5, "Close": 100.0}, index=idx)  # daily ATR = 1
    day = idx.normalize() == pd.Timestamp("2026-02-05", tz="UTC")
    d.loc[day & (idx.hour == 13), ["High", "Close"]] = 101.0
    late = day & (idx.hour >= 14)
    d.loc[late, ["Open", "High", "Low", "Close"]] = [101.0, 101.6, 100.9, 101.5]
    d.loc[day & (idx.hour == 20), "Open"] = 101.5
    got = [t for t in leads.lead_trades("XAUUSD", d, cost=0.05, start=dt.date(2026, 2, 5)) if t["day"] == "2026-02-05"
           and t["lead"] == "big-move follow"]
    assert len(got) == 1 and got[0]["side"] == 1
    assert got[0]["net"] == pytest.approx((0.5 - 0.05) / 0.5)  # +0.5 move, 0.5 stop, minus cost
    open_day = d[d.index < "2026-02-05 18:00+00:00"]  # trade still running: not recorded yet
    assert not [t for t in leads.lead_trades("XAUUSD", open_day, 0.05, dt.date(2026, 2, 5)) if t["lead"] == "big-move follow"]


def test_learning_uses_only_finished_trades_and_turns_negative_after_mistakes():
    import learn
    losses = [(i * 10, i * 10 + 5, "RSI", "EURUSD", -1.0) for i in range(30)]
    ratings, learner = learn.replay(losses, {})
    assert ratings[0] == 0 and ratings[1] < 0 and ratings[29] < ratings[1]
    assert learner.rating("RSI", "EURUSD") < learner.rating("RSI", "GBPUSD") < 0  # same setup, other pair: milder
    assert learner.rating("MA", "EURUSD") == 0  # a different setup is not blamed
    overlapping = [(0, 100, "RSI", "EURUSD", -1.0), (50, 120, "RSI", "EURUSD", 2.0)]
    assert learn.replay(overlapping, {})[0] == [0.0, 0.0]  # first trade still open when the second fires


def test_daily_report_lists_new_results_once():
    import datetime as dt
    import setups
    now = dt.datetime(2026, 12, 18, 18, 5, tzinfo=dt.timezone.utc)
    base = {"sym": "EURUSD", "code": "RSI", "side": 1, "bar": "2026-12-18T10:00:00+00:00", "entry": 1.1, "sl": 1.0985,
            "tp": 1.103, "trend": 1, "closed": "2026-12-18T12:00:00+00:00"}
    old = {**base, "bar": "2026-12-10T10:00:00+00:00", "closed": "2026-12-10T12:00:00+00:00", "result": -1.0}
    state = {"alerts": {"old": old, "win": {**base, "result": 2.0}, "loss": {**base, "side": -1, "result": -1.0},
                        "open": {**base, "result": None}},
             "leads": {"x": {"sym": "XAUUSD", "lead": "big-move follow", "side": -1, "day": "2026-12-17", "net": -1.06}}}
    text, told = setups.daily_report(state, now)
    assert "2 closed: 1 won, 1 lost, +0.8R" in text and "1 still running" in text
    assert "$989 → $997" in text and "✅ EURUSD BUY RSI extreme +1.9R" in text and "❌ XAUUSD SELL big-move follow -1.1R" in text
    for record in told:
        record["told"] = True
    state["daily"] = "2026-12-18"
    assert "No trades closed" in setups.daily_report(state, now + dt.timedelta(days=3))[0]
    print(text)
