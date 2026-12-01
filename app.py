"""Forex signals dashboard. Run with:  .venv/bin/streamlit run app.py"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from datetime import datetime, timezone

from backtest import run_backtest, run_backtest_sltp, trade_list
from signals import PAIRS, analyse, latest_signal, pip_size

st.set_page_config(page_title="Forex Signals", page_icon="📈", layout="wide")

COLORS = {"BUY": "#16a34a", "SELL": "#dc2626", "WAIT": "#6b7280"}
VOTE = {1: "▲ bullish", -1: "▼ bearish", 0: "– neutral"}


@st.cache_data(ttl=3600, show_spinner=False)
def load(ticker: str) -> pd.DataFrame:
    return analyse(ticker)


st.title("📈 Forex Signals")
st.warning(
    "**Educational tool, not financial advice.** Signals come from simple technical rules "
    "(moving averages, MACD, RSI) on daily Yahoo Finance data. Check the backtest before trusting "
    "any signal: these rules have lost money on most pairs historically. Forex trading carries a "
    "high risk of loss."
)

cost_pips = st.sidebar.slider("Trading cost per position change (pips)", 0.0, 5.0, 2.0, 0.5)
st.sidebar.caption("1 pip ≈ 0.01% of price (0.01 for JPY pairs). Spread you pay your broker.")
st.sidebar.divider()
use_sltp = st.sidebar.toggle("Use stop-loss / take-profit", value=False)
sl_atr = st.sidebar.slider("Stop-loss (× ATR)", 0.5, 4.0, 1.5, 0.5, disabled=not use_sltp)
tp_atr = st.sidebar.slider("Take-profit (× ATR)", 0.5, 6.0, 3.0, 0.5, disabled=not use_sltp)
st.sidebar.caption(
    "ATR = the pair's average daily range over 14 days. Stops and targets scale with how "
    "much the pair normally moves."
)
st.sidebar.divider()
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()


def backtest(frame: pd.DataFrame):
    cost = cost_pips * 0.0001
    if use_sltp:
        return run_backtest_sltp(frame, sl_atr, tp_atr, cost)
    return run_backtest(frame, cost)

# ---- Overview table ----
rows, errors = [], []
with st.spinner("Loading prices…"):
    for name, ticker in PAIRS.items():
        try:
            df = load(ticker)
        except Exception as exc:  # network or Yahoo hiccup
            errors.append(f"{name}: {exc}")
            continue
        s = latest_signal(df)
        _, bt = backtest(df)
        rows.append({
            "Pair": name,
            "Signal": s["signal"],
            "Score": s["score"],
            "Trend": VOTE[s["trend"]],
            "MACD": VOTE[s["macd"]],
            "RSI": f"{s['rsi']:.1f} ({VOTE[s['rsi_vote']].split()[1]})",
            "Held (days)": s["held_days"],
            "Close": round(s["close"], 5),
            "Backtest return": bt["total_return"],
            "Buy & hold": bt["buy_hold_return"],
            "As of": s["date"],
        })

for e in errors:
    st.error(e)

if rows:
    table = pd.DataFrame(rows)
    st.subheader("Current signals")
    st.dataframe(
        table.style
        .map(lambda v: f"color: {COLORS.get(v, 'inherit')}; font-weight: 700", subset=["Signal"])
        .map(lambda v: "color: #16a34a" if v > 0 else "color: #dc2626", subset=["Backtest return", "Buy & hold"])
        .format({"Backtest return": "{:+.1%}", "Buy & hold": "{:+.1%}"}),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Score = Trend + MACD + RSI votes. BUY at +2 or more, SELL at −2 or less, otherwise WAIT. "
        "Backtest covers roughly the last 4 years after indicators warm up."
    )

# ---- Pair detail ----
st.divider()
pair = st.selectbox("Pair details", list(PAIRS), index=0)
try:
    df = load(PAIRS[pair])
except Exception as exc:
    st.error(f"Could not load {pair}: {exc}")
    st.stop()

data, stats = backtest(df)
view = df[df["ready"]].iloc[-365:]

s = latest_signal(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Signal", s["signal"], help="Sum of Trend, MACD and RSI votes")
c1.markdown(f"<span style='color:{COLORS[s['signal']]}'>score {s['score']:+d}</span>", unsafe_allow_html=True)
c2.metric("Close", f"{s['close']:.5f}")
c3.metric("RSI (14)", f"{s['rsi']:.1f}")
c4.metric("Signal held", f"{s['held_days']} days")

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"], low=view["Low"],
                             close=view["Close"], name="Price", showlegend=False), row=1, col=1)
fig.add_trace(go.Scatter(x=view.index, y=view["SMA_fast"], name="SMA 50", line=dict(width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=view.index, y=view["SMA_slow"], name="SMA 200", line=dict(width=1.5)), row=1, col=1)

changes = view[view["signal"] != view["signal"].shift()]
for sig, symbol in (("BUY", "triangle-up"), ("SELL", "triangle-down")):
    pts = changes[changes["signal"] == sig]
    fig.add_trace(go.Scatter(x=pts.index, y=pts["Close"], mode="markers", name=f"{sig} starts",
                             marker=dict(symbol=symbol, size=11, color=COLORS[sig])), row=1, col=1)

fig.add_trace(go.Bar(x=view.index, y=view["MACD_hist"], name="MACD hist", showlegend=False,
                     marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in view["MACD_hist"]]), row=2, col=1)
fig.add_trace(go.Scatter(x=view.index, y=view["RSI"], name="RSI", showlegend=False), row=3, col=1)
for level in (30, 70):
    fig.add_hline(y=level, line_dash="dot", line_color="#9ca3af", row=3, col=1)
fig.update_layout(height=650, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                  legend=dict(orientation="h", y=1.04))
fig.update_yaxes(title_text="MACD", row=2, col=1)
fig.update_yaxes(title_text="RSI", row=3, col=1)
st.plotly_chart(fig, use_container_width=True)

# ---- Backtest ----
mode = f"with stop-loss {sl_atr}× ATR / take-profit {tp_atr}× ATR" if use_sltp else "signals only, no stops"
st.subheader(f"Backtest: {pair}, {stats['start']} to {stats['end']}")
st.caption(f"Mode: {mode}. Change it in the sidebar.")
b1, b2, b3 = st.columns(3)
b1.metric("Strategy return", f"{stats['total_return']:+.1%}")
b2.metric("Buy & hold", f"{stats['buy_hold_return']:+.1%}")
b3.metric("Max drawdown", f"{stats['max_drawdown']:.1%}")
b4, b5, b6 = st.columns(3)
b4.metric("Trades", stats["trades"])
b5.metric("Win rate", f"{stats['win_rate']:.0%}")
b6.metric("Time in market", f"{stats['time_in_market']:.0%}")

eq = go.Figure()
eq.add_trace(go.Scatter(x=data.index, y=data["equity"], name="Following signals"))
eq.add_trace(go.Scatter(x=data.index, y=data["buy_hold"], name="Buy & hold"))
eq.update_layout(height=320, yaxis_title="Growth of 1", margin=dict(l=10, r=10, t=10, b=10),
                 legend=dict(orientation="h", y=1.1))
st.plotly_chart(eq, use_container_width=True)
st.caption(
    "Signal decided at each day's close, position taken from the next day (no look-ahead). "
    "Includes the trading cost set in the sidebar; ignores leverage, swap/interest and slippage."
)

with st.expander("Trade list"):
    trades = trade_list(data).sort_values("entry", ascending=False)
    st.dataframe(trades.style.format({"return": "{:+.2%}"}), hide_index=True, use_container_width=True)

# ---- Stop-loss / take-profit levels and risk calculator ----
st.divider()
st.subheader("Risk calculator")
st.info(
    "This does the arithmetic for a trade **you** decide on. It doesn't recommend trades. "
    "The ATR levels below are a mechanical rule, and the backtest above shows how that rule did."
)

pip = pip_size(pair)
atr_pips = float(df["ATR"].iloc[-1]) / pip
direction = {"BUY": 1, "SELL": -1}.get(s["signal"], 0)
st.markdown(f"**{pair} average daily range (ATR 14):** {atr_pips:.0f} pips")
if direction:
    ref = s["close"]
    sl_price = ref - direction * sl_atr * atr_pips * pip
    tp_price = ref + direction * tp_atr * atr_pips * pip
    st.markdown(
        f"Rule-based levels for the current **{s['signal']}** signal, from the last close {ref:.5f}: "
        f"stop-loss {sl_price:.5f} ({sl_atr * atr_pips:.0f} pips), "
        f"take-profit {tp_price:.5f} ({tp_atr * atr_pips:.0f} pips), "
        f"reward-to-risk {tp_atr / sl_atr:.1f} : 1."
    )
else:
    st.markdown("The current signal is **WAIT**, so there are no rule-based levels.")


def pip_value_usd(pair_name: str) -> float | None:
    """USD value of one pip for one standard lot (100,000 units), for a USD account."""
    base, quote = pair_name.split("/")
    pip_in_quote = 100_000 * pip_size(pair_name)
    if quote == "USD":
        return pip_in_quote
    try:
        if base == "USD":
            return pip_in_quote / float(load(PAIRS[pair_name])["Close"].iloc[-1])
        quote_usd = float(load(f"{quote}USD=X")["Close"].iloc[-1])  # e.g. GBPUSD for EUR/GBP
        return pip_in_quote * quote_usd
    except Exception:
        return None


k1, k2, k3 = st.columns(3)
balance = k1.number_input("Account balance (USD)", min_value=0.0, value=1000.0, step=100.0)
risk_pct = k2.number_input("Risk per trade (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.5)
stop_pips = k3.number_input("Stop-loss distance (pips)", min_value=1.0,
                            value=float(round(sl_atr * atr_pips)), step=1.0)
pv = pip_value_usd(pair)
if pv is None:
    st.error("Could not fetch the exchange rate needed for this pair's pip value.")
else:
    risk_usd = balance * risk_pct / 100
    lots = risk_usd / (stop_pips * pv) if stop_pips and pv else 0
    r1, r2, r3 = st.columns(3)
    r1.metric("Money at risk", f"${risk_usd:,.2f}")
    r2.metric("Position size", f"{lots:.2f} lots", f"{lots * 100_000:,.0f} units", delta_color="off")
    r3.metric("Pip value at that size", f"${pv * lots:,.2f}")
    if lots < 0.01:
        st.warning("That's below the smallest common size (0.01 lots, a micro lot). Widen the risk or shrink the stop.")
    st.caption(
        f"1 standard lot of {pair} ≈ ${pv:,.2f} per pip. Size = money at risk ÷ (stop pips × pip value). "
        "Many traders cap risk at 1–2% per trade so a losing streak can't wipe out the account. "
        "Brokers' pip values, spreads and leverage differ, so check with yours."
    )

# ---- Trading sessions ----
st.divider()
st.subheader("Trading sessions (your time)")
SESSIONS = [("Sydney", 21, 6), ("Tokyo", 0, 9), ("London", 7, 16), ("New York", 12, 21)]  # UTC hours, winter
now_utc = datetime.now(timezone.utc)
local_offset = datetime.now().astimezone().utcoffset()


def local_hour(h: int) -> str:
    t = now_utc.replace(hour=h, minute=0) + local_offset
    return t.strftime("%H:%M")


def is_open(start: int, end: int) -> bool:
    h = now_utc.hour
    return start <= h < end if start < end else h >= start or h < end


sess = pd.DataFrame([
    {"Session": n, "Opens": local_hour(a), "Closes": local_hour(b), "Now": "🟢 open" if is_open(a, b) else "closed"}
    for n, a, b in SESSIONS
])
st.dataframe(sess, hide_index=True, use_container_width=False)
st.caption(
    f"The busiest, most liquid period is usually the London–New York overlap "
    f"({local_hour(12)}–{local_hour(16)} your time): tighter spreads and bigger moves. "
    "Quiet hours often have wider spreads. Times shift by an hour when Europe or the US change clocks. "
    "High-impact news (see your Telegram digest) can cause sharp, unpredictable moves."
)
