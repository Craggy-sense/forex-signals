"""Learning from results: the bot rates every alert from how similar alerts have actually done.

Rating = expected result in R after costs, for this setup on this pair:
  1. Start from the setup's average in the 8-year backtest, worth PRIOR trades of evidence.
  2. Blend in every finished paper trade of that setup (all pairs).
  3. Blend in the finished trades of that setup on this pair, again with PRIOR trades of caution.
So a few lucky or unlucky trades move a rating only a little, and repeated mistakes move it a lot.
Ratings only ever use trades that had finished before the alert fired. Nothing is muted: alerts are labelled,
and a second paper account takes only the 👍 ones, which shows whether the learning really helps.
"""
from __future__ import annotations

import heapq
from collections import defaultdict

PRIOR = 50
# Average net R per trade in research/setups_backtest.py, 2019-2026
BACKTEST = {'MA': -0.174, 'PDH': -0.157, 'PDL': -0.133, 'ROUND': -0.14, 'RSI': -0.174}


class Learner:
    def __init__(self, backtest: dict | None = None):
        self.backtest = BACKTEST if backtest is None else backtest
        self.n, self.total = defaultdict(int), defaultdict(float)

    def add(self, code: str, sym: str, net: float) -> None:
        for key in (code, (code, sym)):
            self.n[key] += 1
            self.total[key] += net

    def rating(self, code: str, sym: str) -> float:
        setup = (PRIOR * self.backtest.get(code, 0.0) + self.total[code]) / (PRIOR + self.n[code])
        pair = (code, sym)
        return (PRIOR * setup + self.total[pair]) / (PRIOR + self.n[pair])


def replay(trades: list[tuple], backtest: dict | None = None) -> tuple[list[float], Learner]:
    """Ratings as they stood when each alert fired. trades: (opened, closed, code, sym, net), any order.
    Returns ratings in the input order, and the learner after every trade."""
    learner, pending, ratings = Learner(backtest), [], [0.0] * len(trades)
    for i in sorted(range(len(trades)), key=lambda k: trades[k][0]):
        opened, closed, code, sym, net = trades[i]
        while pending and pending[0][0] <= opened:
            learner.add(*heapq.heappop(pending)[2])
        ratings[i] = learner.rating(code, sym)
        heapq.heappush(pending, (closed, i, (code, sym, net)))
    for _, _, trade in pending:
        learner.add(*trade)
    return ratings, learner


def label(rating: float) -> str:
    return (f"🧠 Bot's rating: {'👍' if rating > 0 else '👎'} {rating:+.2f}R expected "
            f"({'similar alerts have paid' if rating > 0 else 'similar alerts have lost money'} so far)")
