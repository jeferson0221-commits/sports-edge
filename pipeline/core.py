"""Shared maths for Sports Edge. Home perspective, points. No market inputs in the margin."""
import json, math, os
from datetime import datetime, timezone
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK, DATA = os.path.join(ROOT, "work"), os.path.join(ROOT, "site", "data")
os.makedirs(WORK, exist_ok=True); os.makedirs(DATA, exist_ok=True)

def now_iso(): return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")

import collect
fetch = collect.fetch                                    # every download is checked, see collect.py
MODEL, STATE = os.path.join(ROOT, "model"), collect.STATE
def folder(name):
    """site/data is shown to the public, model holds the trained numbers, state is the memory between runs."""
    return MODEL if name.startswith(("params_", "inj_memory_", "inj_params")) else STATE if name in ("log.json", "lines.json") else DATA

def load_json(name, default=None):
    p = os.path.join(folder(name), name)
    return json.load(open(p)) if os.path.exists(p) else default

def save_json(name, obj):
    p = os.path.join(folder(name), name)
    with open(p + ".tmp", "w") as f: json.dump(obj, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    os.replace(p + ".tmp", p)

# ---------- geography ----------
def miles(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))

# ---------- strength ----------
class Ratings:
    """Ridge ratings from margins. Use fit(before=date): only games strictly before that date are used.
    games: DataFrame[date(datetime64), season, home, away, margin, neutral(bool)]. Margins are capped to limit blowouts."""
    def __init__(self, games, half_life_days, prior_games, cap, carry=0.6):
        g = games.dropna(subset=["margin"]).sort_values("date")
        self.g, self.hl, self.k, self.cap, self.carry = g, half_life_days, prior_games, cap, carry
        self.final = {}                      # season -> ({team: rating}, hfa)
    def fit(self, season, before, hfa_prior=None):
        """Returns (ratings dict, hfa, games played dict). Prior = carry * last season's final rating."""
        g = self.g[(self.g.season == season) & (self.g.date < before)]
        prior = {t: self.carry * r for t, r in self.final.get(season - 1, ({}, 0))[0].items()}
        teams = sorted(set(g.home) | set(g.away) | set(prior)); ix = {t: i for i, t in enumerate(teams)}; n = len(teams)
        if n == 0: return {}, hfa_prior or 0.0, {}
        h, a = g.home.map(ix).to_numpy(int), g.away.map(ix).to_numpy(int)
        w = 0.5 ** ((pd.Timestamp(before) - g.date).dt.days.to_numpy(float) / self.hl)
        y = g.margin.clip(-self.cap, self.cap).to_numpy(float); nn = (~g.neutral.astype(bool)).to_numpy(float)
        A = np.zeros((n + 1, n + 1)); b = np.zeros(n + 1)
        np.add.at(A, (h, h), w); np.add.at(A, (a, a), w); np.add.at(A, (h, a), -w); np.add.at(A, (a, h), -w)
        np.add.at(A, (h, n), w * nn); np.add.at(A, (n, h), w * nn); np.add.at(A, (a, n), -w * nn); np.add.at(A, (n, a), -w * nn)
        A[n, n] = (w * nn).sum(); np.add.at(b, h, w * y); np.add.at(b, a, -w * y); b[n] = (w * nn * y).sum()
        p = np.array([prior.get(t, 0.0) for t in teams])
        A[range(n), range(n)] += self.k; b[:n] += self.k * p
        hk = 200.0; A[n, n] += hk; b[n] += hk * (hfa_prior or 0.0)   # home edge leans on earlier seasons
        s = np.linalg.solve(A, b); cnt = pd.concat([g.home, g.away]).value_counts().to_dict()
        return dict(zip(teams, s[:n])), float(s[n]), cnt
    def close_season(self, season, hfa_prior=None):
        end = self.g[self.g.season == season].date.max() + pd.Timedelta(days=1)
        r, h, _ = self.fit(season, end, hfa_prior); self.final[season] = (r, h); return r, h

# ---------- effects ----------
def shrink(beta, se):
    """Positive-part shrinkage: |z|<=1 gets no weight, strong effects keep almost all of theirs."""
    if not se or not np.isfinite(se): return 0.0
    z2 = (beta / se) ** 2
    return float(beta * max(0.0, 1 - 1 / z2)) if z2 > 0 else 0.0

def strength(z, n):
    z = abs(z)
    return "strong" if z >= 3 and n >= 500 else "medium" if z >= 2 and n >= 200 else "weak" if z >= 1 else "none"

def ols(X, y, groups=None):
    """Joint least squares without intercept (caller centres). Cluster-robust SE when groups given. -> beta, se"""
    X, y = np.asarray(X, float), np.asarray(y, float); XtX = np.linalg.pinv(X.T @ X); b = XtX @ X.T @ y; e = y - X @ b
    if groups is None:
        V = XtX * (e @ e) / max(1, len(y) - X.shape[1])
    else:
        g = pd.factorize(np.asarray(groups))[0]; S = np.zeros((g.max() + 1, X.shape[1])); np.add.at(S, g, X * e[:, None]); V = XtX @ (S.T @ S) @ XtX
    return b, np.sqrt(np.maximum(np.diag(V), 0))

# ---------- probability ----------
def win_prob(margin, sigma): return 0.5 * (1 + math.erf(margin / (sigma * math.sqrt(2))))
def ml_prob(ml): return None if ml is None else (100 / (ml + 100) if ml > 0 else -ml / (-ml + 100))
def market_prob(ml_home, ml_away):
    """Moneyline win chance for home with the bookmaker's cut removed."""
    if ml_home is None or ml_away is None: return None
    h, a = ml_prob(ml_home), ml_prob(ml_away); return h / (h + a)

def edge(margin_home, spread_home):
    """(points, side). Positive points toward the side the model leans to, against the line."""
    if spread_home is None: return None, "none"
    e = round(margin_home + spread_home, 1); return abs(e), "home" if e > 0 else "away" if e < 0 else "none"

def beat(margin_home, spread_home, side):
    """'w','l','p' for the given side against the spread."""
    d = (margin_home + spread_home) * (1 if side == "home" else -1); return "w" if d > 0 else "l" if d < 0 else "p"

def starters():
    """Sourced quarterback news: {(game id, team abbr): {name, status: confirmed|expected|unsettled, out, why, src: {name, url}, date}}. Game ids expire by themselves."""
    return {(x["game"], x["team"]): x for x in (load_json("starters.json") or {}).get("items", [])}

def grade(league, games_home, games_away, injury_report, key_questionable, abs_edge, edge_p90, extra=()):
    """Fixed rule, no result was used to set it. Starts at A, loses a level per problem. A gap of 6 points or more is always C. Returns (grade, reasons)."""
    need = {"nfl": 6, "cfb": 6, "nba": 15, "cbb": 10}[league]; drop, why = 0, []
    if min(games_home, games_away) < need: drop += 1; why.append(f"One team has played fewer than {need} games.")
    if not injury_report: drop += 1; why.append("There is no open injury list for this league, so injuries are not in the number.")
    if key_questionable: drop += 1; why.append("A key player's status is not settled.")
    for x in extra: drop += 1; why.append(x)
    if abs_edge is not None and edge_p90 and abs_edge >= min(edge_p90, 6): drop += 2 if abs_edge >= 6 else 1; why.append("Unusually far from the betting line, which often means the model is missing something.")
    if not why: why.append("Enough games played and injury report in" + (", and no unusual gap to the line." if abs_edge is not None else ". There is no line to compare with yet."))
    return "ABC"[min(drop, 2)], why

def round_chain(points, total=None):
    """Round to 0.1 so the parts sum exactly to the rounded total. Returns (rounded parts, total)."""
    p = np.asarray(points, float); total = round(float(p.sum()) if total is None else total, 1)
    f = np.floor(p * 10 + 1e-9); need = int(round(total * 10 - f.sum())); order = np.argsort(-(p * 10 - f), kind="stable")
    live = [i for i in order if abs(p[i]) > 1e-9] or list(order)
    for j in range(abs(need)): f[live[j % len(live)]] += 1 if need > 0 else -1
    return [round(x / 10, 1) + 0.0 for x in f], total
