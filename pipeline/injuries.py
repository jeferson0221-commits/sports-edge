"""Injuries with memory: who is missing, what they are worth, and what usually happens when they return.
Owner: injury-lead.  Notes: docs/NOTES-injuries.md
TRAIN:  python3 pipeline/injuries.py train-nba | train-nfl | tables
DAILY:  load(date, slate) and build_players(slate, projections)"""
import os, re, sys, json, math
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, collect
from core import WORK, DATA, fetch

SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
NFLV = "https://github.com/nflverse/nflverse-data/releases/download/"
NBA_FIRST, NFL_FIRST = 2013, 2013
def nba_season(d): d = pd.Timestamp(d); return d.year + (d.month >= 9)
def nfl_season(d): d = pd.Timestamp(d); return d.year - (d.month < 4)

# =====================================================================  NBA
BOX = ['game_id','season','season_type','game_date','athlete_id','athlete_display_name','team_id','team_abbreviation','minutes','field_goals_made',
 'field_goals_attempted','three_point_field_goals_made','three_point_field_goals_attempted','free_throws_made','free_throws_attempted','offensive_rebounds',
 'defensive_rebounds','rebounds','assists','steals','blocks','turnovers','fouls','plus_minus','points','starter','did_not_play','reason',
 'athlete_position_abbreviation','home_away','team_score','opponent_team_id','opponent_team_abbreviation','opponent_team_score']

CUP_FINAL = {2024: "2023-12-09", 2025: "2024-12-17", 2026: "2025-12-16", 2027: "2026-12-11"}      # the league does not count this game in season records or averages
def cup_final(d, y):
    """True on rows of the NBA Cup final. Later seasons: the last December day (8th to 19th) with a single game."""
    if y < 2024: return pd.Series(False, index=d.index)
    if y in CUP_FINAL: return d.date == CUP_FINAL[y]
    n = d[(d.date.dt.month == 12) & d.date.dt.day.between(8, 19)].groupby("date").game_id.nunique(); n = n[n == 1]
    return d.date == n.index.max() if len(n) and d.date.max() > pd.Timestamp(y - 1, 12, 19) else pd.Series(False, index=d.index)
def nba_box(y, max_age_h=3):
    """One season of ESPN box scores (hoopR). Old seasons are cached as small parquet files."""
    cur = y >= nba_season(datetime.now(timezone.utc)); out = os.path.join(WORK, f"inj_nba_box_{y}.parquet")
    if not cur and os.path.exists(out): d = pd.read_parquet(out)
    else:
        p = fetch(f"{SDV}espn_nba_player_boxscores/player_box_{y}.csv", f"nba_pbox{y % 100}.csv", max_age_h if cur else 1e6)
        if p is None: return None
        d = pd.read_csv(p, low_memory=False); d = d[[c for c in BOX if c in d]]; d["reason"] = d.get("reason", pd.Series(index=d.index, dtype="string")).astype("string")
        d.to_parquet(out)
        if not cur: os.remove(p)
    d = d.copy(); d["date"] = pd.to_datetime(d.game_date); d["minutes"] = pd.to_numeric(d.minutes, errors="coerce")
    n = d.groupby("team_id").game_id.nunique(); d = d[d.team_id.isin(n[n >= max(1, 0.4 * n.max())].index)]      # drops All-Star teams
    d["plus_minus"] = pd.to_numeric(d.plus_minus, errors="coerce"); d["cup"] = cup_final(d, y)
    m = d.minutes.fillna(0)
    d["played"] = (m > 0) | (~d.did_not_play & d.minutes.notna() & (d.points.fillna(0) > 0))
    f = d[['points','field_goals_made','field_goals_attempted','free_throws_made','free_throws_attempted','offensive_rebounds','defensive_rebounds','steals','assists','blocks','fouls','turnovers']].fillna(0)
    d["gs"] = (f.points + .4 * f.field_goals_made - .7 * f.field_goals_attempted - .4 * (f.free_throws_attempted - f.free_throws_made) + .7 * f.offensive_rebounds
               + .3 * f.defensive_rebounds + f.steals + .7 * f.assists + .7 * f.blocks - .4 * f.fouls - f.turnovers)
    return d

COACH = "COACH'S DECISION"
WIN = 15                    # a player counts as "in the rotation" if he played in at least one of the team's last 15 games
NEW = 5                     # missed games (counting tonight) up to which an absence is "new" to the team rating
GS2PTS = 0.55               # points of margin per point of Game Score gap between teams (2013 to 2015 fit, see notes)
K_NOW, K_LAST = 400., 500.  # minutes of prior weight: this season's rate leans on last season's, last season's on replacement level

def nba_prior(y):
    """From the season before: Game Score per minute for each player and the replacement level (players under 12 minutes a game)."""
    b = nba_box(y); 
    if b is None: return {}, .28
    p = b[b.played]; a = p.groupby("athlete_id").agg(m=("minutes", "sum"), n=("game_id", "size"), g=("gs", "sum")); lo = a[a.m / a.n < 12]
    repl = float(lo.g.sum() / lo.m.sum()); return ((a.g + K_LAST * repl) / (a.m + K_LAST)).to_dict(), repl

def nba_panel(box, prior, repl, upcoming=None):
    """One row per team game and player who had already played for that team this season (and not since for another team).
    Every value uses only games strictly before that date. upcoming = {team_id: date} adds a row for a game not yet played (played = None)."""
    pl = box[box.played].sort_values("date"); hist = {}
    for a, g in pl.groupby("athlete_id"):
        hist[a] = (g.date.values, np.concatenate([[0], np.cumsum(g.minutes.fillna(0).values)]), np.concatenate([[0], np.cumsum(g.gs.values)]), g.team_id.values, g.minutes.fillna(0).values, g.points.fillna(0).values)
    meta = box.sort_values("date").groupby("athlete_id").agg(name=("athlete_display_name", "last"), pos=("athlete_position_abbreviation", "last"))
    why = {(g, a): r for g, a, r in box.loc[box.did_not_play, ["game_id", "athlete_id", "reason"]].itertuples(index=False)}
    rows = []
    for tid, tb in box.groupby("team_id"):
        gm = tb.groupby("game_id").date.first().sort_values(); gids, dates = list(gm.index), list(gm.values)
        if upcoming and tid in upcoming:
            d = np.datetime64(pd.Timestamp(upcoming[tid]).normalize()); k = [i for i, x in enumerate(dates) if x < d]; gids, dates = [gids[i] for i in k] + [None], [dates[i] for i in k] + [d]
        ix = {g: i for i, g in enumerate(gids) if g is not None}; n = len(gids); first = n - 1 if upcoming else 0
        if upcoming and tid not in upcoming: continue
        for a, g in tb[tb.played & tb.game_id.isin(ix)].groupby("athlete_id"):
            pt = np.zeros(n, bool); pt[[ix[x] for x in g.game_id]] = True; D, M, G, T, mins, pts = hist[a]
            f = int(np.argmax(pt)); last = f; back = 99; run = 0; gap = 0     # run = games missed in a row before t; back = appearances since a gap of 3+
            for t in range(f + 1, n):
                if pt[t - 1]:
                    if run >= 3: back, gap = 1, run
                    elif back < 99: back += 1
                    run = 0; last = t - 1
                else: run += 1
                if t < first: continue
                i = int(np.searchsorted(D, dates[t])); 
                if i == 0 or T[i - 1] != tid: continue                        # now with another team
                r = (G[i] + K_NOW * prior.get(a, repl)) / (M[i] + K_NOW); me = float(mins[max(0, i - 10):i].mean())
                live = upcoming is not None; p = None if live else bool(pt[t]); s15 = float(pt[max(0, t - WIN):t].mean())
                gb = 1 if run >= 3 else (back + 1 if back < 3 and run == 0 else 0)      # which game back tonight is, if he plays
                rows.append((gids[t], tid, dates[t], t, a, GS2PTS * max(0., r - repl) * me, me, i, s15, run + 1, gb, run if gb == 1 else gap if gb else 0, p, why.get((gids[t], a)), float(pts[max(0, i - 10):i].mean()), r))
    d = pd.DataFrame(rows, columns=["game_id", "team_id", "date", "gp_team", "athlete_id", "value", "min_exp", "gp", "share15", "missed_in_a_row", "game_back", "gap", "played", "reason", "pts10", "rate"])
    d["name"], d["pos"] = d.athlete_id.map(meta.name), d.athlete_id.map(meta.pos); return d

def nba_history(first=NBA_FIRST + 1, last=None):
    last = last or nba_season(datetime.now(timezone.utc)); P, T = [], []
    for y in range(first, last + 1):
        b = nba_box(y); prior, repl = nba_prior(y - 1); d = nba_panel(b, prior, repl); d["season"] = y; coach = d.reason.fillna("").eq(COACH)
        out = ~d.played.astype(bool); rot = d.share15 > 0
        d["miss"] = out & rot & ~coach; d["healthy_out"] = out & rot & coach; d["long_out"] = out & ~rot; d["back"] = d.played.astype(bool) & (d.game_back > 0)
        P.append(d[d.miss | d.healthy_out | d.back])
        tg = b.groupby(["game_id", "team_id"]).agg(game_date=("date", "first"), season=("season", "first"), season_type=("season_type", "first"), margin=("team_score", "first"), o=("opponent_team_score", "first")).reset_index()
        tg["gp_team"] = tg.sort_values("game_date").groupby("team_id").cumcount(); T.append(tg)
    P, T = pd.concat(P, ignore_index=True), pd.concat(T, ignore_index=True); k = ["game_id", "team_id"]; P["unb"] = P.value * P.share15
    m = P[P.miss]; new = m.missed_in_a_row <= NEW
    nm = m[m.value >= .3].sort_values("value", ascending=False).assign(s=lambda x: x.name + " (" + x.value.round(1).astype(str) + ", " + x.missed_in_a_row.astype(str) + ")").groupby(k).s.agg(lambda s: "; ".join(s[:6]))
    for c, s in {"miss_pts": m.groupby(k).value.sum(), "miss_new": m[new].groupby(k).value.sum(), "miss_old": m[~new].groupby(k).value.sum(), "miss_unbaked": m.groupby(k).unb.sum(),
                 "n_missing": m[m.value >= .3].groupby(k).size(), "back_pts": P[P.back].groupby(k).value.sum(), "healthy_out_pts": P[P.healthy_out].groupby(k).value.sum(), "names": nm}.items(): T = T.merge(s.rename(c).reset_index(), on=k, how="left")
    T[["miss_pts", "miss_new", "miss_old", "miss_unbaked", "n_missing", "back_pts", "healthy_out_pts"]] = T[["miss_pts", "miss_new", "miss_old", "miss_unbaked", "n_missing", "back_pts", "healthy_out_pts"]].fillna(0.); T["names"] = T.names.fillna("")
    P.drop(columns=["unb"]).to_parquet(os.path.join(WORK, "inj_nba_hist_players.parquet")); T.drop(columns=["margin", "o"]).to_parquet(os.path.join(WORK, "inj_nba_hist.parquet")); return T


# =====================================================================  NFL
GRP = {**{p: "ol" for p in "T G C OL OT OG".split()}, "WR": "wr", "TE": "te", **{p: "rb" for p in "RB FB HB".split()}, **{p: "dl" for p in "DE DT NT DL".split()},
       **{p: "lb" for p in "LB OLB ILB MLB".split()}, **{p: "db" for p in "CB S FS SS DB".split()}, "QB": "qb"}
OFF, DEF = ["ol", "wr", "te", "rb"], ["dl", "lb", "db"]
STARTER = .40        # recent snap share that makes a man a starter here
NFL_NEW = 3          # missed games (counting this one) up to which an absence is "new"
RTEAM = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "SL": "STL"}

def nfl_file(kind, y):
    tag, f = {"rep": ("injuries", "injuries"), "snap": ("snap_counts", "snap_counts"), "stat": ("stats_player", "stats_player_week"), "rost": ("weekly_rosters", "roster_weekly")}[kind]
    p = fetch(f"{NFLV}{tag}/{f}_{y}.csv", f"inj_nfl_{kind}_{y}.csv", 6 if y >= nfl_season(datetime.now(timezone.utc)) else 1e6); return None if p is None else pd.read_csv(p, low_memory=False)
def nfl_games():
    g = pd.read_csv(fetch(f"{NFLV}schedules/games.csv", "games.csv", 6), low_memory=False); g["date"] = pd.to_datetime(g.gameday); return g
def nfl_ids():
    p = pd.read_csv(fetch(f"{NFLV}players/players.csv", "inj_nfl_players.csv", 72), low_memory=False, usecols=["gsis_id", "pfr_id", "espn_id", "display_name", "position", "latest_team"])
    return p[p.gsis_id.notna()]

def nfl_snaps(years, ids):
    s = pd.concat([d for d in (nfl_file("snap", y) for y in years) if d is not None], ignore_index=True)
    x = ids.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id; s["gsis"] = s.pfr_player_id.map(x); s = s[s.gsis.notna()].copy()
    s["grp"] = s.position.str.split("/").str[0].map(GRP); s["share"] = s[["offense_pct", "defense_pct"]].max(axis=1).clip(0, 1).fillna(0); s["any"] = s[["offense_snaps", "defense_snaps", "st_snaps"]].fillna(0).sum(axis=1) > 0
    return s[s["any"]].drop_duplicates(["game_id", "gsis"])

def nfl_state(snaps, sched, y, upcoming=None, floor=STARTER):
    """Player state before each team game of season y: recent snap share (last 4 games he played, this or last season, before this game),
    games missed in a row counting this one, and whether he is just back. Only players with a real recent role (share >= STARTER) are kept.
    upcoming = set of game_ids not played yet."""
    s = snaps[(snaps.season == y) | (snaps.season == y - 1)]; gd = sched.set_index("game_id").date; s = s.assign(date=s.game_id.map(gd)).sort_values("date")
    g = sched[sched.season == y]; tg = pd.concat([g[["game_id", "date", "week", "home_team"]].rename(columns={"home_team": "team"}), g[["game_id", "date", "week", "away_team"]].rename(columns={"away_team": "team"})]).sort_values("date")
    rows = []; games = {t: x for t, x in tg.groupby("team")}
    for pid, h in s.groupby("gsis"):
        D, S, T, G, Y, grp, nm = h.date.values, h.share.values, h.team.values, h.game_id.values, h.season.values, h.grp.values, h.player.iloc[-1]; mine = set(G)
        cand = set(T[Y == y]) | {T[Y == y - 1][-1]} if (Y == y - 1).any() else set(T[Y == y])
        for t in cand:
            if t not in games: continue
            run = 0; back = 99; gap = 0; q = games[t]; ws = gw = (0, 0)      # ws = first and last week of the current absence, gw = of the last finished one
            for gid, d, w in zip(q.game_id, q.date.values, q.week):
                i = int(np.searchsorted(D, d)); played = gid in mine
                if i and T[i - 1] == t and (not upcoming or gid in upcoming):
                    sh = float(S[max(0, i - 4):i].mean())
                    if sh >= floor:
                        gb = 1 if run >= 2 else (back + 1 if back < 3 and run == 0 else 0)
                        rows.append((gid, t, w, pid, nm, grp[i - 1], sh, run + 1, gb, run if gb == 1 else gap if gb else 0, None if upcoming else played, int((Y[:i] == y).sum()), *(ws if gb == 1 else gw if gb else (0, 0))))
                if played:
                    if run >= 2: back, gap, gw = 1, run, ws
                    elif back < 99: back += 1
                    run = 0
                elif i and T[i - 1] == t: run += 1; ws = (w if run == 1 else ws[0], w)
    return pd.DataFrame(rows, columns=["game_id", "team", "week", "gsis", "name", "grp", "share", "missed_in_a_row", "game_back", "gap", "played", "gp", "gap_from", "gap_to"])

NOT_HURT = "not injury|resting|personal|suspen|coach"
INJ_RES = ["R01", "R04", "R48"]      # roster codes that are always an injury: injured reserve, physically unable to perform, injured reserve with a return window
def hurt_reserve(ro):
    """Rows of the weekly roster that are on a reserve list FOR AN INJURY. Suspended (R40, R30), retired, left the squad, illness, COVID and unexplained lists do not count.
    Until part of 2020 the code is blank; there RES and PUP count, and suspensions have their own status."""
    c = ro.status_description_abbr; return ro.status.isin(["RES", "PUP"]) & (c.isin(INJ_RES) | c.isna())
def nfl_hurt(y):
    """{(week, player)}: listed with an injury on that week's game report, or on a reserve list. A man who sat out and is not in here was not listed as hurt.
    Questionable but on the game-day active list (known from 2020 on) = dressed, so he did not miss the game."""
    rep, ro = nfl_file("rep", y), nfl_file("rost", y); k = ["week", "gsis_id"]
    r = rep[rep.report_status.isin(["Out", "Doubtful", "Questionable"]) & ~rep.report_primary_injury.fillna("").astype(str).str.contains(NOT_HURT, case=False)] if rep is not None else pd.DataFrame(columns=k + ["report_status"])
    no = set(ro[ro.status_description_abbr.isin(["R59", "R62", "R40", "R30"])][k].itertuples(index=False, name=None))
    up = set(ro[(ro.status == "ACT") & (y >= 2020)][k].itertuples(index=False, name=None)) & set(r[r.report_status == "Questionable"][k].itertuples(index=False, name=None)); return {(int(w), g) for x in (r, ro[hurt_reserve(ro)]) for w, g in x[k].itertuples(index=False) if (w, g) not in no and not (x is r and (w, g) in up)}

def nfl_agg(d):
    """d: one row per player with cols team, game_id, grp, share, missed_in_a_row, st in {Out, IR, Questionable, None}, back. Returns {(game_id, team): columns}."""
    d = d[d.grp.notna() & (d.grp != "qb")].copy(); k = ["game_id", "team"]; side = np.where(d.grp.isin(OFF), "off", "def"); skill = d.grp.isin(["wr", "te", "rb"])
    o, ir, fresh = d.st == "Out", d.st == "IR", d.missed_in_a_row <= NFL_NEW; T = d.groupby(k).size().to_frame("_")
    def add(name, m): T[name] = d.share.where(m, 0.).groupby([d.game_id, d.team]).sum()
    for a, m in (("out_", o), ("new_", o & fresh)):
        for p in OFF + DEF: add(a + p, m & (d.grp == p))
        add(a + "off", m & (side == "off")); add(a + "def", m & (side == "def")); add(a + "skill", m & skill)
    for z in ("off", "def"): add("ir_" + z, ir & (side == z)); add("ir_new_" + z, ir & fresh & (side == z))
    add("q_n", d.st == "Questionable"); add("back_n", d.back)
    m = d[o | ir].sort_values("share", ascending=False)
    lab = [f"{n} {g.upper()} ({s:.2f}, {r}{', IR' if t == 'IR' else ''})" for n, g, s, r, t in zip(m['name'], m.grp, m.share, m.missed_in_a_row, m.st)]
    T["names"] = pd.Series(lab, index=m.index, dtype=object).groupby([m.game_id, m.team]).agg("; ".join); T["names"] = T.names.fillna("")
    return T.drop(columns="_").to_dict("index")

def nfl_history(first=NFL_FIRST + 1, last=None):
    last = last or nfl_season(datetime.now(timezone.utc)); ids, sched = nfl_ids(), nfl_games(); snaps = nfl_snaps(range(first - 1, last + 1), ids); A, P = [], []
    done = sched[sched.home_score.notna()]
    for y in range(first, last + 1):
        st = nfl_state(snaps, done, y); rep = nfl_file("rep", y); rep = rep.drop_duplicates(["week", "team", "gsis_id"], keep="last")
        ro = nfl_file("rost", y)[["week", "team", "gsis_id", "status"]]; ro["team"] = ro.team.replace(RTEAM); ir = set(ro[ro.status.isin(["RES", "PUP", "RSN"])].drop_duplicates(["week", "gsis_id"])[["week", "gsis_id"]].itertuples(index=False, name=None))
        st = st.merge(rep[["week", "team", "gsis_id", "report_status", "report_primary_injury"]].rename(columns={"gsis_id": "gsis", "report_primary_injury": "part"}), on=["week", "team", "gsis"], how="left")
        listed = st.report_status.isin(["Out", "Doubtful"]); isir = np.array([(w, p) in ir for w, p in zip(st.week, st.gsis)]) & ~st.played.astype(bool)
        st["st"] = np.where(listed, "Out", np.where(isir, "IR", np.where(st.report_status == "Questionable", "Questionable", None))); st["back"] = st.played.astype(bool) & st.game_back.between(1, 2)
        rr = set(rep[["week", "team"]].itertuples(index=False, name=None)); ag = nfl_agg(st); g = done[done.season == y]
        for side in ("home_team", "away_team"):
            for x in g[["game_id", "season", "week", "game_type", side]].itertuples(index=False):
                A.append({"game_id": x.game_id, "team": x[4], "season": x.season, "week": x.week, "game_type": x.game_type, "has_report": (x.week, x[4]) in rr, **ag.get((x.game_id, x[4]), {})})
        st["season"] = y; P.append(st[st.st.notna() | st.back | ~st.played.astype(bool)])
    A, P = pd.DataFrame(A), pd.concat(P, ignore_index=True); num = [c for c in A if c.startswith(("out_", "new_", "ir_", "q_n", "back_n"))]; A[num] = A[num].fillna(0.); A["names"] = A.names.fillna("")
    A.to_parquet(os.path.join(WORK, "inj_nfl_hist.parquet")); P.to_parquet(os.path.join(WORK, "inj_nfl_hist_players.parquet")); return A


# =====================================================================  "EXPECTED NEXT GAME" INPUTS (same code for the test and for the daily run)
NBA_X = ["form", "last_year", "mates", "opp", "home", "rest0"] + [f"back{g}_{k}" for k in ("s", "m", "l") for g in (1, 2, 3)]
def nba_expected_inputs(b, last_avg, panel, out_share):
    """One row per player game he played (or may play). b = box rows with played True (upcoming rows have points NaN). All inputs use earlier games only and are in points.
    last_avg = {player: last season's points a game}; panel = nba_panel rows; out_share = {(game key, team): missing teammates' usual points still baked into this team}."""
    d = b.sort_values(["date", "gk"]).copy(); g = d.groupby("athlete_id"); prev = lambda c, f: g[c].transform(lambda s: f(s.shift(1)))
    d["gp"] = g.cumcount(); d["avg"] = prev("points", lambda s: s.expanding().mean()); d["l5"] = prev("points", lambda s: s.rolling(5, min_periods=1).mean()); d["mpg"] = prev("minutes", lambda s: s.expanding().mean())
    d["form"] = d.l5 - d.avg; la = d.athlete_id.map(last_avg); d["last_year"] = ((la - d.avg) * 10 / (d.gp + 10)).fillna(0.)
    t = d.drop_duplicates(["gk", "team_id"]).sort_values(["date", "gk"])[["gk", "team_id", "opponent_team_id", "date", "team_score", "opponent_team_score", "home_away"]].copy(); tg = t.groupby("team_id")
    t["tpts"] = tg.team_score.transform(lambda s: s.shift(1).expanding().mean()); t["allow"] = tg.opponent_team_score.transform(lambda s: s.shift(1).expanding().mean()); t["n"] = tg.cumcount(); t["days"] = tg.date.diff().dt.days
    lg = t.sort_values("date").groupby("date").team_score.agg(["sum", "count"]).cumsum().shift(1); lg = (lg["sum"] / lg["count"]); t["lg"] = t.date.map(lg)
    t["oppx"] = ((t.allow - t.lg) / t.lg * t.n / (t.n + 10)).fillna(0.); opp = t.set_index(["gk", "team_id"]).oppx.to_dict(); t = t.set_index(["gk", "team_id"])
    k = list(zip(d.gk, d.team_id)); d["opp"] = d.avg * np.array([opp.get((x, o), 0.) for x, o in zip(d.gk, d.opponent_team_id)]); d["tpts"] = t.tpts.reindex(k).values; d["days"] = t.days.reindex(k).values
    d["mates"] = np.array([out_share.get(x, 0.) for x in k]) * (d.avg / d.tpts).fillna(0.).values; d["home"] = d.avg * np.where(d.home_away == "home", .5, -.5); d["rest0"] = d.avg * (d.days == 1)
    B = {(x, a): (gb, gp) for x, a, gb, gp in panel.loc[panel.game_back > 0, ["game_id", "athlete_id", "game_back", "gap"]].itertuples(index=False)}; st = [B.get(x, (0, 0)) for x in zip(d.gk, d.athlete_id)]
    for c, lo, hi in (("s", 3, 5), ("m", 6, 14), ("l", 15, 999)):
        for j in (1, 2, 3): d[f"back{j}_{c}"] = d.avg * np.array([s[0] == j and lo <= s[1] <= hi for s in st])
    return d

NFL_X = ["form", "last_year", "opp", "home", "qb_out", "mates", "back1", "back2", "back3"]
NFL_STAT = {"qb": "pass_yds", "rb": "rush_yds", "wr": "rec_yds", "te": "rec_yds"}; NFL_MIN = {"qb": 120., "rb": 25., "wr": 20., "te": 20.}
STAT_NAME = {"pts": "points", "pass_yds": "passing yards", "rush_yds": "rushing yards", "rec_yds": "receiving yards"}
def nfl_logs(y, snaps, ids=None):
    """Player game log for the skill positions: every game with a snap, zero yards when no stat row exists."""
    s = nfl_file("stat", y); k = ["game_id", "player_id", "passing_yards", "passing_tds", "attempts", "passing_interceptions", "carries", "rushing_yards", "rushing_tds", "receptions", "targets", "receiving_yards", "receiving_tds"]
    s = s[k].rename(columns={"player_id": "gsis", "passing_yards": "pass_yds", "passing_tds": "pass_td", "passing_interceptions": "int", "rushing_yards": "rush_yds", "rushing_tds": "rush_td", "receptions": "rec", "receiving_yards": "rec_yds", "receiving_tds": "rec_td"}).drop_duplicates(["game_id", "gsis"])
    d = snaps[(snaps.season == y) & snaps.grp.isin(["qb", "rb", "wr", "te"])][["game_id", "season", "week", "gsis", "player", "team", "opponent", "grp", "share"]].merge(s, on=["game_id", "gsis"], how="left")
    c = [x for x in d if x in ("pass_yds", "pass_td", "attempts", "int", "carries", "rush_yds", "rush_td", "rec", "targets", "rec_yds", "rec_td")]; d[c] = d[c].fillna(0.); return d
QB_ATT = 10      # a quarterback's averages, splits and history count only games with this many passes
def passer(d): return (d.grp != "qb") | (d.attempts >= QB_ATT)
def nfl_expected_inputs(d, last_avg, state, skill_out, sched, hurt):
    """One row per player game (upcoming rows have the stat empty). y = the position's main stat. Earlier games only, all inputs in yards.
    last_avg = {player: last season's average}; state = nfl_state rows; skill_out = {(game_id, team): newly missing receivers and backs};
    hurt = nfl_hurt(season): a "game back" counts only when he was listed as hurt while he was away. Quarterbacks: only games they started, from past games with 10 or more passes."""
    g = sched.set_index("game_id"); d = d.copy(); d["date"] = d.game_id.map(g.date); d["home"] = d.game_id.map(g.home_team) == d.team; d["v"] = np.select([d.grp == "qb", d.grp == "rb"], [d.pass_yds, d.rush_yds], d.rec_yds)
    d = d.sort_values(["date", "game_id"]); q = d.groupby("gsis"); prev = lambda c, f: q[c].transform(lambda s: f(s.shift(1)))
    d["gp"] = q.cumcount(); d["avg"] = prev("v", lambda s: s.expanding().mean()); d["form"] = prev("v", lambda s: s.rolling(3, min_periods=1).mean()) - d.avg; d["start"] = True
    qid = {(a, t): q for h in ("home", "away") for a, t, q in sched[["game_id", f"{h}_team", f"{h}_qb_id"]].itertuples(index=False)}; Q = d.index[d.grp == "qb"]; h = {}; o = []
    for i, p, v, n, a, t in zip(Q, *(d.loc[Q, c] for c in ("gsis", "v", "attempts", "game_id", "team"))):
        x = h.setdefault(p, []); o.append((len(x), np.mean(x) if x else np.nan, np.mean(x[-3:]) - np.mean(x) if x else np.nan, n != n or qid.get((a, t)) == p))
        if n >= QB_ATT: x.append(v)
    if o: d.loc[Q, ["gp", "avg", "form"]] = np.array([z[:3] for z in o], float); d.loc[Q, "start"] = [bool(z[3]) for z in o]
    d["last_year"] = ((d.gsis.map(last_avg) - d.avg) * 4 / (d.gp + 4)).fillna(0.)
    t = d.groupby(["game_id", "opponent"]).agg(p=("pass_yds", lambda s: s.sum(min_count=1)), r=("rush_yds", lambda s: s.sum(min_count=1)), date=("date", "first")).reset_index().sort_values("date"); tg = t.groupby("opponent"); t["n"] = tg.cumcount(); opp = {}
    for c in ("p", "r"):
        al = tg[c].transform(lambda s: s.shift(1).expanding().mean()); m = t.groupby("date")[c].agg(["sum", "count"]).cumsum().shift(1); lg = t.date.map(m["sum"] / m["count"]); t["x_" + c] = ((al - lg) / lg * t.n / (t.n + 4)).fillna(0.)
    k = {(a, b): (x, z) for a, b, x, z in t[["game_id", "opponent", "x_p", "x_r"]].itertuples(index=False)}; d["opp"] = d.avg * np.array([k.get((a, b), (0., 0.))[1 if c == "rb" else 0] for a, b, c in zip(d.game_id, d.opponent, d.grp)])
    d["home"] = d.avg * np.where(d.home, .5, -.5); d["mates"] = d.avg * np.array([skill_out.get(x, 0.) for x in zip(d.game_id, d.team)]) * d.grp.ne("qb") - d.avg * np.array([skill_out.get(x, 0.) for x in zip(d.game_id, d.team)]) * d.grp.eq("qb")
    qb = d[(d.grp == "qb")].sort_values(["team", "date"]); st = {}                                         # usual quarterback = most snaps over the team's last 4 games
    for tm, x in qb.groupby("team"):
        gm = list(dict.fromkeys(x.game_id)); by = {a: dict(zip(z.gsis, z.share)) for a, z in x.groupby("game_id")}
        for i, a in enumerate(gm):
            c = {}
            for b in gm[max(0, i - 4):i]:
                for p, v in by[b].items(): c[p] = c.get(p, 0) + v
            u = max(c, key=c.get) if c else None; st[(a, tm)] = bool(u) and by[a].get(u, 0.) == 0
    d["qb_out"] = d.avg * np.array([st.get(x, False) for x in zip(d.game_id, d.team)]) * d.grp.isin(["wr", "te", "rb"])
    B = {(a, b): c for a, b, c, w0, w1 in state.loc[state.game_back > 0, ["game_id", "gsis", "game_back", "gap_from", "gap_to"]].itertuples(index=False) if any((w, b) in hurt for w in range(w0, w1 + 1))}; z = [B.get(x, 0) for x in zip(d.game_id, d.gsis)]
    for j in (1, 2, 3): d[f"back{j}"] = d.avg * np.array([v == j for v in z])
    d["ok"] = d.start & (d.gp >= 3) & (d.avg >= d.grp.map(NFL_MIN)); return d

# =====================================================================  DAILY STATUS
EPATH = {"nba": "basketball/nba", "cbb": "basketball/mens-college-basketball", "nfl": "football/nfl", "cfb": "football/college-football"}
WD = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
E2N = {"WSH": "WAS", "LAR": "LA"}       # ESPN -> nflverse abbreviations
def ntm(abbr): return E2N.get(abbr, abbr)

# Chance of missing the game by listed status. NBA: ESPN keeps no archive, so these are published counts, not our own (see notes).
# NFL: measured here, regulars on the final report 2016 to 2026 against snap counts (see injury_tables.json).
NBA_POUT = {"Out": 1.0, "Traded": 1.0, "Doubtful": .90, "Questionable": .51, "Day-To-Day": .51, "Probable": .08, "Available": 0.0}
NBA_POUT_SRC = {"Questionable": "nba_data project: 49% of 158 questionable players played, 2026-27", "Doubtful": "nba_data project: 10% of doubtful players played, 2018-19 to 2026-27",
                "Probable": "nba_data project: 92% of probable players played, 2018-19 to 2026-27", "Day-To-Day": "estimate: treated like questionable"}
NFL_POUT = {"Out": 1.0, "Injured Reserve": 1.0, "Suspended": 1.0, "Reserve list": 1.0, "Doubtful": .99, "Questionable": .29, "Probable": .05}

def espn_injuries(league, max_age_h=.25):
    """This version has no live injury list: the open files do not include one. Kept as an empty list so the rest of the code stays the same."""
    now = datetime.now(timezone.utc); f = f"inj_nfl_rep_{nfl_season(now)}.csv" if league == "nfl" else f"nba_pbox{nba_season(now) % 100:02d}.csv"
    return [], collect.changed(f) or core.now_iso()

def read_status(r, game_date):
    """Turn ESPN's status field plus the status word in the note into one label for THIS game. The status field often lags behind the note.
    A word tied to another game ("ruled out for the rest of Sunday's game") does not decide this one."""
    c = r["_c"].lower(); gd = pd.Timestamp(game_date); fresh = (gd - pd.Timestamp(r["updated"][:10])).days <= 6
    if re.search(r"\btrad(ed|ing)\b", c) and re.search(r"was traded|were traded|are trading|been traded|acquired", c): return "Traded"
    day = pd.Timestamp(r["updated"]).tz_convert("America/New_York").normalize().tz_localize(None); days = [w for w in WD if re.search(rf"\b{w}('s|\u2019s)? (game|contest|tilt|matchup|loss|win|victory)", c)]
    past = re.search(r"(rest|remainder) of|day('s|\u2019s)? (loss|win|victory)", c); mine = not days or (not past and any(day + pd.Timedelta(days=(WD.index(w) - day.weekday()) % 7) == gd for w in days))      # "Sunday's game" in a note = the first Sunday on or after the note
    word = next((l for l, k in (("Doubtful", r"\bdoubtful\b"), ("Questionable", r"\bquestionable\b|game-time (decision|call)"), ("Probable", r"\bprobable\b"), ("Out", r"ruled out|\bis out\b|won't play|will not play|inactive list|will be sidelined|is inactive"),
                                ("Available", r"\bis available\b|cleared to play|will play|is active for|not on the injury report|off the injury report")) if re.search(k, c)), None)
    if word and mine and fresh: return word
    if r["raw"] in ("Out", "Injured Reserve", "Doubtful", "Questionable", "Probable"): return r["raw"]
    return "Day-To-Day" if r["raw"] == "Day-To-Day" else "Available"

def part_text(r):
    p = r.get("part")
    if not p: return "No reason was given"
    if p in ("Personal", "Illness", "Suspension", "Rest", "Undisclosed", "Concussion"): return p if p != "Personal" else "Personal reasons"
    t = " ".join(x for x in ((r.get("side") or "") if r.get("side") in ("Left", "Right") else "", p.lower(), (r.get("what") or "").lower() if (r.get("what") or "").lower() != p.lower() else "") if x).capitalize()
    return re.sub(r"\b(mcl|acl|pcl|lcl|ucl|ac|sc)\b", lambda m: m.group(0).upper(), t.replace(" - ", ", ")).replace("achilles", "Achilles")

def _slate(slate, league):
    if slate is None: import slate as S; return S.load(league)
    if isinstance(slate, dict): return slate.get(league, [])
    return [g for g in slate if g["league"] == league]
def et_date(iso): return pd.Timestamp(iso).tz_convert("America/New_York").strftime("%Y-%m-%d")

LEN = lambda k: "3-5" if k <= 5 else "6-14" if k <= 14 else "15+"
def nba_drop(x):
    """Usual change for men back from an absence of this length, applied to his own box-score rate."""
    c = ((core.load_json("injury_tables.json") or {}).get("nba") or {}).get("by_length", {}).get(LEN(x.gap)); p = c["points"][x.game_back - 1] if c else None
    return {"drop_pts": None, "change_pct": None, "n": None} if not p else {"drop_pts": round(GS2PTS * x.rate * x.min_exp * -p["production_pct"] / 100, 1), "change_pct": p["production_pct"], "n": p["n"]}

def load_nba(slate):
    y = nba_season(datetime.now(timezone.utc)); b = nba_box(y); prior, repl = nba_prior_saved(y - 1); up = {}
    for g in slate:
        for s in ("home", "away"): up.setdefault(int(g[s]["id"]), et_date(g["start"]))
    listed, asof = espn_injuries("nba"); L = {r["athlete_id"]: r for r in listed}
    d = nba_panel(b, prior, repl, up) if up else pd.DataFrame(); out = {}
    for tid, date in up.items():
        P, back = [], []
        for x in d[d.team_id == tid].itertuples():
            r = L.get(str(x.athlete_id)); label = read_status(r, date) if r else None; rot = x.share15 > 0
            e = {"id": f"nba-{x.athlete_id}", "athlete_id": str(x.athlete_id), "name": x.name, "status": label or "Not listed", "value": round(x.value, 2), "share15": round(x.share15, 2), "unbaked": round(x.value * x.share15, 2),
                 "missed_in_a_row": int(x.missed_in_a_row), "missed_before": int(x.missed_in_a_row) - 1, "min": round(x.min_exp, 1), "in_rotation": bool(rot)}
            if r:
                e.update(p_out=NBA_POUT[label], p_out_src=NBA_POUT_SRC.get(label), detail=part_text(r), part=(r["part"] or "unknown").lower(), updated=r["updated"], return_date=r["return_date"], src="espn-inj")
                P.append(e)
            if x.game_back and (label in ("Probable", "Available", "Questionable", "Day-To-Day") if x.missed_in_a_row > 1 else label not in ("Out", "Doubtful", "Traded")):
                back.append({"id": e["id"], "name": x.name, "value": e["value"], "game_back": int(x.game_back), "missed": int(x.gap), "status": e["status"], **nba_drop(x)})
        P.sort(key=lambda e: -e["value"]); R = [e for e in P if e["in_rotation"]]; f = lambda k, c=lambda e: True: round(sum(e[k] * (e["p_out"] if True else 1) for e in R if c(e)), 2)
        sure = [e for e in R if e["p_out"] >= .85]; new = lambda e: e["missed_in_a_row"] <= NEW; q = [e for e in R if .15 < e["p_out"] < .85]
        out[str(tid)] = {"players": P, "names": sure, "questionable": q, "back": back, "back_pts": round(sum(e["value"] for e in back), 2),
            "miss_pts": round(sum(e["value"] for e in sure), 2), "miss_new": round(sum(e["value"] for e in sure if new(e)), 2), "miss_old": round(sum(e["value"] for e in sure if not new(e)), 2),
            "miss_unbaked": f("unbaked"), "exp_miss_pts": f("value"), "exp_miss_new": f("value", new), "exp_miss_old": f("value", lambda e: not new(e)),
            "key_questionable": any(e["value"] >= 2 for e in q), "report": False, "asof": asof, "for_game": date, "note": "The open files have no NBA injury list."}
    return out

def load_nfl(slate):
    y = nfl_season(datetime.now(timezone.utc)); ids, sched = nfl_ids(), nfl_games(); emap = ids.dropna(subset=["espn_id"]).assign(e=lambda x: x.espn_id.astype(int).astype(str)).drop_duplicates("e").set_index("e").gsis_id
    want = {g["espn_id"]: g for g in slate}; sched["espn"] = pd.to_numeric(sched.espn, errors="coerce").fillna(0).astype(int).astype(str); up = sched[sched.espn.isin(want) & sched.home_score.isna()]; out = {}
    if not len(up): return out
    snaps = nfl_snaps([y - 1, y], ids); st = nfl_state(snaps, sched[sched.home_score.notna() | sched.game_id.isin(up.game_id)], y, set(up.game_id))
    rep = nfl_file("rep", y); rep = rep if rep is not None else pd.DataFrame(columns=["week", "team", "gsis_id", "report_status"]); ro = nfl_file("rost", y); ro["team"] = ro.team.replace(RTEAM)
    listed, asof = espn_injuries("nfl"); W = {}; dates = {}
    for x in up.itertuples():
        for t in (x.home_team, x.away_team): W[t] = (x.game_id, int(x.week)); dates[t] = et_date(want[x.espn]["start"])
    E = {}; team_of = ro.sort_values("week").drop_duplicates("gsis_id", keep="last").set_index("gsis_id").team.to_dict()
    for r in listed:
        g = emap.get(r["athlete_id"]); t = team_of.get(g)
        if g and t in W: E[g] = (r, read_status(r, dates[t]) if r["raw"] != "Active" else "Active")
    wk = ro.week.max(); now = ro[ro.week == wk]; away = now[now.status.isin(["RES", "PUP", "RSN"]) & ~hurt_reserve(now)].set_index("gsis_id").status_description_abbr.map(lambda c: "Suspended" if c in ("R40", "R30") else "Reserve list").to_dict(); ir = set(now[hurt_reserve(now)].gsis_id); st["st"] = None; st["back"] = False; info = {}
    fin = rep[rep.report_status.isin(["Out", "Questionable", "Doubtful"])].groupby(["week", "team"]).size()
    RP = {(int(a), b, c): (d, e, f) for a, b, c, d, e, f in rep[["week", "team", "gsis_id", "report_status", "report_primary_injury", "practice_primary_injury"]].itertuples(index=False)} if len(rep) else {}
    def label(t, g):
        """One label per player: the official game report when it is out, then ESPN if it is newer or worse, then the roster's reserve list."""
        if g in away: return away[g], None, None                                 # out, but not for an injury we can name
        off = RP.get((W[t][1], t, g)); r, e = E.get(g, (None, None)); o = off[0] if off and isinstance(off[0], str) else None; final = (W[t][1], t) in fin.index; rank = {"Injured Reserve": 5, "Out": 4, "Doubtful": 3, "Questionable": 2, "Day-To-Day": 2}
        if e in ("Active", "Available", "Probable"): e = None
        l = max((x for x in (o, e, "Injured Reserve" if g in ir else None) if x), key=lambda x: rank.get(x, 0), default=None)
        part = (r["part"] if r and r["part"] else None) or (off and next((x for x in off[1:] if isinstance(x, str)), None)); return ("Questionable" if l == "Day-To-Day" else l), part, r
    for i, x in zip(st.index, st.itertuples()):
        l, part, r = label(x.team, x.gsis); st.loc[i, "st"] = {"Out": "Out", "Doubtful": "Out", "Injured Reserve": "IR", "Suspended": "IR", "Reserve list": "IR", "Questionable": "Questionable"}.get(l); st.loc[i, "back"] = 0 < x.game_back <= 2 and l not in ("Out", "Doubtful", "Injured Reserve", "Suspended", "Reserve list") and (x.missed_in_a_row == 1 or l == "Questionable")
        info[(x.team, x.gsis)] = (l, part, r)
    ag = nfl_agg(st); inv = {g: e for e, g in emap.items()}
    for t, (gid, w) in W.items():
        q = st[st.team == t]; T = {k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in ag.get((gid, t), {}).items()}; T["names_text"] = T.pop("names", "")
        def ent(x):
            l, part, r = info[(t, x.gsis)]; return {"id": f"nfl-{inv.get(x.gsis)}" if inv.get(x.gsis) else None, "gsis": x.gsis, "name": x.name, "pos": (x.grp or "").upper(), "status": l, "p_out": NFL_POUT.get(l, 0.), "share": round(x.share, 2), "part": (part or "unknown").lower(),
                       "detail": part_text(r) if r else (part or "No reason was given"), "missed_in_a_row": int(x.missed_in_a_row), "missed_before": int(x.missed_in_a_row) - 1, "updated": r["updated"] if r else None, "src": "espn-inj" if r else "nflverse"}
        # a man now on another roster stays in the counts, as in the history, but is not named here
        nq = q[(q.grp != "qb") & (q.gsis.map(team_of).fillna(t) == t)].sort_values("share", ascending=False); T["names"] = [ent(x) for x in nq[nq.st.isin(["Out", "IR"])].itertuples()]; T["questionable"] = [ent(x) for x in nq[nq.st == "Questionable"].itertuples()]
        T["back"] = [{**ent(x), "game_back": int(x.game_back), "missed": int(x.gap)} for x in nq[nq.back].itertuples()]
        qb = [r for r in ro[(ro.week == wk) & (ro.team == t) & (ro.position == "QB")][["gsis_id", "full_name"]].drop_duplicates("gsis_id").itertuples(index=False)]; T["qb"] = []
        for g, n in qb:
            l, part, r = label(t, g)
            if l: T["qb"].append({"id": f"nfl-{inv.get(g)}" if inv.get(g) else None, "gsis": g, "name": n, "status": l, "p_out": NFL_POUT.get(l), "part": (part or "unknown").lower(), "detail": part_text(r) if r else part, "updated": r["updated"] if r else None})
        lead = q[(q.grp == "qb")].gsis.tolist()
        T["listed"] = []                                                        # every man on the roster with a label, also below the 40% snap share used for "starters missing"
        for g, n in ro[(ro.week == wk) & (ro.team == t) & ro.gsis_id.notna()][["gsis_id", "full_name"]].drop_duplicates("gsis_id").itertuples(index=False):
            l, part, r = label(t, g)
            if l: T["listed"].append({"id": f"nfl-{inv.get(g)}" if inv.get(g) else None, "gsis": g, "name": n, "status": l, "p_out": NFL_POUT.get(l, 0.), "part": (part or "unknown").lower(), "detail": part_text(r) if r else (part or "No reason was given"), "updated": r["updated"] if r else None, "src": "espn-inj" if r else "nflverse"})
        T.update(final_report=(w, t) in fin.index, key_questionable=any(e["status"] == "Questionable" and e["gsis"] in lead for e in T["qb"]) or any(e["pos"] in ("WR", "TE", "RB") and e["share"] >= .7 for e in T["questionable"]), report=True, asof=asof, for_game=dates[t],
                 note="Final game report is in." if (w, t) in fin.index else "The final game report is not out yet. Status is from the roster's reserve list.")
        out[t] = T
    return out

def load_college(league, slate):
    try: listed, asof = espn_injuries(league)
    except Exception: listed, asof = [], core.now_iso()
    out = {}
    for g in slate:
        for s in ("home", "away"):
            t = g[s]["id"]; r = [x for x in listed if x["team_id"] == t]
            out[t] = {"report": False, "asof": asof, "key_questionable": False, "names": [{"id": f"{league}-{x['athlete_id']}", "name": x["name"], "status": read_status(x, et_date(g["start"])), "detail": part_text(x), "updated": x["updated"]} for x in r],
                      "note": "There is no reliable open injury list for this league."}
    return out

def load(date=None, slate=None, leagues=("nba", "nfl", "cbb", "cfb")):
    """Current injury picture for every team with a game on the slate. date = today's date (ESPN has no past lists, so an older date returns report False).
    Returns {"nba": {espn team id: T}, "nfl": {nflverse abbr: T}, "cbb"/"cfb": {espn team id: T}, "meta": {...}}. One league failing never stops the others."""
    if date in EPATH: leagues, date = (date,), None                              # daily.py calls load("nba", games)
    res = {"meta": {"asof": core.now_iso(), "errors": {}}}; today = datetime.now(timezone.utc)
    old = date is not None and (today - pd.Timestamp(str(date)[:10], tz="UTC").to_pydatetime()).days > 2
    for l in leagues:
        try:
            if old: raise RuntimeError("past date: no injury list is kept for past days")
            s = _slate(slate, l); res[l] = load_nba(s) if l == "nba" else load_nfl(s) if l == "nfl" else load_college(l, s)
        except Exception as e: res[l] = {}; res["meta"]["errors"][l] = f"{type(e).__name__}: {e}"[:200]; import traceback; traceback.print_exc(); print(f"INJURIES FAILED for {l}: no injury data and no player pages for this league", file=sys.stderr)
    return res

def nba_prior_saved(y):
    """Last season's rates, from the small saved table so a fresh machine does not need last season's box scores."""
    m = core.load_json("inj_memory_nba.json")
    if m and m.get("prior_season") == y: return {int(k): v for k, v in m["rate"].items()}, m["repl"]
    return nba_prior(y)

# =====================================================================  PLAYER PAGES
def _wl(margins, lines=None):
    m = np.asarray(margins, float); r = {"gp": int(len(m)), "w": int((m > 0).sum()), "l": int((m < 0).sum()), "t": int((m == 0).sum()), "net": round(float(m.mean()), 1) if len(m) else 0.0, "beat_spread": None}
    if lines is not None:
        k = np.asarray(lines, float); c = (m - k)[np.isfinite(k)]
        if len(c): r["beat_spread"] = {"w": int((c > 0).sum()), "l": int((c < 0).sum()), "p": int((c == 0).sum())}
    return r
def _why(avg, exp, parts):
    """Rounded reasons, each a full sentence, that add up exactly to the rounded gap between expected and average."""
    a, e = round(avg, 1), max(0., round(exp, 1)); r, _ = core.round_chain([p["raw"] for p in parts], round(e - a, 1)); return a, e, [{"label": p["label"], "delta": d} for p, d in zip(parts, r) if d]
def _plural(n, w): return f"{n} {w}" + ("" if n == 1 else "s")
EPISODE_DAYS = 45
EPISODE_RULE = "Same body part, fewer than 45 days apart = one injury. Planned rest is not counted."
def episodes(ab, loose=False):
    """Group absences into injuries. ab rows = [season, from, to, missed, part, ...]. Same body part and fewer than 45 days between the end of one and the start of the next = one injury.
    loose=True also joins an absence with no recorded reason to its neighbour, because we cannot tell them apart. Used for own returns, never for "recurring"."""
    day = lambda x: pd.Timestamp(x); groups = []; leg = {"leg", "shin or lower leg", "calf", "hamstring", "quadriceps"}
    for r in sorted(ab, key=lambda r: r[1]):
        for g in reversed(groups):
            l = g[-1]; same = r[4] == l[4] != "unknown" or ("leg" in (r[4], l[4]) and r[4] in leg and l[4] in leg) or (loose and "unknown" in (r[4], l[4]))
            if same and (day(r[1]) - day(l[2] or r[1])).days < EPISODE_DAYS: g.append(r); break
        else: groups.append([r])
    return groups
MIN_OWN = 5
def _own(ab, i0, k0, names):
    """The player's own past returns, one per injury (its longest absence of 3+ games): [game, change %, n]. Nothing below MIN_OWN returns."""
    out = []; best = [max(v, key=lambda r: r[3]) for g in episodes(ab, loose=True) if (v := [r for r in g if len(r) > k0 and r[3] >= 3 and r[k0]])]
    for j in (1, 2, 3):
        x = [a for a in best if a[i0] and a[i0 + j] is not None]; y = [a for a in best if a[k0 + j] is not None]
        if len(y) < MIN_OWN: break
        out.append({"game": j, names: round(100 * (sum(a[i0 + j] for a in x) / sum(a[i0] for a in x) - 1), 1) if x else None, "production_pct": round(100 * (sum(a[k0 + j] for a in y) / sum(a[k0] for a in y) - 1), 1), "n": len(y)})
    return out or None
def _recurring(ab):
    c = {}
    for g in episodes([a for a in ab if a[4] not in ("unknown", "illness", "not injury") and not a[4].startswith("rest")]): q = next((r[4] for r in g if r[4] != "leg"), "leg"); c[q] = c.get(q, 0) + 1
    p = max(c, key=c.get) if c else None; return {"part": p, "times": c[p], "rule": EPISODE_RULE} if p and c[p] >= 2 else None
def _next_game(slate, key=lambda t: str(t["id"])):
    n = {}
    for g in sorted(slate, key=lambda g: g["start"]):
        for s, o in (("home", "away"), ("away", "home")): n.setdefault(key(g[s]), (g, s, g[o]))
    return n
def _missed_note(rows, all_games, off):
    """The sentence for a page with no absence rows. None = we cannot tell, so say nothing."""
    return None if rows else "Has played in every team game this season." if all_games else f"Did not play in {_plural(off, 'team game')} this season. No injury was recorded." if off else None
def _status(e, asof, missed, listed=None):
    """listed (football only): was he on a game report or a reserve list while he was away? None = no such record (basketball)."""
    out = f"Did not play in the last {_plural(missed, 'game')}." if missed > 1 else "Did not play in the last game."
    if e is None:
        d = None if not missed else f"{out} No injury was listed." if listed is False else f"Not on the injury list now. {out}" + (" That absence was listed as an injury." if listed else ""); return {"label": "Active", "detail": d, "updated": asof, "src": "nflverse-injuries"}
    tail = "" if not missed else f" {out}" if listed is False else f" Missed the last {_plural(missed, 'game')}." if missed > 1 else " Missed the last game."; ir = e["status"] == "Injured Reserve"; w = e.get("last_listed"); p = (e.get("detail") or "No reason was given").rstrip(".")
    d = {"Traded": "Being traded, so not counted for this team", "Suspended": "Suspended", "Reserve list": "On a reserve list, reason not given"}.get(e["status"]) or ((f"On injured reserve. Last listed with {w}" if w else "On injured reserve. The roster file does not say why") if p == "No reason was given" else "On injured reserve: " + (p if p.startswith("Achilles") else p[0].lower() + p[1:])) if ir else f"No reason was given. Last listed with {w}" if w and p == "No reason was given" else p
    return {"label": "Out" if ir or e["status"] in ("Suspended", "Reserve list") else e["status"], "detail": f"{d}.{tail}", "updated": e.get("updated") or asof, "src": "nflverse-injuries"}
def _played(missed, asof, last):
    """NBA: only what the box scores say. There is no injury list in the open files, so no claim about tonight."""
    d = f"Played in the team's last game, on {last:%B} {last.day}." if not missed else ("Did not play in the team's last game" if missed == 1 else f"Did not play in the team's last {missed} games") + f", through {last:%B} {last.day}. The box score does not always say why."
    return {"label": "Played last game" if not missed else "Missed last game" if missed == 1 else f"Missed last {missed}", "detail": d, "updated": asof, "src": "box", "missed": missed}
def _names(x): return f"Teammate {x[0]} is" if len(x) == 1 else f"Teammates {x[0]} and {x[1]} are"
ORD = ("first", "second", "third")

def build_nba(slate, T, tables, par):
    import injuries_train as TR
    y = nba_season(datetime.now(timezone.utc)); b = nba_box(y); M = core.load_json("inj_memory_nba.json"); prior, repl = nba_prior_saved(y - 1); nx = _next_game(slate); up = {int(t): et_date(g["start"]) for t, (g, s, o) in nx.items()}; P = nba_panel(b, prior, repl, up); tb = tables["nba"]
    LINE = {}                                             # betting lines inside the SportsDataverse files are not covered by its license, so they are not shown
    pl = b[b.played & ~b.cup].copy(); pl["min"] = pl.minutes.fillna(0); tg = b[~b.cup].groupby(["team_id", "game_id"]).agg(date=("date", "first"), ha=("home_away", "first"), a=("team_score", "first"), o=("opponent_team_score", "first"), opp=("opponent_team_id", "first")).reset_index().sort_values("date")
    tg["margin"] = tg.a - tg.o; tg["line"] = [LINE.get(g, np.nan) * (1 if h == "home" else -1) for g, h in zip(tg.game_id, tg.ha)]; tg["rest"] = tg.groupby("team_id").date.diff().dt.days - 1
    A = TR.nba_absences(y, last_team={int(k): v for k, v in M["last_team"].items()}); late = A[A.season_start].set_index(["athlete_id", "team_id"])["from"].to_dict(); now = TR.nba_rows(A)
    for v in now.values(): v[:] = [z[:2] + [None if z[5] == 1 else z[2]] + z[3:] for z in v]
    # who gets a page: top 8 by minutes among men in the rotation, plus listed men who normally play
    E = {int(e["athlete_id"]): e for t in up for e in (T.get(str(t)) or {}).get("players", [])}; pick = {}
    for t, d in P.groupby("team_id"):
        rot = d[d.share15 > 0].sort_values("min_exp", ascending=False); pick[t] = list(dict.fromkeys(list(rot.athlete_id[:8]) + [a for a, m in zip(d.athlete_id, d.min_exp) if a in E and m >= 15]))
    # expected next game
    pout = {a: e["p_out"] for a, e in E.items()}; R = P[P.share15 > 0]; miss = [(t, a, n, p * s, p * s * pout.get(a, 0.)) for t, a, n, p, s in zip(R.team_id, R.athlete_id, R["name"], R.pts10, R.share15) if pout.get(a, 0) > 0]; share = {t: sum(x[4] for x in miss if x[0] == t) for t in up}
    base = pl.rename(columns={"game_id": "gk"})[["gk", "date", "athlete_id", "team_id", "opponent_team_id", "home_away", "team_score", "opponent_team_score", "points", "minutes"]]; new = []
    for t, (g, s, o) in ((int(k), v) for k, v in nx.items()):
        for a in pick.get(t, []):
            if pout.get(a, 0) < .85: new.append({"gk": -int(g["espn_id"]), "date": pd.Timestamp(up[t]), "athlete_id": a, "team_id": t, "opponent_team_id": int(o["id"]), "home_away": s})
    F = nba_expected_inputs(pd.concat([base, pd.DataFrame(new)], ignore_index=True), {int(k): v for k, v in M["last_avg"].items()}, P.assign(game_id=[-int(nx[str(t)][0]["espn_id"]) for t in P.team_id]), {(-int(nx[str(t)][0]["espn_id"]), t): v for t, v in share.items()}); F = F[F.gk < 0].set_index("athlete_id"); W = par["nba"]["pts"]["w"]; rg = par["nba"]["pts"]["range"]; ts = par["nba"]["pts"]["test"]; out = {}
    for t, ids in pick.items():
        g, side, opp = nx[str(t)]; G = tg[tg.team_id == t]; info = P[P.team_id == t].set_index("athlete_id"); tp = pl[pl.team_id == t]
        for a in ids:
            x = info.loc[a]; me = pl[pl.athlete_id == a].merge(tg[["team_id", "game_id", "rest"]], on=["team_id", "game_id"]).sort_values("date"); e = E.get(a); missed = int((G.date > me[me.team_id == t].date.max()).sum()); ab = [list(z) for z in M["abs"].get(str(a), [])] + now.get(int(a), []); ab.sort(key=lambda z: z[1])
            if ab and ab[-1][2] is None and e and ab[-1][4] == "unknown": ab[-1][4] = TR.nba_part([e["part"]]) if TR.nba_part([e["part"]]) != "unknown" else "unknown"; ab[-1] = ab[-1][:6] + ["nflverse-injuries"]
            if ab and ab[-1][2] is None and e and TR.nba_part([e["part"]]) == "unknown" and re.search("personal|rest|not injury|suspen", e["part"], re.I): ab.pop()
            av = lambda q: {"gp": int(len(q)), "pts": round(float(q.points.mean()), 1), "min": round(float(q["min"].mean()), 1)} if len(q) else None; part = TR.nba_part([e["part"]]) if e else "unknown"
            first = me[me.team_id == t].date.min(); since = G[G.date >= min(first, pd.Timestamp(late.get((a, t), first)))]; pg = set(me.game_id); on, off = since[since.game_id.isin(pg)], since[~since.game_id.isin(pg)]; fills = []
            if len(off) >= 2:
                w0, w1 = tp[tp.game_id.isin(on.game_id)], tp[tp.game_id.isin(off.game_id)]; q = w0.groupby("athlete_id").agg(m=("min", "mean"), p=("points", "mean"), k=("min", "size")).join(w1.groupby("athlete_id").agg(m1=("min", "mean"), p1=("points", "mean"), k1=("min", "size"), nm=("athlete_display_name", "last")), how="inner"); q = q[(q.k1 >= max(2, .4 * len(off))) & (q.k >= 3)]; q["d"] = q.m1 - q.m
                fills = [{"name": z.nm, "min_with": round(z.m, 1), "min_without": round(z.m1, 1), "pts_with": round(z.p, 1), "pts_without": round(z.p1, 1), "n": int(z.k1)} for z in q[q.d > 1].sort_values("d", ascending=False).head(3).itertuples()]
            gb, gap = int(x.game_back), int(x.gap); part = part if e else ab[-1][4] if gb and ab else "unknown"; known = part != "unknown" and not part.startswith("rest"); hurt = known and part != "illness" and (missed >= 3 or gb > 0); ln_ = LEN(gap or missed) if (gap or missed) >= 3 else None; curve = tb["by_length"].get(ln_) if hurt and ln_ else None; am = tb["already_missed"].get(str(min(missed, 30))) if missed >= 3 and known else None; bp = tb["by_part"].get(part)
            ua = {"median_games": am["median_total"], "n": am["n"], "what": f"Total games missed by NBA regulars who had already missed {missed if missed < 30 else '30 or more'}, any reason, 2015-16 to 2026-27"} if am and am["median_total"] else {"median_games": bp["median_games"], "n": bp["n"], "what": f"NBA absences where the box score named the {part}, 2015-16 to 2026-27" if part != "illness" else "NBA absences where the box score said illness, 2015-16 to 2026-27"} if bp and e and not am else None
            V = me[me.opponent_team_id == int(opp["id"])]; old = M["vs"].get(str(a), {}).get(str(opp["id"]), [0, 0, 0]); n = old[0] + len(V); tonight = None
            if a in F.index and F.loc[a].gp >= 5 and F.loc[a].mpg >= 15 and missed < 2:
                f = F.loc[a]; c = {k: float(f[k]) * W[k]["w"] for k in W if abs(float(f[k])) > 1e-9}; hot = sorted((m for m in miss if m[0] == t and m[1] != a), key=lambda m: -m[4])
                if "mates" in c: c["mates"] = W["mates"]["w"] * (share[t] - sum(m[4] for m in miss if m[1] == a)) * f.avg / f.tpts
                al = lambda v: f"{abs(100 * v):.0f}% {'more' if v > 0 else 'fewer'} points than average"
                L = {"form": f"The last 5 games averaged {f.l5:.1f}.", "last_year": f"Last season's average was {M['last_avg'].get(str(a), 0):.1f}.", "mates": _names([m[2] + (" (traded)" if E[m[1]]["status"] == "Traded" else "") for m in hot[:2]]) + " out or unsure." if hot else "", "opp": f"This opponent has allowed {al(float(f.opp) / f.avg)} so far.", "home": f"This is a {'home' if side == 'home' else 'road'} game.", "rest0": "This is the second game in two days."}
                parts = [{"label": L.get(k) or f"This is the {ORD[int(k[4]) - 1]} game back after {_plural(gap, 'missed game')}.", "raw": v} for k, v in c.items() if abs(v) > 1e-9 and not (k == "mates" and not hot) and not (k == "opp" and abs(float(f.opp) / f.avg) < .005)]
                avg, exp, why = _why(f.avg, f.avg + sum(p["raw"] for p in parts), parts); tonight = {"stat": "points", "avg": avg, "exp": exp, "lo": max(0, round(exp + min(0, rg["lo"][0] * exp + rg["lo"][1]))), "hi": round(exp + rg["hi"][0] * exp + rg["hi"][1]), "why": why, "range": "8 in 10 games", "note": f"If this player plays. Typical miss in past tests: {ts['miss_model']:.1f} points."}
            out[f"nba-{a}"] = {"id": f"nba-{a}", "league": "nba", "name": x["name"], "team": next(z["name"] for z in (g[side],)), "team_id": str(t), "pos": x.pos, "headshot": None, "status": _played(missed, (T.get(str(t)) or {}).get("asof"), G.date.max()),
                "injuries": [{"from": z[1], "to": z[2], "missed": z[3], "part": z[4], "src": z[6] if len(z) == 7 else "box", **({"approx": True} if z[5] == 2 else {})} for z in ab[-8:]], "recurring": _recurring(ab), "usual_absence": ua, "return_curve": {"what": curve["what"], "after": "missed games", "n": curve["n"], "points": [{k: p[k] for k in ("game", "minutes_pct", "production_pct", "n")} for p in curve["points"]]} if curve else None,
                "own_return": _own([z for z in ab if len(z) > 7], 6, 10, "minutes_pct") if curve else None, "season": {"gp": len(me), "min": round(float(me["min"].mean()), 1), "pts": round(float(me.points.mean()), 1), "reb": round(float(me.rebounds.mean()), 1), "ast": round(float(me.assists.mean()), 1)},
                "splits": {k: v for k, v in {"home": av(me[me.home_away == "home"]), "away": av(me[me.home_away == "away"]), "rest0": av(me[me.rest == 0]), "rest1": av(me[me.rest == 1]), "rest2plus": av(me[me.rest >= 2])}.items() if v}, "vs_opp": {"opp": opp["abbr"], "gp": n, "pts": round((old[1] + float(V.points.sum())) / n, 1), "span": f"{M['vs_seasons'][0] - 1}-{str(M['vs_seasons'][0])[2:]} to {y - 1}-{str(y)[2:]}"} if n else None,
                "team_with": _wl(on.margin, on.line), "team_without": _wl(off.margin, off.line) if len(off) else None, "team_since": str(first)[:10] if (me.team_id != t).any() else None, "missed_note": _missed_note(ab, set(G.game_id) <= pg, len(off)), "fills_in": fills, "tonight": tonight}
    return out

def build_nfl(slate, T, tables, par):
    import injuries_train as TR
    y = nfl_season(datetime.now(timezone.utc)); ids, sched = nfl_ids(), nfl_games(); M = core.load_json("inj_memory_nfl.json"); tb = tables["nfl"]; nx = _next_game(slate, lambda t: ntm(t["abbr"])); sched["espn"] = pd.to_numeric(sched.espn, errors="coerce").fillna(0).astype(int).astype(str)
    snaps = nfl_snaps([y - 1, y], ids); snaps["week"] = snaps.game_id.str[5:7].astype(int); done = sched[(sched.season == y) & sched.home_score.notna()]; ups = sched[sched.espn.isin([g["espn_id"] for g in slate]) & sched.home_score.isna()]; gid = {}
    for x in ups.itertuples(): gid[x.home_team] = gid[x.away_team] = x.game_id
    st = nfl_state(snaps, pd.concat([done, ups]), y, set(ups.game_id)); full = nfl_state(snaps, done, y); L = nfl_logs(y, snaps); hurt_wk = nfl_hurt(y); RP = {(int(a), b): c for a, b, c in nfl_file("rep", y).dropna(subset=["report_primary_injury"])[["week", "gsis_id", "report_primary_injury"]].itertuples(index=False)}; inv = ids.dropna(subset=["espn_id"]).assign(e=lambda x: x.espn_id.astype(int).astype(str)).drop_duplicates("gsis_id").set_index("gsis_id").e.to_dict()
    h = done.rename(columns={"home_team": "team", "away_team": "opp", "home_rest": "rest"})[["game_id", "week", "gameday", "team", "opp", "rest", "home_score", "away_score", "spread_line"]].assign(ha="home"); w = done.rename(columns={"away_team": "team", "home_team": "opp", "away_rest": "rest"})[["game_id", "week", "gameday", "team", "opp", "rest", "home_score", "away_score", "spread_line"]].assign(ha="away"); tg = pd.concat([h, w]); s_ = np.where(tg.ha == "home", 1, -1); tg["margin"] = (tg.home_score - tg.away_score) * s_; tg["line"] = tg.spread_line * s_; day = done.set_index("game_id").gameday.to_dict()
    ab_now = {}
    def timeline(who):
        E, _ = TR.nfl_absences(y, y, 0., who)
        for e in E.itertuples(): ab_now.setdefault(e.gsis, []).append([e.season, day[e.from_id], None if e.open else day[e.to_id], int(e.missed), e.part, int(e.open)] + ([None if not np.isfinite(getattr(e, c)) else float(getattr(e, c)) for c in ("snap0", "snap1", "snap2", "snap3", "yds0", "yds1", "yds2", "yds3")] if e.direct and e.gp_before >= 3 else []))
    ro = nfl_file("rost", y); ro = ro[ro.week == ro.week.max()]; ROS = {}; rs = nfl_file("rost", y); rs["team"] = rs.team.replace(RTEAM); [ROS.setdefault(g_, {}).update({int(w_): (t_, s_)}) for w_, g_, t_, s_ in rs.sort_values("status", ascending=False)[["week", "gsis_id", "team", "status"]].itertuples(index=False)]; off_ros = set(ro[ro.status.isin(["DEV", "CUT", "RET", "TRC", "TRD", "TRT"])].gsis_id); S = snaps[snaps.season == y]; L["v"] = np.select([L.grp == "qb", L.grp == "rb"], [L.pass_yds, L.rush_yds], L.rec_yds); info = {}; new = []; skill = {}; pages = {}; starts = {}
    for t, (g, side, opp) in nx.items():
        if t not in gid: continue
        TT = T.get(t) or {}; info.update({e["gsis"]: e for k in ("listed", "names", "questionable", "qb") for e in TT.get(k, [])}); skill[(gid[t], t)] = TT.get("new_skill", 0.) + TT.get("ir_new_off", 0.); q = st[st.team == t].set_index("gsis"); gone = lambda i: info.get(i, {}).get("p_out", 0) >= .85
        me = L[L.team == t]; last4 = sorted(me.week.unique())[-4:]; u = me[me.week.isin(last4)].groupby(["gsis", "grp"]).agg(s=("share", "sum"), v=("v", "mean")).reset_index(); last = me.sort_values("week").groupby("gsis").team.last(); here = set(S.sort_values("week").groupby("gsis").team.last().loc[lambda z: z == t].index) - off_ros; u = u[u.gsis.isin(here)]
        qbs = list(u[u.grp == "qb"].sort_values("s", ascending=False).gsis); start = (((g.get("qb") or {}).get(side) or {}).get("gsis")) if "qb" in g else next((i for i in qbs if not gone(i)), None)      # the quarterback the game page assumes
        starts[t] = start; usual = [i for i in q[q.grp == "qb"].sort_values("share", ascending=False).index[:1]]
        sk = [i for p, n in (("rb", 2), ("wr", 3), ("te", 1)) for i in u[u.grp == p].sort_values("v", ascending=False).gsis[:n]]; hurt = [e["gsis"] for e in sorted(TT.get("names", []) + TT.get("questionable", []), key=lambda e: (e["pos"] not in ("WR", "TE", "RB"), -e["share"])) if (e["missed_before"] <= 8 or e["pos"] in ("WR", "TE", "RB")) and e["gsis"] in here][:5]
        pages[t] = list(dict.fromkeys(([start] if start else []) + [i for i in qbs[:1] + usual if (gone(i) or info.get(i)) and i in here] + sk + hurt))
        for i in pages[t]:
            r = S[S.gsis == i]
            if len(r) and not gone(i) and r.grp.iloc[-1] in NFL_STAT and (r.grp.iloc[-1] != "qb" or i == start): new.append({"game_id": gid[t], "season": y, "week": int(gid[t][5:7]), "gsis": i, "player": r.player.iloc[-1], "team": t, "opponent": ntm(opp["abbr"]), "grp": r.grp.iloc[-1], "share": 1.})
    F = nfl_expected_inputs(pd.concat([L.drop(columns="v"), pd.DataFrame(new)], ignore_index=True), M["last_avg"], st, skill, sched[sched.season == y], hurt_wk); F = F[F.game_id.isin(set(gid.values()))].set_index("gsis"); out = {}; timeline({i for q in pages.values() for i in q})
    for t, plist in pages.items():
        g, side, opp = nx[t]; G = tg[tg.team == t].sort_values("week"); ot = ntm(opp["abbr"]); T1 = S[(S.team == t) & (S.grp == "qb") & (S.share >= .5)].groupby("gsis").week.agg(["size", "max"]); out_starter = {i for i in plist if i in T1.index and info.get(i, {}).get("p_out", 0) >= .85 and T1.loc[i, "size"] >= 3 and T1.loc[i, "size"] > .5 * (G.week <= T1.loc[i, "max"]).sum()}      # the usual starter, now out, is not a backup: he led more than half the games up to his last one
        for i in plist:
            r = S[S.gsis == i].sort_values("week"); e = info.get(i); xs = st[(st.gsis == i) & (st.team == t)]; x = xs.iloc[0] if len(xs) else None; key = f"nfl-{inv.get(i, i)}"
            if not len(r) and not e and i != starts[t]: continue
            grp = r.grp.iloc[-1] if len(r) else (x.grp if x is not None else None); stat = NFL_STAT.get(grp); m = L[(L.gsis == i)].merge(tg[["game_id", "team", "ha", "rest"]], on=["game_id", "team"]); played = set(r[r.team == t].game_id); missed = 0
            on = G[G.game_id.isin(played)]; mine = ROS.get(i, {}); there = lambda w: mine.get(int(w), (None, ""))[0] == t and mine[int(w)][1] not in ("DEV", "CUT", "RET", "TRC", "TRD", "TRT")
            miss_ = lambda w: (int(w), i) in hurt_wk or mine[int(w)][1] not in (("ACT", "INA") if grp == "qb" else ("ACT",))      # on the team and missed the game: listed as hurt, inactive or on a list. A dressed man did not miss it, and neither did a healthy backup quarterback
            off = G[[z not in played and there(w) and miss_(w) for z, w in zip(G.game_id, G.week)]]
            for z, w in zip(reversed(list(G.game_id)), reversed(list(G.week))):
                if z in played or not there(w): break
                missed += 1
            ab = [list(z) for z in M["abs"].get(i, [])] + ab_now.get(i, []); ab.sort(key=lambda z: z[1]); part = TR.nfl_part(e["part"]) if e and e["part"] != "unknown" else (ab[-1][4] if e and ab and ab[-1][2] is None else "unknown")
            if ab and ab[-1][2] is None and ab[-1][4] == "unknown" and part not in ("unknown", "not injury"): ab[-1][4] = part; ab[-1] = ab[-1][:6] + ["nflverse-injuries"]
            k = max((k for k, a in RP if a == i), default=0); new_part = bool(e) and (e["part"] != "unknown" or (k and int(gid[t][5:7]) - k <= 4 and TR.nfl_part(RP[(k, i)]) == part))      # a body part last named more than 4 weeks ago says little about now
            if e and e["part"] == "unknown" and part != "unknown" and k and TR.nfl_part(RP[(k, i)]) == part: e = {**e, "last_listed": f"{'an' if part[0] in 'aeiou' else 'a'} {part}{'' if part in ('concussion', 'illness') else ' injury'}, in the week {k} game report"}
            hm = ab[-1][3] if ab and ab[-1][2] is None else 0; listed = hm > 0; missed = hm or missed; seen = part      # hm = games in the open row; seen = what this absence was called at any time
            if not new_part: part = "unknown"
            gb, gap = (int(x.game_back), int(x.gap)) if x is not None else (0, 0)
            if not e and gb and ab: part = seen = ab[-1][4]
            known = part not in ("unknown", "not injury") and not (e and re.search(NOT_HURT, e["part"], re.I))
            bp = tb["by_part"].get(part) if known else None; am = tb["already_missed"].get(str(min(hm, 15))) if hm >= 3 and known else None; ua = {"median_games": am["median_total"], "n": am["n"], "what": f"Total games missed by NFL regulars who had already missed {hm if hm < 15 else '15 or more'}, any injury, 2016 to 2026"} if am and am["median_total"] else {"median_games": bp["median_games"], "n": bp["n"], "what": f"NFL regulars listed with {'an' if part[0] in 'aeiou' else 'a'} {part} injury, 2016 to 2026" if part != "illness" else "NFL regulars listed with an illness, 2016 to 2026"} if bp and bp["median_games"] and e and not am and e["status"] != "Injured Reserve" else None      # reserve means at least four games out, so the all-cases median would mislead
            curve = None
            if gb and not any((k, i) in hurt_wk for k in range(int(x.gap_from), int(x.gap_to) + 1)): gb = 0            # he sat out without being listed as hurt
            if grp in ("rb", "wr", "te") and part != "illness" and seen != "illness" and (known or seen not in ("unknown", "not injury") and not (e and re.search(NOT_HURT, e["part"], re.I))) and (gb or listed):
                c = next((tb["by_part"][k] for k in (part, "all") if k in tb["by_part"] and tb["by_part"][k].get("return") and all(p["production_pct"] is not None for p in tb["by_part"][k]["return"]["points"])), None); k = part if c is tb["by_part"].get(part) else "all"
                curve = {"what": f"NFL backs and receivers returning from {'an' if k[0] in 'aeiou' else 'a'} {k} injury" if k != "all" else "NFL backs and receivers returning from any injury", "after": "injury", "n": c["return"]["points"][0]["n_prod"], "points": [{"game": p["game"], "minutes_pct": p["snap_pct"], "production_pct": p["production_pct"], "n": p["n_prod"]} for p in c["return"]["points"]]} if c else None
            tonight = None
            if i in F.index and bool(F.loc[i].ok):
                f = F.loc[i]; pk = "wrte" if f.grp in ("wr", "te") else f.grp; W, rg, ts = (par["nfl"][pk][k] for k in ("w", "range", "test")); c = {k: float(f[k]) * W[k]["w"] for k in W if abs(float(f[k])) > 1e-9}; al = float(f.opp) / f.avg; unit = STAT_NAME[NFL_STAT[f.grp]]
                full3 = grp != "qb" or bool((m.sort_values("week").attempts.tail(3) >= QB_ATT).all())
                Lb = {"form": f"The last 3 games {'' if full3 else 'with 10 or more passes '}averaged {f.form + f.avg:.0f}.", "last_year": f"Last season's average was {M['last_avg'].get(i, 0):.0f}.", "opp": f"This opponent has allowed {abs(100 * al):.0f}% {'more' if al > 0 else 'fewer'} {'rushing' if f.grp == 'rb' else 'passing'} yards than average so far.", "home": f"This is a {'home' if side == 'home' else 'road'} game.", "qb_out": "The usual quarterback is out.", "mates": "Teammates on offense are newly out."}
                parts = [{"label": Lb.get(k) or f"This is the {ORD[int(k[4]) - 1]} game back after {_plural(gap, 'missed game')}, listed as hurt.", "raw": v} for k, v in c.items() if abs(v) > 1e-9 and not (k == "opp" and abs(al) < .005)]; avg, exp, why = _why(f.avg, f.avg + sum(p["raw"] for p in parts), parts)
                tonight = {"stat": unit, "avg": avg, "exp": exp, "lo": max(0, round(exp + min(0, rg["lo"][0] * exp + rg["lo"][1]))), "hi": round(exp + rg["hi"][0] * exp + rg["hi"][1]), "why": why, "range": "8 in 10 games", "note": f"If this player plays. Typical miss in past tests: {ts['miss_model']:.0f} yards."}
            mp = m[passer(m)] if len(m) else m; av = lambda q: ({"gp": int(len(q)), stat: round(float(q[stat].mean()), 1)} if len(q) and stat else None); fills = []
            if len(off) >= 2 and grp in ("rb", "wr", "te"):
                q = L[(L.team == t) & (L.gsis != i) & (L.grp == grp if grp == "rb" else L.grp.isin(["wr", "te"]))]; j0, j1 = q[q.game_id.isin(on.game_id)], q[q.game_id.isin(off.game_id)]; z = j0.groupby("gsis").agg(s=("share", "mean"), v=("v", "mean"), k=("v", "size")).join(j1.groupby("gsis").agg(s1=("share", "mean"), v1=("v", "mean"), k1=("v", "size"), nm=("player", "last")), how="inner"); z = z[(z.k1 >= 2) & (z.k >= 2) & (z.s1 - z.s > .03)].assign(d=lambda a: a.s1 - a.s).sort_values("d", ascending=False)
                fills = [{"name": a.nm, "snap_with": round(100 * a.s), "snap_without": round(100 * a.s1), "unit": STAT_NAME[stat], "yds_with": round(a.v, 1), "yds_without": round(a.v1, 1), "n": int(a.k1)} for a in z.head(3).itertuples()]
            old = M["vs"].get(i, {}).get(ot, [0, 0]); V = mp[mp.opponent == ot] if len(mp) else mp; n = old[0] + len(V); ses = {"gp": int(len(r)), "snaps": round(100 * float(r.share.mean())) if len(r) else 0}
            for c in {"qb": ("pass_yds", "pass_td", "int"), "rb": ("rush_yds", "rec_yds"), "wr": ("rec_yds", "rec"), "te": ("rec_yds", "rec")}.get(grp, ()): ses[c] = round(float(mp[c].mean()), 1) if len(mp) else None
            if stat: ses = {"gp": ses["gp"], **{k: v for k, v in ses.items() if k not in ("gp", "snaps") and v is not None}, "snaps": ses["snaps"], **({"note": f"Averages count the {_plural(len(mp), 'game')} with 10 or more passes."} if grp == "qb" and 0 < len(mp) < len(m) else {})}
            again = bp and bp.get("setback") and bp["setback"]["n"] >= 50 and bp["setback"]
            out[key] = {"id": key, "league": "nfl", "name": r.player.iloc[-1] if len(r) else e["name"] if e else g["qb"][side]["name"], "team": g[side]["name"], "team_id": str(g[side]["id"]), "pos": (r.position.iloc[-1] if len(r) else (grp or "").upper()), "headshot": None, "status": _status(e, (T.get(t) or {}).get("asof"), missed, listed), "missed_note": _missed_note(ab, set(G.game_id) <= played, len(off)), "backup": True if grp == "qb" and i != starts[t] and not (i in out_starter) else None, "injuries": [{"from": z[1], "to": z[2], "missed": z[3], "part": z[4], "src": z[6] if len(z) == 7 else "nflverse"} for z in ab[-8:]],
                "recurring": _recurring(ab), "usual_absence": ua, "comes_back": {"part": part, "pct": again["pct"], "n": again["n"], "next_season_pct": (bp.get("next_season") or {}).get("pct"), "next_season_n": (bp.get("next_season") or {}).get("n"), "what": "missed more games with the same body part within 45 days of coming back"} if again and e else None, "return_curve": curve, "own_return": _own([z for z in ab if len(z) > 7], 6, 10, "minutes_pct") if curve else None, "season": ses, "per_game": True,
                "splits": {k: v for k, v in {"home": av(mp[mp.ha == "home"]), "away": av(mp[mp.ha == "away"]), "short": av(mp[mp.rest <= 6]), "normal": av(mp[mp.rest == 7]), "long": av(mp[mp.rest >= 8])}.items() if v} if stat and len(mp) else {}, "vs_opp": {"opp": opp["abbr"], "gp": n, stat: round((old[1] + float(V.v.sum() if len(V) else 0)) / n, 1), "span": f"{M['vs_seasons'][0]} to {y}"} if n and stat else None, "team_with": _wl(on.margin, on.line) if len(on) else None, "team_without": _wl(off.margin, off.line) if len(off) and len(on) else None, "team_since": day[on.game_id.iloc[0]] if len(on) and (r.team != t).any() else None, "fills_in": [], "takes_over": fills, "tonight": tonight}
    return out

def build_players(games, states):
    """Player pages for NBA and NFL games on the slate, and fills game["players"] with the ids shown on each game. states = {league: load(...)} or one load() result."""
    tables, par, out = core.load_json("injury_tables.json"), core.load_json("inj_params.json"), {}
    for l, f in (("nba", build_nba), ("nfl", build_nfl)):
        sl = [g for g in games if g["league"] == l]; T = states.get(l) or {}; T = T.get(l, T) if isinstance(T.get(l, None), dict) else T
        if not sl or not T: continue
        try: P = f(sl, T, tables, par)
        except Exception as e: import traceback; traceback.print_exc(); print(f"injuries: {l} player pages failed: {type(e).__name__}"); continue
        P = {i: {k: v for k, v in p.items() if k in ('id', 'league', 'name', 'team', 'team_id', 'pos', 'status', 'season', 'injuries') or v not in (None, [], {})} for i, p in P.items()}
        for i, n in {n["player"]: n for n in (core.load_json("status_notes.json") or {}).get("items", [])}.items():      # a named source knows more than the injury list: used only while he is still listed
            if i in P and P[i]["status"]["label"] in ("Out", "Doubtful", "Questionable"):
                st = P[i]["status"]; m = re.search(r"Missed the last (\d+ games|game)\.$", st["detail"]); st.update(detail=n["detail"] + (f" {m.group(0)}" if m else ""), source={**n["src"], "date": n["date"]}); [P[i].pop(k, None) for k in ("comes_back", "return_curve", "own_return", "usual_absence")]
                if P[i]["injuries"] and P[i]["injuries"][-1]["to"] is None: P[i]["injuries"][-1].update(part=n["part"], src="note")
        out.update(P); R = {"Out": 0, "Doubtful": 1, "Traded": 1, "Questionable": 2, "Day-To-Day": 2, "Probable": 3}
        for g in sl:
            t = {str(g["home"]["id"]), str(g["away"]["id"])}; q = [p for p in P.values() if p["team_id"] in t]; q.sort(key=lambda p: (R.get(p["status"]["label"], 2 if p["status"]["label"].startswith("Missed") else 4), -(p["season"].get("min") or p["season"].get("snaps") or 0))); g["players"] = [p["id"] for p in q]
    return out

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train-nba": print(nba_history().tail())
    if cmd == "train-nfl": print(nfl_history().tail())
