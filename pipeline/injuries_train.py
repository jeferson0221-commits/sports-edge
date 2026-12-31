"""TRAIN side of injuries: absence study tables, player memory files, test of the "expected tonight" projection.
python3 pipeline/injuries_train.py tables | memory | expected       (owner: injury-lead, notes in docs/NOTES-injuries.md)"""
import os, sys, re, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, injuries as I
from core import WORK
CUR_NBA, CUR_NFL = I.nba_season(pd.Timestamp.now(tz="UTC")), I.nfl_season(pd.Timestamp.now(tz="UTC"))
NBA_SPAN, NFL_SPAN = (2016, CUR_NBA), (2016, CUR_NFL)     # 2016: first NFL season without the "Probable" label and with full reserve-list data

# ---------- small statistics ----------
def km(L, done):
    """Kaplan-Meier over absence lengths. L = games missed (so far), done = True if he came back in the data. Returns median, quartiles."""
    L, done = np.asarray(L), np.asarray(done, bool); s = 1.; q = {}
    for t in np.unique(L):
        at = (L >= t).sum(); s *= 1 - (done & (L == t)).sum() / at
        for p in (.25, .5, .75):
            if p not in q and s <= 1 - p + 1e-12: q[p] = int(t)
    return {"median_games": q.get(.5), "q25": q.get(.25), "q75": q.get(.75)}
def ratio(a, b, ids, rng=np.random.default_rng(7), B=400):
    """100 * (sum after / sum before - 1) with a bootstrap standard error that resamples players."""
    a, b = np.asarray(a, float), np.asarray(b, float); k = pd.factorize(np.asarray(ids))[0]; n = k.max() + 1; A, Z = np.bincount(k, a, n), np.bincount(k, b, n); w = rng.multinomial(n, np.ones(n) / n, B); r = (w @ A) / (w @ Z)
    return round(100 * (a.sum() / b.sum() - 1), 1), round(100 * float(r.std()), 1)

# ---------- NBA absences ----------
NOT_INJ = r"PERSONAL|SUSPEN|NOT WITH TEAM|REST\b|G LEAGUE|G-LEAGUE|TRADE|PATERNITY|FAMILY|BEREAVE|CONTRACT|ASSIGN|RECONDITIONING|ELIGIB|RELIGIOUS|HEALTH & SAFETY|HEALTH AND SAFETY"
PARTS = [("hamstring", "HAMSTRING"), ("achilles", "ACHILLES"), ("ankle", "ANKLE"), ("knee", r"KNEE|PATELLA|MENISC|ACL|MCL|PCL"), ("calf", "CALF|SOLEUS"), ("groin", "GROIN|ADDUCTOR|ABDUCTOR"), ("quadriceps", "QUAD|THIGH"), ("back", r"BACK|LUMBAR|SPINE"), ("hip", "HIP|GLUTE"),
         ("foot", "FOOT|HEEL|PLANTAR|METATARSAL|CUBOID"), ("toe", "TOE"), ("shoulder", r"SHOULDER|ROTATOR|\bAC JOINT|\bSC JOINT"), ("hand or wrist", "HAND|WRIST|THUMB|FINGER"), ("elbow", "ELBOW"), ("forearm", "FOREARM"), ("upper arm", "TRICEP|BICEP"), ("concussion", "CONCUSS|HEAD"), ("ribs or chest", r"\bRIB|CHEST|PECTORAL|STERNUM"), ("abdomen", "ABDOM|OBLIQUE"),
         ("neck", "NECK|CERVICAL"), ("shin or lower leg", "SHIN|TIBIA|FIBULA|LOWER LEG"), ("illness", r"ILLNESS|FLU\b|INFLUENZA|VIRUS|SICK|GASTRO|MIGRAINE|RESPIRATORY|FOOD POISON|SORE THROAT|STREP|MONONUC"), ("face", r"NASAL|NOSE|SINUS|EYE|CORNEA|ORBITAL|FACIAL|\bFACE\b|JAW|MAXILL|\bLIP\b"), ("tooth or mouth", r"TOOTH|DENTAL|\bORAL\b|MOUTH"), ("tailbone", "TAILBONE|COCCYX"), ("pelvis", "PELVI"), ("leg", r"\bLEG\b")]      # "leg" is all the source says
def nba_part(reasons):
    """Body part only when the box score names one. INJURY/ILLNESS and unnamed reasons stay unknown."""
    r = " ; ".join(x.upper() for x in reasons).replace("INJURY/ILLNESS", "INJURY"); p = next((p for p, k in PARTS if re.search(k, r)), "unknown")
    planned = reasons and p != "unknown" and all(re.search("MANAGEMENT|REHAB|RECOVERY|MAINTENANCE", x.upper()) for x in reasons)      # planned nights off for an old problem are not a new injury
    return f"rest ({p})" if planned else p

def nba_split(reasons):
    """One missed stretch, one reason (or "") per game in order. Returns [(first game, last game, part)] and leaves out games that were not an injury.
    One named part (or one with 80% or more of the named games) = one row. Several = one row each; games with no reason between two different reasons stay unknown."""
    c = [None if r == "" else "X" if r == I.COACH else p if (p := nba_part([r])) != "unknown" else "X" if re.search(NOT_INJ, r.upper()) else None for r in reasons]; hurt = {x for x in c if x not in (None, "X")}
    c = [None if hurt and r.upper().startswith("NOT WITH TEAM") else x[6:-1] if x and x.startswith("rest (") and x[6:-1] in hurt else x for x, r in zip(c, reasons)]; named = [x for x in c if x]; hurt = [x for x in named if x != "X"]
    if not named: return [(0, len(c) - 1, "unknown")]
    if not hurt: return [] if len(named) >= .5 * len(c) else [(0, len(c) - 1, "unknown")]
    top = max(sorted(set(hurt)), key=hurt.count)
    if hurt.count(top) >= .8 * len(named): return [(0, len(c) - 1, top)]
    k = [i for i, x in enumerate(c) if x]; c[:k[0]] = [c[k[0]] if c[k[0]] != "X" else None] * k[0]
    for a, b in zip(k, k[1:]):
        if c[a] == c[b]: c[a:b] = [c[a]] * (b - a)
    if len(set(hurt)) == 1 and c[k[-1]] != "X": c[k[-1]:] = [c[k[-1]]] * (len(c) - k[-1])
    out = []; i = 0
    while i < len(c):
        j = i
        while j + 1 < len(c) and c[j + 1] == c[i]: j += 1
        if c[i] != "X": out.append((i, j, c[i] or "unknown"))
        i = j + 1
    return out
def nba_rows(A):
    """Page rows {player: [[season, from, to, missed, part, flag, minutes and production before and in games 1 to 3 back]]} from nba_absences. flag: 0 came back, 1 season ended first or still out, 2 changed teams while out."""
    out = {}; r1 = lambda x: None if not np.isfinite(x) else round(float(x), 1); A = A[~A.not_injury & ~A.scratch]
    for e in A.rename(columns={"from": "start"}).sort_values("start").itertuples():
        for n, (i, j, p) in enumerate(e.split):
            last = n == len(e.split) - 1; m = j - i + 1; op = e.open and last
            if not (m >= 3 or p != "unknown" or op): continue
            out.setdefault(int(e.athlete_id), []).append([e.season, str(e.days[i])[:10], str(e.days[j])[:10], m, p, 2 if e.trade else int(op)] + ([r1(getattr(e, f"{c}{q}")) for c in ("min", "pra") for q in (0, 1, 2, 3)] if m >= 3 and last and not e.open and not e.trade and e.gp_before >= 5 and e.min0 >= 10 else []))
    return out
def nba_last_team(y):
    """{player: team} for men who averaged 10 minutes over 20 or more games in season y, and the team they ended it with."""
    l = I.nba_box(y)
    if l is None: return {}
    l = l[l.played].sort_values("date"); u = l.groupby("athlete_id").agg(m=("minutes", "mean"), n=("minutes", "size"), t=("team_id", "last")); return u[(u.m >= 10) & (u.n >= 20)].t.astype(int).to_dict()
def nba_absences(y, min_len=1, last_team=None):
    """Every gap between two appearances for the same team in one season, plus open gaps at the end. One row per gap with the player's level before it and his next 3 games."""
    b = I.nba_box(y); b = b[~b.cup].copy(); b["reason"] = b.reason.fillna("").astype(str); rows = []; b["pra"] = b.points.fillna(0) + b.rebounds.fillna(0) + b.assists.fillna(0); last_any = b[b.played].groupby("athlete_id").date.max(); mx = b.date.max()
    for t, tb in b.groupby("team_id"):
        gm = tb.groupby("game_id").date.first().sort_values(); ix = {g: i for i, g in enumerate(gm.index)}; ds = gm.values; dn = tb[tb.did_not_play]; R = {}
        for a, g, r in zip(dn.athlete_id, dn.game_id, dn.reason): R.setdefault(a, {})[ix[g]] = r
        for a, g in tb[tb.played].assign(i=tb.game_id.map(ix)).sort_values("i").groupby("athlete_id"):
            p, m, q, pt = g.i.values, g.minutes.fillna(0).values, g.pra.values, g.points.fillna(0).values; nm = g.athlete_display_name.iloc[-1]
            for k in range(len(p)):
                end = k == len(p) - 1; L = (len(ds) if end else p[k + 1]) - p[k] - 1
                if L < min_len or (end and last_any[a] > ds[p[k]]): continue          # open gap of a man now playing elsewhere = trade
                rr = [R.get(a, {}).get(j, "") for j in range(p[k] + 1, p[k] + 1 + L)]; pre = slice(max(0, k - 15), k)      # last game before the gap left out: he may have been hurt in it
                rows.append({"season": y, "team_id": t, "athlete_id": a, "name": nm, "from": ds[p[k] + 1], "to": ds[p[k] + L], "missed": L, "open": end, "gp_before": k, "min0": m[pre].mean() if k else np.nan, "pra0": q[pre].mean() if k else np.nan, "pts0": pt[pre].mean() if k else np.nan,
                             "coach": sum(r == I.COACH for r in rr), "reasons": sorted({r for r in rr if r and r != I.COACH}), "days": list(ds[p[k] + 1:p[k] + 1 + L]), "split": nba_split(rr), **{f"{c}{j}": (v[k + j] if k + j < len(p) and p[min(k + j, len(p) - 1)] else np.nan) for j in (1, 2, 3) for c, v in (("min", m), ("pra", q), ("pts", pt))}, "back_i": p[k] + L + 1})
    # two kinds the loop above cannot see. They have no usable "before" level, so they are for the player pages only, never for the study tables
    last = nba_last_team(y - 1) if last_team is None else last_team; D = {t: x.groupby("game_id").date.first().sort_values() for t, x in b.groupby("team_id")}
    dnp = b[b.did_not_play & ~b.reason.isin(["", I.COACH])]; CO = b[b.did_not_play & (b.reason == I.COACH)].groupby("athlete_id").date.agg(set).to_dict(); WHY = {a: list(zip(x.date, x.team_id, x.reason)) for a, x in dnp.groupby("athlete_id")}; none = {f"{c}{j}": np.nan for j in range(4) for c in ("min", "pra", "pts")}
    for a, g in b[b.played].sort_values("date").groupby("athlete_id"):
        t, dt, mi = g.team_id.values, g.date.values, g.minutes.fillna(0).values; R0 = WHY.get(a, []); add = lambda **k: rows.append({"season": y, "athlete_id": a, "name": g.athlete_display_name.iloc[-1], **{"open": False, "gp_before": 0, "coach": 0, "back_i": -1, **none, **k}})
        before = [r for d0, q, r in R0 if d0 < g.date.iloc[0] and q == t[0]]; q = D[t[0]]; q = q[q < g.date.iloc[0]]                        # out from the first game of the season: same team as last season and a regular there, or the box names an injury
        if len(q) and (last.get(a) == t[0] or any(nba_part([r]) != "unknown" for r in before)): add(team_id=t[0], **{"from": q.iloc[0], "to": q.iloc[-1]}, missed=len(q), reasons=sorted(set(before)), season_start=True, days=list(q.values), coach=sum(d0 in CO.get(a, ()) for d0 in q), split=nba_split([I.COACH if d0 in CO.get(a, ()) else {d1: r for d1, c, r in R0 if c == t[0]}.get(d0, "") for d0 in q]))
        for k in np.flatnonzero(t[1:] != t[:-1]):                                                                                                # changed teams while out: the trade day is not in the data, so the count is the smaller of the two teams' games
            x, z = dt[k], dt[k + 1]; n = [D[c][(D[c] > x) & (D[c] < z)] for c in (t[k], t[k + 1])]; m = min(map(len, n)); rs = sorted({r for d0, _, r in R0 if x < d0 < z}); hurt = nba_part(rs) != "unknown"
            if m >= 3 and (hurt or (m >= 8 and mi[max(0, k - 9):k + 1].mean() >= 24)): add(team_id=t[k + 1], **{"from": n[0].iloc[0], "to": n[1].iloc[-1]}, missed=m, reasons=rs, trade=True, days=[n[0].iloc[0]] * (m - 1) + [n[1].iloc[-1]], split=[(0, m - 1, max((v := [w for w in (nba_part([r]) for r in rs) if w != "unknown"]), key=v.count) if hurt else "unknown")])
    d = pd.DataFrame(rows); d["season_start"], d["trade"] = (d[c].fillna(False).astype(bool) if c in d else False for c in ("season_start", "trade")); r = d.reasons.map(lambda x: " ; ".join(x).upper()); d["part"] = [x[0][2] if len(x) == 1 and x[0][0] == 0 and x[0][1] == m - 1 else nba_part(r) if not x else "unknown" for x, m, r in zip(d.split, d.missed, d.reasons)]      # several different reasons in one absence: not used in the body-part study
    d["not_injury"] = r.str.contains(NOT_INJ) & (d.part == "unknown") & np.array([all(z[2] == "unknown" for z in x) for x in d.split], bool); d["scratch"] = (d.coach > 0) & (d.reasons.str.len() == 0); return d

def curve(d, base, cols, n_games=3, extra=None):
    out = []
    for j in range(1, n_games + 1):
        x = d[d[f"{cols[0][1]}{j}"].notna()]
        if len(x) < 2: break
        r = {"game": j, "n": int(len(x))}
        for name, c in cols:
            y = x[x[f"{c}{j}"].notna() & (x[f"{c}0"] > 0)]; v, se = ratio(y[f"{c}{j}"], y[f"{c}0"], y[base]); r[name], r[name + "_se"] = v, se
        out.append(r)
    return out

def nba_tables():
    A = pd.concat([nba_absences(y) for y in range(NBA_SPAN[0], NBA_SPAN[1] + 1)], ignore_index=True); A.drop(columns=["days", "split"]).to_parquet(os.path.join(WORK, "inj_nba_absences.parquet"))
    A = A[~A.season_start & ~A.trade]; reg = A[(A.min0 >= 15) & (A.gp_before >= 5) & ~A.not_injury & ~A.scratch]; cols = [("minutes_pct", "min"), ("production_pct", "pra"), ("points_pct", "pts")]; T = {"span": "2015-16 to 2026-27", "by_length": {}, "by_part": {}, "already_missed": {}}
    for k, lo, hi, w in (("3-5", 3, 5, "3 to 5 games"), ("6-14", 6, 14, "6 to 14 games"), ("15+", 15, 999, "15 or more games")):
        x = reg[(reg.missed >= lo) & (reg.missed <= hi) & ~reg.open]; T["by_length"][k] = {"what": f"NBA regulars back after missing {w}, reason usually not recorded", "n": int(len(x)), "points": curve(x, "athlete_id", cols), "reason_known_pct": round(100 * float((x.part != "unknown").mean()))}
    for p, x in reg[(reg.part != "unknown") & ~reg.part.str.startswith("rest")].groupby("part"):
        if len(x) < 30: continue
        z = x[(x.missed >= 3) & ~x.open]; T["by_part"][p] = {"n": int(len(x)), **km(x.missed, ~x.open), "return": {"n": int(len(z)), "points": curve(z, "athlete_id", cols)} if len(z) >= 30 else None}
    for k in list(range(1, 31)):
        x = reg[reg.missed >= k]; m = km(x.missed, ~x.open); T["already_missed"][str(k)] = {"n": int(len(x)), "median_total": m["median_games"], "back_within_5_pct": None}
        c = x[(~x.open) | (x.missed >= k + 5)]; T["already_missed"][str(k)]["back_within_5_pct"] = round(100 * float(((c.missed < k + 5) & ~c.open).mean())); T["already_missed"][str(k)]["n5"] = int(len(c))
    # comparison: ordinary nights measured the same way (this game against the average of the 15 games before the last one)
    C = []
    for y in range(NBA_SPAN[0], NBA_SPAN[1] + 1):
        b = I.nba_box(y); b = b[b.played].sort_values("date"); b["pra"] = b.points.fillna(0) + b.rebounds.fillna(0) + b.assists.fillna(0); b["min"] = b.minutes.fillna(0); g = b.groupby("athlete_id")
        for c in ("min", "pra", "points"): b[c + "0"] = g[c].transform(lambda s: s.shift(2).rolling(15, min_periods=4).mean())
        C.append(b[(b.min0 >= 15)][["athlete_id", "min", "min0", "pra", "pra0", "points", "points0"]])
    C = pd.concat(C); T["ordinary_night"] = {"n": int(len(C)), "minutes_pct": round(100 * float(C["min"].sum() / C.min0.sum() - 1), 1), "production_pct": round(100 * float(C.pra.sum() / C.pra0.sum() - 1), 1), "points_pct": round(100 * float(C.points.sum() / C.points0.sum() - 1), 1),
        "what": "The same comparison on ordinary nights, to show how much of the drop is just normal change"}
    return T

# ---------- NFL absences ----------
def nfl_part(*xs):
    x = next((v for v in xs if isinstance(v, str) and v.strip()), None)
    if x is None: return "unknown"
    if re.search("not injury|resting|personal|suspen|coach", x, re.I): return "not injury"
    x = x.upper().replace("QUADRICEP", "QUAD"); return next((p for p, k in PARTS if re.search(k, x)), x.lower())

def nfl_absences(first, last, floor=I.STARTER, who=None):
    """One row per stretch of games a man missed WHILE LISTED AS HURT (game report, or a reserve list for an injury). Built week by week from the roster, so trades, cuts, suspensions and healthy games on the bench are not counted.
    The body part comes only from a report in the missed weeks. floor = recent snap share needed (last 4 games before it); who = only these players.
    open = still out after the last game played; cens = the listing ended without a return we can see (cut, suspended, practice squad); direct = he played the very next game."""
    ids, sched = I.nfl_ids(), I.nfl_games(); done = sched[sched.home_score.notna()]; snaps = I.nfl_snaps(range(first - 1, last + 1), ids); snaps = (snaps[snaps.gsis.isin(who)] if who is not None else snaps).copy(); snaps["week"] = snaps.game_id.str[5:7].astype(int); E, C = [], []
    for y in range(first, last + 1):
        g = done[done.season == y]; GM = {(int(w), t): i for i, w, h, a in g[["game_id", "week", "home_team", "away_team"]].itertuples(index=False) for t in (h, a)}; WK = sorted({w for w, _ in GM}); HW = I.nfl_hurt(y)
        rep = I.nfl_file("rep", y).drop_duplicates(["week", "gsis_id"], keep="last"); RP = {(int(w), g_): (t, nfl_part(a, b)) for w, g_, t, a, b in rep[["week", "gsis_id", "team", "report_primary_injury", "practice_primary_injury"]].itertuples(index=False)}
        ro = I.nfl_file("rost", y); ro["team"] = ro.team.replace(I.RTEAM); RT = {(int(w), g_): (t, s_) for w, g_, t, s_ in ro.sort_values("status").drop_duplicates(["week", "gsis_id"], keep="first")[["week", "gsis_id", "team", "status"]].itertuples(index=False)}      # two rows in a week: active wins
        s = I.nfl_file("stat", y); s["yds"] = s[["rushing_yards", "receiving_yards", "passing_yards"]].fillna(0).sum(axis=1); Y = dict(zip(zip(s.game_id, s.player_id), s.yds)); S = snaps[snaps.season.isin([y - 1, y])].sort_values(["season", "week"]).copy()
        S["yds"] = [Y.get(k, 0.) for k in zip(S.game_id, S.gsis)]; S.loc[~S.grp.isin(["wr", "te", "rb", "qb"]), "yds"] = np.nan
        H = dict(list(S.groupby("gsis"))); H.update({k: S.iloc[:0] for k in (who or ()) if k not in H}); nm = ids.set_index("gsis_id").display_name.to_dict()      # who: also men with no snap yet
        for g_, h in H.items():
            cur = h[h.season == y]; pl = set(cur.week); segs, seg = [], None
            for w in WK:
                if w in pl: segs += [{**seg, "direct": True}] if seg else []; seg = None; continue
                t = (RT.get((w, g_)) or RP.get((w, g_)) or (None, None))[0]; st = RT.get((w, g_), (None, "ACT"))[1]
                if t is None or (w, t) not in GM: continue
                if (w, g_) in HW: seg = seg or {"team": t, "ws": [], "ids": []}; seg["ws"].append(w); seg["ids"].append(GM[(w, t)])
                elif seg: segs.append({**seg, "cens": st not in ("ACT", "INA")}); seg = None
            if seg: segs.append({**seg, "open": True})
            for q in segs:
                w0, w1 = q["ws"][0], q["ws"][-1]; past = pd.concat([h[h.season < y], cur[cur.week < w0]])
                if not len(past) and who is None: continue
                sh = float(past.share.tail(4).mean()) if len(past) else 0.
                if sh < floor: continue
                b, a = cur[cur.week < w0].iloc[:-1], cur[cur.week > w1]; part = next((x for k in q["ws"] if (x := RP.get((k, g_), (None, "unknown"))[1]) not in ("unknown", "not injury")), "unknown")
                e = {"season": y, "team": q["team"], "gsis": g_, "name": h.player.iloc[-1] if len(h) else nm.get(g_), "grp": past.grp.iloc[-1] if len(past) else None, "share": sh, "from_week": w0, "to_week": w1, "from_id": q["ids"][0], "to_id": q["ids"][-1], "missed": len(q["ws"]), "open": q.get("open", False), "cens": q.get("cens", False), "direct": q.get("direct", False), "part": part, "gp_before": len(b)}
                e["snap0"], e["yds0"] = (b.share.mean(), b.yds.mean()) if len(b) else (np.nan, np.nan)
                for k in (1, 2, 3): e[f"snap{k}"], e[f"yds{k}"] = (a.share.values[k - 1], a.yds.values[k - 1]) if len(a) >= k else (np.nan, np.nan)
                E.append(e)
        S = S[S.season == y].copy(); S["snap0"] = S.groupby("gsis").share.transform(lambda v: v.shift(2).expanding(3).mean()); S["yds0"] = S.groupby("gsis").yds.transform(lambda v: v.shift(2).expanding(3).mean()); C.append(S[S.snap0 >= .4][["gsis", "grp", "share", "snap0", "yds", "yds0"]])
    return pd.DataFrame(E), pd.concat(C)

def nfl_tables():
    E, C = nfl_absences(*NFL_SPAN); E.to_parquet(os.path.join(WORK, "inj_nfl_absences.parquet")); E = E[E.grp.notna()].copy(); E["off"] = E.open | E.cens; inj = E; DAY = I.nfl_games().set_index("game_id").gameday.to_dict(); T = {"span": "2016 to 2026", "episode_rule": I.EPISODE_RULE, "setback_means": "missed more games with the same body part within 45 days of coming back", "again_means": "a separate injury to the same body part, 45 or more days later in the same season", "by_part": {}, "what": "NFL regulars (40% of snaps or more) listed Out, Doubtful, Questionable or on reserve"}; cols = [("snap_pct", "snap"), ("production_pct", "yds")]
    played = set(); 
    ids = I.nfl_ids(); sn = I.nfl_snaps(range(NFL_SPAN[0], NFL_SPAN[1] + 1), ids); played = set(sn[["season", "gsis"]].itertuples(index=False, name=None)); miss = E.groupby(["season", "gsis"]).part.agg(set).to_dict()
    def pts(x):
        z = x[x.direct & (x.gp_before >= 3) & (x.snap0 >= .3)]
        if len(z) < 30: return None
        out = curve(z, "gsis", [("snap_pct", "snap")]); s = z[z.grp.isin(["wr", "te", "rb"]) & (z.yds0 >= 15)]
        for r in out:
            q = s[s[f"yds{r['game']}"].notna()]
            r["n_prod"] = int(len(q)); r["production_pct"], r["production_pct_se"] = ratio(q[f"yds{r['game']}"], q.yds0, q.gsis) if len(q) >= 30 else (None, None)
        return {"n": int(len(z)), "points": out}
    for p, x in [("all", inj)] + list(inj[inj.part != "unknown"].groupby("part")):
        if len(x) < 40: continue
        ep = [] if p == "all" else [g for _, z in x.groupby("gsis") for g in I.episodes([[r.season, DAY[r.from_id], DAY[r.to_id], r.missed, r.part, r.off, r.gsis] for r in z.itertuples()])]      # one injury = same part, fewer than 45 days apart
        ret = [g for g in ep if not g[0][5]]; set_ = [len(g) > 1 for g in ret]; done_ = [g for g in ep if not g[-1][5]]; starts = {}
        for g in ep: starts.setdefault(g[0][6], []).append((g[0][0], g[0][1]))
        again = [any(s == g[-1][0] and d > g[-1][2] for s, d in starts[g[0][6]]) for g in done_]
        fin = x[x.season < CUR_NFL].drop_duplicates(["season", "gsis"]); nx = [(p in miss.get((e.season + 1, e.gsis), set())) for e in fin.itertuples() if (e.season + 1, e.gsis) in played]
        oth = [(p in m2) for (s, g) in played if s < CUR_NFL and (s + 1, g) in played and p not in miss.get((s, g), set()) and (s, g) in REG for m2 in [miss.get((s + 1, g), set())]] if p != "all" else []
        T["by_part"][p] = {"n": int(len(x)), **km(x.missed, ~x.off), "ended_season_pct": round(100 * float((x.open & (x.season < CUR_NFL)).sum() / max(1, (x.season < CUR_NFL).sum()))),
            "injuries": len(ep) or None, "setback": {"k": int(sum(set_)), "n": len(set_), "pct": round(100 * sum(set_) / len(set_), 1)} if set_ else None, "again_same_season": {"k": int(sum(again)), "n": len(again), "pct": round(100 * sum(again) / len(again), 1)} if again else None, "next_season": {"k": int(sum(nx)), "n": len(nx), "pct": round(100 * sum(nx) / len(nx), 1), "others_pct": round(100 * sum(oth) / len(oth), 1), "others_n": len(oth)} if nx and oth else None, "return": pts(x)}
    T["already_missed"] = {}
    for k in range(1, 16):
        x = inj[inj.missed >= k]
        if len(x) >= 40: T["already_missed"][str(k)] = {"n": int(len(x)), "median_total": km(x.missed, ~x.off)["median_games"]}
    s = C[C.grp.isin(["wr", "te", "rb"]) & (C.yds0 >= 15)]; T["ordinary_game"] = {"n": int(len(C)), "snap_pct": round(100 * float(C.share.sum() / C.snap0.sum() - 1), 1), "production_pct": round(100 * float(s.yds.sum() / s.yds0.sum() - 1), 1), "n_prod": int(len(s)), "what": "The same comparison in ordinary games"}
    # how often listed regulars play, final report
    R = pd.concat([I.nfl_file("rep", y) for y in range(NFL_SPAN[0], CUR_NFL + 1)]); reg = {(a, b, c) for a, b, c in PANEL}; pl = set(sn.assign(week=sn.game_id.str[5:7].astype(int))[["season", "week", "gsis"]].itertuples(index=False, name=None)); T["play_rate"] = {}
    R = R[[k in reg for k in R[["season", "week", "gsis_id"]].itertuples(index=False, name=None)]]
    for s_, x in R.groupby("report_status"):
        if len(x) >= 50: k = sum(z in pl for z in x[["season", "week", "gsis_id"]].itertuples(index=False, name=None)); T["play_rate"][s_] = {"played": int(k), "n": int(len(x)), "pct": round(100 * k / len(x), 1)}
    return T

PANEL, REG = [], set()
def nfl_panel_keys():
    """(season, week, player) for every regular before every played game, used as denominators."""
    ids, sched = I.nfl_ids(), I.nfl_games(); done = sched[sched.home_score.notna()]; sn = I.nfl_snaps(range(NFL_SPAN[0] - 1, NFL_SPAN[1] + 1), ids)
    for y in range(NFL_SPAN[0], NFL_SPAN[1] + 1):
        st = I.nfl_state(sn, done, y); PANEL.extend(zip([y] * len(st), st.week, st.gsis)); REG.update((y, g) for g in st.gsis.unique())


# ---------- does the "expected next game" number beat the plain season average? ----------
def nba_expected_data(y):
    b = I.nba_box(y); prior, repl = I.nba_prior(y - 1); P = I.nba_panel(b, prior, repl); p = b[b.played & ~b.cup].copy(); p["gk"] = p.game_id; l = I.nba_box(y - 1); l = l[l.played & ~l.cup].groupby("athlete_id").points.agg(["mean", "size"]); l = l[l["size"] >= 20]["mean"].to_dict()
    m = P[~P.played.astype(bool) & (P.share15 > 0) & (P.reason.fillna("") != I.COACH)]; out = (m.pts10 * m.share15).groupby([m.game_id, m.team_id]).sum().to_dict(); d = I.nba_expected_inputs(p, l, P, out); d["season"] = y; return d[(d.gp >= 5) & (d.mpg >= 15)]
def expected_nba():
    D = pd.concat([nba_expected_data(y) for y in range(2015, CUR_NBA + 1)], ignore_index=True); D["y"] = D.points - D.avg; X = I.NBA_X; res = []
    variants = {"form only": ["form"], "form + last year": ["form", "last_year"], "all": X, "all without teammates": [x for x in X if x != "mates"]}
    for y in range(2019, CUR_NBA + 1):
        tr, te = D[D.season < y], D[D.season == y]; r = {"season": y, "n": len(te), "avg": te.y.abs().mean(), "l5": (te.points - te.l5).abs().mean()}
        for nm, c in variants.items():
            b, s = core.ols(tr[c], tr.y, tr.athlete_id); w = np.array([core.shrink(*z) for z in zip(b, s)]); e = te.y - te[c] @ w; r[nm] = e.abs().mean(); r[nm + "_rmse"] = (e ** 2).mean() ** .5; bk = te[[k for k in X if k.startswith("back")]].abs().sum(axis=1) > 0; r[nm + "_back"] = e[bk].abs().mean()
        r["avg_rmse"] = (te.y ** 2).mean() ** .5; r["avg_back"] = te.y[bk].abs().mean(); r["n_back"] = int(bk.sum()); res.append(r)
    R = pd.DataFrame(res); print(R.round(3).T.to_string()); D0 = D; D = D[D.season < CUR_NBA]; b, s = core.ols(D[X], D.y, D.athlete_id); N = {x: int((D[x] != 0).sum()) for x in X}
    print(pd.DataFrame({"b": b, "se": s, "z": b / s, "n": [N[x] for x in X]}, index=X).round(3).to_string()); return D0, R, dict(zip(X, zip(b, s))), N

def nfl_expected_data(y, snaps, done):
    g = done[done.season == y]; st = I.nfl_state(snaps, done, y); L = I.nfl_logs(y - 1, snaps); L["v"] = np.select([L.grp == "qb", L.grp == "rb"], [L.pass_yds, L.rush_yds], L.rec_yds); l = L[I.passer(L)].groupby("gsis").v.agg(["mean", "size"]); l = l[l["size"] >= 6]["mean"].to_dict()
    h = HIST[HIST.season == y]; sk = dict(zip(zip(h.game_id, h.team), h.new_skill + h.ir_new_off)); d = I.nfl_expected_inputs(I.nfl_logs(y, snaps), l, st, sk, g, I.nfl_hurt(y)); return d[d.ok]
HIST = None
def expected_nfl():
    global HIST; HIST = pd.read_parquet(os.path.join(WORK, "inj_nfl_hist.parquet")); ids, sched = I.nfl_ids(), I.nfl_games(); done = sched[sched.home_score.notna()]; sn = I.nfl_snaps(range(2013, CUR_NFL + 1), ids)
    D = pd.concat([nfl_expected_data(y, sn, done) for y in range(2015, CUR_NFL + 1)], ignore_index=True); D["y"] = D.v - D.avg; OUT = {}
    for pos in ("qb", "rb", "wrte"):
        d = D[D.grp.isin(["wr", "te"] if pos == "wrte" else [pos])]; X = [x for x in I.NFL_X if not (pos == "qb" and x == "qb_out")]; res = []
        for y in range(2019, CUR_NFL + 1):
            tr, te = d[d.season < y], d[d.season == y]; b, s = core.ols(tr[X], tr.y, tr.gsis); w = np.array([core.shrink(*z) for z in zip(b, s)]); e = te.y - te[X] @ w; bk = te[["back1", "back2", "back3"]].sum(axis=1) > 0
            res.append({"season": y, "n": len(te), "avg": te.y.abs().mean(), "model": e.abs().mean(), "avg_rmse": (te.y ** 2).mean() ** .5, "model_rmse": (e ** 2).mean() ** .5, "bias": te.y.mean(), "n_back": int(bk.sum()), "avg_back": te.y[bk].abs().mean(), "model_back": e[bk].abs().mean()})
        R = pd.DataFrame(res); print(pos); print(R.round(2).to_string()); d0 = d; d = d[d.season < CUR_NFL]; b, s = core.ols(d[X], d.y, d.gsis); N = {x: int((d[x] != 0).sum()) for x in X}; print(pd.DataFrame({"b": b, "se": s, "z": b / s, "n": [N[x] for x in X]}, index=X).round(3).T.to_string()); OUT[pos] = (d0, R, dict(zip(X, zip(b, s))), N)
    return OUT

def spread_of(exp, y, cur):
    """10th and 90th percentile of the miss, as a straight line in the expected value. Fitted on earlier seasons, coverage checked on the current one."""
    e, r, cur = np.asarray(exp, float), np.asarray(y, float) - np.asarray(exp, float), np.asarray(cur, bool); a, b = e[~cur], r[~cur]; q = np.quantile(a, np.linspace(0, 1, 16)); k = np.clip(np.searchsorted(q, a, side="right") - 1, 0, 14); mid = [a[k == i].mean() for i in range(15)]
    lo, hi = (np.polyfit(mid, [np.quantile(b[k == i], p) for i in range(15)], 1) for p in (.1, .9)); f = lambda c, x: c[0] * x + c[1]
    inside = (r[cur] >= np.minimum(f(lo, e[cur]), 0)) & (r[cur] <= f(hi, e[cur])); return {"lo": [round(float(x), 4) for x in lo], "hi": [round(float(x), 4) for x in hi], "inside_pct_this_season": round(100 * float(inside.mean()), 1), "n": int(cur.sum())}

def params():
    """Weights for "expected next game", from seasons before the current one, shrunk; and the walk-forward test against the plain season average."""
    P = {"asof": core.now_iso(), "nba": {}, "nfl": {}}; D, R, B, N = expected_nba(); O = {"pts": (D.assign(v=D.points), R.rename(columns={"all": "model", "all_back": "model_back"}), B, N, CUR_NBA)}
    for k, v in expected_nfl().items(): O[k] = (*v, CUR_NFL)
    for k, (d, r, b, n, cur) in O.items():
        w = {x: {"w": round(core.shrink(*z), 4), "b": round(float(z[0]), 4), "se": round(float(z[1]), 4), "n": n[x]} for x, z in b.items()}; e = d.avg + sum(d[x] * w[x]["w"] for x in w); g = lambda c, c2="n": float((r[c] * r[c2]).sum() / r[c2].sum())
        P["nba" if k == "pts" else "nfl"][k] = {"w": w, "range": spread_of(e, d.v, d.season == cur), "test": {"seasons": f"{int(r.season.min())} to {int(r.season.max())}", "n": int(r.n.sum()), "miss_model": round(g("model"), 2), "miss_season_avg": round(g("avg"), 2), "seasons_better": int((r.model < r.avg).sum()), "seasons_total": len(r),
            "back": {"n": int(r.n_back.sum()), "miss_model": round(g("model_back", "n_back"), 2), "miss_season_avg": round(g("avg_back", "n_back"), 2)}, "by_season": [{"season": int(x.season), "n": int(x.n), "model": round(x.model, 2), "avg": round(x.avg, 2)} for x in r.itertuples()]}}
    core.save_json("inj_params.json", P); print(json.dumps({k: {a: {x: v[x] for x in ("test", "range")} for a, v in P[k].items()} for k in ("nba", "nfl")}))

def memory():
    """Small per-player files so the daily run needs only current-season downloads."""
    y = CUR_NBA; act = set(); r1 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 1)
    b = I.nba_box(y); act = set(b[b.played].athlete_id.astype(int)); b1 = I.nba_box(y - 1); b1 = b1[b1.played].groupby('athlete_id').minutes.agg(['mean', 'size']); act |= set(b1[(b1['mean'] >= 15) & (b1['size'] >= 20)].index.astype(int))
    rate, repl = I.nba_prior(y - 1); l = I.nba_box(y - 1); l = l[l.played & ~l.cup].groupby("athlete_id").points.agg(["mean", "size"]); A = pd.concat([nba_absences(k) for k in range(NBA_FIRST_MEM, y)], ignore_index=True)
    ab = {str(a): v for a, v in nba_rows(A[A.athlete_id.isin(act)]).items()}
    V = pd.concat([I.nba_box(k) for k in range(y - 3, y)]); V = V[V.played & ~V.cup & V.athlete_id.isin(act)].groupby(["athlete_id", "opponent_team_id"]).agg(n=("points", "size"), p=("points", "sum"), m=("minutes", "sum")); vs = {}
    for (a, o), x in V.iterrows(): vs.setdefault(str(int(a)), {})[str(int(o))] = [int(x.n), int(x.p), int(x.m)]
    core.save_json("inj_memory_nba.json", {"asof": core.now_iso(), "prior_season": y - 1, "repl": round(repl, 4), "rate": {str(int(a)): round(v, 4) for a, v in rate.items() if a in act}, "last_team": {str(int(a)): t for a, t in nba_last_team(y - 1).items()}, "last_avg": {str(int(a)): round(x, 1) for a, x in l[l["size"] >= 20]["mean"].items()}, "abs_cols": ["season", "from", "to", "missed", "part", "0 = came back, 1 = season ended first, 2 = changed teams while out (count approximate)", "min before", "min game 1", "min game 2", "min game 3", "pts+reb+ast before", "game 1", "game 2", "game 3"], "abs": ab, "vs_seasons": [y - 3, y - 1], "vs": vs})
    y = CUR_NFL; ids, sched = I.nfl_ids(), I.nfl_games(); sn = I.nfl_snaps(range(2016, y + 1), ids); act = set(sn[(sn.season == y)].gsis) | set(sn[(sn.season == y - 1) & (sn.share >= .5)].gsis); day = sched.set_index("game_id").gameday.to_dict(); E, _ = nfl_absences(2016, y - 1, 0., act); ab = {}
    for e in E.sort_values(["season", "from_week"]).itertuples(): ab.setdefault(e.gsis, []).append([e.season, day[e.from_id], day[e.to_id], int(e.missed), e.part, int(e.open)] + ([None if not np.isfinite(getattr(e, c)) else round(float(getattr(e, c)), 2 if c[0] == "s" else 1) for c in ("snap0", "snap1", "snap2", "snap3", "yds0", "yds1", "yds2", "yds3")] if e.direct and e.gp_before >= 3 else []))
    L = pd.concat([I.nfl_logs(k, sn) for k in range(2020, y)]); L = L[L.gsis.isin(act) & I.passer(L)]; L["v"] = np.select([L.grp == "qb", L.grp == "rb"], [L.pass_yds, L.rush_yds], L.rec_yds); la = L[L.season == y - 1].groupby("gsis").v.agg(["mean", "size"]); vs = {}
    for (g, o), x in L.assign(opponent=L.opponent.replace({"OAK": "LV"})).groupby(["gsis", "opponent"]).v.agg(["size", "sum"]).iterrows(): vs.setdefault(g, {})[o] = [int(x["size"]), int(x["sum"])]
    core.save_json("inj_memory_nfl.json", {"asof": core.now_iso(), "last_season": y - 1, "last_avg": {g: round(x, 1) for g, x in la[la["size"] >= 6]["mean"].items()}, "abs_cols": ["season", "from", "to", "missed", "part", "season ended before he returned", "snap share before", "game 1", "game 2", "game 3", "yards before", "game 1", "game 2", "game 3"], "abs": ab, "vs_seasons": [2020, y - 1], "vs": vs})
    for f in ("inj_memory_nba.json", "inj_memory_nfl.json", "injury_tables.json"): print(f, os.path.getsize(os.path.join(core.folder(f), f)) // 1000, "KB")
NBA_FIRST_MEM = 2016

if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "tables"
    if c == "tables-nba": T = core.load_json("injury_tables.json", {}); T["nba"] = nba_tables(); T["asof"] = core.now_iso(); core.save_json("injury_tables.json", T); print(json.dumps(T["nba"], indent=0)[:6000])
    if c == "tables-nfl": nfl_panel_keys(); T = core.load_json("injury_tables.json", {}); T["nfl"] = nfl_tables(); T["asof"] = core.now_iso(); core.save_json("injury_tables.json", T); print(json.dumps(T["nfl"]))
    if c == "expected-nba": expected_nba()
    if c == "expected-nfl": expected_nfl()
    if c == "params": params()
    if c == "memory": memory()
