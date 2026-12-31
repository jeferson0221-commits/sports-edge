"""NBA and men's college basketball model. Home perspective, points.
  python3 pipeline/basketball.py train nba|cbb   walk-forward backtest, factor leaderboard, params for DAILY
  python3 pipeline/basketball.py demo [nba|cbb]  project today's real slate and print the full chains
  python3 pipeline/basketball.py rotations       NBA five-man units and bench numbers for the current season
  python3 pipeline/basketball.py check nba|cbb   leakage test: rebuild past days with the future deleted, compare
DAILY entry point: project(league, slate, inj, ctx) -> list[game]. The betting line is never an input."""
import io, math, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")            # small matrices: more threads only fight over the cores
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, collect
try:                                          # the setting above is ignored when another file loaded numpy first, and then one ratings fit can take 2 seconds instead of 2 thousandths
    from threadpoolctl import threadpool_limits; threadpool_limits(1)
except ImportError: pass

ET = ZoneInfo("America/New_York")
REL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
TAG = {"nba": ("espn_nba", "nba_schedule"), "cbb": ("espn_mens_college_basketball", "mbb_schedule")}
FIRST = {"nba": 2013, "cbb": 2013}            # first season only feeds priors
NOND1 = -99                                    # all non Division I opponents share one rating
FORCE_NEUTRAL = {"Lake Buena Vista", "Las Vegas", "London", "Paris", "Berlin", "Manchester", "Mexico City"}   # ESPN leaves some of these flags off
HIGH_FT = 4000
BREAK_DAYS = 4                                 # this many days off or more: the team has been home in between
# places outside the US cities file -> airport code in the airports file (coordinates, height, time zone come from that file)
ABROAD = {"Toronto": "YYZ", "London": "LHR", "Paris": "CDG", "Berlin": "BER", "Manchester": "MAN", "Mexico City": "MEX", "Lake Buena Vista": "MCO"}
NEAREST = {"Winston-Salem": "INT", "Highland Heights": "CVG", "Coral Gables": "MIA", "Nassau": "NAS", "Homewood": "BHM", "Moon Township": "PIT", "Riverdale": "LGA", "Lawrenceville": "TTN",
    "Ashwaubenon": "GRB", "Queens": "JFK", "Maui": "OGG", "Storrs": "BDL", "Cancun": "CUN", "Rosemont": "ORD", "St. Thomas": "STT", "Saint Thomas": "STT", "Charlotte Amalie": "STT",
    "George Town": "GCM", "San Juan": "SJU", "Bayamon": "SJU", "Montego Bay": "MBJ", "Greenview": "CAE", "College Park": "ATL", "Sunrise": "FLL", "Freeport": "FPO", "Bimini": "BIM", "Belfast": "BFS", "Dublin": "DUB"}
CFG = {"nba": dict(top=6, soft=3.0, near=3, trip=4, styleK=10.0, splitK=25.0, formK=5.0),
       "cbb": dict(top=40, soft=6.0, near=5, trip=3, styleK=6.0, splitK=15.0, formK=5.0)}

def cur_season(now=None):
    n = now or datetime.now(ET); return n.year + (n.month >= 8)
def label(y): return f"{y - 1}-{str(y)[2:]}"

# ---------- data ----------
class _Range(io.RawIOBase):
    """Reads only the byte ranges parquet asks for, so three columns of a 100 MB file cost under 1 MB."""
    def __init__(s, url):
        s.s, s.u, s.p = requests.Session(), url, 0
        r = s.s.head(url, allow_redirects=True, timeout=60)
        if r.status_code == 404: raise FileNotFoundError(url)
        r.raise_for_status(); s.n = int(r.headers["content-length"])
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = {0: o, 1: s.p + o, 2: s.n + o}[w]; return s.p
    def read(s, n=-1):
        n = s.n - s.p if n < 0 else min(n, s.n - s.p)
        if n <= 0: return b""
        for _ in range(3):
            r = s.s.get(s.u, headers={"Range": f"bytes={s.p}-{s.p + n - 1}"}, timeout=60)
            if r.status_code == 206: break
        if r.status_code != 206: raise RuntimeError(f"range read failed {r.status_code}")
        s.p += len(r.content); return r.content

def lines(lg, y, max_age_h=9999):
    """One line per game from the play-by-play file. hoopR home_team_spread is ALREADY home-positive (checked in train)."""
    import pyarrow as pa, pyarrow.parquet as pq
    p = os.path.join(core.WORK, f"{lg}_lines_{y}.parquet")
    if not os.path.exists(p) or (datetime.now().timestamp() - os.path.getmtime(p)) / 3600 > max_age_h:
        try: f = _Range(f"{REL}/{TAG[lg][0]}_pbp/play_by_play_{y}.parquet")
        except FileNotFoundError: return pd.DataFrame(columns=["gid", "mkt"])
        d = pq.ParquetFile(pa.PythonFile(f, mode="r")).read(columns=["game_id", "game_spread_available", "home_team_spread"], use_threads=False).to_pandas()
        d.drop_duplicates("game_id").to_parquet(p)
    d = pd.read_parquet(p); d = d[d.game_spread_available.fillna(False).astype(bool)]
    return pd.DataFrame({"gid": d.game_id.astype("int64"), "mkt": d.home_team_spread.astype(float) + 0.0})

def raw(lg, y, kind, max_age_h=9999):
    a, s = TAG[lg]; path = {"sched": f"{a}_schedules/{s}_{y}.parquet", "tbox": f"{a}_team_boxscores/team_box_{y}.parquet"}[kind]
    p = core.fetch(f"{REL}/{path}", f"{lg}_{kind}_{y}.parquet", max_age_h); return None if p is None else pd.read_parquet(p)

def games(lg, y, max_age_h=9999):
    """One row per game of a season, finished or still to come."""
    s = raw(lg, y, "sched", max_age_h).drop_duplicates("game_id"); s = s[(s.home_id > 0) & (s.away_id > 0) & ~s.status_type_name.isin(["STATUS_POSTPONED", "STATUS_CANCELED"])]
    if lg == "nba": s = s[s.home_id.between(1, 30) & s.away_id.between(1, 30)]      # drops All-Star teams
    fin = s.status_type_completed.fillna(False).astype(bool)
    g = pd.DataFrame({"gid": s.game_id.astype("int64"), "season": y, "stype": s.season_type.astype(int), "date": pd.to_datetime(s.game_date.astype(str)),
        "neutral": s.neutral_site.fillna(False).astype(bool), "city": s.venue_address_city.astype(object).fillna(""), "state": s.venue_address_state.astype(object).fillna(""),
        "home": s.home_id.astype("int64"), "away": s.away_id.astype("int64"), "hp": pd.to_numeric(s.home_score).where(fin), "ap": pd.to_numeric(s.away_score).where(fin)})
    for a, b in (("hconf", "home_conference_id"), ("aconf", "away_conference_id")): g[a] = pd.to_numeric(s[b], errors="coerce") if b in s else np.nan
    if lg == "nba":
        # Two games carry March 1, 2020 but sit in the February 29 block of game numbers, and Golden State cannot have played twice on March 1.
        g.loc[g.gid.isin([401161530, 401161536]), "date"] = pd.Timestamp("2020-02-29")
        g["neutral"] |= g.city.isin(FORCE_NEUTRAL); h = g[~g.neutral]; usual = h.groupby("home").city.agg(lambda c: c.value_counts().index[0]); few = h.groupby(["home", "city"]).gid.transform("size") <= 4
        fix = h.index[few & (h.city != "Austin") & (h.city != h.home.map(usual))]          # a handful of home games carry another team's city in the file
        st = h.drop_duplicates("city").set_index("city").state; g.loc[fix, "city"] = g.loc[fix, "home"].map(usual); g.loc[fix, "state"] = g.loc[fix, "city"].map(st)
    else:
        g.loc[g.hconf.isna(), "home"] = NOND1; g.loc[g.aconf.isna(), "away"] = NOND1; g = g[~((g.home == NOND1) & (g.away == NOND1))]
    g["margin"] = (g.hp - g.ap).where((g.hp + g.ap) > 0)
    return g.sort_values(["date", "gid"]).reset_index(drop=True)

STYLE = ["pace", "off3", "opp3", "tov", "force", "orb", "orb_ag"]
def style_raw(lg, y, max_age_h=9999):
    """Per team and game: how a team plays, from box scores."""
    t = raw(lg, y, "tbox", max_age_h).drop_duplicates(["game_id", "team_id"]); n = lambda c: pd.to_numeric(t[c], errors="coerce")
    d = pd.DataFrame({"gid": t.game_id.astype("int64"), "team": t.team_id.astype("int64"), "opp": t.opponent_team_id.astype("int64"), "fga": n("field_goals_attempted"), "tpa": n("three_point_field_goals_attempted"),
        "tpm": n("three_point_field_goals_made"), "fta": n("free_throws_attempted"), "oreb": n("offensive_rebounds"), "dreb": n("defensive_rebounds"), "to": n("total_turnovers")})
    d = d[d.fga > 20]; d["poss"] = d.fga - d.oreb + d["to"] + 0.44 * d.fta
    m = d.merge(d.rename(columns={c: "o_" + c for c in d.columns if c not in ("gid", "team", "opp")}).drop(columns="opp").rename(columns={"team": "opp"}), on=["gid", "opp"])
    return pd.DataFrame({"gid": m.gid, "team": m.team, "pace": (m.poss + m.o_poss) / 2, "off3": m.tpa / m.fga, "opp3": m.o_tpm / m.o_tpa.clip(lower=1), "tov": m["to"] / m.poss, "force": m.o_to / m.o_poss,
        "orb": m.oreb / (m.oreb + m.o_dreb).clip(lower=1), "orb_ag": m.o_oreb / (m.o_oreb + m.dreb).clip(lower=1)})

# ---------- places ----------
def places(pairs, high_check=True):
    """(city, state) -> [lat, lon, ft, tz]. City coordinates from a US cities file; height and time zone from the nearest airports.
    Heights near or above HIGH_FT are replaced by the National Weather Service grid height when it answers."""
    c = pd.read_csv(core.fetch("https://raw.githubusercontent.com/kelvins/US-Cities-Database/main/csv/us_cities.csv", "us_cities.csv", 9999))
    a = pd.read_csv(core.fetch("https://raw.githubusercontent.com/mborsetti/airportsdata/main/airportsdata/airports.csv", "airports.csv", 9999), low_memory=False)
    code = a.dropna(subset=["iata"]).drop_duplicates("iata").set_index("iata"); us = a[(a.country == "US") & a.elevation.notna()]
    norm = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z ]", "", regex=True).str.replace(r"^(st|saint) ", "st ", regex=True).str.replace(r"^(ft|fort) ", "ft ", regex=True).str.strip()
    c["k"] = norm(c.CITY); key = c.drop_duplicates(["k", "STATE_CODE"]).set_index(["k", "STATE_CODE"]); one = c.drop_duplicates("k", keep=False).set_index("k"); out = {}
    full, uk = c.drop_duplicates("STATE_CODE").set_index("STATE_CODE").STATE_NAME, norm(us.city)
    for city, st in pairs:
        k = norm(pd.Series([city]))[0]
        def port(i): r = code.loc[i]; return [round(float(r.lat), 3), round(float(r.lon), 3), int(r.elevation), r.tz]
        if city in ABROAD and st in ("", "ON", "FL"): out[(city, st)] = port(ABROAD[city]); continue
        if not k: continue
        q = key.loc[(k, st)] if (k, st) in key.index else one.loc[k] if not st and k in one.index else None
        if q is None:                                          # small places and spelling: use an airport of the same name in the state
            z = us[uk.eq(k) & us.subd.eq(full.get(st, ""))]
            if not len(z):
                if city in NEAREST: out[(city, st)] = port(NEAREST[city])
                continue
            la, lo = float(z.lat.iloc[0]), float(z.lon.iloc[0])
        else: la, lo = float(q.LATITUDE), float(q.LONGITUDE)
        d = core.miles(la, lo, us.lat.to_numpy(), us.lon.to_numpy()); i = np.argsort(d)[:3]
        out[(city, st)] = [round(la, 3), round(lo, 3), int(np.median(us.elevation.to_numpy()[i])), us.tz.iloc[i[0]]]
    if high_check:
        import json; hp = os.path.join(core.WORK, "heights.json"); H = json.load(open(hp)) if os.path.exists(hp) else {}
        for k, v in out.items():
            if v[2] <= HIGH_FT - 1200 or k[0] in ABROAD or not v[3].startswith("America"): continue
            q = f"{v[0]},{v[1]}"
            if q not in H:
                try:
                    h = collect.AGENT; u = requests.get(f"https://api.weather.gov/points/{q}", headers=h, timeout=20).json()["properties"]["forecastGridData"]
                    H[q] = int(round(requests.get(u, headers=h, timeout=20).json()["properties"]["elevation"]["value"] * 3.28084, -1))
                except (requests.RequestException, KeyError, ValueError, TypeError): continue
            v[2] = H[q]
        with open(hp, "w") as f: json.dump(H, f)
    return out

# ---------- walking through a season ----------
def zone_hours(tz, dates):
    """UTC offset in hours for each date (noon), per zone."""
    z = ZoneInfo(tz); return {d: z.utcoffset(datetime(d.year, d.month, d.day, 12)).total_seconds() / 3600 for d in dates}

def blank_prior(): return {"rat": {}, "hfa": [], "split": {}, "style": {}, "style_mean": None, "style_sd": None}

def season_table(lg, y, g, style, geo, prior, hp, inj=None, upto=None):
    """Every game of one season with everything known BEFORE its date. Finished and future games run through the same code.
    Returns (table, prior for next season)."""
    c = CFG[lg]; g = g.sort_values(["date", "gid"]).reset_index(drop=True).copy(); n = len(g)
    # --- schedule facts, one row per team and game ---
    side = lambda s, o, k: pd.DataFrame({"i": g.index, "h": k, "team": g[s], "opp": g[o], "date": g.date, "city": list(zip(g.city, g.state)), "neutral": g.neutral, "stype": g.stype, "win": ((g.margin > 0) == bool(k)).where(g.margin.notna())})
    L = pd.concat([side("home", "away", 1), side("away", "home", 0)]).sort_values(["team", "date", "i"]).reset_index(drop=True); T = L.groupby("team", sort=False)
    base = {t: v.value_counts().index[0] for t, v in L[(L.h == 1) & ~L.neutral].groupby("team").city}      # home city this season
    L["prev"], L["next"] = T.date.shift(1), T.date.shift(-1); L["po"], L["no"], L["pwin"] = T.opp.shift(1), T.opp.shift(-1), T.win.shift(1)
    L["days"] = (L.date - L.prev).dt.days; L["ndays"] = (L.next - L.date).dt.days
    d2, d3 = (L.date - T.date.shift(2)).dt.days, (L.date - T.date.shift(3)).dt.days
    L["t34"], L["f46"] = (d2 <= 3).astype(float), (d3 <= 5).astype(float); L["rest"] = (L.days - 1).fillna(9).clip(0, 9)
    road = ((L.h == 0) | L.neutral); rested = (L.days >= BREAK_DAYS + 1)            # after a break like this a team has been home, so a new trip starts
    L["trip"] = road.astype(int).groupby([L.team, (~road | rested).groupby(L.team).cumsum()]).cumsum()
    L["ptrip"] = T.trip.shift(1).fillna(0); nr = T.h.shift(-1).eq(1) & ~T.neutral.shift(-1, fill_value=False).astype(bool)
    # the next game may only be used when it was fixed in advance: not in the playoffs, not at neutral tournaments, not in college from March on
    fixed = L.stype.eq(2) & T.stype.shift(-1).eq(2) & ~T.neutral.shift(-1, fill_value=True).astype(bool) & ~L.neutral & ((lg == "nba") | L.date.dt.month.isin([11, 12, 1, 2]))
    L["finale"] = (L.trip >= c["trip"]) & nr & fixed
    b = [base.get(t) for t in L.team]; pc = T.city.shift(1); pc = [q if isinstance(q, tuple) and not z else w for q, w, z in zip(pc, b, rested)]
    P = lambda k, j: geo[k][j] if k in geo else np.nan
    la, lo, la0, lo0 = (np.array([P(k, j) for k in v], float) for v, j in ((L.city, 0), (L.city, 1), (pc, 0), (pc, 1)))
    L["miles"] = np.nan_to_num(core.miles(la0, lo0, la, lo)); hb = np.array([P(k, 0) for k in b], float), np.array([P(k, 1) for k in b], float); L["from_home"] = core.miles(hb[0], hb[1], la, lo)
    ds = sorted(g.date.unique()); off = {z: zone_hours(z, ds) for z in {v[3] for v in geo.values()}}
    o = lambda ks: np.array([off[geo[k][3]][d] if k in geo else np.nan for k, d in zip(ks, L.date)], float)
    dz = np.nan_to_num(o(L.city) - o(pc)); recent = (L.days.fillna(9) <= 3).to_numpy(); L["east"], L["west"] = np.clip(dz, 0, 4) * recent, np.clip(-dz, 0, 4) * recent
    L["ft"] = [P(k, 2) for k in L.city]; L["base_ft"] = [P(k, 2) for k in b]
    # last meeting this season (regular season only)
    L["pair"] = [(min(p), max(p)) for p in zip(L.team, L.opp)]; k = L.groupby(["team", "pair"], sort=False)
    L["lost_last"] = (k.win.shift(1).eq(False) & (L.stype == 2)).astype(float); L["met"] = k.cumcount()
    # --- ratings, refit on every date from earlier games only ---
    if inj is not None:
        m = {(a, b): v for a, b, v in zip(inj.gid, inj.team, inj.miss)}; g["mh"] = [m.get(q, 0.0) for q in zip(g.gid, g.home)]; g["ma"] = [m.get(q, 0.0) for q in zip(g.gid, g.away)]
    R = core.Ratings(g, hp["half_life"], hp["prior_games"], hp["cap"], hp["carry"]); R.final[y - 1] = (prior["rat"], 0.0)
    h0 = float(np.mean(prior["hfa"][-3:])) if prior["hfa"] else hp["hfa0"]; teams = sorted(set(g.home) | set(g.away)); ix = {t: i for i, t in enumerate(teams)}
    M = np.zeros((len(ds), len(teams))); H = np.zeros(len(ds)); C = np.zeros((len(ds), len(teams))); top = np.zeros(len(ds)); dx = {d: i for i, d in enumerate(ds)}
    for i, d in enumerate(ds):
        if upto is not None and i and d > upto: M[i], C[i], H[i], top[i] = M[i - 1], C[i - 1], H[i - 1], top[i - 1]; continue      # later dates are only on the schedule, nobody reads their ratings
        r, h, cnt = R.fit(y, d, h0); M[i] = [r.get(t, 0.0) for t in teams]; C[i] = [cnt.get(t, 0) for t in teams]; H[i] = h; top[i] = np.sort(M[i])[-c["top"]]
    def rat(ts, dd): return np.array([M[dx[d], ix[t]] if t in ix else np.nan for t, d in zip(ts, dd)])
    L["r"], L["ro"], L["rp"], L["rn"] = rat(L.team, L.date), rat(L.opp, L.date), rat(L.po, L.date), rat(L.no, L.date); L["gp"] = [C[dx[d], ix[t]] for t, d in zip(L.team, L.date)]
    tp = np.array([top[dx[d]] for d in L.date]); soft = (L.r - L.ro) >= c["soft"]; reg = L.stype == 2
    L["letdown"] = (soft & reg & (L.rp >= tp) & (L.days <= c["near"] + 1) & L.pwin.eq(True)).astype(float)
    L["lookahead"] = (soft & reg & fixed & (L.rn >= tp) & (L.no != L.opp) & (L.ndays <= c["near"])).astype(float)
    g["rh"], g["ra"] = rat(g.home, g.date), rat(g.away, g.date); g["strength"] = g.rh - g.ra; g["hfa"] = np.where(g.neutral, 0.0, [H[dx[d]] for d in g.date]); g["base"] = g.strength + g.hfa
    # --- leftovers: home/road split and recent form, from earlier games' misses ---
    e = g.margin - g.base; L["e"] = np.where(L.h == 1, e.loc[L.i], -e.loc[L.i]); T = L.groupby("team", sort=False); K = c["splitK"]
    before = lambda s: s.groupby(L.team).cumsum() - s                                   # strictly earlier games of that team
    for nm, on in (("at_home", (L.h == 1) & ~L.neutral), ("on_road", (L.h == 0) & ~L.neutral)):
        v = L.e.clip(-25, 25).where(on & L.e.notna()); j = 0 if nm == "at_home" else 1; p0 = np.array([prior["split"].get(t, (0, 0))[j] for t in L.team])
        L[nm] = (before(v.fillna(0)) + K * 0.5 * p0) / (before(v.notna().astype(float)) + K)
    v = L.e.clip(-25, 25); L["form"] = (sum(T.e.shift(j).clip(-25, 25).fillna(0) for j in range(1, 6))) / (5 + c["formK"])
    # --- playing style, season to date, pulled toward last season and the league ---
    S = L[["i", "team", "date"]].assign(gid=g.gid.loc[L.i].to_numpy()).merge(style, on=["gid", "team"], how="left"); mean0 = prior["style_mean"] or {k: (float(style[k].mean()) if prior["style_sd"] is None and len(style) else 0) for k in STYLE}
    fin_style, sds, means = {}, {}, {}
    for k in STYLE:
        v, ok = S[k].fillna(0), S[k].notna().astype(float); day = pd.DataFrame({"d": S.date, "v": v, "k": ok}).groupby("d").sum().cumsum().shift(1).fillna(0)
        lgm = ((day.v + 200 * mean0[k]) / (day.k + 200)).reindex(S.date).to_numpy(); p0 = np.array([prior["style"].get(t, {}).get(k, 0.0) for t in S.team]); dev = v - lgm * ok
        val = (dev.groupby(S.team).cumsum() - dev + c["styleK"] * 0.5 * p0) / (ok.groupby(S.team).cumsum() - ok + c["styleK"]); L[k] = val.to_numpy() / (prior["style_sd"][k] if prior["style_sd"] else 1.0)
        L["lg_" + k] = lgm; means[k] = float(((S[k]).sum() + 200 * mean0[k]) / (ok.sum() + 200)); f = ((S[k] - means[k]).groupby(S.team).sum() + c["styleK"] * 0.5 * pd.Series({t: prior["style"].get(t, {}).get(k, 0.0) for t in teams})) / (ok.groupby(S.team).sum() + c["styleK"])
        fin_style[k] = f; sds[k] = float(f[f.index != NOND1].std())
    # --- put both sides beside each other ---
    A, B = L[L.h == 1].set_index("i").sort_index(), L[L.h == 0].set_index("i").sort_index()
    x = pd.DataFrame(index=g.index); nn = (~g.neutral).astype(float); r1 = lambda q: q.rest.clip(1, 3)
    x["rest"] = r1(A) - r1(B); x["b2b_away"] = ((B.rest == 0) & (A.rest > 0)).astype(float); x["b2b_home"] = -((A.rest == 0) & (B.rest > 0)).astype(float); x["b2b_both"] = ((A.rest == 0) & (B.rest == 0)).astype(float) * nn
    x["third_in_4"] = B.t34 - A.t34; x["fourth_in_6"] = B.f46 - A.f46; x["travel"] = (B.miles - A.miles) / 1000; x["tz_east"] = B.east - A.east; x["tz_west"] = B.west - A.west
    x["altitude"] = ((A.ft >= HIGH_FT) & (B.base_ft < HIGH_FT)).astype(float) * nn; x["long_trip"] = (B.trip >= c["trip"]).astype(float) * nn; x["trip_finale"] = B.finale.astype(float) * nn
    x["first_home"] = -((A.trip == 0) & (A.ptrip >= c["trip"]) & (A.days <= BREAK_DAYS)).astype(float) * nn
    x["letdown"] = B.letdown - A.letdown; x["lookahead"] = B.lookahead - A.lookahead; x["revenge"] = A.lost_last - B.lost_last
    x["pace_scale"] = g.strength * (((A.pace * (prior["style_sd"] or {"pace": 1.0})["pace"] + B.pace * (prior["style_sd"] or {"pace": 1.0})["pace"]) / A.lg_pace)); x["pace_clash"] = A.pace - B.pace
    x["threes"] = A.off3 * B.opp3 - B.off3 * A.opp3; x["pressure"] = A.force * B.tov - B.force * A.tov; x["boards"] = A.orb * B.orb_ag - B.orb * A.orb_ag
    x["split"] = (A.at_home - B.on_road) * nn; x["form"] = A.form - B.form
    x["neutral_miles"] = ((B.from_home - A.from_home) / 1000).fillna(0) * g.neutral
    if lg == "nba":
        x["familiar"] = -pd.Series([DIV.get(a) == DIV.get(b) for a, b in zip(g.home, g.away)], index=g.index).astype(float) * nn
        if inj is not None: x["missing"] = g.ma - g.mh
    else:
        same = (g.hconf == g.aconf) & g.hconf.notna(); x["familiar"] = -same.astype(float) * nn; md = g.date.dt.month * 100 + g.date.dt.day
        x["students_away"] = -((md >= 1216) | (md <= 107)).astype(float) * nn; x["fam_gap"] = -g.strength * same
    dbl = L.duplicated(["team", "date"], keep=False) & (L.team != NOND1); g["twice"] = g.index.isin(L.i[dbl])       # a team listed twice on one day: date is wrong or unusual, never used in a fit
    g["gph"], g["gpa"] = A.gp, B.gp; keep = ["rest", "miles", "east", "west", "trip", "ptrip", "ft", "base_ft", "days", "ndays", "at_home", "on_road", "form", "po", "no", "from_home", "met"] + STYLE
    for k in keep: g["h_" + k], g["a_" + k] = A[k], B[k]
    # --- what next season starts from ---
    done = g[g.margin.notna()]
    if len(done):
        r, h = R.close_season(y, h0); lastd = L[L.e.notna()]; K = c["splitK"]; sp = {}
        for t, q in lastd.groupby("team"):
            v = q.e.clip(-25, 25); p0 = prior["split"].get(t, (0, 0)); sp[t] = tuple(float((v[m].sum() + K * 0.5 * p0[j]) / (m.sum() + K)) for j, m in enumerate(((q.h == 1) & ~q.neutral, (q.h == 0) & ~q.neutral)))
        nxt = {"rat": r, "hfa": (prior["hfa"] + [h])[-3:], "split": sp, "style": {t: {k: float(fin_style[k][t]) for k in STYLE} for t in teams}, "style_mean": means, "style_sd": sds}
    else: nxt = prior
    return pd.concat([g, x.add_prefix("x_")], axis=1), nxt

# ESPN team ids. Division membership has not changed in the seasons used here.
DIV = {t: d for d, ts in {"Atlantic": (2, 17, 18, 20, 28), "Central": (4, 5, 8, 11, 15), "Southeast": (1, 14, 19, 27, 30), "Northwest": (7, 16, 22, 25, 26), "Pacific": (9, 12, 13, 21, 23), "Southwest": (3, 6, 10, 24, 29)}.items() for t in ts}

# ---------- factor list, written down before looking at any result ----------
# key: (stage, label, plain sentence, unit, continuous?, leagues). x is built so that a POSITIVE effect is the expected direction.
F = {
 "rest": ("conditions", "Extra days off", "The team with more days off since its last game, counting 1 to 3 days. Back-to-backs are counted on their own.", "per extra day off", 0, "nba cbb"),
 "b2b_away": ("conditions", "Road team played last night", "The visiting team played yesterday and the home team did not.", "when it applies", 0, "nba cbb"),
 "b2b_home": ("conditions", "Home team played last night", "The home team played yesterday and the visiting team did not.", "when it applies", 0, "nba cbb"),
 "b2b_both": ("conditions", "Both teams played last night", "Both teams played yesterday, so the home team skips the late travel.", "when it applies", 0, "nba cbb"),
 "third_in_4": ("conditions", "Third game in four nights", "One team is playing its third game in four nights and the other is not.", "when it applies", 0, "nba cbb"),
 "fourth_in_6": ("conditions", "Fourth game in six nights", "One team is playing its fourth game in six nights and the other is not.", "when it applies", 0, "nba"),
 "travel": ("conditions", "Miles travelled", "Straight-line miles to this game, from the last game or, after 4 or more days off, from home.", "per 1,000 extra miles", 1, "nba cbb"),
 "tz_east": ("conditions", "Flew east, lost hours", "Time zones crossed going east since the last game, within three days.", "per time zone", 0, "nba cbb"),
 "tz_west": ("conditions", "Flew west, gained hours", "Time zones crossed going west since the last game, within three days.", "per time zone", 0, "nba cbb"),
 "altitude": ("conditions", "Thin air", "A home floor above 4,000 feet against a visitor from lower ground.", "when it applies", 0, "nba cbb"),
 "long_trip": ("conditions", "Long road trip", "The visitor is deep into a run of straight road games with no long break (4 or more in the NBA, 3 or more in college).", "when it applies", 0, "nba cbb"),
 "trip_finale": ("spot", "Last stop of a road trip", "The visitor goes home after tonight, at the end of a long road trip.", "when it applies", 0, "nba cbb"),
 "first_home": ("spot", "First home game after a long trip", "The home team is just back from a long road trip.", "when it applies", 0, "nba cbb"),
 "letdown": ("spot", "Letdown spot", "A team just beat one of the best teams and now faces a clearly weaker one.", "when it applies", 0, "nba cbb"),
 "lookahead": ("spot", "Lookahead spot", "A team faces a clearly weaker opponent right before playing one of the best teams.", "when it applies", 0, "nba cbb"),
 "revenge": ("spot", "Revenge game", "One team lost the last meeting between these two this season.", "when it applies", 0, "nba cbb"),
 "familiar": ("spot", "Teams that know each other well", "Division or conference opponents. The idea is that home edge shrinks, which helps the visitor.", "when it applies", 0, "nba cbb"),
 "fam_gap": ("spot", "Favorites in conference games", "Conference games may run closer than the ratings say.", "per point of rating gap", 1, "cbb"),
 "students_away": ("spot", "Students away on break", "College home games from December 16 to January 7, when campuses are mostly empty.", "when it applies", 0, "cbb"),
 "neutral_miles": ("conditions", "Closer to home at a neutral court", "At a neutral court, how much farther one team is from its home city.", "per 1,000 extra miles", 1, "nba cbb"),
 "pace_scale": ("matchup", "Fast game, bigger gaps", "When both teams play fast there are more trips, so the better team can pull further away.", "for each point that pace adds to the gap", 1, "nba cbb"),
 "pace_clash": ("matchup", "Fast team against slow team", "One team likes to run and the other likes to slow it down.", "when the matchup leans clearly one way", 1, "nba cbb"),
 "threes": ("matchup", "Threes against three-point defense", "A team that lives on threes meets a team that allows a high or low share of them to go in.", "when the matchup leans clearly one way", 1, "nba cbb"),
 "pressure": ("matchup", "Ball pressure against ball security", "A team that forces turnovers meets a team that is careless or careful with the ball.", "when the matchup leans clearly one way", 1, "nba cbb"),
 "boards": ("matchup", "Offensive rebounding clash", "A team that chases its own misses meets a team that gives up or stops second chances.", "when the matchup leans clearly one way", 1, "nba cbb"),
 "split": ("spot", "Home and road habits", "A team that has been better at home, or worse on the road, than its rating says.", "per point of past difference", 1, "nba cbb"),
 "form": ("strength", "Last five games", "How the last five games went against what the ratings expected.", "per point per game", 1, "nba cbb"),
}
RETIRED = {"revenge": {"nba": "Teams that lost the last meeting do about as well as their rating says. The number shown is mostly our own ratings counting that last meeting too much, so it adds no points.",
    "cbb": "Teams that lost the last meeting do about as well as their rating says. When our ratings leave that meeting out, the team that lost it does slightly worse, not better. So there is no sign of a revenge lift, and it adds no points."}}
SD = "when the matchup leans clearly one way"      # effect for one standard deviation of the matchup number
TWO_SIDED = {"pace_clash"}                     # no expected direction
HP = {"nba": dict(half_life=70, prior_games=8, cap=35, carry=0.85, hfa0=3.0), "cbb": dict(half_life=250, prior_games=4, cap=40, carry=1.0, hfa0=4.0)}
LINES_OK_NEUTRAL = 2026
FLIPPED = [401169657, 401174713, 401187492]    # neutral games ESPN does not mark as neutral, with the line stored for the wrong team (found by the outside review)
TRAIN_FROM, TEST_FROM = 2014, 2018             # rating settings were picked on 2014 to 2016 only
def keys(lg): return [k for k, v in F.items() if lg in v[5].split()]

MIN_GAMES = 200                                # house rule for every league: fewer past games than this, no weight
def counts(t, ks): return {k: int((t["x_" + k] != 0).sum()) for k in ks}
def weight(k, b, se, n):
    """Weight a factor may carry: shrunk, and an effect against the expected direction needs strong evidence (|z| of 3)."""
    if not se or not np.isfinite(se) or k in RETIRED or n < MIN_GAMES: return 0.0
    if k not in TWO_SIDED and b < 0 and abs(b / se) < 3: return 0.0
    return core.shrink(b, se)

def fit(t, ks):
    """Joint fit on finished games. The first column is a plain home-court term so the factors measure only what is extra."""
    X = np.column_stack([(~t.neutral).astype(float)] + [t["x_" + k] for k in ks]); b, se = core.ols(X, t.margin - t.base, t.date.astype("int64"))
    return float(b[0]), dict(zip(ks, b[1:])), dict(zip(ks, se[1:]))

def predict(t, c0, w): return t.base + c0 * (~t.neutral) + sum(w[k] * t["x_" + k] for k in w)

def build(lg, last=None, max_age_h=9999):
    """All seasons, one walk forward. Returns (table, state at the start of the current season, geo, G)."""
    now = cur_season(); ys = range(FIRST[lg], (last or now) + 1); age = lambda y: 6 if y == now else max_age_h
    with ThreadPoolExecutor(4) as ex: G = dict(zip(ys, ex.map(lambda y: games(lg, y, age(y)), ys))); S = dict(zip(ys, ex.map(lambda y: style_raw(lg, y, age(y)), ys))); N = dict(zip(ys, ex.map(lambda y: lines(lg, y, age(y)), ys)))
    geo = places(sorted({k for g in G.values() for k in zip(g.city, g.state)}))
    inj, pr, out, start = None, blank_prior(), [], None
    for y in ys:
        if y == now: start = pr
        f, pr = season_table(lg, y, G[y], S[y], geo, pr, HP[lg], None if inj is None else inj[inj.season == y]); out.append(f.merge(N[y], on="gid", how="left"))
    t = pd.concat(out, ignore_index=True)
    # College only: before 2025-26 ESPN's line providers disagree on who is "home" at neutral courts, so some lines have the favorite on the wrong side.
    # Rule by place and season only, never by result or by our own number: those lines are not used at all. NBA neutral lines were checked and look right.
    if lg == "cbb": t.loc[(t.neutral & (t.season < LINES_OK_NEUTRAL)) | t.gid.isin(FLIPPED), "mkt"] = np.nan
    return t, start or pr, geo, pr

def wl(d):
    """Series of signed results -> w, l, p."""
    d = d.dropna(); return {"w": int((d > 1e-9).sum()), "l": int((d < -1e-9).sum()), "p": int((d.abs() <= 1e-9).sum())}

def usable(t): return t[t.margin.notna() & (t.home != NOND1) & (t.away != NOND1) & ~t.twice.astype(bool)]

def walk(t, ks, lg):
    """Walk-forward predictions for every test season. Nothing from season S or later is used for S."""
    d = usable(t); d = d[d.season >= TRAIN_FROM]; out, fits, prev = [], {}, None
    for y in sorted(d.season.unique()):
        if y < TEST_FROM: continue
        tr, te = d[d.season < y], d[d.season == y].copy(); c0, b, se = fit(tr, ks); nn = counts(tr, ks); w = {k: weight(k, b[k], se[k], nn[k]) for k in ks}; ptr = predict(tr, c0, w)
        old = prev if prev is not None else pd.DataFrame({"e": tr.margin - ptr, "em": tr.margin - tr.mkt, "edge": (ptr - tr.mkt).abs()})      # first test season: errors on its training seasons
        sg, sm, p90 = float(old.e.std()), float(old.em.std()), float(old.edge.quantile(0.9)); te["pred"] = predict(te, c0, w); te["home_base"] = te.base + c0 * (~te.neutral); te["sigma"], te["sigma_m"], te["p90"] = sg, sm, p90
        for k in ks: te["side_" + k] = np.sign(te["x_" + k] * b[k]).where((te["x_" + k].abs() >= tr["x_" + k].abs().quantile(2 / 3)) if F[k][4] else te["x_" + k] != 0, 0.0)
        out.append(te); fits[y] = (c0, b, se, w); new = pd.DataFrame({"e": te.margin - te.pred, "em": te.margin - te.mkt, "edge": (te.pred - te.mkt).abs()}); prev = new if prev is None else pd.concat([prev, new])
    return pd.concat(out), fits, prev

# ---------- train ----------
def rnd(x, k=2): return None if x is None or not np.isfinite(x) else round(float(x), k) + 0.0

def leaderboard(lg, t, w, c0, b, se, wt, now):
    """One row per factor. Effect = joint fit on seasons before the current one. Records = walk-forward test seasons only."""
    d = usable(t); tr = d[(d.season >= TRAIN_FROM) & (d.season < now)]; m = w[w.mkt.notna()]; out = []
    q = tr[tr.mkt.notna()]; _, lb, ls = fit(q.assign(base=q.mkt), keys(lg))                  # same seasons and same joint fit, with the line in place of our base
    for k in keys(lg):
        stage, lab, plain, per, cont, _ = F[k]; x, n = tr["x_" + k], int((tr["x_" + k] != 0).sum()); sd = float(x.std()) if per == SD else 1.0; z = b[k] / se[k] if se[k] else 0.0
        sg = w["side_" + k]; did = (sg * (w.margin - w.home_base)).where(sg != 0); cov = (m["side_" + k] * (m.margin - m.mkt)).where(m["side_" + k] != 0)
        vb, vs = lb[k] * sd, ls[k] * sd
        out.append({"key": k, "stage": stage, "label": lab, "plain": plain + (" The records count only the clearest third of games." if cont else ""),
            "effect_pts": rnd(b[k] * sd), "weight_pts": rnd(wt[k] * sd, 3), "per": per, "se": rnd(se[k] * sd, 3), "z": rnd(z), "n": n, "span": f"{label(TRAIN_FROM)} to {label(now - 1)}",
            "right": {i: v for i, v in wl(did).items() if i != "p"}, "this_season": {i: v for i, v in wl(did[w.season == now]).items() if i != "p"}, "beat_spread": wl(cov), "records_span": f"{label(TEST_FROM)} to {label(now)}",
            "vs_market": {"pts": rnd(vb), "se": rnd(vs, 3), "z": rnd(vb / vs) if vs else 0.0, "n": int((q["x_" + k] != 0).sum())}, "strength": core.strength(z, n) if wt[k] else "none",
            "note": None if wt[k] else RETIRED.get(k, {}).get(lg) or (f"Only {n} past games. We ask for {MIN_GAMES} before a factor may add points." if n < MIN_GAMES else "Went the other way from what people expect, and not strongly enough to trust." if b[k] < 0 and k not in TWO_SIDED and z <= -1 else "Too small or too shaky to count, so it adds no points.")})
    return sorted(out, key=lambda r: (not r["weight_pts"], -abs(r["z"])))

def backtest(lg, w, now):
    """Walk-forward results against the last line ESPN kept."""
    m = w[w.mkt.notna()].copy(); m["pm"] = [core.win_prob(a, b) for a, b in zip(m.pred, m.sigma)]; m["pk"] = [core.win_prob(a, b) for a, b in zip(m.mkt, m.sigma_m)]
    m["edge"] = (m.pred.round(1) - m.mkt).round(1); m["res"] = (m.margin - m.mkt) * np.sign(m.edge); m.loc[m.edge == 0, "res"] = np.nan; m["won"] = (m.margin > 0).astype(float)
    m["grade"] = [core.grade(lg, a, b, False, False, abs(e), p)[0] for a, b, e, p in zip(m.gph, m.gpa, m.edge, m.p90)]
    def summ(d):
        k = d[(d.pred != 0) & (d.mkt != 0)]
        return {"n": len(d), "mae_model": rnd((d.margin - d.pred).abs().mean()), "mae_market": rnd((d.margin - d.mkt).abs().mean()), "winner_pct_model": rnd(100 * ((k.pred > 0) == (k.margin > 0)).mean(), 1), "winner_pct_market": rnd(100 * ((k.mkt > 0) == (k.margin > 0)).mean(), 1),
                "brier_model": rnd(((d.pm - d.won) ** 2).mean(), 4), "brier_market": rnd(((d.pk - d.won) ** 2).mean(), 4)}
    fp, fw = np.maximum(m.pm, 1 - m.pm), np.where(m.pm >= 0.5, m.won, 1 - m.won); cal = []
    for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
        q = (fp >= lo) & (fp < lo + 0.1 + (lo == 0.9))
        if q.sum(): cal.append({"lo": lo, "hi": round(lo + 0.1, 1), "p": rnd(fp[q].mean(), 3), "won": rnd(fw[q].mean(), 3), "n": int(q.sum())})
    a = m.edge.abs(); band = lambda lo, hi: m[(a >= lo) & (a < hi)]
    return {"league": lg, "seasons": [int(y) for y in sorted(m.season.unique())], "asof": core.now_iso(), **summ(m), "spread": wl(m.res), "calibration": cal,
        "by_edge": [{"lo": lo, "hi": hi, **wl(band(lo, hi).res)} for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 6), (6, 99))],
        "by_grade": {g: {**wl(q.res), "n": len(q), "mae": rnd((q.margin - q.pred).abs().mean())} for g, q in m.groupby("grade")},
        "by_season": [{"season": label(y), **summ(q), **wl(q.res)} for y, q in m.groupby("season")],
        "notes": ["Backtest, not the live record. Every season is predicted with weights fitted on earlier seasons only.",
                  "The line is the last one ESPN kept. In the games we checked it matches the DraftKings close for 2025-26 and 2026-27. Before that it comes from a secondary source and may differ from the true close by half a point or more."]
            + (["Injuries are not in this version of the model, because the open files have no NBA injury list."] if lg == "nba" else
               ["Lines at neutral courts before 2025-26 are left out, because the sources disagree on which team is the home side. Three more games with the line stored for the wrong team are left out too.", "No lines are on file for 2023-24 and 2024-25, so those seasons are not in the comparison.", "There is no reliable college injury report, so injuries are not in the model."])}

def train(lg):
    now = cur_season(); t, prior, geo, _ = build(lg); ks = keys(lg); x = usable(t)[lambda q: q.mkt.notna()]
    print("line sign check: corr(line, margin)", round(x.mkt.corr(x.margin), 3), "| miss", round((x.margin - x.mkt).abs().mean(), 2), "| miss with the sign flipped", round((x.margin + x.mkt).abs().mean(), 2))
    if x.mkt.corr(x.margin) < 0.2: raise SystemExit("line sign looks wrong")
    w, fits, prev = walk(t, ks, lg); d = usable(t); tr = d[(d.season >= TRAIN_FROM) & (d.season < now)]; c0, b, se = fit(tr, ks); nn = counts(tr, ks); wt = {k: weight(k, b[k], se[k], nn[k]) for k in ks}
    err = w[w.season < now]; q3 = {k: float(tr["x_" + k].abs().quantile(2 / 3)) for k in ks if F[k][4]}; el = err[err.mkt.notna()]
    fac = leaderboard(lg, t, w, c0, b, se, wt, now); bt = backtest(lg, w, now)
    core.save_json(f"factors_{lg}.json", fac); core.save_json(f"backtest_{lg}.json", bt)
    r4 = lambda o: {str(k): r4(v) for k, v in o.items()} if isinstance(o, dict) else [r4(v) for v in o] if isinstance(o, (list, tuple)) else round(float(o), 4) if isinstance(o, (float, np.floating)) else o
    core.save_json(f"params_{lg}.json", {"league": lg, "made": core.now_iso(), "season": now, "hp": HP[lg], "home_extra": c0, "weights": {k: float(v) for k, v in wt.items() if v}, "sigma": float((err.margin - err.pred).std()),
        "edge_p90": float((el.pred - el.mkt).abs().quantile(0.9)), "clear": r4(q3), "prior": r4(prior), "geo": {f"{a}|{b_}": v for (a, b_), v in geo.items()}})
    for r in fac: print(f"{r['key']:14s} {r['effect_pts']:7.2f} se {r['se']:6.3f} z {r['z']:6.2f} weight {r['weight_pts']:7.3f} n {r['n']:6d} {r['strength']:7s} right {r['right']} spread {r['beat_spread']} vs line {r['vs_market']['pts']} (z {r['vs_market']['z']})")
    print({k: v for k, v in bt.items() if k not in ("by_season", "notes", "calibration")}); print(pd.DataFrame(bt["by_season"]).to_string(index=False)); print(bt["calibration"])

# ---------- daily ----------
def load_params(lg):
    P = core.load_json(f"params_{lg}.json"); ik = lambda d: {int(k): v for k, v in d.items()}; q = P["prior"]
    P["prior"] = {**q, "rat": ik(q["rat"]), "split": ik(q["split"]), "style": ik(q["style"])}; P["geo"] = {tuple(k.split("|")): v for k, v in P["geo"].items()}; return P

def merge_slate(lg, g, slate):
    """Slate facts (date, place, neutral) win over the schedule file. Unknown games are added. A live score is never let in."""
    rows = {r["gid"]: r for r in g.to_dict("records")}
    for q in slate:
        i, d, v = int(q["espn_id"]), pd.Timestamp(datetime.fromisoformat(q["start"].replace("Z", "+00:00")).astimezone(ET).date()), q["venue"]
        if i not in rows:
            c = {s: float(q[s]["conf"]) if q[s].get("conf") else np.nan for s in ("home", "away")}; tid = {s: int(q[s]["id"]) if lg == "nba" or c[s] == c[s] else NOND1 for s in c}
            rows[i] = {"gid": i, "season": cur_season(), "stype": q.get("season_type") or 2, "city": "", "state": "", **tid, "hconf": c["home"], "aconf": c["away"]}
        rows[i].update(date=d, neutral=bool(q["neutral"]) or (lg == "nba" and v.get("city") in FORCE_NEUTRAL), hp=np.nan, ap=np.nan, margin=np.nan)
        if v.get("city"): rows[i].update(city=v["city"], state=v.get("state") or "")
    return pd.DataFrame(list(rows.values()))[list(g.columns)]

def facts(k, r, H, A, ft):
    """The label: what is true for this game. r = one table row. None = the condition is not there."""
    x = r["x_" + k]
    if x == 0 or x != x: return None
    up, dn, d = (H, A, "a_") if x > 0 else (A, H, "h_"); off = lambda v: "9 or more" if v >= 9 else str(int(v)); more = "" if r.lg == "nba" else "s"
    return {"rest": lambda: f"Days off: {H} {off(r.h_rest)}, {A} {off(r.a_rest)}", "b2b_away": lambda: f"{A} played last night, {H} did not", "b2b_home": lambda: f"{H} played last night, {A} did not",
        "b2b_both": lambda: "Both teams played last night", "third_in_4": lambda: f"{dn}: third game in four nights", "fourth_in_6": lambda: f"{dn}: fourth game in six nights",
        "travel": lambda: f"Travel to this game: {H} {r.h_miles:,.0f} miles, {A} {r.a_miles:,.0f} miles",
        "tz_east": lambda: f"{dn} crossed {r[d + 'east']:.0f} time zone{'s' if r[d + 'east'] != 1 else ''} going east since the last game", "tz_west": lambda: f"{dn} crossed {r[d + 'west']:.0f} time zone{'s' if r[d + 'west'] != 1 else ''} going west since the last game",
        "altitude": lambda: f"Thin air: about {ft:,} feet above sea level", "long_trip": lambda: f"{A}: road game number {int(r.a_trip)} in a row", "trip_finale": lambda: f"{A}: last stop of a {int(r.a_trip)}-game road trip",
        "first_home": lambda: f"{H}: first home game after {int(r.h_ptrip)} straight away from home", "letdown": lambda: f"{dn}: coming off a win over one of the top teams", "lookahead": lambda: f"{dn}: one of the top teams is next",
        "revenge": lambda: f"{up} lost the last meeting this season", "familiar": lambda: "Division opponents" if r.lg == "nba" else "Conference game: smaller home edge", "fam_gap": lambda: "Conference game: favorites win by a little less",
        "students_away": lambda: "Winter break: home crowds may be smaller.", "neutral_miles": lambda: f"Distance from home: {H} {r.h_from_home:,.0f} miles, {A} {r.a_from_home:,.0f} miles",
        "pace_scale": lambda: "Fast game expected, which stretches the gap" if x * r.strength > 0 else "Slow game expected, which shrinks the gap", "pace_clash": lambda: f"{up} play{more} faster than {dn}",
        "threes": lambda: f"Three-point matchup points to {up}", "pressure": lambda: f"Turnover matchup points to {up}", "boards": lambda: f"Rebounding matchup points to {up}", "split": lambda: f"Home and road habits point to {up}",
        "form": lambda: f"Last five games against expectations point to {up}"}[k]()

WHAT = {"rest": "teams with more days off", "b2b_away": "home teams in this spot", "b2b_home": "road teams in this spot", "third_in_4": "the fresher teams", "fourth_in_6": "the fresher teams", "travel": "teams that travelled less", "revenge": "teams that lost the last meeting"}
def size(x): return "less than 0.1 points" if abs(x) < 0.05 else f"{abs(x):.1f} point{'' if round(abs(x), 1) == 1 else 's'}"
def evidence(r, pts):
    """What it is worth in this game, and how many past games stand behind it."""
    base = r["plain"].split(" The records count")[0]; past = f"{r['n']:,} past games ({r['span']})"
    if r["key"] in RETIRED: return "Teams that lost the last meeting do about as well as their rating says, so this adds no points."
    if r["weight_pts"]: return f"{base} It is worth {size(pts)} in this game, based on {past}."
    return f"{base} In {past} the effect was too small or too shaky to trust, so it adds no points."
ASKED = ["rest", "altitude", "travel", "b2b_both", "long_trip", "tz_east", "tz_west", "third_in_4", "fourth_in_6", "lookahead", "letdown", "trip_finale", "form", "b2b_home", "familiar", "neutral_miles", "pace_scale", "threes", "pressure", "boards", "pace_clash", "split", "first_home", "revenge"]

def project(league, slate, inj=None, ctx=None):
    """Model part of the daily board. slate: game skeletons from slate.load. inj: injuries.load() result, or its league part. ctx is accepted but not used: daily.py adds the event rows.
    Returns the skeletons with model, chain, similar, unknowns and players filled in. College games against teams outside Division I are left out: we cannot rate them."""
    if not slate: return []
    P, y, nba, today = load_params(league), cur_season(), league == "nba", datetime.now(ET).date(); FA = {r["key"]: r for r in core.load_json(f"factors_{league}.json")}; BT = core.load_json(f"backtest_{league}.json", {})
    if P["season"] != y: raise RuntimeError(f"params_{league}.json is for season {P['season']}, run train first")
    I = inj or {}; I = I[league] if league in I else I; g = merge_slate(league, games(league, y, .9), slate); need = sorted(set(zip(g.city, g.state)) - set(P["geo"]) - {("", "")})
    if need: P["geo"].update(places(need))
    t, _ = season_table(league, y, g, style_raw(league, y, .9), P["geo"], P["prior"], P["hp"], upto=g[g.gid.isin([int(q["espn_id"]) for q in slate])].date.max()); t = t.set_index("gid"); out = []; last = g[g.margin.notna()].date.max()
    for q in slate:
        r = t.loc[int(q["espn_id"])].copy(); r["lg"] = league; H, A, geo = q["home"]["short"], q["away"]["short"], P["geo"].get((r.city, r.state)); rows, tiny, idle = [], [], []; few = int(min(r.gph, r.gpa))
        if NOND1 in (r.home, r.away): continue
        def add(key, stage, lab, pts, ev, n=0, span=None, st="none", bs=None, kind="model", src=("espn-box",)): rows.append(dict(key=key, stage=stage, label=lab, points_home=float(pts), evidence=ev, n=int(n), span=span, strength=st, beat_spread=bs, kind=kind, src=list(src)))
        add("strength", "strength", f"Team ratings: {H} {r.rh:+.1f}, {A} {r.ra:+.1f}", r.strength, f"Points better or worse than an average team, adjusted for opponents. Recent games count more. Built from {int(r.gph)} and {int(r.gpa)} games this season, with last season as the starting point.", r.gph + r.gpa, label(y), "strong" if few >= 20 else "medium" if few >= 10 else "weak")
        nh = int((g.margin.notna() & ~g.neutral).sum())
        if r.neutral: add("home", "strength", "Neutral court", 0.0, "Neither team is at home, so there are no home points.", 0, label(y))
        else: add("home", "strength", f"Home court: {H}", r.hfa + P["home_extra"], f"What a normal home game is worth, from {nh:,} home games this season and the last three seasons.", nh, label(y), "strong")
        for k in keys(league):
            lab, f, w, x = facts(k, r, H, A, geo[2] if geo else 0), FA[k], P["weights"].get(k, 0.0), r["x_" + k]
            if lab is None or (not w and F[k][4] and abs(x) < P["clear"][k]) or (k == "travel" and not w and abs(x) < 0.5): continue       # weak and barely there: leave it out
            if w and abs(w * x) < 0.05: tiny.append(w * x); continue
            if not w: idle.append(k)
            add(k, F[k][0], lab, w * x, evidence, f["n"], f["span"], f["strength"], {**f["beat_spread"], "what": WHAT.get(k, "teams this points to")}, "stat")
        ids = []
        order = ["strength", "conditions", "matchup", "player", "spot", "context"]
        drop = set(sorted(idle, key=lambda k: ASKED.index(k) if k in ASKED else 99)[3:]); rows = [c for c in rows if c["key"] not in drop]      # at most three rows without weight
        if not any(c["stage"] == "conditions" for c in rows): add("rest_travel", "conditions", "Rest and travel: nothing big enough to count", 0.0, "Both teams come in on similar terms, or the difference is worth less than 0.1 points in this game.")
        rows.sort(key=lambda c: order.index(c["stage"]))
        if abs(sum(tiny)) >= 0.05: rows.insert(next((i for i, c in enumerate(rows) if order.index(c["stage"]) > 4), len(rows)), dict(key="small", stage="spot", label="Several very small things together", points_home=float(sum(tiny)), evidence=f"{len(tiny)} factors that are each worth less than 0.1 points in this game.", n=0, span=None, strength="weak", beat_spread=None, kind="model", src=["espn-box"]))
        parts, total = core.round_chain([c["points_home"] for c in rows], sum(c["points_home"] for c in rows) + (0 if abs(sum(tiny)) >= 0.05 else sum(tiny)))
        for c, v in zip(rows, parts):
            c["points_home"] = v
            if not v and c["strength"] in ("strong", "medium") and c["key"] != "strength": c["strength"] = "weak"
            if c["evidence"] is evidence: c["evidence"] = evidence(FA[c["key"]], v)         # written last, so the sentence and the shown points agree
        sp = (q.get("market") or {}).get("spread_home"); e, side = core.edge(total, sp); rep = kq = False
        gr, why = core.grade(league, int(r.gph), int(r.gpa), rep, kq, e, P["edge_p90"]); why = ["Enough games played and the injury report is in. There is no line to compare with yet."] if e is None and gr == "A" else why; band = next((b for b in BT.get("by_edge", []) if e is not None and b["lo"] <= e < b["hi"]), None); unk = []
        unk.append("The open files have no NBA injury list. A star who sits out can change this number a lot, so check the injury report." if nba else "There is no reliable open injury list for college basketball, so injuries are not in this number.")
        if geo is None: unk.append("The arena could not be placed on the map, so travel is not counted.")
        if today - last.date() > timedelta(days=3): unk.append(f"The latest results we have are from {last:%B} {last.day}.")
        if (g.margin.isna() & (g.date >= pd.Timestamp(today) - pd.Timedelta(days=3)) & (g.date < r.date) & (g.home.isin([r.home, r.away]) | g.away.isin([r.home, r.away]))).any(): unk.append("One of these teams has an earlier game whose result is not in the file yet.")
        out.append({**q, "neutral": bool(r.neutral), "venue": {**q["venue"], "elev_ft": geo[2] if geo else None}, "model": {"margin_home": total, "sigma": round(P["sigma"], 1), "p_home": round(min(max(core.win_prob(total, P["sigma"]), 0.005), 0.995), 4), "edge_pts": e, "edge_side": side, "grade": gr, "grade_reasons": why},
            "chain": rows, "similar": None if not band else {"what": f"Games where this model differed from the line by {band['lo']} " + (f"to {band['hi']} points" if band["hi"] < 99 else "points or more"), "w": band["w"], "l": band["l"], "p": band["p"]}, "unknowns": unk, "players": list(dict.fromkeys(ids))})
    return out

def show(q):
    m, mk = q["model"], q.get("market") or {}; print(f"\n{q['away']['short']} {'vs' if q['neutral'] else 'at'} {q['home']['short']}  {q['start']}  {q['venue']['city']}  line {mk.get('spread_home')}  | model home {m['margin_home']:+.1f}  p {m['p_home']:.0%}  edge {m['edge_pts']} {m['edge_side']}  grade {m['grade']} {m['grade_reasons']}")
    for c in q["chain"]: print(f"   {c['points_home']:+5.1f}  [{c['stage']}/{c['strength']}] {c['label']}  | {c['evidence']}")
    print("   ", q["similar"], q["unknowns"], q["players"])

def demo(lgs):
    import slate as S, injuries
    for lg in lgs:
        t0 = datetime.now(); s = S.load(lg)
        try: inj = injuries.load(None, s, (lg,))
        except Exception as e: print("injuries failed:", type(e).__name__, e); inj = {}
        out = project(lg, s, inj)
        for q in out: assert round(sum(c["points_home"] for c in q["chain"]), 1) == q["model"]["margin_home"], q["id"]
        for q in out[:15 if lg == "nba" else 8]: show(q)
        d = [(q["model"]["margin_home"], -q["market"]["spread_home"]) for q in out if q.get("market") and q["market"]["spread_home"] is not None]
        print(f"\n{lg}: {len(out)} of {len(s)} games projected in {(datetime.now() - t0).seconds}s. {len(d)} with a line." + (f" Average gap to the line {np.mean([abs(a - b) for a, b in d]):.1f} points." if d else ""))

# ---------- rotations (NBA, this season) ----------
def lineups(p, box):
    """Five-man units from substitutions. p: play-by-play of a season, box: player box scores.
    Returns (stints[gid, team, five, sec, pf, pa], share of team periods with a clean five)."""
    team = {(a, b): c for a, b, c in zip(box.game_id, box.athlete_id, box.team_id)}; out, good, tot = [], 0, 0
    bench_ok = p.type_text.str.contains("Technical|Delay|Ejection|Timeout|Challenge|Review|End ", case=False, na=False); P = p.assign(sec=p.clock_minutes * 60 + p.clock_seconds, skip=bench_ok)
    for gid, g in P.sort_values(["game_id", "order_index"]).groupby("game_id", sort=False):
        h, a = int(g.home_team_id.iloc[0]), int(g.away_team_id.iloc[0]); prev = {h: [], a: []}; s0 = {h: 0, a: 0}
        for per, q in g.groupby("period_number", sort=True):
            on, came = {h: [], a: []}, {h: set(), a: set()}; ev = list(zip(q.is_substitution.fillna(False), q.sub_in_player_id, q.sub_out_player_id, q.athlete_id_1, q.athlete_id_2, q.skip, q.sec, q.home_score, q.away_score))
            for sub, i, o, x, y, skip, *_ in ev:                                       # who was on the floor when the period began
                if sub:
                    t = team.get((gid, o)) or team.get((gid, i))
                    if t and o == o and o not in came[t] and o not in on[t]: on[t].append(o)
                    if t and i == i: came[t].add(i)
                elif not skip:
                    for z in (x, y):
                        t = team.get((gid, z)) if z == z else None
                        if t and z not in came[t] and z not in on[t]: on[t].append(z)
            length = 720 if per <= 4 else 300
            for t in (h, a):
                on[t] += [z for z in prev[t] if z not in on[t] and z not in came[t]][:max(0, 5 - len(on[t]))]; tot += 1
                ok = len(on[t]) == 5; good += ok; cur, last, sc = set(on[t]), length, (s0[h], s0[a]); acc = {}
                for sub, i, o, x, y, skip, sec, hs, as_ in ev:
                    if ok and len(cur) == 5:
                        k = tuple(sorted(cur)); v = acc.setdefault(k, [0, 0, 0]); v[0] += max(0, last - sec); d = (hs - sc[0], as_ - sc[1])
                        v[1] += max(0, d[0] if t == h else d[1]); v[2] += max(0, d[1] if t == h else d[0])
                    last, sc = min(last, sec), (max(sc[0], hs), max(sc[1], as_))
                    if sub and (team.get((gid, o)) == t or team.get((gid, i)) == t): cur.discard(o); cur.add(i)
                out += [(gid, t, k, *v) for k, v in acc.items()]; prev[t] = list(cur) if len(cur) == 5 else on[t][:5]
            s0 = {h: max(s0[h], int(q.home_score.max())), a: max(s0[a], int(q.away_score.max()))}
    return pd.DataFrame(out, columns=["gid", "team", "five", "sec", "pf", "pa"]), good / max(1, tot)

def rotations():
    """Writes rotations_nba.json: this season's units, starters against bench, close games, minutes load."""
    import pyarrow as pa, pyarrow.parquet as pq
    y = cur_season(); box = pd.read_parquet(core.fetch(f"{REL}/espn_nba_player_boxscores/player_box_{y}.parquet", f"nba_pbox_{y}.parquet", 6))
    cols = ["game_id", "type_text", "period_number", "clock_minutes", "clock_seconds", "home_score", "away_score", "athlete_id_1", "athlete_id_2", "sub_in_player_id", "sub_out_player_id", "is_substitution", "home_team_id", "away_team_id", "order_index"]
    plays = collect.table(f"nba_subs_{y}.parquet", 6, lambda: pq.ParquetFile(pa.PythonFile(_Range(f"{REL}/espn_nba_pbp/play_by_play_{y}.parquet"), mode="r")).read(columns=cols, use_threads=False).to_pandas(), REL)
    box = box[box.minutes.notna() & box.team_id.between(1, 30)].copy(); box["pm"] = pd.to_numeric(box.plus_minus, errors="coerce"); st, clean = lineups(plays, box)
    # quality gate: rebuilt minutes and plus-minus must match the box score
    e = st.explode("five"); e["five"] = e.five.astype(float).astype("int64"); e = e.groupby(["gid", "five"])[["sec", "pf", "pa"]].sum().reset_index(); q = box.merge(e, left_on=["game_id", "athlete_id"], right_on=["gid", "five"])
    qc = {"minutes_corr": rnd(q.minutes.corr(q.sec / 60), 3), "plus_minus_corr": rnd(q.pm.corr(q.pf - q.pa), 3), "clean_periods_pct": rnd(100 * clean, 1)}; print("rotation check", qc)
    if qc["minutes_corr"] < 0.97 or qc["plus_minus_corr"] < 0.95: print("rotation quality too poor, file not written"); return None
    name = box.drop_duplicates("athlete_id").set_index("athlete_id").athlete_display_name.to_dict(); fives = {k: set(v.athlete_id) for k, v in box[box.starter.fillna(False).astype(bool)].groupby(["game_id", "team_id"])}
    st["min"] = st.sec / 60; st["net"] = st.pf - st.pa; st["first"] = [len(fives.get((g, t), set()) & {int(z) for z in f}) >= 3 for g, t, f in zip(st.gid, st.team, st.five)]
    pv = float((st.net ** 2).sum() / st["min"].sum())                                    # variance of the margin per minute, measured on all stints
    s = st.groupby(["team", "first"])[["net", "min"]].sum().unstack("first"); a, b = (s["net"][k] / s["min"][k] * 48 for k in (True, False)); diff = a - b; se2 = pv * 48 ** 2 * (1 / s["min"][True] + 1 / s["min"][False])
    mu = float(np.average(diff, weights=1 / se2)); tau2 = max(0.0, float(diff.var() - se2.mean())); keep = tau2 / (tau2 + se2); fair = mu + keep * (diff - mu); u = st.groupby(["team", "five"])[["net", "min"]].sum().reset_index()
    g = games("nba", y, 6); g = g[g.margin.notna()]; out = {}
    for t in sorted(box.team_id.unique()):
        d = box[box.team_id == t]; last = sorted(d.game_id.unique(), key=lambda i: (d[d.game_id == i].game_date.iloc[0], i))[-10:]; r = d[d.game_id.isin(last)]; top = r[r.starter.fillna(False).astype(bool)].athlete_id.value_counts(); best = []
        for x in u[(u.team == t) & (u["min"] >= 40)].sort_values("min", ascending=False).head(6).itertuples():
            n48 = x.net / x.min * 48; z = n48 / (48 * math.sqrt(pv / x.min)); best.append({"players": [name.get(int(i), "?") for i in x.five], "min": int(round(x.min)), "plus_minus": int(x.net), "net48": rnd(n48, 1), "strength": "medium" if abs(z) >= 2 and x.min >= 300 else "weak"})
        m = np.concatenate([g[g.home == t].margin, -g[g.away == t].margin]); c = m[np.abs(m) <= 5]; yv = rnd(5 / 48 * fair[t], 1); load = r.groupby("athlete_id").minutes.agg(["mean", "size"]); load = load[load["size"] >= 3].sort_values("mean", ascending=False).head(3)
        out[str(t)] = {"starters": [name[i] for i in top.index[:5]], "top_units": best, "starters_net48": rnd(a[t], 1), "bench_net48": rnd(b[t], 1), "starters_min": rnd(s["min"][True][t] / d.game_id.nunique(), 1), "games": int(d.game_id.nunique()),
            "close_games": {"w": int((c > 0).sum()), "l": int((c < 0).sum()), "what": "games decided by 5 points or fewer"}, "minutes_load": [{"name": name[i], "min_last10": rnd(v["mean"], 1), "min_season": rnd(d[d.athlete_id == i].minutes.mean(), 1)} for i, v in load.iterrows()],
            "what_if_pts": yv, "what_if": "If the starters play 5 more minutes, the expected scoring margin " + ("does not change." if not yv else f"goes {'up' if yv > 0 else 'down'} by {abs(yv):.1f} points.")}
    core.save_json("rotations_nba.json", {"asof": core.now_iso(), "season": label(y), "check": qc, "note": "Starters means at least three of that night's five starters are on the floor. Bench means two or fewer. Unit numbers come from few minutes and swing a lot, so treat them as background. Starters usually face other starters.",
        "what_if_note": f"The gap between starters and bench is pulled toward the league average of {mu:.1f} points per 48 minutes, because {100 * (1 - float(keep.mean())):.0f}% of what we see is likely luck.", "teams": out})
    print("teams", len(out), "average gap", round(mu, 2), "kept", round(float(keep.mean()), 2)); return out

# ---------- leakage test ----------
def check(lg, tries=12, seed=7):
    """Delete every result on or after a date, rebuild that date from what is left, and compare with the training table."""
    now = cur_season(); rng = np.random.default_rng(seed); worst = 0.0; full, pr = {}, {FIRST[lg]: blank_prior()}; G, S = {}, {}; ys = range(FIRST[lg], now + 1); geo = load_params(lg)["geo"]
    for y in ys: G[y], S[y] = games(lg, y), style_raw(lg, y); full[y], pr[y + 1] = season_table(lg, y, G[y], S[y], geo, pr[y], HP[lg])
    for _ in range(tries):
        y = int(rng.choice(list(ys)[1:])); g = G[y].copy(); done = sorted(g[g.margin.notna()].date.unique()); d = done[int(rng.integers(5, len(done)))]
        g.loc[g.date >= d, ["hp", "ap", "margin"]] = np.nan; s = S[y][S[y].gid.isin(g[g.date < d].gid)]; a, _ = season_table(lg, y, g, s, geo, pr[y], HP[lg]); cs = ["base", "strength", "hfa"] + ["x_" + k for k in keys(lg)]
        in_use = lambda q: q[(q.date == d) & (q.home != NOND1) & (q.away != NOND1) & ~q.twice].set_index("gid")[cs]      # games against outsiders are never fitted, scored or shown
        A, B = in_use(a), in_use(full[y]); diff = (A - B).abs().max(); worst = max(worst, float(diff.max())); print(label(y), pd.Timestamp(d).date(), len(A), "games, largest difference", f"{diff.max():.2e}", diff.idxmax())
    print("OK: nothing on or after the date changes the inputs" if worst < 1e-8 else "PROBLEM: inputs change when the future is removed"); return worst

if __name__ == "__main__":
    cmd, arg = (sys.argv + ["", ""])[1:3]
    if cmd == "train":
        train(arg)
        if arg == "nba": rotations()
    elif cmd == "rotations": rotations()
    elif cmd == "check": check(arg)
    elif cmd == "demo": demo([arg] if arg else ["nba", "cbb"])
    else: print(__doc__)
