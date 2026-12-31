"""Football (nfl, cfb): walk-forward ratings, factor tests and daily projections. See docs/NOTES-football.md.
  python3 pipeline/football.py train nfl|cfb      heavy, writes params_/factors_/backtest_ JSON
  python3 pipeline/football.py demo [nfl|cfb]     next 7 days, full chains
  project(league, slate, inj, ctx) -> list[game]  used by daily.py"""
import sys, os, io, re, math, json, time
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(_v, "1")      # small solves run faster on one thread
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, requests
import core, collect, guard
from core import WORK
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
def season_now(): d = datetime.now(ET); return d.year if d.month >= 7 else d.year - 1

# ============================ downloads (columns only, by HTTP range) ============================
class RangeFile(io.RawIOBase):
    """Lets pyarrow read a few columns of a big parquet on GitHub without downloading all of it."""
    def __init__(s, url):
        s.s = requests.Session(); r = s.get(url, "bytes=0-0"); s.url, s.n, s.p = r.url, int(r.headers["Content-Range"].split("/")[1]), 0
    def get(s, url, rng):
        for i in range(4):
            try:
                r = s.s.get(url, headers={"Range": rng, "User-Agent": "Mozilla/5.0"}, timeout=60); r.raise_for_status()
                if r.status_code != 206: raise RuntimeError("no range support")
                return r
            except requests.RequestException as e: err = e; time.sleep(2 ** i)
        raise RuntimeError(f"range read failed {url}: {err}")
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = {0: o, 1: s.p + o, 2: s.n + o}[w]; return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else min(k, s.n - s.p)
        if k <= 0: return b""
        c = s.get(s.url, f"bytes={s.p}-{s.p + k - 1}").content; s.p += len(c); return c

def columns(url, cols):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(RangeFile(url), pre_buffer=True); have = set(f.schema.names)
    d = f.read(columns=[c for c in cols if c in have]).to_pandas()
    for c in cols:
        if c not in have: d[c] = np.nan
    return d

def cached(name, max_age_h, make): return collect.table(name, max_age_h, make, SDV if "cfb" in name else NFLV)
def age(season): return 6 if season >= season_now() else 24 * 365

SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
MOVED = {401237105: "LSU v Missouri 2020, played at Missouri", 401249003: "New Mexico v San Jose State 2020, played at San Jose State"}      # the schedule file names the wrong home team
BAD_LINE = {"400933837", "400953409", "401012680"}      # stored line has the wrong favorite (two other ESPN sources disagree with it), so these lines are dropped
CFBD = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main"
NFLV = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES = NFLV + "/schedules/games.csv"
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# ============================ play by play -> small per-game tables ============================
def summarise(d):
    """d: one row per scrimmage play [game_id, off, dfn, kind('p'|'r'), epa, wp, qb, qbname, order]. EPA capped at +-4 per play."""
    d = d[d.epa.notna() & d.off.notna()].copy(); d["epa"] = d.epa.clip(-4, 4)
    t = d.groupby(["game_id", "off", "dfn", "kind"]).epa.agg(["size", "sum"]).unstack("kind", fill_value=0)
    t.columns = [f"{'n' if a == 'size' else 'e'}_{b}" for a, b in t.columns]
    return t.reset_index()

def qb_table(d):
    q = d[d.qb.notna() & d.epa.notna()].copy(); q["epa"] = q.epa.clip(-4, 4)
    q = q.groupby(["game_id", "off", "qb"]).agg(name=("qbname", "last"), db=("epa", "size"), epa=("epa", "sum"), first=("order", "min")).reset_index()
    return q

def nfl_plays(season):
    def make():
        c = ["game_id", "posteam", "defteam", "qb_dropback", "pass", "rush", "epa", "qb_epa", "id", "name", "wp", "down", "ydstogo", "yardline_100", "qtr", "play_type", "qb_kneel", "qb_spike", "two_point_attempt", "weather"]
        d = columns(f"{NFLV}/pbp/play_by_play_{season}.parquet", c)
        for k in ("posteam", "defteam"): d[k] = d[k].replace(FIX)
        d["order"] = np.arange(len(d)); s = d[((d["pass"] == 1) | (d["rush"] == 1)) & (d.qb_kneel != 1) & (d.qb_spike != 1) & (d.two_point_attempt != 1)].copy()
        s["kind"] = np.where(s["pass"] == 1, "p", "r"); s = s.rename(columns={"posteam": "off", "defteam": "dfn"})
        t = summarise(s); q = s[s["pass"] == 1].copy(); q["epa"] = q.qb_epa; q["qb"], q["qbname"] = q.id, q.name
        q = qb_table(q)
        f = d[(d.down == 4) & d.wp.between(.2, .8) & (d.qtr <= 3) & (d.ydstogo <= 5) & d.play_type.isin(["run", "pass", "punt", "field_goal"])].copy()
        f["go"] = f.play_type.isin(["run", "pass"]).astype(int); f["yl"] = pd.cut(f.yardline_100, [0, 5, 20, 40, 60, 100], labels=False)
        f = f.rename(columns={"posteam": "off"})[["game_id", "off", "go", "ydstogo", "yl"]]
        w = d.drop_duplicates("game_id")[["game_id", "weather"]]
        out = pd.concat([t.assign(tab="team"), q.assign(tab="qb"), f.assign(tab="fourth"), w.assign(tab="wx")], ignore_index=True)
        for c in ("ydstogo", "yl", "go"): out[c] = out[c].astype(float)
        return out
    return cached(f"fb_nfl_{season}.parquet", age(season), make)

def name_key(v):
    if not isinstance(v, str): return None
    k = re.sub(r"[^a-z ]", "", v.lower().replace("-", " ")); k = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", k); k = " ".join(k.split())
    return None if k in ("", "team", "tm") else k

def cfb_plays(season):
    def make():
        c = ["game_id", "pos_team", "def_pos_team", "home", "away", "home_team_id", "away_team_id", "pass", "rush", "EPA", "wp_before", "spread", "over_under", "provider", "formatted_spread",
             "passer_player_name", "completion_player", "incompletion_player", "sack_taken_player", "interception_thrown_player"]
        d = columns(f"{SDV}/cfbfastR_cfb_pbp/play_by_play_{season}.parquet", c); d["order"] = np.arange(len(d))
        for k, n in (("pos_team", "off"), ("def_pos_team", "dfn")): d[n] = np.where(d[k] == d.home, d.home_team_id, np.where(d[k] == d.away, d.away_team_id, np.nan))
        s = d[((d["pass"] == 1) | (d["rush"] == 1)) & d.dfn.notna()].rename(columns={"EPA": "epa"}); s["kind"] = np.where(s["pass"] == 1, "p", "r")
        t = summarise(s); q = s[s["pass"] == 1].copy()
        # ids are sometimes the receiver's, so the key is the passer's name. 2025 on lacks passer_player_name: use the completion/incompletion name there.
        nm = q.passer_player_name if q.passer_player_name.notna().mean() > .9 else q.completion_player.fillna(q.incompletion_player).fillna(q.sack_taken_player).fillna(q.interception_thrown_player).fillna(q.passer_player_name)
        q["qbname"] = nm; q["qb"] = nm.map(name_key); q = qb_table(q)
        l = d.dropna(subset=["spread"]).drop_duplicates("game_id", keep="last")[["game_id", "spread", "over_under", "provider", "formatted_spread", "home", "away", "home_team_id", "away_team_id"]]
        return pd.concat([t.assign(tab="team"), q.assign(tab="qb"), l.assign(tab="line")], ignore_index=True)
    return cached(f"fb_cfb_{season}.parquet", age(season), make)


# ============================ places ============================
Z = {"ET": "America/New_York", "CT": "America/Chicago", "MT": "America/Denver", "AZ": "America/Phoenix", "PT": "America/Los_Angeles", "HI": "Pacific/Honolulu"}
# nfl team -> (last season there, city, state, zone); the city coordinates come from work/us_cities.csv
NFL_HOME = {"ARI": [(9999, "Glendale", "AZ", "AZ")], "ATL": [(9999, "Atlanta", "GA", "ET")], "BAL": [(9999, "Baltimore", "MD", "ET")], "BUF": [(9999, "Orchard Park", "NY", "ET")],
  "CAR": [(9999, "Charlotte", "NC", "ET")], "CHI": [(9999, "Chicago", "IL", "CT")], "CIN": [(9999, "Cincinnati", "OH", "ET")], "CLE": [(9999, "Cleveland", "OH", "ET")],
  "DAL": [(9999, "Arlington", "TX", "CT")], "DEN": [(9999, "Denver", "CO", "MT")], "DET": [(9999, "Detroit", "MI", "ET")], "GB": [(9999, "Green Bay", "WI", "CT")],
  "HOU": [(9999, "Houston", "TX", "CT")], "IND": [(9999, "Indianapolis", "IN", "ET")], "JAX": [(9999, "Jacksonville", "FL", "ET")], "KC": [(9999, "Kansas City", "MO", "CT")],
  "LA": [(2015, "Saint Louis", "MO", "CT"), (9999, "Inglewood", "CA", "PT")], "LAC": [(2016, "San Diego", "CA", "PT"), (9999, "Inglewood", "CA", "PT")],
  "LV": [(2019, "Oakland", "CA", "PT"), (9999, "Las Vegas", "NV", "PT")], "MIA": [(9999, "Miami", "FL", "ET")], "MIN": [(9999, "Minneapolis", "MN", "CT")],
  "NE": [(9999, "Foxboro", "MA", "ET")], "NO": [(9999, "New Orleans", "LA", "CT")], "NYG": [(9999, "East Rutherford", "NJ", "ET")], "NYJ": [(9999, "East Rutherford", "NJ", "ET")],
  "PHI": [(9999, "Philadelphia", "PA", "ET")], "PIT": [(9999, "Pittsburgh", "PA", "ET")], "SEA": [(9999, "Seattle", "WA", "PT")],
  "SF": [(2013, "San Francisco", "CA", "PT"), (9999, "Santa Clara", "CA", "PT")], "TB": [(9999, "Tampa", "FL", "ET")], "TEN": [(9999, "Nashville", "TN", "CT")], "WAS": [(9999, "Hyattsville", "MD", "ET")]}
# cities outside the US file: public map coordinates, typed by hand to one or two decimals
ABROAD = {"London": (51.51, -.13, "Europe/London"), "Frankfurt": (50.11, 8.68, "Europe/Berlin"), "Munich": (48.14, 11.58, "Europe/Berlin"), "Berlin": (52.52, 13.40, "Europe/Berlin"), "Madrid": (40.42, -3.70, "Europe/Madrid"),
  "Dublin": (53.35, -6.26, "Europe/Dublin"), "Paris": (48.86, 2.35, "Europe/Paris"), "Saint-Denis": (48.86, 2.35, "Europe/Paris"), "Melbourne": (-37.81, 144.96, "Australia/Melbourne"), "Sydney": (-33.87, 151.21, "Australia/Sydney"),
  "Sao Paulo": (-23.55, -46.63, "America/Sao_Paulo"), "Rio de Janeiro": (-22.91, -43.17, "America/Sao_Paulo"), "Mexico City": (19.43, -99.13, "America/Mexico_City"), "Toronto": (43.65, -79.38, "America/Toronto"), "Nassau": (25.05, -77.36, "America/Nassau")}
NFL_VENUE = {"BUF01": "Toronto", "FRA00": "Frankfurt", "GER00": "Munich", "MUN01": "Munich", "LON00": "London", "LON01": "London", "LON02": "London", "MAD01": "Madrid", "MEL00": "Melbourne", "MEX00": "Mexico City",
  "PAR00": "Paris", "RIO00": "Rio de Janeiro", "SAO00": "Sao Paulo", "ATL97": "Atlanta, GA, ET", "CLE00": "Cleveland, OH, ET", "DAL00": "Arlington, TX, CT", "DET00": "Detroit, MI, ET", "HOU00": "Houston, TX, CT",
  "IND00": "Indianapolis, IN, ET", "JAX00": "Jacksonville, FL, ET", "LAX01": "Inglewood, CA, PT", "MIA00": "Miami, FL, ET", "MIN01": "Minneapolis, MN, CT", "NOR00": "New Orleans, LA, CT", "NYC01": "East Rutherford, NJ, ET",
  "PHO00": "Glendale, AZ, AZ", "PIT00": "Pittsburgh, PA, ET", "SFO01": "Santa Clara, CA, PT", "TAM00": "Tampa, FL, ET", "VEG00": "Las Vegas, NV, PT"}
CFB_VENUE = {"Qualcomm Stadium": "San Diego, CA, PT", "Legion Field": "Birmingham, AL, CT", "Ladd Peebles Stadium": "Mobile, AL, CT", "AT&T Stadium": "Arlington, TX, CT", "Georgia Dome": "Atlanta, GA, ET", "Camping World Stadium": "Orlando, FL, ET",
  "Mercedes-Benz Stadium": "Atlanta, GA, ET", "Bank of America Stadium": "Charlotte, NC, ET", "Caesars Superdome": "New Orleans, LA, CT", "Mercedes-Benz Superdome": "New Orleans, LA, CT", "Ford Field": "Detroit, MI, ET", "EverBank Stadium": "Jacksonville, FL, ET",
  "Gillette Stadium": "Foxboro, MA, ET", "NRG Stadium": "Houston, TX, CT", "Cotton Bowl": "Dallas, TX, CT", "Lucas Oil Stadium": "Indianapolis, IN, ET", "Yankee Stadium": "Bronx, NY, ET", "Cramton Bowl": "Montgomery, AL, CT", "State Farm Stadium": "Glendale, AZ, AZ",
  "Levi's Stadium": "Santa Clara, CA, PT", "Independence Stadium": "Shreveport, LA, CT", "War Memorial Stadium (AR)": "Little Rock, AR, CT", "Chase Field": "Phoenix, AZ, AZ", "Thomas A. Robinson National Stadium": "Nassau", "Toyota Stadium": "Frisco, TX, CT",
  "Paul Brown Stadium": "Cincinnati, OH, ET", "Fenway Park": "Boston, MA, ET", "Sports Authority Field at Mile High": "Denver, CO, MT", "GEHA Field at Arrowhead Stadium": "Kansas City, MO, CT", "M&T Bank Stadium": "Baltimore, MD, ET", "SoFi Stadium": "Inglewood, CA, PT",
  "Aviva Stadium": "Dublin", "Wrigley Field": "Chicago, IL, CT", "Northwest Stadium": "Hyattsville, MD, ET", "MetLife Stadium": "East Rutherford, NJ, ET", "Tropicana Field": "Saint Petersburg, FL, ET", "Marlins Park": "Miami, FL, ET", "Soldier Field": "Chicago, IL, CT",
  "Lumen Field": "Seattle, WA, PT", "Petco Park": "San Diego, CA, PT", "Lambeau Field": "Green Bay, WI, CT", "The Dome at America's Center": "Saint Louis, MO, CT", "Wembley Stadium": "London", "ANZ Stadium": "Sydney", "Ford Center At The Star": "Frisco, TX, CT",
  "Aloha Stadium": "Honolulu, HI, HI", "Rose Bowl": "Pasadena, CA, PT", "Allegiant Stadium": "Las Vegas, NV, PT", "Sam Boyd Stadium": "Las Vegas, NV, PT", "Lincoln Financial Field": "Philadelphia, PA, ET"}
_city = {}
def city(name, state=None, zone=None):
    """-> (lat, lon, tz name) or None"""
    if name in ABROAD: return ABROAD[name]
    if not _city:
        c = pd.read_csv(core.fetch("https://raw.githubusercontent.com/kelvins/US-Cities-Database/main/csv/us_cities.csv", "us_cities.csv", 24 * 365)).drop_duplicates(["CITY", "STATE_CODE"])
        _city.update({(a.lower(), b): (x, y) for a, b, x, y in zip(c.CITY, c.STATE_CODE, c.LATITUDE, c.LONGITUDE)})
    n = (name or "").lower().replace("st. ", "saint "); n = {"miami gardens": "miami", "foxborough": "foxboro", "landover": "hyattsville", "paradise": "las vegas"}.get(n, n)
    p = _city.get((n, state))
    if not p: return None
    return (*p, Z.get(zone) or state_zone(state, p[1]))
def state_zone(st, lon):
    if st == "AZ": return Z["AZ"]
    if st == "HI": return Z["HI"]
    if st in ("WA", "OR", "CA", "NV"): return Z["PT"]
    if st in ("MT", "WY", "UT", "CO", "NM", "ID") or (st == "TX" and lon < -105): return Z["MT"]
    if st in ("ND", "SD", "NE", "KS", "OK", "TX", "MN", "IA", "MO", "AR", "LA", "WI", "IL", "MS", "AL") or (st == "TN" and lon < -85.5) or (st == "FL" and lon < -85.2): return Z["CT"]
    return Z["ET"]
def place(txt):
    b = [x.strip() for x in txt.split(",")]; return city(*b)
def offset(tz, ts):
    """Hours from UTC in zone tz at UTC timestamp ts."""
    return ts.tz_localize("UTC").tz_convert(tz).utcoffset().total_seconds() / 3600

# ============================ schedules: one row per game, home view ============================
def nfl_games(max_age_h=6):
    g = pd.read_csv(core.fetch(GAMES, "games.csv", max_age_h), low_memory=False)
    g = g[g.season >= 2006].copy(); o = pd.DataFrame({"gid": g.game_id, "season": g.season, "week": g.week, "date": pd.to_datetime(g.gameday)})
    et = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")); o["ts"] = et.dt.tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC").dt.tz_localize(None)
    o["home"], o["away"] = g.home_team.replace(FIX), g.away_team.replace(FIX); o["home_name"], o["away_name"] = o.home, o.away
    o["margin"], o["neutral"], o["post"], o["bowl"] = g.result, g.location.eq("Neutral"), g.game_type.ne("REG"), False
    last = g[g.game_type == "REG"].groupby("season").week.max(); o["final_week"] = g.game_type.eq("REG") & (g.week == g.season.map(last)); o["known_next"] = g.game_type.eq("REG")
    o["familiar"], o["line"], o["total"], o["ml_home"], o["ml_away"] = g.div_game.eq(1), g.spread_line, g.total_line, g.home_moneyline, g.away_moneyline
    o["outdoor"] = g.roof.map({"outdoors": 1.0, "open": 1.0, "dome": 0.0, "closed": 0.0}); o["temp"], o["wind"] = g.temp, g.wind
    o["qb_home"], o["qb_away"], o["coach_home"], o["coach_away"], o["rest_home"], o["rest_away"] = g.home_qb_id, g.away_qb_id, g.home_coach, g.away_coach, g.home_rest, g.away_rest
    o["espn"], o["stadium_id"], o["qbn_home"], o["qbn_away"], o["scored"] = g.espn, g.stadium_id, g.home_qb_name, g.away_qb_name, g.home_score + g.away_score
    loc = lambda t, y: next(city(*r[1:]) for r in NFL_HOME[t] if y <= r[0])
    for s, k in (("h", "home"), ("a", "away")): o[[f"{s}_lat", f"{s}_lon", f"{s}_tz"]] = [loc(t, y) for t, y in zip(o[k], o.season)]
    v = [place(NFL_VENUE[i]) if n and i in NFL_VENUE else (a, b, c) if not n else (np.nan, np.nan, None) for i, n, a, b, c in zip(g.stadium_id, o.neutral, o.h_lat, o.h_lon, o.h_tz)]
    o[["v_lat", "v_lon", "v_tz"]] = v; o["v_elev"] = o["h_elev"] = o["a_elev"] = np.nan
    return o.sort_values(["ts", "gid"]).reset_index(drop=True)

def cfb_info(season):
    y = min(season, season_now()); p = core.fetch(f"{CFBD}/team_info/parquet/cfb_team_info_{y}.parquet", f"cfb_ti_{y}.parquet", 24 * 30 if y == season_now() else 24 * 365)
    t = pd.read_parquet(p); t["key"] = t.team_id.astype(int).astype(str)
    for c in ("latitude", "longitude", "elevation"): t[c] = pd.to_numeric(t[c], errors="coerce")
    return t.drop_duplicates("key").set_index("key")

def cfb_games(seasons, max_age_h=6):
    """FBS games. Teams outside FBS are pooled as one team called FCS."""
    S = []
    for y in seasons:
        s = pd.read_csv(core.fetch(f"{CFBD}/schedules/csv/cfb_schedules_{y}.csv", f"cfb_sched_{y}.csv", max_age_h if y >= season_now() else 24 * 365), low_memory=False)
        s = s[s.home_division.eq("fbs") | s.away_division.eq("fbs")].copy(); i = s.game_id.isin(MOVED)
        if i.any(): h = [c for c in s if c.startswith("home_")]; a = ["away_" + c[5:] for c in h]; s.loc[i, h + a] = s.loc[i, a + h].to_numpy(); s.loc[i, "venue_id"] = np.nan
        t = cfb_info(y); o = pd.DataFrame({"gid": s.game_id.astype(int).astype(str), "season": y, "week": s.week})
        ts = pd.to_datetime(s.start_date, utc=True); o["ts"] = ts.dt.tz_localize(None); o["date"] = ts.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        hid, aid = s.home_id.astype(int).astype(str), s.away_id.astype(int).astype(str)
        o["home"] = np.where(s.home_division.eq("fbs"), hid, "FCS"); o["away"] = np.where(s.away_division.eq("fbs"), aid, "FCS"); o["home_name"], o["away_name"] = s.home_team, s.away_team
        o["margin"], o["neutral"], o["scored"] = s.home_points - s.away_points, s.neutral_site.astype(bool), s.home_points + s.away_points
        post = s.season_type.ne("regular"); champ = s.conference_game.astype(bool) & s.neutral_site.astype(bool) & (s.week >= 13) | s.notes.fillna("").str.contains("Championship", case=False) & ~post
        o["post"], o["bowl"], o["final_week"], o["familiar"], o["known_next"] = post, post, False, s.conference_game.astype(bool), ~post & ~champ
        o["conf_home"], o["conf_away"] = s.home_conference, s.away_conference
        for sd, k in (("h", hid), ("a", aid)):
            for c, d in (("lat", "latitude"), ("lon", "longitude"), ("tz", "timezone"), ("elev", "elevation")): o[f"{sd}_{c}"] = k.map(t[d])
        o["h_dome"], o["a_dome"] = hid.map(t.dome.astype(str).eq("True")).fillna(False).astype(bool), aid.map(t.dome.astype(str).eq("True")).fillna(False).astype(bool)
        vt = t.dropna(subset=["venue_id", "latitude"]).drop_duplicates("venue_id").set_index("venue_id"); rows = []
        for vid, vn, neu, a, b, c, e, dm in zip(s.venue_id, s.venue, o.neutral, o.h_lat, o.h_lon, o.h_tz, o.h_elev, o.h_dome):
            if vid in vt.index: r = vt.loc[vid]; rows.append((r.latitude, r.longitude, r.timezone, r.elevation, 0.0 if str(r.dome) == "True" else 1.0))
            elif not neu: rows.append((a, b, c, e, 0.0 if dm else 1.0))
            elif isinstance(vn, str) and vn in CFB_VENUE and (p := place(CFB_VENUE[vn])): rows.append((*p, np.nan, np.nan))
            else: rows.append((np.nan, np.nan, None, np.nan, np.nan))
        o[["v_lat", "v_lon", "v_tz", "v_elev", "outdoor"]] = rows; S.append(o)
    o = pd.concat(S, ignore_index=True)
    for c in ("line", "total", "ml_home", "ml_away", "temp", "wind", "rest_home", "rest_away"): o[c] = np.nan
    for c in ("qb_home", "qb_away", "coach_home", "coach_away"): o[c] = None
    for tz in ("h_tz", "a_tz", "v_tz"): o[tz] = [x if isinstance(x, str) and "/" in x else None for x in o[tz]]
    return o.sort_values(["ts", "gid"]).reset_index(drop=True)

# ============================ walk-forward engine (same code for history and for tonight) ============================
# Rating settings: see docs/NOTES-football.md for the seasons they were chosen on (never test seasons).
HYP = {"nfl": dict(hl=120, k=4.0, cap=28, carry=0.6, od_hl=120, od_kp=12.0, od_kr=6.0, od_carry=0.5, qb_hl=700, qb_k=250, qb_prior=-0.11),
       "cfb": dict(hl=300, k=2.5, cap=60, carry=0.75, od_hl=120, od_kp=12.0, od_kr=8.0, od_carry=0.5, qb_hl=500, qb_k=150, qb_prior=-0.08)}
SPOT = {"nfl": dict(fav=3, gap=6, good=3, dog=3), "cfb": dict(fav=7, gap=14, good=10, dog=7)}      # lookahead / letdown cut-offs, fixed before testing
POOL = "FCS"

def new_state():
    return {"rating": {}, "hfas": [], "od": {}, "lg": {"p": 0.0, "r": 0.0, "np": 37.0, "nr": 27.0}, "qb": {}, "team_qb": {}, "split": {}, "met": {}, "coach": {}, "go": {}, "dome": {}}

def od_fit(ix_o, ix_d, y, w, home, n, po, pd_, k, mu0):
    """Ridge for y = mu + h*home + off[o] - def[d]. Prior means po, pd_."""
    m = 2 * n + 2; A = np.zeros((m, m)); b = np.zeros(m); d = ix_d + n; M, H = 2 * n, 2 * n + 1; yy = y - mu0
    for i, j, s in ((ix_o, ix_o, 1), (d, d, 1), (ix_o, d, -1), (d, ix_o, -1)): np.add.at(A, (i, j), s * w)
    for i, s in ((ix_o, 1), (d, -1)):
        np.add.at(A, (i, M), s * w); np.add.at(A, (M, i), s * w); np.add.at(A, (i, H), s * w * home); np.add.at(A, (H, i), s * w * home); np.add.at(b, i, s * w * yy)
    A[M, M] = w.sum() + 5; A[H, H] = (w * home * home).sum() + 20; A[M, H] = A[H, M] = (w * home).sum(); b[M] = (w * yy).sum(); b[H] = (w * home * yy).sum()
    r = np.arange(2 * n); A[r, r] += k; b[:n] += k * po; b[n:2 * n] += k * pd_
    s = np.linalg.solve(A, b); return s[:n], s[n:2 * n], mu0 + s[M]

def hfa_prior(state): h = state["hfas"][-5:]; return float(np.mean(h)) if h else 2.5

class Season:
    """One season. prepare(date) uses only games dated before `date`; features(row) then describes one game."""
    def __init__(s, league, season, games, plays, state, hyp=None):
        s.lg, s.season, s.st, s.h = league, season, state, hyp or HYP[league]; s.g = games.reset_index(drop=True); s.hist = {}
        done = s.g[s.g.margin.notna()]
        s.R = core.Ratings(done[["date", "season", "home", "away", "margin", "neutral"]], s.h["hl"], s.h["k"], s.h["cap"], s.h["carry"])
        prior = dict(state["rating"])
        if league == "cfb" and prior:                          # leagues of teams meet rarely, so the part that is not carried over goes to the average of the team's conference, not to zero
            c = dict(zip(s.g.home, s.g.conf_home)); c.update(zip(s.g.away, s.g.conf_away)); c = {t: v for t, v in c.items() if t != POOL and isinstance(v, str)}
            m = pd.Series({t: prior[t] for t in c if t in prior}); m = m.groupby(pd.Series(c)).mean(); k_ = s.h["carry"]
            for t, v in c.items(): prior[t] = (k_ * prior.get(t, m.get(v, 0.0)) + (1 - k_) * float(m.get(v, 0.0))) / k_
        s.R.final[season - 1] = (prior, 0)
        s.order = done.sort_values(["ts", "gid"]); s.fbs = set(s.g.home) | set(s.g.away); s.ptr = 0; gi = s.g.set_index("gid")
        t = plays[plays.tab.eq("team") & plays.game_id.isin(gi.index)].copy() if len(plays) else pd.DataFrame(columns=["game_id", "off", "dfn", "n_p", "n_r", "e_p", "e_r"])
        nm = (lambda v: v) if league == "nfl" else (lambda v: (str(int(float(v))) if str(int(float(v))) in s.fbs else POOL))
        for c in ("off", "dfn"): t[c] = [nm(v) for v in t[c]]
        if len(t): t["date"] = t.game_id.map(gi.date); t["home"] = np.where(t.game_id.map(gi.neutral).astype(bool), 0.0, np.where(t.off == t.game_id.map(gi.home), 1.0, -1.0))
        s.t = t; q = plays[plays.tab.eq("qb") & plays.game_id.isin(gi.index)].copy() if len(plays) else pd.DataFrame(columns=["game_id", "off", "qb", "db", "epa", "first", "name"])
        q["off"] = [nm(v) for v in q.off]; s.qb_by_game = {k: v for k, v in q[q.off != POOL].groupby("game_id")}
        f = plays[plays.tab.eq("fourth")] if len(plays) and league == "nfl" else pd.DataFrame(); s.fourth = {k: v for k, v in f.groupby("game_id")} if len(f) else {}; s.f_all = f
        s.qb = {k: list(v) for k, v in state["qb"].items()}; s.split = {k: [x * .7 for x in v] for k, v in state["split"].items()}; s.met = dict(state["met"])
        s.coach = {k: [x * .6 for x in v] for k, v in state["coach"].items()}; s.dome = {k: [x * .5 for x in v] for k, v in state["dome"].items()}; s.past = {}; s.last_qb = {}; s.start = {}; s.base = {}; s.od = None
        a = pd.concat([s.g[["gid", "ts", "date", "home", "known_next"]].rename(columns={"home": "t"}).assign(o=s.g.away), s.g[["gid", "ts", "date", "away", "known_next"]].rename(columns={"away": "t"}).assign(o=s.g.home)])
        s.sched = {k: list(zip(v.gid, v.date, v.o, v.known_next)) for k, v in a[a.t != POOL].sort_values("ts").groupby("t")}
    def absorb(s, D):
        """Take in finished games one by one, only those dated before D."""
        rows = s.order; st = s.st
        while s.ptr < len(rows) and rows.date.iloc[s.ptr] < D:
            r = rows.iloc[s.ptr]; s.ptr += 1; b = s.base.get(r.gid)
            for t, o, sg in ((r.home, r.away, 1), (r.away, r.home, -1)):
                if t == POOL: continue
                s.met[f"{t}|{o}"] = [str(r.date.date()), float(sg * r.margin)]; s.past.setdefault(t, []).append((r.date, o, float(sg * r.margin), None if b is None else sg * b, r.gid))
                if b is not None and not r.neutral and POOL not in (r.home, r.away):
                    e = float(np.clip(sg * (r.margin - b), -28, 28)); v = s.split.setdefault(t, [0.0, 0.0, 0.0, 0.0]); i = 0 if sg == 1 else 2; v[i] += e; v[i + 1] += 1
            if s.lg == "nfl" and not r.neutral and r.outdoor == r.outdoor: v = s.dome.setdefault(r.home, [0.0, 0.0]); v[0] += 1 - r.outdoor; v[1] += 1
            if s.lg == "nfl": s.start[r.home], s.start[r.away] = r.qb_home, r.qb_away
            q = s.qb_by_game.get(r.gid)
            if q is not None:
                for t, x in q.groupby("off"):
                    opp = r.away if t == r.home else r.home; dp = s.od["p"][1].get(opp, 0.0)
                    for k, db, epa in zip(x.qb, x.db, x.epa):
                        v = s.qb.get(k) or [0.0, 0.0, str(r.date.date())]; f = 0.5 ** ((r.date - pd.Timestamp(v[2])).days / s.h["qb_hl"])
                        s.qb[k] = [v[0] * f + db, v[1] * f + epa - (st["lg"]["p"] - dp) * db, str(r.date.date())]
                    s.hist.setdefault(t, []).append((r.date, list(zip(x.qb, x.db)))); m = x.sort_values("db").iloc[-1]; s.last_qb[t] = (m.qb, m["name"])
            f4 = s.fourth.get(r.gid)
            if f4 is not None and st["go"]:
                for t, x in f4.groupby("off"):
                    c = r.coach_home if t == r.home else r.coach_away; e = [st["go"].get(f"{int(a)}|{int(b)}") if b == b else None for a, b in zip(x.ydstogo, x.yl)]; ok = [(g - p) for g, p in zip(x.go, e) if p is not None]
                    if ok and isinstance(c, str): v = s.coach.setdefault(c, [0.0, 0.0]); v[0] += float(sum(ok)); v[1] += len(ok)
    def prepare(s, D):
        D = pd.Timestamp(D); s.D = D; st, h = s.st, s.h
        s.r, s.hfa, s.cnt = s.R.fit(s.season, D, hfa_prior(st)); s.r = {k: float(v) for k, v in s.r.items()}
        t = s.t[s.t.date < D] if len(s.t) else s.t; names = sorted(s.fbs); ix = {n: i for i, n in enumerate(names)}; n = len(names); od = {}
        for kd in ("p", "r"):
            p = st["od"].get(kd, ({}, {})); po = np.array([h["od_carry"] * p[0].get(x, 0.0) for x in names]); pd_ = np.array([h["od_carry"] * p[1].get(x, 0.0) for x in names]); u = t[t[f"n_{kd}"] > 0] if len(t) else t
            if len(u):
                w = 0.5 ** ((D - u.date).dt.days.to_numpy(float) / h["od_hl"]) * u[f"n_{kd}"].to_numpy(float) / st["lg"][f"n{kd}"]
                o, d, mu = od_fit(u.off.map(ix).to_numpy(int), u.dfn.map(ix).to_numpy(int), (u[f"e_{kd}"] / u[f"n_{kd}"]).to_numpy(float), w, u.home.to_numpy(float), n, po, pd_, h["od_k" + kd], st["lg"][kd])
            else: o, d, mu = po, pd_, st["lg"][kd]
            o, d = o - o.mean(), d - d.mean(); od[kd] = (dict(zip(names, o)), dict(zip(names, d)), float(mu))
        s.od = od; s.absorb(D)
    def qb_value(s, k):
        v = s.qb.get(k); K = s.h["qb_k"]; p = s.h["qb_prior"]
        if not v: return p
        f = 0.5 ** ((s.D - pd.Timestamp(v[2])).days / s.h["qb_hl"]); return (v[1] * f + K * p) / (v[0] * f + K)
    def qb_base(s, t):
        """QB play already inside the team rating: same weights as the rating itself."""
        k, c = s.h["k"], s.h["carry"]; W, E = k, k * c * s.st["team_qb"].get(t, 0.0)
        for d, L in s.hist.get(t, []):
            w = 0.5 ** ((s.D - d).days / s.h["hl"]); n = sum(x[1] for x in L); W += w; E += w * sum(x[1] * s.qb_value(x[0]) for x in L) / n
        return E / W
    def split_edge(s, t):
        v = s.split.get(t)
        if not v or v[1] < 1 or v[3] < 1: return 0.0
        n = 2 / (1 / v[1] + 1 / v[3]); return (v[0] / v[1] - v[2] / v[3]) / 2 * n / (n + 40)
    def aggression(s, c): v = s.coach.get(c) if isinstance(c, str) else None; return v[0] / (v[1] + 40) if v else 0.0
    def is_dome(s, t): v = s.dome.get(t); return bool(v and v[1] > 0 and v[0] / v[1] >= .6)
    def features(s, r, inj=None):
        """r: one schedule row. Returns (dict of x, dict of facts for the text)."""
        h, a, st, S = r.home, r.away, s.st, SPOT[s.lg]; x, f = {}, {}; get = s.r.get
        f["rh"], f["ra"] = get(h, 0.0), get(a, 0.0); x["strength"] = f["rh"] - f["ra"]; x["home"] = 0.0 if r.neutral else s.hfa; base = x["strength"] + x["home"]; s.base[r.gid] = base; f["base"] = base
        f["n_h"], f["n_a"] = s.cnt.get(h, 0), s.cnt.get(a, 0); P, U = s.od["p"], s.od["r"]; np_, nr = st["lg"]["np"], st["lg"]["nr"]; g = lambda d, t: d.get(t, 0.0)
        pas = np_ * ((g(P[0], h) + g(P[1], h)) - (g(P[0], a) + g(P[1], a))); run = nr * ((g(U[0], h) + g(U[1], h)) - (g(U[0], a) + g(U[1], a))); f["pass_gap"], f["run_gap"] = pas, run
        x["play_quality"] = pas + run - x["strength"]; x["pass_tilt"] = (pas - run) / 2; x["pass_match"] = np_ * 5 * (g(P[0], h) * -g(P[1], a) - g(P[0], a) * -g(P[1], h))
        f["po"], f["pd"] = {t: g(P[0], t) for t in (h, a)}, {t: g(P[1], t) for t in (h, a)}
        # quarterbacks
        if s.lg == "nfl": qh, qa = r.qb_home, r.qb_away
        else: qh, qa = [ov[0] if (ov := getattr(r, k, None)) is not None and isinstance(ov, tuple) else (s.last_qb.get(t) or (None,))[0] for k, t in (("qb_ov_h", h), ("qb_ov_a", a))]   # qb_ov_*: (id or None,), live games only
        ok = isinstance(qh, str) and isinstance(qa, str) and h != POOL and a != POOL and bool(s.qb)
        for sd, t, q in (("h", h, qh), ("a", a, qa)):
            i = isinstance(q, str); f[f"qb_{sd}"] = q if i else None; f[f"qbv_{sd}"] = s.qb_value(q) if i else None; f[f"qbb_{sd}"] = s.qb_base(t); f[f"qbn_{sd}"] = (s.qb.get(q) or [0.0])[0] if i else 0.0
        x["qb"] = np_ * ((f["qbv_h"] - f["qbb_h"]) - (f["qbv_a"] - f["qbb_a"])) if ok else 0.0
        if s.lg == "nfl":                                       # a better man than last game's starter, same season
            for sd, t in (("h", h), ("a", a)):
                q, o = f["qb_" + sd], s.start.get(t); f["up_" + sd] = max(0.0, np_ * (f["qbv_" + sd] - f["qbb_" + sd])) if ok and isinstance(o, str) and o != q and f["qbv_" + sd] > s.qb_value(o) else 0.0
            x["qb_up"] = f["up_h"] - f["up_a"]; x["qb"] -= x["qb_up"]
        if s.lg == "cfb":                                       # who really played, known only at kickoff: tested, never used in a projection
            z = s.qb_by_game.get(r.gid); v = {}
            if z is not None:
                for t, y in z.groupby("off"): y = y[y.db >= .25 * y.db.sum()]; m = y.sort_values("first").iloc[0]; v[t] = np_ * (s.qb_value(m.qb) - s.qb_base(t))
            x["qb_kick"] = v.get(h, 0.0) - v.get(a, 0.0) if len(v) == 2 else 0.0
        # rest
        def rest(t, given):
            if given is not None and given == given: return float(given)
            p = [d for i, d, _, _ in s.sched.get(t, []) if d < r.date]; return float((r.date - p[-1]).days) if p else 7.0
        Rh, Ra = rest(h, r.rest_home), rest(a, r.rest_away); f["rest"] = (Rh, Ra); reg = not r.bowl
        x["rest"] = float(np.clip(Rh - Ra, -3, 3)) if reg and max(Rh, Ra) <= 11 else 0.0
        by = lambda d: float(12 <= d <= 21); x["bye"] = by(Rh) - by(Ra) if reg else 0.0
        x["short_week"] = float(reg and not r.neutral and Rh <= 5 and Ra <= 5)
        # travel, clocks, altitude
        mi = lambda q: float(core.miles(r[f"{q}_lat"], r[f"{q}_lon"], r.v_lat, r.v_lon)) if r.v_lat == r.v_lat and r[f"{q}_lat"] == r[f"{q}_lat"] else np.nan
        mh, ma = (0.0 if not r.neutral else mi("h")), mi("a"); f["miles"] = (mh, ma); ok = mh == mh and ma == ma; x["travel"] = (ma - mh) / 1000 if ok else 0.0
        if s.lg == "cfb": x["bowl_travel"] = x["travel"] if r.bowl else 0.0; x["travel"] = 0.0 if r.bowl else x["travel"]       # bowl teams travel days early, so bowls get their own number
        x["tz_east"] = x["tz_west"] = x["west_early"] = x["night_west"] = 0.0; f["clock"] = None
        if ok and r.v_tz and r.h_tz and r.a_tz:
            ov, oh, oa = (offset(z, r.ts) for z in (r.v_tz, r.h_tz, r.a_tz)); th, ta = (0.0 if not r.neutral else ov - oh), ov - oa
            if max(abs(th), abs(ta)) <= 6:
                x["tz_east"], x["tz_west"] = max(ta, 0) - max(th, 0), max(-ta, 0) - max(-th, 0); hr = r.ts.hour + r.ts.minute / 60; ch, ca = (hr + oh) % 24, (hr + oa) % 24; f["clock"] = (ch, ca, ta)
                early = lambda c, d: float(8 <= c <= 10.75 and d >= 2); x["west_early"] = early(ca, ta) - early(ch, th)
                et = (hr + offset("America/New_York", r.ts)) % 24; x["night_west"] = float(oa - oh) / 3 if (et >= 20 or et < 4) and abs(oa - oh) >= 2 and not r.bowl else 0.0   # + when the home team is the western one
        if s.lg == "nfl": x["altitude"] = float(h == "DEN" and not r.neutral)
        else:
            low = lambda e: float(e == e and e * 3.28084 < 3000); hi = r.v_elev == r.v_elev and r.v_elev * 3.28084 >= 4000; x["altitude"] = low(r.a_elev) - (low(r.h_elev) if r.neutral else 0.0) if hi else 0.0; f["elev_ft"] = r.v_elev * 3.28084 if r.v_elev == r.v_elev else None
        # weather (nfl only: no public history file for college)
        if s.lg == "nfl":
            out = r.outdoor == 1; T, Wd = (r.temp, r.wind) if out else (np.nan, np.nan); cold = T == T and T <= 40; dh, da = s.is_dome(h), s.is_dome(a); wh, wa = r.h_lat < 35 and not dh, r.a_lat < 35 and not da
            f["wx"] = (T, Wd, out); x["dome_cold"] = float(da) - float(dh) if cold else 0.0; x["warm_cold"] = float(wa) - float(wh) if cold else 0.0; f["dome"] = (dh, da)
            gust = max(0.0, (Wd if Wd == Wd else 0.0) - 10) / 10; x["wind_fav"] = -base * gust / 7; x["wind_pass"] = -pas * gust / 7
        else:
            late = r.date.month in (11, 12, 1) and r.outdoor == 1 and r.v_lat == r.v_lat and r.v_lat >= 39; x["warm_north"] = float(r.a_lat < 33) - float(r.h_lat < 33) if late else 0.0
        x["familiar_fav"] = -base / 7 if r.familiar else 0.0; x["familiar_home"] = -1.0 if r.familiar and not r.neutral else 0.0
        # spots
        def spot(t, opp, b):
            if t == POOL or opp == POOL: return 0.0, 0.0, None, None
            look = let = 0.0; nx = None; L = s.sched.get(t, []); i = next((j for j, q in enumerate(L) if q[0] == r.gid), None); ro = get(opp, 0.0)
            if i is not None and i + 1 < len(L) and L[i + 1][3] and (L[i + 1][1] - r.date).days <= 10:
                nx = L[i + 1][2]
                if b >= S["fav"] and nx != POOL and get(nx, 0.0) - ro >= S["gap"] and get(nx, 0.0) >= S["good"]: look = 1.0
            p = (s.past.get(t) or [None])[-1]
            if b >= S["fav"] and p and (r.date - p[0]).days <= 10 and p[2] > 0 and p[1] != POOL and (get(p[1], 0.0) >= S["good"] or (p[3] is not None and p[3] <= -S["dog"])): let = 1.0
            return look, let, nx, p[1] if p else None
        lh, eh, f["next_h"], f["prev_h"] = spot(h, a, base); la, ea, f["next_a"], f["prev_a"] = spot(a, h, -base); x["lookahead"], x["letdown"] = la - lh, ea - eh; f["spot"] = (lh, la, eh, ea)
        def rev(t, o): m = s.met.get(f"{t}|{o}") if POOL not in (t, o) else None; return m if m and (r.date - pd.Timestamp(m[0])).days <= 400 and m[1] < 0 else None
        vh, va = rev(h, a), rev(a, h); f["revenge"] = (vh, va); x["revenge"] = float(bool(vh)) - float(bool(va))
        x["home_split"] = s.split_edge(h) + s.split_edge(a) if not r.neutral and POOL not in (h, a) else 0.0; f["split"] = (s.split_edge(h), s.split_edge(a))
        if s.lg == "nfl": f["aggr"] = (s.aggression(r.coach_home), s.aggression(r.coach_away)); x["fourth_down"] = 10 * (f["aggr"][0] - f["aggr"][1]); x["final_fav"] = -base / 7 if r.final_week else 0.0
        else: x["bowl_fav"] = -base / 7 if r.bowl else 0.0
        if s.lg == "nfl":
            for k in ("inj_off", "inj_def", "inj_old", "inj_q"): x[k] = 0.0
            i, j = inj or (None, None); v = lambda d, *c: float(sum(d.get(k, 0.0) or 0.0 for k in c)); f["inj"] = bool(i and j)
            if i and j:
                x["inj_off"] = v(j, "new_off", "ir_new_off") - v(i, "new_off", "ir_new_off"); x["inj_def"] = v(j, "new_def", "ir_new_def") - v(i, "new_def", "ir_new_def"); x["inj_q"] = v(j, "q_n") - v(i, "q_n")
                al, nw = ("out_off", "out_def", "ir_off", "ir_def"), ("new_off", "new_def", "ir_new_off", "ir_new_def"); x["inj_old"] = (v(j, *al) - v(j, *nw)) - (v(i, *al) - v(i, *nw))
        return x, f
    def close(s):
        """State handed to next season."""
        done = s.g[s.g.margin.notna()]; D = done.date.max() + pd.Timedelta(days=1); s.prepare(D); st = s.st; rd = lambda d, n=4: {k: round(float(v), n) for k, v in d.items()}
        o = {"rating": rd(s.r, 3), "hfas": (st["hfas"] + [round(s.hfa, 3)])[-8:], "od": {k: (rd(v[0]), rd(v[1])) for k, v in s.od.items()} if len(s.t) else {}, "split": {k: [round(x, 3) for x in v] for k, v in s.split.items()},
             "met": {k: v for k, v in s.met.items() if (D - pd.Timestamp(v[0])).days <= 420}, "coach": {k: [round(x, 3) for x in v] for k, v in s.coach.items() if v[1] > 5}, "dome": {k: [round(x, 3) for x in v] for k, v in s.dome.items()}}
        if len(s.t): o["lg"] = {"p": round(float(s.t.e_p.sum() / s.t.n_p.sum()), 5), "r": round(float(s.t.e_r.sum() / s.t.n_r.sum()), 5), "np": round(float(s.t.n_p.mean()), 2), "nr": round(float(s.t.n_r.mean()), 2)}
        else: o["lg"] = st["lg"]
        o["team_qb"] = {t: round(sum(n * s.qb_value(q) for _, L in H for q, n in L) / sum(n for _, L in H for _, n in L), 5) for t, H in s.hist.items()}
        o["qb"] = {k: [round(v[0], 1), round(v[1], 2), v[2]] for k, v in s.qb.items() if v[0] >= 5 and (D - pd.Timestamp(v[2])).days <= 900}; o["go"] = {}
        if len(s.f_all): z = s.f_all.dropna(subset=["yl"]).groupby(["ydstogo", "yl"]).go.agg(["sum", "size"]); m = float(s.f_all.go.mean()); o["go"] = {f"{int(a)}|{int(b)}": round((q["sum"] + 5 * m) / (q["size"] + 5), 3) for (a, b), q in z.iterrows()}
        return o

def fill_weather(g, plays):
    w = plays[plays.tab == "wx"].dropna(subset=["weather"]).drop_duplicates("game_id").set_index("game_id").weather; T = w.str.extract(r"Temp:\s*(-?\d+)")[0].astype(float); W = w.str.extract(r"Wind:.*?(\d+)\s*mph")[0].astype(float); m = g.outdoor.eq(1)
    g.loc[m & g.temp.isna(), "temp"] = g.gid.map(T); g.loc[m & g.wind.isna(), "wind"] = g.gid.map(W); return g

def plays_for(league, y):
    if league == "nfl": return nfl_plays(y)
    if y < 2014: return pd.DataFrame(columns=["tab", "game_id"])
    p = cfb_plays(y).copy(); p["game_id"] = p.game_id.astype(int).astype(str); return p

def load_all(league):
    if league == "nfl":
        g = nfl_games(); return fill_weather(g, pd.concat([nfl_plays(y).query("tab=='wx'") for y in range(2006, season_now() + 1)]))
    g = cfb_games(range(2005, season_now() + 1)); L = pd.concat([plays_for("cfb", y).query("tab=='line'") for y in range(2014, season_now() + 1)]).drop_duplicates("game_id").set_index("game_id")
    g["line"], g["total"] = -g.gid.map(L.spread).astype(float), g.gid.map(L.over_under).astype(float); g.loc[g.gid.isin(BAD_LINE), "line"] = np.nan; return g

def walk(league, g, hyp=None, inj=None, last=9999):
    """Feature table for every game, plus the state at the start of each season."""
    st, out, states = new_state(), [], {}
    for y in sorted(q for q in g.season.unique() if q <= last):
        states[int(y)] = st; s = Season(league, y, g[g.season == y], plays_for(league, y), st, hyp)
        for D, q in s.g.groupby("date"):
            s.prepare(D)
            for _, r in q.iterrows():
                x, f = s.features(r, (inj or {}).get(r.gid)); out.append({"gid": r.gid, **x, "n_min": min(f["n_h"], f["n_a"]), "base": f["base"]})
        st = s.close()
    return pd.DataFrame(out).merge(g, on="gid", how="left", suffixes=("", "_g")), states

# ============================ factor catalogue ============================
# key: (short name, plain sentence, unit of the effect, stage, continuous?)
FACTORS = {
 "play_quality": ("Play quality vs scoreboard", "Teams whose plays were better than their scores suggest, measured by points added per play.", "for each point that play quality runs ahead of the scores", "strength", True),
 "qb": ("Quarterback vs what the rating assumes", "How good this quarterback has been, against the quarterback play already built into the team's rating.", "for each point of quarterback difference", "player", True),
 "qb_up": ("Better quarterback than last week", "A team starts a better quarterback than it did in its last game, this season.", "for each point of quarterback upgrade", "player", True),
 "inj_off": ("Offense starters newly out", "Offense starters in their first three missed games. Quarterbacks are counted separately.", "for each extra offense starter the other team has just lost", "player", False),
 "inj_def": ("Defense starters newly out", "Defense starters in their first three missed games.", "for each extra defense starter the other team has just lost", "player", False),
 "inj_old": ("Starters out for weeks", "Starters who have missed more than three games. The rating already knows about them.", "for each extra starter the other team has been missing for weeks", "player", False),
 "inj_q": ("Starters listed as questionable", "Starters whose status was not settled on the final report.", "for each extra questionable starter on the other team", "player", False),
 "rest": ("Rest days", "One team has had more days off, without a full week off.", "for each extra day of rest", "conditions", False),
 "bye": ("Coming off a week off", "One team had a week off before this game and the other did not.", "to the team coming off a week off", "conditions", False),
 "short_week": ("Short week for both, one must travel", "Both teams have five days or less since their last game, as on Thursday nights. Does home field grow?", "to the home team on a short week", "conditions", False),
 "travel": ("Travel distance", "How much farther one team had to travel.", "for each 1,000 extra miles the other team travels", "conditions", True),
 "bowl_travel": ("Travel distance to a bowl", "How much farther one team had to travel to a bowl or playoff game. Teams arrive days early.", "for each 1,000 extra miles the other team travels", "conditions", True),
 "tz_east": ("Traveling east", "Hours lost by flying east.", "for each time zone the other team crosses going east", "conditions", False),
 "tz_west": ("Traveling west", "Hours gained by flying west.", "for each time zone the other team crosses going west", "conditions", False),
 "west_early": ("Western team in a morning kickoff", "A team from two or more time zones west kicks off before 11 am by its own clock.", "to the team on normal time", "conditions", False),
 "night_west": ("Night game across time zones", "Kickoff at 8 pm Eastern or later between teams two or more time zones apart. The eastern team plays closer to its bedtime.", "to the western team in a coast-to-coast game", "conditions", False),
 "altitude": ("High altitude", "A team from low ground plays at a high stadium.", "to the team used to the height", "conditions", False),
 "dome_cold": ("Indoor team in the cold", "A team that plays home games under a roof plays outside at 40 degrees or colder.", "to the team facing the indoor team", "conditions", False),
 "warm_cold": ("Warm-weather team in the cold", "An outdoor team from the far south plays at 40 degrees or colder.", "to the team facing the warm-weather team", "conditions", False),
 "warm_north": ("Southern team up north late in the season", "A team from the far south plays outdoors in the north from November on. We have no college weather history, so this uses place and month.", "to the team facing the southern team", "conditions", False),
 "wind_fav": ("Wind and the favorite", "Does wind above 10 mph shrink the favorite's edge?", "to the underdog against a 7-point favorite, for each 10 mph above 10", "conditions", True),
 "wind_pass": ("Wind and the better passing team", "Does wind above 10 mph hurt the team that relies on its better passing game?", "to the weaker passing team, for a 7-point passing edge and each 10 mph above 10", "conditions", True),
 "familiar_fav": ("Teams that know each other", "Do games inside the division or conference shrink the favorite's edge?", "to the underdog against a 7-point favorite", "matchup", True),
 "familiar_home": ("Home team in division or conference games", "Does our rating run a little high for home teams inside the division or conference? This corrects our rating. It does not say home field is worth less.", "to the visitor", "matchup", False),
 "lookahead": ("Lookahead spot", "A clear favorite has a much stronger opponent next week.", "to the team facing the one looking ahead", "spot", False),
 "letdown": ("Letdown spot", "A clear favorite just beat a strong team or won as an underdog.", "to the team facing the one in the letdown spot", "spot", False),
 "revenge": ("Lost the last meeting", "One team lost when these two last met, within about a year.", "to the team that lost last time", "spot", False),
 "home_split": ("Home edge bigger than usual", "Some teams have done better at home and worse away than others. Pulled hard toward average.", "for each point of past extra home edge", "conditions", True),
 "fourth_down": ("Fourth-down boldness", "The coach goes for it on fourth down more often than others in the same spot. Information only.", "for each 10 extra tries in 100 chances", "matchup", True),
 "final_fav": ("Final week of the season", "Do favorites hold back in the last regular-season week?", "to the underdog against a 7-point favorite", "spot", True),
 "bowl_fav": ("Bowl games", "Do favorites win by less than expected in bowl and playoff games?", "to the underdog against a 7-point favorite", "spot", True),
 "qb_kick": ("Quarterback who really started", "Uses the starter seen at kickoff. College teams do not have to name him before, so this is shown for information and never used.", "for each point of quarterback difference", "player", True)}
# The joint models were fixed before any test season was scored. The rest are tested alone and stay on the leaderboard with zero weight.
JOINT = {"nfl": ["play_quality", "qb", "qb_up", "inj_off", "inj_def", "rest", "bye", "short_week", "travel", "west_early", "altitude", "dome_cold", "warm_cold", "wind_fav", "familiar_fav", "familiar_home", "lookahead", "letdown", "revenge", "home_split"],
         "cfb": ["play_quality", "qb", "rest", "bye", "short_week", "travel", "west_early", "altitude", "warm_north", "familiar_fav", "familiar_home", "lookahead", "letdown", "revenge", "home_split", "bowl_fav"]}
ALONE = {"nfl": ["tz_east", "tz_west", "night_west", "wind_pass", "inj_old", "inj_q", "final_fav", "fourth_down"], "cfb": ["tz_east", "tz_west", "night_west", "bowl_travel", "qb_kick"]}
MIN_N = 200                                                 # chosen after review: no weight below this many past games
CAP = {"cfb": {"familiar_home": 0.3}}                       # chosen after review: a rating correction, so only a little of it
FAILED = {"night_west": "It looked real in early seasons and did not hold up in later ones.", "bowl_travel": "Using it made bowl predictions worse.", "qb_up": "Past quarterback upgrades did not show up in results."}
FIRST = {"nfl": (2010, 2014), "cfb": (2015, 2018)}         # (first training season, first test season)
BINS = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 99)]

# ============================ train ============================
def record(res): return {"w": int((res > 0).sum()), "l": int((res < 0).sum())}
def rec3(res): return {**record(res), "p": int((res == 0).sum())}

def table(league):
    """Feature table with residuals. Games with a team outside FBS are left out."""
    g = load_all(league); inj = None
    if league == "nfl":
        p = os.path.join(WORK, "inj_nfl_hist.parquet")
        if os.path.exists(p):
            h = pd.read_parquet(p); h["team"] = h.team.replace(FIX); h = {(a, b): r for a, b, r in zip(h.game_id, h.team, h.to_dict("records")) if r["has_report"]}
            inj = {i: (h.get((i, a)), h.get((i, b))) for i, a, b in zip(g.gid, g.home, g.away)}
        else: raise RuntimeError("the NFL injury history is missing. Run first: python3 pipeline/injuries.py train-nfl")
    W, st = walk(league, g, inj=inj); W = W[(W.home_g != POOL) & (W.away != POOL)].copy(); W["resid"] = W.margin - W.base
    iso = W.date.dt.isocalendar(); W["cl"] = W.season * 100 + iso.week.astype(int); return W, st

def weight(b, se):
    """core.shrink plus one stricter rule: every x is built so that plus is the direction the idea predicts, and an effect that points the other way gets no weight."""
    return core.shrink(b, se) if b > 0 else 0.0

def fit(T, keys, league):
    b, se = core.ols(T[keys], T.resid, T.cl); live = (T[keys] != 0).any().to_numpy(); b, se = np.where(live, b, 0.0), np.where(live, se, np.nan)
    return dict(zip(keys, b)), dict(zip(keys, se)), {k: min(weight(x, s), CAP.get(league, {}).get(k, 99.0)) if (T[k] != 0).sum() >= MIN_N else 0.0 for k, x, s in zip(keys, b, se)}

def walk_forward(W, league, keys=None, first=None):
    """Coefficients from earlier seasons only. Adds pred, sigma, and each factor's raw beta sign for that season."""
    keys = keys or JOINT[league]; t0, s0 = FIRST[league]; s0 = first or s0; out = []; D = W[W.margin.notna()]; cur = season_now()
    for S in range(s0, cur + 1):
        T = D[(D.season >= t0) & (D.season < S)]; Q = D[D.season == S].copy()
        if not len(Q): continue
        b, se, w = fit(T, keys, league); Q["pred"] = Q.base + sum(w[k] * Q[k] for k in keys); e0 = T.resid - sum(w[k] * T[k] for k in keys)
        pe = pd.concat([o.margin - o.pred for o in out]) if len(out) >= 2 else e0; Q["sigma"] = float(np.sqrt((pe ** 2).mean())); pm = D[(D.season < S) & (D.season >= t0) & D.line.notna()]; Q["sigma_m"] = float(np.sqrt(((pm.margin - pm.line) ** 2).mean()))
        for k in keys: Q["b_" + k] = b[k]
        for k in ALONE[league]: Q["b_" + k] = core.ols(T[[k]], T.resid, T.cl)[0][0] if (T[k] != 0).any() else 0.0
        for k in keys + ALONE[league]: a = T[k].abs(); Q["t_" + k] = float(a[a > 0].quantile(2 / 3)) if FACTORS[k][4] and (a > 0).any() else 0.0
        out.append(Q)
    return pd.concat(out)

def score(Q):
    """Model against closing line on the same games."""
    L = Q[Q.line.notna()]; phi = np.vectorize(core.win_prob); won = np.where(L.margin == 0, .5, (L.margin > 0).astype(float)); pm, pk = phi(L.pred, L.sigma), phi(L.line, L.sigma_m)
    hit = lambda p: float(100 * np.mean((np.sign(p) == np.sign(L.margin))[(p != 0) & (L.margin != 0)])); e = L.pred - L.line; r = np.sign(e) * (L.margin - L.line)
    return {"n": int(len(L)), "mae_model": round(float((L.margin - L.pred).abs().mean()), 2), "mae_market": round(float((L.margin - L.line).abs().mean()), 2), "winner_pct_model": round(hit(L.pred), 1), "winner_pct_market": round(hit(L.line), 1),
            "brier_model": round(float(np.mean((pm - won) ** 2)), 4), "brier_market": round(float(np.mean((pk - won) ** 2)), 4), **rec3(r[e != 0])}

def why_zero(k, b, z, n):
    if k == "qb_up" or k in FAILED and abs(z) >= 1: return FAILED[k]
    if abs(z) < 1: return "It made no clear difference."
    if b < 0: return "It went the other way from the idea."
    return f"Only {n} past games. We wait for {MIN_N} before anything counts." if n < MIN_N else "Tested on its own, for information."

def say(k, b, z, n, used, alone, per):
    """One line for the leaderboard with the direction in words."""
    if used: return f"Worth {abs(b):.2g} points {per}." + (" We use only a small part of it, because it corrects our rating and may not last." if used == CAP.get("cfb", {}).get(k) else " The evidence is thin, so we use only part of it." if used < .75 * b else "")
    return ("" if abs(z) < 1 else f"History shows {'minus ' if b < 0 else ''}{abs(b):.2g} points {per}. ") + why_zero(k, b, z, n) + " It counts for 0."

def train(league):
    t0 = time.time(); W, st = table(league); W.to_parquet(os.path.join(WORK, f"fb_feat_{league}.parquet")); cur = season_now(); D = W[W.margin.notna()]; Q = walk_forward(W, league); keys = JOINT[league]
    P = D[(D.season >= FIRST[league][0]) & (D.season < cur)]; b, se, w = fit(P, keys, league); lines = P[P.line.notna()]; span = f"{P.season.min()} to {P.season.max()}"; F = []
    for k in keys + ALONE[league]:
        al = k not in keys
        if al: bb, ss = core.ols(P[[k]], P.resid, P.cl); bk, sk = float(bb[0]), float(ss[0])
        else: bk, sk = float(b[k]), float(se[k])
        n = int((P[k] != 0).sum()); z = bk / sk if sk and np.isfinite(sk) and n else 0.0; vb, vs = core.ols(lines[[k]], lines.margin - lines.line, lines.cl); thr = Q["t_" + k]; on = Q[(Q[k] != 0) & (Q[k].abs() >= thr) & (Q["b_" + k] != 0)]; sd = np.sign(on[k] * on["b_" + k]); r = sd * on.resid; ok = on.line.notna(); c = on.season == cur
        used = 0.0 if al else w[k]; lab, plain, per, stage, cont = FACTORS[k]; first = P[P[k] != 0].season
        F.append({"key": k, "label": lab, "plain": plain + (" The records count only the biggest third of cases." if cont else ""), "effect_pts": round(bk, 2), "used_pts": round(used, 2), "per": per, "se": round(sk, 2) if np.isfinite(sk) else None, "z": round(z, 1), "n": n, "span": f"{first.min()} to {first.max()}" if n else span,
                  "right": record(r), "this_season": record(r[c]), "beat_spread": rec3((sd * (on.margin - on.line))[ok]), "vs_market": {"pts": round(float(vb[0]), 2), "se": round(float(vs[0]), 2), "z": round(float(vb[0] / vs[0]), 1) if vs[0] else 0.0},
                  "strength": "none" if used == 0 else core.strength(z, n), "say": say(k, bk, z, n, used, al, per), "zero": None if used else why_zero(k, bk, z, n), "stage": stage, "alone": al, "evidence_strength": core.strength(z, n) if n else "none"})
    F.sort(key=lambda f: -abs(f["z"])); L = Q[Q.line.notna()].copy(); L["e"] = L.pred - L.line; prev = L[L.season < cur]; err = (Q.margin - Q.pred)[Q.season < cur]; sig = float(np.sqrt((err ** 2).mean()))
    # are some games harder to predict? only widen when earlier seasons say so clearly
    grp = "bowl" if league == "cfb" else "final_week"; m = Q[Q.season < cur][grp].astype(bool); ab = (Q.margin - Q.pred)[Q.season < cur].abs(); d = ab[m].mean() - ab[~m].mean(); dz = d / math.sqrt(ab[m].var() / m.sum() + ab[~m].var() / (~m).sum()); mult = max(1.0, float(math.sqrt((err[m] ** 2).mean()) / math.sqrt((err[~m] ** 2).mean()))) if dz >= 2 else 1.0
    phi = np.vectorize(core.win_prob); ph = phi(Q.pred, Q.sigma); fav = np.maximum(ph, 1 - ph); won = np.where(ph >= .5, Q.margin > 0, Q.margin < 0); cal = []
    for lo in (.5, .6, .7, .8, .9):
        i = (fav >= lo) & (fav < lo + .1 + (1e-9 if lo == .9 else 0)) & (Q.margin != 0).to_numpy()
        if i.sum(): cal.append({"lo": lo, "hi": round(lo + .1, 1), "p": round(float(fav[i].mean()), 3), "won": round(float(won[i].mean()), 3), "n": int(i.sum())})
    res = np.sign(L.e) * (L.margin - L.line); p90 = {S: float(L[L.season < S].e.abs().quantile(.9)) if (L.season < S).any() else None for S in L.season.unique()}; first_test = L.season.min()
    gr = [core.grade(league, int(a), int(a), league == "nfl", False, abs(e), p90[S])[0] for a, e, S in zip(L.n_min, L.e, L.season)]
    BT = {"seasons": sorted(int(s) for s in Q.season.unique()), **{k: v for k, v in score(Q).items() if k not in "wlp"}, "beat_spread": {k: v for k, v in score(Q).items() if k in "wlp"}, "calibration": cal,
          "by_edge": [{"lo": lo, "hi": hi, **rec3(res[(L.e.abs() >= lo) & (L.e.abs() < hi) & (L.e != 0)])} for lo, hi in BINS], "by_season": [{"season": int(S), **score(q)} for S, q in Q.groupby("season")],
          "by_grade": {G: {**rec3(res[[x == G for x in gr]]), "n": int(sum(x == G for x in gr)), "mae": round(float((L.margin - L.pred).abs()[[x == G for x in gr]].mean()), 2)} for G in "ABC" if G in gr},
          "steps": [{"what": n_, "mae": round(float((L.margin - v).abs().mean()), 3)} for n_, v in (("Strength and home edge only", L.base), ("With all factors", L.pred), ("Closing line", L.line))],
          "harder_games": {"what": "bowl and playoff games" if grp == "bowl" else "last regular-season week", "miss": round(float(ab[m].mean()), 2), "miss_other": round(float(ab[~m].mean()), 2), "z": round(float(dz), 1), "n": int(m.sum()), "sigma_mult": round(mult, 3)},
          "note": ("The backtest knows who really started at quarterback. In 89 of its games that was still open on the final injury report. " if league == "nfl" else "") + "Backtest, not the live record. Lines are closing lines. Each season was predicted with numbers learned only from earlier seasons. The grade here cannot see questionable stars."}
    core.save_json(f"factors_{league}.json", F); core.save_json(f"backtest_{league}.json", BT)
    core.save_json(f"params_{league}.json", {"league": league, "season": cur, "made": core.now_iso(), "span": span, "betas": {k: round(v, 5) for k, v in w.items()}, "sigma": round(sig, 2), "sigma_mult": {grp: round(mult, 3)}, "edge_p90": round(float(prev.e.abs().quantile(.9)), 1), "state": st[cur]})
    print(league, "train", round(time.time() - t0), "s", {k: BT[k] for k in ("n", "mae_model", "mae_market", "winner_pct_model", "winner_pct_market", "brier_model", "brier_market", "beat_spread", "steps", "harder_games")}, "sigma", round(sig, 2), "p90", round(float(prev.e.abs().quantile(.9)), 1))
    print(pd.DataFrame([{**{k: f[k] for k in ("key", "effect_pts", "used_pts", "se", "z", "n", "strength")}, "right": f["right"], "bs": f["beat_spread"], "mz": f["vs_market"]["z"], "mp": f["vs_market"]["pts"]} for f in F]).to_string()); print(pd.DataFrame(BT["by_season"]).to_string()); print(BT["by_edge"], BT["by_grade"], cal)

# ============================ daily ============================
def forecast(lat, lon, ts, key=None, what=""):
    """Hourly forecast from the US National Weather Service at kickoff: (temp F, wind mph, date of the numbers) or None. A forecast that jumps more than 25% waits for the next one."""
    new = when = ver = None
    try:
        if not (24 < lat < 50 and -125 < lon < -66): return None
        k = f"wx_{lat:.2f}_{lon:.2f}"; p = json.load(open(core.fetch(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}", k + ".json", 24 * 30)))
        q_ = json.load(open(core.fetch(p["properties"]["forecastHourly"], k + "_h.json", .9)))["properties"]; when = ver = pd.Timestamp(q_["updateTime"]).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")
        for q in q_["periods"]:
            a, b = (pd.Timestamp(q[c]).tz_convert("UTC").tz_localize(None) for c in ("startTime", "endTime"))
            if a <= ts < b:
                if q["temperatureUnit"] != "F" or "mph" not in q["windSpeed"]: raise ValueError("unknown units")
                w = [int(v) for v in re.findall(r"\d+", q["windSpeed"])]; new = {"temp": float(q["temperature"]), "wind": float(max(w) if w else 0)}
    except Exception as e: print("forecast missing:", type(e).__name__, file=sys.stderr)
    if key is None: return (new["temp"], new["wind"], when) if new else None
    if new is None and "wx:" + key not in guard.S: return None
    v, at, _ = guard.check("wx:" + key, new, {"temp": 5, "wind": 5}, ver, when, f"Weather forecast, {what}", lambda v: f"{v['temp']:.0f} degrees, wind {v['wind']:.0f} mph"); return v["temp"], v["wind"], at

def depth_chart():
    """Newest published NFL depth chart: {team: [{"id", "espn", "name"}] quarterbacks in order}. The file is newest first, so only its start is read."""
    def make():
        r = requests.get(f"{NFLV}/depth_charts/depth_charts_{season_now()}.csv", headers={"Range": "bytes=0-900000", **collect.AGENT}, timeout=60); r.raise_for_status()
        t = r.text[:r.text.rindex("\n")] if r.status_code == 206 else r.text; d = pd.read_csv(io.StringIO(t), low_memory=False)
        if not {"dt", "team", "pos_abb", "pos_rank", "gsis_id", "espn_id", "player_name"} <= set(d): raise collect.Refused("the depth chart lost a column we need")
        d = d[d.pos_abb.eq("QB")]; d = d[d.dt.eq(d.groupby("team").dt.transform("max"))].sort_values(["team", "pos_rank"])
        if d.team.nunique() < 24: raise collect.Refused(f"the depth chart covers only {d.team.nunique()} teams")
        return d[["team", "dt", "gsis_id", "espn_id", "player_name"]].astype({"gsis_id": "string", "player_name": "string"}).reset_index(drop=True)
    try: d = collect.table("nfl_depth_qb.parquet", 3, make, NFLV)
    except Exception as e: print("depth chart missing:", repr(e), file=sys.stderr); return {}
    o = {t: [{"id": a, "espn": None if pd.isna(b) else str(int(b)), "name": n} for a, b, n in zip(q.gsis_id, q.espn_id, q.player_name) if isinstance(a, str)] for t, q in d.groupby("team")}; o["asof"] = str(d.dt.max()); return o

def live_row(league, e, g):
    """Schedule row for one slate game, taken from the schedule file. None when the file does not have the game yet."""
    ts = pd.Timestamp(e["start"]).tz_convert("UTC").tz_localize(None); date = pd.Timestamp(e["start"]).tz_convert("America/New_York").normalize().tz_localize(None); eid = str(e.get("espn_id") or e["id"].split("-")[-1])
    m = g[g.gid == eid] if league == "cfb" else g[pd.to_numeric(g.espn, errors="coerce") == int(eid)]
    if not len(m): return None
    r = m.iloc[0].copy(); r["ts"], r["date"], r["margin"] = ts, date, np.nan; v = e.get("venue") or {}
    if bool(e["neutral"]) != bool(r.neutral): r["neutral"] = bool(e["neutral"])
    if r.v_lat != r.v_lat or r.neutral:
        c = city(v.get("city"), v.get("state"))
        if c: r["v_lat"], r["v_lon"], r["v_tz"] = c
    if v.get("indoor") is not None and (r.outdoor != r.outdoor or v["indoor"]): r["outdoor"] = 0.0 if v["indoor"] else 1.0
    return r

def clockt(h): m = int(round(h * 60)) % 1440; return f"{(m // 60 - 1) % 12 + 1}:{m % 60:02d} {'am' if m < 720 else 'pm'}"

def the(league, t): return "the " + t["short"] if league == "nfl" else t["short"]
def cap(t): return t[:1].upper() + t[1:]
def own(n): return n + ("'" if n.endswith("s") else "'s")
OFF = ("OL", "WR", "TE", "RB", "FB", "T", "G", "C", "OT", "OG")
ASKED = [("qb_up",), ("rest", "bye", "short_week"), ("travel", "bowl_travel"), ("dome_cold", "warm_cold", "warm_north", "wind_fav"), ("altitude",), ("familiar_fav",), ("revenge",)]      # zero-weight rows a fan asks about, one per group, three at most

def describe(k, league, e, r, x, f, S, nm, inj):
    """What is true tonight, in plain words. None = does not apply to this game, so no row."""
    H, A = the(league, e["home"]), the(league, e["away"]); v = x.get(k, 0.0); up, dn = (H, A) if v > 0 else (A, H); N = league == "nfl"; has = "have" if N else "has"; fav = H if f["base"] >= 0 else A
    if k == "play_quality": return f"{cap(up)} {has} played better than the scores show"
    if k == "qb":
        if not f["qb_h"] or not f["qb_a"]: return None
        d = {q: S.st["lg"]["np"] * (f["qbv_" + q] - f["qbb_" + q]) for q in "ha"}; few = [nm[q] for q in "ha" if f["qbn_" + q] < 100]; up_ = {q: f.get("up_" + q, 0.0) for q in "ha"}
        return "Quarterbacks against what each team rating assumes: " + ", ".join(f"{nm[q]} {round(d[q], 1) + 0.0:+.1f}" + (" (a step up from last game, counted separately)" if up_[q] else "") for q in "ha") + (f". {' and '.join(few)} {'has' if len(few) == 1 else 'have'} few throws on record" if few else "")
    if k == "qb_up": t = [f"{nm[q]} is a step up from {own(w)} last starter" for q, w in (("h", H), ("a", A)) if f.get("up_" + q, 0.0) > 0]; return ". ".join(t) if t else None
    if k in ("inj_off", "inj_def"):
        o = k == "inj_off"; t = [(w, [z["name"] for z in (d or {}).get("names", []) if isinstance(z, dict) and (z.get("p_out") or 0) >= .75 and (z.get("missed_in_a_row") or 1) <= 3 and (z["pos"] in OFF) == o]) for w, d in zip((H, A), inj or (None, None))]
        t = [f"{cap(w)}: {', '.join(n[:4])}" + (f" and {len(n) - 4} more" if len(n) > 4 else "") for w, n in t if n]; return f"New absences on {'offense' if o else 'defense'}. " + ". ".join(t) if t else f"{cap(dn)} are thinner on {'offense' if o else 'defense'} than last month"
    if k == "rest": return f"Rest: {H} {f['rest'][0]:.0f} days, {A} {f['rest'][1]:.0f} days" if v else None
    if k == "bye": return f"{cap(up)} had last week off" if v else None
    if k == "short_week": return f"Short week for both, and {A} must travel" if v else None
    if k in ("travel", "bowl_travel"): m = f["miles"]; return None if not v else f"{cap(A)} travel{'' if N else 's'} about {m[1]:,.0f} miles" if not r.neutral else f"Travel: {H} about {m[0]:,.0f} miles, {A} about {m[1]:,.0f} miles"
    if k == "west_early": return f"Kickoff is {clockt(f['clock'][1] if v > 0 else f['clock'][0])} on {own(dn)} home clock" if v else None
    if k == "night_west": return f"Late night game across time zones. {cap(up)} play{'' if N else 's'} closer to home hours" if v else None
    if k == "altitude": return (f"High stadium, about {f['elev_ft']:,.0f} feet up" if f.get("elev_ft") else "High stadium in Denver") + f". {cap(dn)} play{'' if N else 's'} home games on lower ground" if v else None
    if k == "dome_cold": return f"{cap(dn)} usually play indoors. Forecast {f['wx'][0]:.0f} degrees" if v else None
    if k == "warm_cold": return f"{cap(dn)} come from warm weather. Forecast {f['wx'][0]:.0f} degrees" if v else None
    if k == "warm_north": return f"{cap(dn)} comes from the far south to play up north" if v else None
    if k == "wind_fav": return f"Wind near {f['wx'][1]:.0f} mph" if v else None
    if k == "familiar_fav": return f"{'Division' if N else 'Conference'} game" if v else None
    if k == "familiar_home": return f"Our ratings run a little high for home teams in {'division' if N else 'conference'} games" if v else None
    if k == "lookahead": return f"{cap(dn)} play{'' if N else 's'} a much stronger team next week" if v else None
    if k == "letdown": return f"{cap(dn)} {'are' if N else 'is'} coming off a big win" if v else None
    if k == "revenge": return f"{cap(up)} lost the last meeting, on {pd.Timestamp(f['revenge'][0 if v > 0 else 1][0]).strftime('%b %-d, %Y')}" if v else None
    if k == "home_split": q = 0 if abs(f["split"][0]) >= abs(f["split"][1]) else 1; return f"{cap((H, A)[q])} {has} had a {'bigger' if f['split'][q] > 0 else 'smaller'} home edge than most teams" if v else None
    if k == "bowl_fav": return f"Bowl or playoff game with a clear favorite, {fav}" if v else None
    return None
SRC = {"nfl": {"strength": ["nflverse-games"], "conditions": ["nflverse-games"], "matchup": ["nflverse-pbp"], "player": ["nflverse-pbp"], "spot": ["nflverse-games"]}, "cfb": {"strength": ["cfb-schedules"], "conditions": ["cfb-schedules"], "matchup": ["cfb-pbp"], "player": ["cfb-pbp"], "spot": ["cfb-schedules"]}}
def sources(league, k):
    if k == "play_quality": return SRC[league]["matchup"]
    if k.startswith("inj_"): return ["nflverse-injuries"]
    if k == "qb" and league == "nfl": return ["nflverse-pbp", "nflverse-depth"]
    if k in ("dome_cold", "warm_cold", "wind_fav"): return ["nws", "nflverse-games"]
    if k.startswith("familiar"): return SRC[league]["strength"]
    return SRC[league][FACTORS[k][3]]
def evidence(F, w, pts, league, e):
    """What the row is worth in this game and how much history stands behind it."""
    n = f"{F['n']:,} past games ({F['span']})"
    if not w: return f"Counts for 0. {F.get('zero') or 'It made no clear difference.'}" + ("" if f"{F['n']} past games" in (F.get("zero") or "") else f" Based on {n}.")
    if not pts: return f"The difference is too small to matter here. Based on {n}."
    return f"Worth {abs(pts):.1f} points to {the(league, e['home'] if pts > 0 else e['away'])} here. Based on {n}." + (" The evidence is thin, so we use only part of it." if abs(w) < .75 * abs(F["effect_pts"]) or F["strength"] == "weak" else "")

def project(league, slate, inj=None, ctx=None):
    """slate: list of game skeletons (slate.py). inj: injuries.load() result or None. ctx is accepted and not used. Returns the games with model, chain, similar, unknowns, players."""
    P = core.load_json(f"params_{league}.json"); FT = {f["key"]: f for f in core.load_json(f"factors_{league}.json", [])}; BT = core.load_json(f"backtest_{league}.json", {}); cur = season_now()
    if not slate: return []
    if not P or P["season"] != cur: raise RuntimeError(f"params_{league}.json is missing or for another season. Run: python3 pipeline/football.py train {league}")
    plays = plays_for(league, cur); g = nfl_games() if league == "nfl" else cfb_games([cur]); g = fill_weather(g[g.season == cur].copy(), plays) if league == "nfl" else g; rows = {}
    for e in slate:
        r = live_row(league, e, g)
        if r is None: print("no schedule row for", e["id"], file=sys.stderr)
        else: rows[e["id"]] = r
    g = g.copy(); g.loc[g.gid.isin([r.gid for r in rows.values()]), "margin"] = np.nan      # a game on the board never feeds its own projection
    past = g[g.margin.notna()]; S = Season(league, cur, g, plays, P["state"]); live = {}; by = {e["id"]: e for e in slate}
    for D in sorted(set(past.date) | {r.date for r in rows.values()}):
        S.prepare(D)
        for _, q in past[past.date == D].iterrows(): S.base[q.gid] = S.r.get(q.home, 0.0) - S.r.get(q.away, 0.0) + (0.0 if q.neutral else S.hfa)
        for i, r in rows.items():
            if r.date == D: live[i] = tonight(league, by[i], r, S, P, FT, BT, inj)
    return [live[e["id"]] for e in slate if e["id"] in live]

def qb_id(S, team, name):
    """Id of a named quarterback, most recent team games first. A quarterback with no record gets a fresh id, so the model gives an average newcomer's value."""
    key = lambda n: re.sub(r"[^a-z]", "", str(n).lower()); last = lambda n: key(re.sub(r"\b(jr|sr|ii|iii|iv)\.?$", "", str(n).lower().strip()).split()[-1]); hit = None
    for z in S.qb_by_game.values():
        for u, n, t in zip(z.qb, z["name"], z["off"]):
            if key(n) == key(name): return u
            if t == team and last(n) == last(name) and str(n)[:1].lower() == str(name)[:1].lower(): hit = u
    return hit or "new:" + key(name)

def tonight(league, e, r, S, P, FT, BT, inj):
    H, A, unk, ev, nm, alerts, extra = e["home"], e["away"], [], None, {}, [], []; ST = core.starters(); J = (inj or {}).get(league) or {}
    if league == "nfl":
        r = r.copy()
        if r.outdoor == 1:
            w = forecast(r.v_lat, r.v_lon, r.ts, e["id"], f"{A['short']} at {H['short']}"); r["temp"], r["wind"] = w[:2] if w else (np.nan, np.nan); e["weather"] = {"temp": w[0], "wind": w[1], "asof": w[2]} if w else None
            if not w: unk.append("No weather forecast yet for this stadium, so weather is not in this number.")
        ih, ia = J.get(r.home), J.get(r.away); ev = (ih, ia) if ih and ia and ih.get("report") and ia.get("report") else None
        if not ev: unk.append("No injury report is loaded for one or both teams, so injuries are not in this number.")
        elif not (ih.get("final_report") and ia.get("final_report")): unk.append("The final injury report is not out yet. More players may be ruled out before kickoff.")
        full = {i: n for i, n in zip([*S.g.qb_home, *S.g.qb_away], [*S.g.qbn_home, *S.g.qbn_away]) if isinstance(i, str) and isinstance(n, str)}; DC = depth_chart(); espn = {z["id"]: z["espn"] for v in DC.values() if isinstance(v, list) for z in v}; full.update({z["id"]: z["name"] for v in DC.values() if isinstance(v, list) for z in v}); qbs = {}
        for sd, t, d, key, q0, qn in (("h", H, ih, r.home, "qb_home", "qbn_home"), ("a", A, ia, r.away, "qb_away", "qbn_away")):
            bad = {z["gsis"] for z in (d or {}).get("qb", []) if (z.get("p_out") or 0) >= .75}; tot = {}
            for _, L in S.hist.get(key, []):
                for u, c in L: tot[u] = tot.get(u, 0) + c
            chart = [z["id"] for z in DC.get(key, [])]; q = r[q0] if isinstance(r[q0], str) else None; who = the(league, t)      # order: depth chart, then the schedule file, then most used; men listed out are skipped
            pick = next((u for u in [*chart, q, *sorted(tot, key=tot.get, reverse=True)] if u and u not in bad), None); n = full.get(pick)
            if chart and chart[0] in bad and pick: unk.append(f"{full.get(chart[0], 'The first-choice quarterback')} is listed as out for {who}. We assume {n or 'the next man on the depth chart'} starts.")
            elif not pick: unk.append(f"We do not know who starts at quarterback for {who}.")
            elif not chart: unk.append(f"No depth chart is loaded for {who}, so the starting quarterback is not confirmed.")
            q = pick
            o = ST.get((e["id"], t["abbr"]))
            if o and o.get("name"): q, n = next((i for i, m in full.items() if name_key(m) == name_key(o["name"])), None) or qb_id(S, key, o["name"]), o["name"]; unk = [u for u in unk if t["short"] not in u or "starts" not in u and "quarterback" not in u]
            if o and o["status"] == "unsettled": extra.append(f"The {t['short']} quarterback is not settled.")
            if o and o.get("why"): alerts.append({"text": o["why"], "src": o["src"], "date": o["date"]})
            qbs["home" if sd == "h" else "away"] = {"id": f"nfl-{espn[q]}" if espn.get(q) else q, "gsis": q, "name": n} if q and not (o and o["status"] == "unsettled" and not o.get("name")) else None
            r[q0] = q; nm[sd] = n if isinstance(n, str) else "The starter"
        unk.append(f"We assume {nm['h']} starts at quarterback for the {H['short']} and {nm['a']} for the {A['short']}.")
    else:
        r = r.copy(); known = 0
        for sd, k, t in (("h", r.home, H), ("a", r.away, A)):
            nm[sd] = (S.last_qb.get(k) or (None, None))[1] or "the last starter"; o = ST.get((e["id"], t["abbr"])); known += bool(o and o["status"] in ("confirmed", "expected"))
            if not o: continue
            if o["status"] == "unsettled" or not o.get("name"): r["qb_ov_" + sd] = (None,); nm[sd] = "not settled"
            else: r["qb_ov_" + sd] = (qb_id(S, k, o["name"]),); nm[sd] = o["name"]
            if o.get("why"): alerts.append({"text": o["why"], "src": o["src"], "date": o["date"]}); extra.append(f"{t['short']}'s usual quarterback is out or in doubt.")
        if r.bowl and known < 2 and not extra: extra.append("We have not confirmed both starting quarterbacks.")
        unk.append("There is no reliable open injury list for college football, so injuries are not in this number."); unk.append(f"Quarterbacks we assume: {H['short']}, {nm['h']}. {A['short']}, {nm['a']}." + ("" if known == 2 else " This app cannot read quarterback news, so a change may be missing."))
    x, f = S.features(r, ev); C = []; yrs = BT.get("seasons") or [P["season"]]; n_, span = int(BT.get("n") or f["n_h"] + f["n_a"]), f"{yrs[0]} to {yrs[-1]}"
    C.append(("strength", "strength", "", x["strength"], "Built from scores this season, adjusted for the opponent. Recent games count more, and a part of last season is kept.", n_, span, "strong", None, SRC[league]["strength"]))
    C.append(("home", "conditions", f"Home field: {the(league, H)} at home" if not r.neutral else "Neutral field, so no home edge", x["home"], "Home teams have done this much better than their strength alone says, this season and in recent ones." if not r.neutral else "Neither team is at home, so home field counts for 0.", n_, span, "strong", None, SRC[league]["strength"]))
    order = ["strength", "conditions", "matchup", "player", "spot"]; raw = {k: P["betas"].get(k, 0.0) * x[k] for k in JOINT[league]}; rows, zero = [k for k in raw if abs(raw[k]) >= .05], []
    for G in ASKED:
        k = next((k for k in G if k in x and abs(x[k]) >= (.3 if "travel" in k or k == "qb_up" else 2 if k == "rest" else 1e-9) and k not in rows and describe(k, league, e, r, x, f, S, nm, ev)), None)
        if k and not any(q in rows for q in G) and not (k == "familiar_fav" and "familiar_home" in rows) and len(zero) < 3: zero.append(k)
    for k in sorted(rows + zero, key=lambda k: order.index(FACTORS[k][3])):
        lab = describe(k, league, e, r, x, f, S, nm, ev); F = FT.get(k)
        if F: C.append((k, FACTORS[k][3], lab or FACTORS[k][0], raw[k] if k in rows else 0.0, None, F["n"], F["span"], F["strength"] if k in rows else "none", {**F["beat_spread"], "what": "teams this factor favored"}, sources(league, k)))
    pts, tot = core.round_chain([c[3] for c in C], x["strength"] + x["home"] + sum(raw.values()))
    lead = f"Team strength: {the(league, H if pts[0] > 0 else A)} rated {abs(pts[0]):.1f} points better than {the(league, A if pts[0] > 0 else H)}" if pts[0] else f"Team strength: {the(league, H)} and {the(league, A)} are rated even"; C[0] = (*C[0][:2], lead, *C[0][3:])      # same number in the words and in the points
    chain = [{"key": c[0], "stage": c[1], "label": c[2], "points_home": p, "evidence": c[4] or evidence(FT[c[0]], P["betas"].get(c[0], 0.0), p, league, e), "n": c[5], "span": c[6], "strength": c[7], "beat_spread": c[8], "kind": "model" if c[0] in ("strength", "home", "play_quality", "qb") else "stat", "src": c[9]} for c, p in zip(C, pts)]
    mk = e.get("market")
    sig = P["sigma"] * (P["sigma_mult"].get("bowl", 1.0) if r.bowl else P["sigma_mult"].get("final_week", 1.0) if r.final_week else 1.0); ed, side = core.edge(tot, (mk or {}).get("spread_home"))
    kq = bool(ev and (ev[0].get("key_questionable") or ev[1].get("key_questionable"))); gr, why = core.grade(league, f["n_h"], f["n_a"], bool(ev), kq, ed, P["edge_p90"], extra[:1])
    if league == "cfb" and r.bowl: unk.append("Bowl teams can lose players who sit out or change schools, and coaches who leave. That is not in this number.")
    if r.final_week: unk.append("Last week of the regular season. Teams with nothing to play for may rest starters.")
    b = next((b for b in BT.get("by_edge", []) if ed is not None and b["lo"] <= ed < b["hi"]), None); w = "" if not b else f"by {b['lo']} to {b['hi']} points" if b["hi"] < 90 else f"by {b['lo']} points or more"
    ven = dict(e["venue"])
    if f.get("elev_ft") is not None and ven.get("elev_ft") is None: ven["elev_ft"] = int(round(f["elev_ft"]))
    return {**e, "venue": ven, "market": mk, "model": {"margin_home": tot, "sigma": round(sig, 1), "p_home": round(min(.995, max(.005, core.win_prob(tot, sig))), 3), "edge_pts": ed, "edge_side": side, "grade": gr, "grade_reasons": why}, "chain": chain,
            "similar": {"what": f"Past games where this model differed from the line {w}", "w": b["w"], "l": b["l"], "p": b["p"]} if b else None, "unknowns": unk, "alerts": alerts, "players": [], **({"qb": qbs} if league == "nfl" else {})}

def demo(leagues):
    import slate
    for l in leagues:
        sl = slate.load(l)
        try: import injuries; inj = injuries.load(None, sl, (l,))
        except Exception as e: print("no injuries:", repr(e)); inj = None
        t = time.time(); G = project(l, sl, inj, None); print(f"===== {l}: {len(G)} games in {time.time() - t:.1f}s")
        for g in G:
            m, k = g["model"], g["market"] or {}; print(f"\n{g['away']['short']} at {g['home']['short']}  {g['start']}  neutral={g['neutral']}  model {m['margin_home']:+.1f} (sigma {m['sigma']}, p {m['p_home']}) line {k.get('spread_home')} {k.get('book')} edge {m['edge_pts']} {m['edge_side']} grade {m['grade']} {m['grade_reasons']}")
            for c in g["chain"]: print(f"   {c['points_home']:+5.1f} [{c['stage']}/{c['key']}/{c['strength']}] {c['label']} | {c['evidence']} {c['beat_spread'] or ''} {c['src']}")
            assert abs(sum(c["points_home"] for c in g["chain"]) - m["margin_home"]) < 1e-6; print("   ", g["similar"], g["unknowns"])

if __name__ == "__main__":
    a = sys.argv[1:] or ["demo"]
    if a[0] == "train":
        for l in a[1:] or ["nfl", "cfb"]: train(l)
    elif a[0] == "demo": demo(a[1:] or ["nfl", "cfb"])
