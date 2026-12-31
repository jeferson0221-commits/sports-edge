"""Every download goes through here. A file is only accepted after it passes its checks. If a site is down, or the file looks wrong,
the last good copy stays in use and the app says so. work/ holds the copies (GitHub keeps it between runs), state/sources.json remembers
what the last good copy looked like, so a shrunken file is caught even when work/ is empty."""
import functools, hashlib, json, os, re, threading, time
from datetime import datetime, timezone
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK, STATE = os.path.join(ROOT, "work"), os.path.join(ROOT, "state")
os.makedirs(WORK, exist_ok=True); os.makedirs(STATE, exist_ok=True)
LIMIT = 0.25                                             # a file that loses more than this share of its rows or results is refused
AGENT = {"User-Agent": "Mozilla/5.0 (scheduled data reader)"}      # generic on purpose: nothing about the owner is sent
now = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")

SDV, NFLV, CFBR = "https://github.com/sportsdataverse/sportsdataverse-data", "https://github.com/nflverse/nflverse-data", "https://github.com/sportsdataverse/cfbfastR-data"
CC = "CC BY 4.0"
# id -> what the app shows on its Data page. "often" is what we have seen the publisher do, not a promise.
GROUPS = {
    "sdv-nba": {"name": "SportsDataverse: NBA", "what": "NBA schedule, scores and box scores, first collected from ESPN", "url": SDV, "license": CC, "often": "about once a day, in the morning", "leagues": ["nba"]},
    "sdv-cbb": {"name": "SportsDataverse: college basketball", "what": "College basketball schedule, scores and box scores, first collected from ESPN", "url": SDV, "license": CC, "often": "about once a day, in the morning", "leagues": ["cbb"]},
    "nflverse": {"name": "nflverse", "what": "NFL schedule, scores, betting lines, game reports, rosters and player statistics", "url": NFLV, "license": CC, "often": "several times a day in season", "leagues": ["nfl"]},
    "cfbfastr": {"name": "SportsDataverse: college football (cfbfastR)", "what": "College football schedule, scores and plays, first collected from CollegeFootballData and ESPN", "url": CFBR, "license": CC, "often": "about once a day in December and January", "leagues": ["cfb"]},
    "nws": {"name": "US National Weather Service", "what": "Hourly forecasts for outdoor NFL stadiums, and arena heights", "url": "https://www.weather.gov", "license": "US government work", "often": "hourly", "leagues": ["nfl"]},
    "places": {"name": "US Cities Database and airportsdata", "what": "City and airport coordinates for travel distances", "url": "https://github.com/kelvins/US-Cities-Database", "license": "MIT", "often": "rarely", "leagues": []},
}
STATUS = {"STATUS_SCHEDULED", "STATUS_FINAL", "STATUS_IN_PROGRESS", "STATUS_HALFTIME", "STATUS_END_PERIOD", "STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_DELAYED", "STATUS_FORFEIT", "STATUS_UNCONTESTED", "STATUS_SUSPENDED", "STATUS_ABANDONED"}
NFL_TEAMS = set("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS OAK SD STL".split())
SCHED = ["game_id", "game_date", "start_date", "home_id", "away_id", "home_score", "away_score", "neutral_site", "season_type", "status_type_name", "status_type_completed", "venue_address_city", "venue_address_state", "home_short_display_name", "away_short_display_name"]
TBOX = ["game_id", "team_id", "opponent_team_id", "field_goals_attempted", "three_point_field_goals_attempted", "offensive_rebounds", "total_turnovers"]
# file name pattern -> (group, needed columns, fewest rows, column that says a game is finished, {column: words we know})
CHECKS = [
    (r"^nba_sched_", "sdv-nba", SCHED, 1000, "status_type_completed", {"status_type_name": STATUS}),
    (r"^cbb_sched_", "sdv-cbb", SCHED + ["home_conference_id", "away_conference_id"], 4000, "status_type_completed", {"status_type_name": STATUS}),
    (r"^nba_tbox_", "sdv-nba", TBOX, 1, None, {}), (r"^cbb_tbox_", "sdv-cbb", TBOX, 1, None, {}),
    (r"^nba_pbox", "sdv-nba", ["game_id", "game_date", "athlete_id", "athlete_display_name", "team_id", "minutes", "points", "did_not_play", "home_away", "team_score", "opponent_team_score"], 1, None, {}),
    (r"^nba_subs_|^nba_lines_|^inj_nba", "sdv-nba", [], 1, None, {}), (r"^cbb_lines_", "sdv-cbb", [], 1, None, {}),
    (r"^games\.csv$", "nflverse", ["game_id", "season", "game_type", "week", "gameday", "gametime", "away_team", "home_team", "away_score", "home_score", "result", "location", "spread_line", "total_line", "home_moneyline", "away_moneyline", "roof", "espn", "stadium_id", "stadium", "home_qb_id", "away_qb_id"], 7000, "home_score", {"home_team": NFL_TEAMS, "game_type": {"REG", "WC", "DIV", "CON", "SB"}, "location": {"Home", "Neutral"}}),
    (r"^inj_nfl_rep_", "nflverse", ["week", "team", "gsis_id", "report_status", "report_primary_injury", "practice_primary_injury"], 1, None, {"report_status": {"Out", "Doubtful", "Questionable", "Probable", "Note"}}),
    (r"^inj_nfl_rost_", "nflverse", ["week", "team", "gsis_id", "full_name", "position", "status", "status_description_abbr"], 1500, None, {"status": {"ACT", "INA", "RES", "DEV", "CUT", "PUP", "RSN", "RSR", "RET", "EXE", "SUS", "TRC", "TRD", "TRT", "NWT", "UFA", "RFA", "RSN", "E14", "NON", "PRA"}}),
    (r"^inj_nfl_snap_", "nflverse", ["game_id", "pfr_player_id", "player", "position", "team", "opponent", "offense_pct", "defense_pct"], 1, None, {}),
    (r"^inj_nfl_stat_", "nflverse", ["game_id", "player_id", "passing_yards", "attempts", "rushing_yards", "receiving_yards"], 1, None, {}),
    (r"^inj_nfl_players", "nflverse", ["gsis_id", "pfr_id", "espn_id", "display_name", "position", "latest_team"], 10000, None, {}),
    (r"^nfl_teams", "nflverse", ["team_abbr", "team_name", "team_nick", "team_color", "team_color2"], 32, None, {}),
    (r"^nfl_depth|^fb_nfl_", "nflverse", [], 1, None, {}),
    (r"^cfb_sched_", "cfbfastr", ["game_id", "season", "week", "season_type", "start_date", "completed", "neutral_site", "conference_game", "home_id", "home_team", "home_division", "home_points", "away_id", "away_team", "away_division", "away_points", "venue_id", "venue", "notes"], 500, "home_points", {"home_division": {"fbs", "fcs", "ii", "iii"}, "season_type": {"regular", "postseason"}}),
    (r"^cfb_ti_", "cfbfastr", ["team_id", "school", "abbreviation", "color", "alt_color", "city", "state", "timezone", "latitude", "longitude", "elevation", "dome", "venue_id"], 130, None, {}),
    (r"^fb_cfb_", "cfbfastr", [], 1, None, {}),
    (r"^wx_", "nws", [], 0, None, {}), (r"^(us_cities|airports|heights)", "places", [], 1, None, {}),
]
PART = ("nba_subs_", "nba_pbp", "cbb_pbp", "fb_", "nfl_depth", "nba_lines", "cbb_lines")                   # tables we cut out of bigger files: their date is ours, not the publisher's
LOCK = threading.RLock()                                 # training downloads several files at once: only one may write the notes at a time
def one_at_a_time(f):
    @functools.wraps(f)
    def g(*a, **k):
        with LOCK: return f(*a, **k)
    return g
class Refused(Exception): "The file arrived but does not look right."

def load(name, d):
    try: return json.load(open(os.path.join(STATE, name)))
    except (OSError, ValueError): return d
KNOWN = load("sources.json", {})                         # file -> what its last good copy looked like
SEEN = {}                                                # file -> what happened in this run
_meta = os.path.join(WORK, "meta.json")
try: META = json.load(open(_meta))
except (OSError, ValueError): META = {}

def rule(name): return next((r for r in CHECKS if re.search(r[0], name)), (None, None, [], 0, None, {}))
def frame(path, cols=None):
    import pandas as pd
    return pd.read_parquet(path) if ".parquet" in os.path.basename(path) else pd.read_csv(path, low_memory=False)

def inspect(name, path):
    """Raises Refused when the file is not what we expect. Returns its measurements."""
    import pandas as pd
    _, group, need, least, fin, words = rule(name); out = {"bytes": os.path.getsize(path)}
    if path_is(name, ".json"):
        try: json.load(open(path))
        except ValueError: raise Refused("it is not readable data any more")
        return out
    try: d = frame(path)
    except Exception as e: raise Refused("it could not be opened as a table") from e
    lost = [c for c in need if c not in d]
    if lost: raise Refused(f"it no longer has the column {lost[0]}" + (f" and {len(lost) - 1} more" if len(lost) > 1 else ""))
    out["rows"] = len(d)
    if len(d) < least: raise Refused(f"it has only {len(d)} rows")
    for c, known in words.items():
        v = d[c].dropna().astype(str); odd = v[~v.isin(known)]
        if len(v) and len(odd) > 0.02 * len(v): raise Refused(f"it uses words we do not know in {c}, such as {str(odd.iloc[0])[:30]!r}")
    if fin: out["finished"] = int(d[fin].fillna(False).astype(bool).sum()) if fin == "status_type_completed" else int(pd.to_numeric(d[fin], errors="coerce").notna().sum())
    sc = next((c for c in ("home_score", "home_points") if fin and c in d), None); old = KNOWN.get(name) or {}
    if sc:                                               # scores that make no sense: a changed column would poison every rating
        v = pd.to_numeric(d[sc], errors="coerce"); v = v[v > 0]
        if len(v) and (v.max() > 250 or v.min() < 0): raise Refused(f"it has a score of {v.max():g}")
        if len(v): out["average_score"] = round(float(v.mean()), 2)
        if old.get("average_score") and len(v) and abs(out["average_score"] / old["average_score"] - 1) > LIMIT: raise Refused(f"its average score moved from {old['average_score']} to {out['average_score']}")
    for k, what in (("rows", "rows"), ("finished", "finished games")):
        if old.get(k) and out.get(k) is not None and out[k] < (1 - LIMIT) * old[k]: raise Refused(f"it lost {round(100 * (1 - out[k] / old[k]))}% of its {what}")
    return out
def path_is(name, ext): return name.endswith(ext)

def note(name, state, why=None):
    m = META.get(name, {}); SEEN[name] = {"state": state, "why": why, "checked": m.get("checked"), "changed": m.get("changed")}
@one_at_a_time
def _save():
    with open(_meta + ".tmp", "w") as f: json.dump(META, f)
    os.replace(_meta + ".tmp", _meta)
def _human(e):
    if isinstance(e, Refused): return str(e)
    c = getattr(getattr(e, "response", None), "status_code", None)
    if c in (401, 403, 451): return f"the site refused us (code {c})"
    return f"the site answered with an error (code {c})" if c else "the site did not answer"

@one_at_a_time
def accept(name, tmp, extra=None):
    """Check a freshly downloaded file and swap it in."""
    m = inspect(name, tmp); sha = hashlib.sha256(open(tmp, "rb").read()).hexdigest()[:16]; p = os.path.join(WORK, name); old = META.get(name, {})
    os.replace(tmp, p); META[name] = {**(extra or {}), "checked": now(), "sha": sha, "changed": old.get("changed") if old.get("sha") == sha else ((extra or {}).get("modified") or now())}
    remember(name, m); _save()

@one_at_a_time
def remember(name, m=None):
    """Write down what a good copy looks like, for the next comparison."""
    if rule(name)[1] in ("nws", None) or (m is None and name in KNOWN): return
    KNOWN[name] = {k: v for k, v in (m or inspect(name, os.path.join(WORK, name))).items() if k != "bytes"}; finish()

def fetch(url, name, max_age_h=6, tries=3):
    """Path of a good copy of the file, or None when the site says it does not exist. Asks the site at most once per max_age_h, and only downloads when the file changed."""
    p = os.path.join(WORK, name); have = os.path.exists(p); m = META.get(name, {}); last = m.get("t") or (os.path.getmtime(p) if have else 0)
    if have and name in SEEN: return p
    if have and (time.time() - last) / 3600 < max_age_h: remember(name); note(name, "ok"); return p
    err = None
    for i in range(tries):
        try:
            h = dict(AGENT)
            if have and m.get("etag"): h["If-None-Match"] = m["etag"]
            with requests.get(url, timeout=(20, 120), stream=True, headers=h) as r:
                if r.status_code == 304: META[name] = {**m, "checked": now(), "t": time.time()}; _save(); note(name, "ok"); return p
                if r.status_code == 404:
                    if have: raise Refused("the file has disappeared from the site")
                    note(name, "none", "not published yet"); return None
                r.raise_for_status(); tmp = f"{p}.{os.getpid()}-{threading.get_ident()}.part"; lm = r.headers.get("Last-Modified")
                with open(tmp, "wb") as f:
                    for c in r.iter_content(1 << 20): f.write(c)
            mod = datetime.strptime(lm, "%a, %d %b %Y %H:%M:%S %Z").strftime("%Y-%m-%dT%H:%MZ") if lm else None
            try: accept(name, tmp, {"etag": r.headers.get("ETag"), "modified": mod, "t": time.time()})
            except Refused:
                keep = os.path.join(WORK, "refused"); os.makedirs(keep, exist_ok=True); os.replace(tmp, os.path.join(keep, name)); raise
            note(name, "ok"); return p
        except Refused as e: err = e; break              # asking again will not change a bad file
        except requests.RequestException as e:
            err = e
            if getattr(e.response, "status_code", None) in (401, 403, 451): break       # a refusal is an answer: we do not try to get around it
            if i + 1 < tries: time.sleep(2 ** (i + 1))
    why = _human(err); note(name, "failed", why); print(f"SOURCE {name}: {why}." + (" Using the last good copy." if have else ""))
    if have: return p
    raise RuntimeError(f"{name}: {why}")

def table(name, max_age_h, make, url=""):
    """Same promise for tables we build ourselves from part of a large file (we read only the columns we need)."""
    import pandas as pd
    p = os.path.join(WORK, name); have = os.path.exists(p); m = META.get(name, {}); last = m.get("t") or (os.path.getmtime(p) if have else 0)
    if have and (name in SEEN or (time.time() - last) / 3600 < max_age_h):
        if name not in SEEN: note(name, "ok")
        return pd.read_parquet(p)
    try:
        d = make(); tmp = p + f".{os.getpid()}.part"; d.to_parquet(tmp); accept(name, tmp, {"t": time.time()}); note(name, "ok"); return d
    except Exception as e:
        why = _human(e) if isinstance(e, (Refused, requests.RequestException)) else f"it could not be read ({type(e).__name__})"; note(name, "failed", why); print(f"SOURCE {name}: {why}." + (" Using the last good copy." if have else ""))
        if have: return pd.read_parquet(p)
        raise RuntimeError(f"{name}: {why}") from e

def changed(name): return (SEEN.get(name) or META.get(name) or {}).get("changed")
def version(name): return (META.get(name) or {}).get("sha")

def report(old=()):
    """One row per publisher, for the app. A source we did not need in this run keeps its old row."""
    before = {r["id"]: r for r in old}; out = []
    for i, g in GROUPS.items():
        f = {n: s for n, s in SEEN.items() if rule(n)[1] == i and not re.search(r"_(20[01]\d|202[0-4])\.", n)}; bad = {n: s for n, s in f.items() if s["state"] == "failed"}; b = before.get(i, {}); r = {"id": i, **g}
        if not f: out.append({**r, **{k: b.get(k) for k in ("state", "checked", "changed", "why")}, "state": b.get("state") or "unused"}); continue
        ok = [s for s in f.values() if s["state"] == "ok"]
        r["state"] = "failed" if bad else "ok"; r["checked"] = max((s["checked"] or now() for s in ok), default=None) if not bad else (b.get("checked") if b.get("state") == "ok" or b.get("checked") else min((s["checked"] for s in bad.values() if s["checked"]), default=None))
        r["changed"] = max((s["changed"] for n, s in f.items() if s["state"] == "ok" and s["changed"] and not n.startswith(PART)), default=b.get("changed")); r["why"] = f"{len(bad)} of {len(f)} files: {next(iter(bad.values()))['why']}" if bad else None
        out.append(r)
    return out
@one_at_a_time
def finish():
    with open(os.path.join(STATE, "sources.json"), "w") as f: json.dump(KNOWN, f, indent=0, sort_keys=True)
