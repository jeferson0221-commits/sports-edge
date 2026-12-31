"""Upcoming games and results, from open files only (see collect.GROUPS). Same shape for every league."""
import os, sys, re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, collect, guard
ET = ZoneInfo("America/New_York")
DAYS = {"nba": 2, "cbb": 2, "nfl": 7, "cfb": 7}
# nflverse abbreviation -> (id used by the player files, abbreviation shown)
NFL_ID = {"ARI": 22, "ATL": 1, "BAL": 33, "BUF": 2, "CAR": 29, "CHI": 3, "CIN": 4, "CLE": 5, "DAL": 6, "DEN": 7, "DET": 8, "GB": 9, "HOU": 34, "IND": 11, "JAX": 30, "KC": 12, "LA": 14, "LAC": 24, "LV": 13, "MIA": 15, "MIN": 16,
          "NE": 17, "NO": 18, "NYG": 19, "NYJ": 20, "PHI": 21, "PIT": 23, "SEA": 26, "SF": 25, "TB": 27, "TEN": 10, "WAS": 28}
SHOW = {"WAS": "WSH", "LA": "LAR"}
ROUND = {"WC": "Wild Card round", "DIV": "Divisional round", "CON": "Conference championship", "SB": "Super Bowl"}
iso = lambda t: pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")
num = lambda x: None if x is None or pd.isna(x) else float(x)
txt = lambda x: None if x is None or (not isinstance(x, str) and pd.isna(x)) or not str(x).strip() else str(x).strip()
hexc = lambda x, d: x.lstrip("#").lower() if isinstance(x, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", x) else d
whole = lambda x: None if num(x) is None else int(num(x))
_day = {}

def season(league, now=None):
    n = now or datetime.now(ET); return n.year + (n.month >= 10) if league in ("nba", "cbb") else n.year - (n.month <= 6)

def _records(rows):
    """Win-loss records counted from the finished games in the same file, so they carry the same date as the scores."""
    r = {}
    for h, a, x, y in rows:
        if x is None or y is None or x == y == 0: continue
        for t, d in ((h, x - y), (a, y - x)): q = r.setdefault(t, [0, 0, 0]); q[0 if d > 0 else 1 if d < 0 else 2] += 1
    return {t: f"{w}-{l}" + (f"-{k}" if k else "") for t, (w, l, k) in r.items()}

def _basketball(lg):
    import basketball as B
    s = B.raw(lg, season(lg), "sched", .9)
    if s is None: return [], None
    s = s.drop_duplicates("game_id"); s = s[(s.home_id > 0) & (s.away_id > 0)]
    if lg == "nba": s = s[s.home_id.between(1, 30) & s.away_id.between(1, 30)]
    done = s.status_type_completed.fillna(False).astype(bool); reg = done & s.season_type.ne(1); rec = _records(zip(s.home_id[reg], s.away_id[reg], s.home_score[reg].map(num), s.away_score[reg].map(num))); out = []
    for x, dn in zip(s.itertuples(), done):
        g = lambda k: getattr(x, k, None); day = pd.Timestamp(str(x.game_date))
        def team(p):
            r = num(g(p + "_current_rank")); return {"id": str(int(g(p + "_id"))), "abbr": txt(g(p + "_abbreviation")) or str(g(p + "_short_display_name"))[:4].upper(), "name": txt(g(p + "_display_name")), "short": txt(g(p + "_short_display_name")) or txt(g(p + "_name")),
                "color": hexc(g(p + "_color"), "444444"), "alt": hexc(g(p + "_alternate_color"), "ffffff"), "record": rec.get(g(p + "_id")), "rank": int(r) if r and r <= 25 else None, "conf": whole(g(p + "_conference_id")), "score": num(g(p + "_score")) if dn else None}
        out.append({"id": f"{lg}-{x.game_id}", "espn_id": str(x.game_id), "league": lg, "start": iso(pd.Timestamp(x.start_date)), "neutral": bool(x.neutral_site), "season_type": int(x.season_type), "week": None, "conference_game": bool(g("conference_competition")), "note": txt(g("notes_headline")),
            "tv": txt(g("broadcast")), "tbd": not bool(g("time_valid")), "status": x.status_type_name, "done": dn, "day": day.date(), "venue": {"name": txt(g("venue_full_name")), "city": txt(x.venue_address_city), "state": txt(x.venue_address_state), "indoor": True, "elev_ft": None}, "home": team("home"), "away": team("away"), "market": None})
    last = pd.to_datetime(s.game_date.astype(str))[done].max(); return out, None if pd.isna(last) else last.strftime("%Y-%m-%d")

def say_line(h, a): return lambda v: "even" if not v["spread"] else f"{h} by {v['spread']:g}" if v["spread"] > 0 else f"{a} by {-v['spread']:g}"
def _nfl(lg):
    import football as F
    y = season(lg); g = pd.read_csv(core.fetch(F.GAMES, "games.csv", .9), low_memory=False); g = g[g.season == y]; when, ver = collect.changed("games.csv"), collect.version("games.csv")
    t = pd.read_csv(core.fetch(F.NFLV + "/teams/teams_colors_logos.csv", "nfl_teams.csv", 24 * 30)).drop_duplicates("team_abbr").set_index("team_abbr"); reg = g[(g.game_type == "REG") & g.home_score.notna()]
    r = _records(zip(reg.home_team, reg.away_team, reg.home_score.map(num), reg.away_score.map(num))); out = []; now = datetime.now(timezone.utc)
    for x in g.itertuples():
        if not (isinstance(x.home_team, str) and x.home_team in NFL_ID and x.away_team in NFL_ID) or pd.isna(x.espn): continue
        tbd = not isinstance(x.gametime, str); st = pd.Timestamp(f"{x.gameday} {'13:00' if tbd else x.gametime}").tz_localize(ET); done = num(x.home_score) is not None; m = None
        if not done and st > now and num(x.spread_line) is not None:
            tot, sp = num(x.total_line), num(x.spread_line); v = {"spread": sp, "total": tot, "ml_home": whole(x.home_moneyline), "ml_away": whole(x.away_moneyline), "p": core.market_prob(whole(x.home_moneyline), whole(x.away_moneyline))}
            if tot: v.update(home_pts=(tot + sp) / 2, away_pts=(tot - sp) / 2)      # the score the line implies: this is what the 25% rule looks at, because a spread itself can be near zero
        else: v = None
        if not done and st > now and (v or f"line:{x.game_id}" in guard.S):
            hs, as_ = t.team_nick.get(x.home_team), t.team_nick.get(x.away_team); v, at, held = guard.check(f"line:{x.game_id}", v, {"home_pts": 2, "away_pts": 2, "total": 2, "p": .05}, ver, when, f"Betting line, {as_} at {hs}", say_line(hs, as_))
            m = {"book": "nflverse", "asof": at, "held": held, "spread_home": 0.0 - v["spread"], "spread_home_open": None, "total": v["total"], "total_open": None, "ml_home": v["ml_home"], "ml_away": v["ml_away"], "ml_home_open": None, "ml_away_open": None}
        def team(a, sc): return {"id": str(NFL_ID[a]), "abbr": SHOW.get(a, a), "name": t.team_name[a], "short": t.team_nick[a], "color": hexc(t.team_color[a], "444444"), "alt": hexc(t.team_color2[a], "ffffff"), "record": r.get(a), "rank": None, "conf": None, "score": num(sc)}
        neu = x.location == "Neutral"; city = (F.NFL_VENUE.get(x.stadium_id) or "").split(", ") if neu else list(next(z[1:3] for z in F.NFL_HOME[x.home_team] if y <= z[0]))
        out.append({"id": f"nfl-{int(x.espn)}", "espn_id": str(int(x.espn)), "league": lg, "start": iso(st), "neutral": neu, "season_type": 2 if x.game_type == "REG" else 3, "week": int(x.week), "conference_game": False, "note": ROUND.get(x.game_type), "tv": None, "tbd": tbd, "status": "STATUS_FINAL" if done else "STATUS_SCHEDULED",
            "done": done, "day": st.date(), "venue": {"name": txt(x.stadium), "city": city[0] or None, "state": city[1] if len(city) > 1 else None, "indoor": {"dome": True, "closed": True, "outdoors": False, "open": False}.get(x.roof), "elev_ft": None}, "home": team(x.home_team, x.home_score), "away": team(x.away_team, x.away_score), "market": m})
    last = g[g.home_score.notna()].gameday.max(); return out, last if isinstance(last, str) else None

def _cfb(lg):
    import football as F
    y = season(lg); s = pd.read_csv(core.fetch(f"{F.CFBD}/schedules/csv/cfb_schedules_{y}.csv", f"cfb_sched_{y}.csv", .9), low_memory=False); s = s[s.home_division.eq("fbs") | s.away_division.eq("fbs")]; t = F.cfb_info(y)
    done = s.home_points.notna() & s.away_points.notna(); r = _records(zip(s.home_id[done], s.away_id[done], s.home_points[done].map(num), s.away_points[done].map(num))); out = []; vt = t.dropna(subset=["venue_id"]).drop_duplicates("venue_id").set_index("venue_id")
    for x, dn in zip(s.itertuples(), done):
        st = pd.Timestamp(x.start_date).tz_convert("UTC")
        def team(i, n, sc):
            k = str(int(i)); q = t.loc[k] if k in t.index else {}; return {"id": k, "abbr": txt(q.get("abbreviation")) or n[:4].upper(), "name": " ".join(z for z in (n, txt(q.get("mascot"))) if z), "short": n, "color": hexc(q.get("color"), "444444"), "alt": hexc(q.get("alt_color"), "ffffff"), "record": r.get(i), "rank": None, "conf": None, "score": num(sc) if dn else None}
        neu = bool(x.neutral_site); v = vt.loc[x.venue_id] if x.venue_id in vt.index else (t.loc[str(int(x.home_id))] if not neu and str(int(x.home_id)) in t.index else None); p = (F.CFB_VENUE.get(x.venue) or "").split(", ")
        ven = {"name": txt(x.venue), "city": txt(v.city) if v is not None else p[0] or None, "state": txt(v.state) if v is not None else p[1] if len(p) > 1 else None, "indoor": str(v.dome) == "True" if v is not None else None, "elev_ft": None}; tbd = str(x.start_time_tbd) == "True"
        out.append({"id": f"cfb-{int(x.game_id)}", "espn_id": str(int(x.game_id)), "league": lg, "start": iso(st), "neutral": neu, "season_type": 2 if x.season_type == "regular" else 3, "week": int(x.week), "conference_game": bool(x.conference_game), "note": txt(x.notes), "tv": None, "tbd": tbd,
            "status": "STATUS_FINAL" if dn else "STATUS_SCHEDULED", "done": bool(dn), "day": st.tz_convert(ET).date(), "venue": ven, "home": team(x.home_id, x.home_team, x.home_points), "away": team(x.away_id, x.away_team, x.away_points), "market": None})
    last = max((g["day"] for g in out if g["done"]), default=None); return out, str(last) if last else None

def games(league):
    """Every game of the season in the source file: (games, date of the newest result)."""
    if league not in _day: _day[league] = {"nba": _basketball, "cbb": _basketball, "nfl": _nfl, "cfb": _cfb}[league](league)
    return _day[league]
def through(league): return games(league)[1]
def day(league, d, max_age_h=None): return [g for g in games(league)[0] if g["day"] == d]
def load(league, start=None, days=None, include_started=False):
    """Games on the board: today and the next days that have not started."""
    a = start or datetime.now(ET).date(); b = a + timedelta(days=days or DAYS[league]); now = datetime.now(timezone.utc); out = []
    for g in games(league)[0]:
        ahead = not g["done"] and g["status"] not in ("STATUS_POSTPONED", "STATUS_CANCELED") and (pd.Timestamp(g["start"]) > now or (g["tbd"] and g["day"] >= now.astimezone(ET).date()))
        if a <= g["day"] < b and g["season_type"] != 1 and g["home"]["id"] != g["away"]["id"] and (ahead or include_started): out.append({k: v for k, v in g.items() if k != "day"})
    return sorted(out, key=lambda g: (g["start"], g["id"]))

if __name__ == "__main__":
    for l in DAYS:
        s = load(l); m = [g for g in s if g["market"]]; print(f"\n{l}: {len(s)} games ahead, {len(m)} with a line, results through {through(l)}")
        for g in s[:4]: print("  ", g["id"], g["start"], g["away"]["short"], g["away"]["record"], "at", g["home"]["short"], g["home"]["record"], "|", g["venue"]["name"], g["venue"]["city"], g["venue"]["state"], "|", g["note"], "|", g["market"] and (g["market"]["spread_home"], g["market"]["total"], g["market"]["asof"]))
