"""One run: open files -> projections -> answers -> log and grade -> brief -> JSON for the app. No AI, no keys, no personal data.
Usage: python3 pipeline/daily.py            (writes site/data/*.json and state/*.json)
If a league cannot be updated, its last good numbers stay on the board with their old date. A logged prediction never changes after the game starts."""
import sys, os, re, json, time, traceback
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")           # one thread is far faster on a shared machine
from collections import defaultdict
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, collect, guard, slate as S
LEAGUES = ["nba", "cbb", "nfl", "cfb"]
NAME = {"nba": "NBA", "cbb": "college basketball", "nfl": "NFL", "cfb": "college football"}
STAGE = ["strength", "conditions", "matchup", "player", "spot", "context"]
# Our own sentences only. "lock" is matched in lower case alone, so a player or place named Lock is fine.
BANNED = re.compile(r"\b(a lock|locks?|(?i:guaranteed|can'?t lose|can'?t miss|sure thing|best bet|slam dunk|free money|must[- ]bet))\b")
def ours(g): return " ".join([c["label"] + " " + c["evidence"] for c in g["chain"]] + g["model"]["grade_reasons"] + (g.get("unknowns") or []) + [x["text"] for x in g.get("alerts") or []] + [x for q in g.get("qa") or [] for x in [q["q"], *q["a"]]])
ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
pts = lambda x: f"{abs(x):.1f} point{'' if abs(round(x, 1)) == 1 else 's'}"
def wlp(b): return b["w"], b["l"], b.get("p", 0)
def rate(b): return None if not b or b["w"] + b["l"] == 0 else b["w"] / (b["w"] + b["l"])
def spread_txt(g, side="home"):
    s = g["market"]["spread_home"] * (1 if side == "home" else -1); return "even" if s == 0 else f"{s:+g}"

# ---------- checks: a game that fails is left off the board, never patched ----------
def check(g):
    m = g["model"]; bad = []
    if round(sum(c["points_home"] for c in g["chain"]), 1) != round(m["margin_home"], 1): bad.append("chain does not add up")
    if not 0 < m["p_home"] < 1: bad.append("win chance out of range")
    if (m["p_home"] - 0.5) * m["margin_home"] < -1e-6: bad.append("win chance and margin disagree")
    e, side = core.edge(m["margin_home"], (g.get("market") or {}).get("spread_home"))
    if (e or 0) != (m["edge_pts"] or 0) or side != m["edge_side"]: bad.append("edge does not match line")
    if BANNED.search(ours(g)): bad.append("hype word")
    return bad

# ---------- one-tap answers: plain sentences, every number already in the game record ----------
PRO = ("nba", "nfl")
def T(g, t, cap=False):                                   # "the Hawks" but "Syracuse"
    s = ("the " if g["league"] in PRO else "") + t["short"]; return s[0].upper() + s[1:] if cap and g["league"] in PRO else s
def be(g): return "are" if g["league"] in PRO else "is"
def an(n): return f"an {n}%" if str(n)[0] == "8" or n in (11, 18) else f"a {n}%"
def margin_txt(g, x):                                     # x: margin for the home side
    return "it even" if abs(x) < .05 else f"{T(g, g['home'] if x > 0 else g['away'])} by {pts(x)}"
def low(s): return s[:1].lower() + s[1:] if s[:4] in ("Game", "Play") else s       # labels start with team names, so leave them alone
def off(x): return "about level with" if abs(round(x)) < 1 else f"{abs(x):.0f}% {'below' if x < 0 else 'above'}"
def helped(c, g): return g["home"] if c["points_home"] > 0 else g["away"]
def qa(g, players, facts):
    H, A, m, mk, ch = g["home"], g["away"], g["model"], g.get("market"), [{**c, "label": re.sub(r"\. [^.]* has few throws on record\.?$", "", c["label"])} for c in g["chain"]]
    win, lose, big = (H, A, 1) if m["margin_home"] >= 0 else (A, H, -1); out = []
    src = lambda cs: sorted({s for c in cs for s in c.get("src", [])})
    st = [c for c in ch if c["stage"] == "strength" and c["key"] != "home"]; rest = [c for c in ch if c["stage"] != "strength" or c["key"] == "home"]
    gap = sum(c["points_home"] for c in st) * big; other = sum(c["points_home"] for c in rest) * big
    top = sorted((c for c in rest if c["points_home"]), key=lambda c: -abs(c["points_home"]))[:2]
    # 1. why this number
    if mk and mk["spread_home"] is not None and mk["spread_home"] != 0:
        fav, dog, sp = (H, A, -mk["spread_home"]) if mk["spread_home"] < 0 else (A, H, mk["spread_home"])
        s = 1 if fav is H else -1; fg = sum(c["points_home"] for c in st) * s; fo = sum(c["points_home"] for c in rest) * s
        a = [f"{T(g, fav, 1)} {be(g)} favored by {sp:g} in the betting line.",
             f"On team strength alone we rate {T(g, fav if fg >= 0 else dog)} {pts(fg)} better." if abs(fg) >= .05 else "On team strength alone we have them level.",
             f"Everything else moves our number {pts(fo)} toward {T(g, fav if fo >= 0 else dog)}." if round(fo, 1) else "Nothing else moves our number."]
        if top: a.append("The biggest " + ("pieces: " if len(top) > 1 else "piece: ") + ", and ".join(f"{low(c['label'])} ({pts(c['points_home'])} for {T(g, helped(c, g))})" for c in top) + ".")
        left = round(sp - m["margin_home"] * s, 1); ours_ = m["margin_home"] * s
        a.append(f"That gets us to {margin_txt(g, m['margin_home'])}" + (", the same as the line." if abs(left) < .05 else f". We have the other side ahead, {pts(left)} away from the line." if ours_ <= -.05 else f", so {pts(left)} of the line is not explained by our factors." if left > 0 else f", which is {pts(left)} more than the line."))
        if any(x.get("src") and "quarterback" in x["text"].lower() for x in g.get("alerts") or []): a[-1] += " Quarterback news may explain part of the gap. Read the note at the top of this page."
        q = f"Why {be(g)} {T(g, fav)} favored when we rate {T(g, dog)} higher?" if fg < -.05 else f"Why {be(g)} {T(g, fav)} favored by more than the talent gap?" if sp > fg else f"Why {be(g)} {T(g, fav)} favored by only {sp:g}?"
        out.append({"q": q, "a": a[:5], "src": src(st + top) + ["odds"]})
    else:
        a = ["There is no betting line for this game yet." if g["league"] == "nfl" else "We have no open source for betting lines in this league, so this is our number alone.", f"On team strength we rate {T(g, win if gap >= 0 else lose)} {pts(gap)} better.",
             f"Everything else adds {pts(other)} for {T(g, win if other >= 0 else lose)}." if round(other, 1) else "Nothing else moves our number.",
             f"That makes it {margin_txt(g, m['margin_home'])}, {an(round(100 * max(m['p_home'], 1 - m['p_home'])))} win chance."]
        out.append({"q": f"Why does the model have {T(g, win)} ahead?", "a": a, "src": src(st + rest)})
    # 2. missing player
    pick = sorted((p for i in g.get("players", []) if (p := players.get(i)) and p.get("team_without") and (p["team_without"].get("gp") or 0) >= 3 and (p.get("team_with") or {}).get("gp", 0) >= 3 and not p.get("backup")),
                  key=lambda p: (p["status"]["label"] in ("Active", "Probable", "Played last game"), -(p.get("season") or {}).get("min", 0)))
    if pick:
        p = pick[0]; w, o = p["team_with"], p["team_without"]
        a = [f"With {p['name']}, the team is {w['w']}-{w['l']} with an average margin of {w['net']:+.1f}.",
             f"Without {p['name']}, the team is {o['w']}-{o['l']} with an average margin of {o['net']:+.1f}."]
        if p.get("fills_in"):
            f = p["fills_in"][0]
            if f.get("pts_with") is not None: a.append(f"{f['name']} picks up the most: {f['min_with']:.0f} minutes and {f['pts_with']:.1f} points in games {p['name']} plays, {f['min_without']:.0f} and {f['pts_without']:.1f} in games {p['name']} misses.")
        few = min(w["gp"], o["gp"])
        if few < 20: a.append(f"One side of that is only {few} games, so treat it as a weak signal. Opponents and other injuries also differ.")
        out.append({"q": f"What happens to {T(g, H if str(p['team_id']) == H['id'] else A)} when {p['name']} misses games?", "a": a, "src": ["box"]})
    # 3. return from injury
    ret = [p for i in g.get("players", []) if (p := players.get(i)) and p.get("return_curve") and p["return_curve"].get("points") and p["status"]["label"] not in ("Active", "Played last game")]
    if ret:
        p = sorted(ret, key=lambda p: -(p.get("season") or {}).get("min", 0))[0]; c = p["return_curve"]; k = c["points"]
        a = [f"We looked at {low(c['what'])}.", f"In the first game back, production was {off(k[0]['production_pct'])} the player's own average ({k[0]['n']:,} returns)."]
        if len(k) >= 3: a.append(f"By the third game back it was {off(k[2]['production_pct'])} average.")
        if p.get("own_return") and p["own_return"][0]["n"] >= 5: a.append(f"{p['name']}'s own past returns: {off(p['own_return'][0]['production_pct'])} average in the first game back, from {p['own_return'][0]['n']} returns. That is a small sample.")
        d = (p["status"].get("detail") or "").strip().rstrip("."); a.append(f"{p['name']} d{d[1:]}." if g["league"] == "nba" and d.startswith("Did") else f"{p['name']} is listed as {p['status']['label'].lower()}" + (f": {d[:1].lower() + d[1:]}." if d else "."))
        out.append({"q": f"How does {p['name']} usually play in the first game back after {(p.get('return_curve') or {}).get('after') or 'missed games'}?", "a": a[:5], "src": ["box", "inj"]})
    # 4. rest and travel
    cond = [c for c in ch if c["stage"] == "conditions" and c["key"] != "home"]; tot = sum(c["points_home"] for c in cond)
    if cond:
        a = [f"{c['label']}: " + (f"worth {pts(c['points_home'])} to {T(g, helped(c, g))}." if c["points_home"] else "no points, because the difference is too small to matter." if c["strength"] != "none" else "no points, because the history is too weak to count it.") for c in sorted(cond, key=lambda c: -abs(c["points_home"]))[:3]]
        a.append(f"All conditions together: {pts(tot)} toward {T(g, H if tot > 0 else A)}." if round(tot, 1) else "All conditions together: no advantage either way.")
        big_c = max(cond, key=lambda c: abs(c["points_home"]))
        if big_c.get("n"): a.append(f"The main estimate comes from {big_c['n']:,} past games ({big_c['span']}).")
    else: a = ["Nothing on rest, travel, altitude or weather is big enough to move this number.", "We test these on past seasons, and most are worth less than a point or two when they do apply.", "So we add no points to either side."]
    out.append({"q": "Who has the rest or travel advantage, and what is it worth?", "a": a, "src": src(cond)})
    # 5. underdog
    if mk and mk["spread_home"]:
        dog, fav, sp, s = (A, H, -mk["spread_home"], -1) if mk["spread_home"] < 0 else (H, A, mk["spread_home"], 1)
        lean = m["margin_home"] * s + sp > 0                      # does our margin put the underdog inside the number?
        forit = sorted((c for c in ch if c["points_home"] * s < 0), key=lambda c: c["points_home"] * s)[:1]; own = sorted((c for c in ch if c["points_home"] * s > 0), key=lambda c: -c["points_home"] * s)[:1]
        a = [f"{T(g, dog, 1)} must lose by fewer than {sp:g}, or win.", f"Our projection has {margin_txt(g, m['margin_home'])}" + (", exactly on the line." if not m["edge_pts"] else ", which would be enough." if lean else ", which would not be enough.")]
        if own: a.append(f"What helps them most: {low(own[0]['label'])} ({pts(own[0]['points_home'])}).")
        if forit: a.append(f"What they must overcome: {low(forit[0]['label'])} ({pts(forit[0]['points_home'])} against them).")
        sim = g.get("similar"); r = rate(sim)
        if r is not None:
            n = sim["w"] + sim["l"]; coin = abs(r - .5) * 2 * n ** .5 < 2
            a.append(f"The betting line has been more accurate than our model. With gaps this size, the side our model preferred covered {round(100 * r)}% of the time ({sim['w']:,}-{sim['l']:,})" + (", which is about a coin flip." if coin else "."))
        out.append({"q": f"What would have to be true for {T(g, dog)} to cover?", "a": a[:5], "src": ["model", "odds"]})
    else:                                                       # no line, or an even one: talk about winning instead
        s = -1 if win is H else 1; p = min(m["p_home"], 1 - m["p_home"])
        own = sorted((c for c in ch if c["points_home"] * s > 0), key=lambda c: -c["points_home"] * s)[:1]; ag = sorted((c for c in ch if c["points_home"] * s < 0), key=lambda c: c["points_home"] * s)[:1]
        a = [f"We give {T(g, lose)} about {an(round(100 * p))} chance to win."]
        if own: a.append(f"What helps them most: {low(own[0]['label'])} ({pts(own[0]['points_home'])}).")
        if ag: a.append(f"What they must overcome: {low(ag[0]['label'])} ({pts(ag[0]['points_home'])} against them).")
        a.append(f"Single games swing a lot. Our typical miss is about {round(m['sigma'] * .8)} points.")
        out.append({"q": f"What would have to be true for {T(g, lose)} to win?", "a": a, "src": ["model"]})
    if g["league"] == "nba" and len(out) < 5: out.append({"q": "Are injuries in this number?", "a": ["No. The open files have no NBA injury list, so we leave injuries out.", "A star who sits out can move an NBA game by several points.", "Check the official NBA injury report before the game."], "src": ["model"]})
    if g["league"] not in PRO:
        out.append({"q": "Are injuries in this number?", "a": ["No. College leagues have no reliable open injury list, so we leave injuries out.", "If a key player is out, the betting line may know it and our number will not.", "Check the school's own announcements before the game."], "src": ["model"]})
    return out

gm = lambda k: f"{k} game" + ("" if k == 1 else "s")
def player_qa(p, names={}):
    """Same rules as qa(): short sentences, only numbers already in the player's record."""
    out = []; w, o = p.get("team_with") or {}, p.get("team_without") or {}; c, T = p.get("return_curve"), p.get("tonight"); n = p["name"]
    st, inj = p["status"], sorted(p.get("injuries") or [], key=lambda i: i["from"], reverse=True); lab, day = st["label"], lambda d: f"{datetime.fromisoformat(d[:10]):%B} {int(d[8:10])}, {d[:4]}"
    listed = "the NFL game reports and rosters that nflverse publishes"
    a = [{"Active": f"{n} is not listed as out or in doubt.", "Traded": f"{n} was traded."}.get(lab, f"{n} is listed as {lab.lower()}.")]
    d = (st.get("detail") or "").strip()
    if d and lab != "Traded": a.append(d if d.endswith(".") else d + ".")
    if lab in ("Questionable", "Day-To-Day", "Doubtful", "Probable"): a.append("That can change up to the start, so check the latest report before the game.")
    a.append(f"This comes from {listed}" + (f", dated {day(st['updated'])}." if st.get("updated") else "."))
    if p["league"] == "nba": a = ["We don't know. The open files have no NBA injury list.", d, "Check the official NBA injury report before the game."]
    out.append({"q": f"Is {n} expected to play?", "a": a, "src": [st.get("src") or "inj"]})
    if inj:
        k = inj[0]; part = k.get("part"); why = f" ({part})" if part and part != "unknown" else ""; tot = sum(i["missed"] for i in inj)
        a = [(f"{n} has missed {gm(k['missed'])}{' in a row' if k['missed'] > 1 else ''} since {day(k['from'])}{why}." if not k.get("to") else f"The latest absence was {gm(k['missed'])}, starting {day(k['from'])}{why}."),
             f"In the data we have, {n} has missed {'about ' if any(i.get('approx') for i in inj) else ''}{gm(tot)} over {len(inj)} separate stretch{'es' if len(inj) != 1 else ''} since {inj[-1]['from'][:4]}."]
        if p.get("recurring"): a.append(f"The {p['recurring']['part']} shows up {p['recurring']['times']} separate times.")
        if p.get("usual_absence") and lab not in ("Active", "Traded"): u = p["usual_absence"]; a.append(f"The usual absence is {gm(u['median_games'])} ({low(u['what'])}, {u['n']:,} cases).")
        if any(i.get("part") in (None, "unknown") for i in inj): a.append("Some absences have no reason in the data, so they may not all be injuries.")
        out.append({"q": f"What has {n} missed time with?", "a": a[:5], "src": sorted({i["src"] for i in inj})})
    if T:
        a = [f"The season average is {T['avg']:.1f} {T['stat']}. We expect {T['exp']:.1f}" + ("." if p["status"]["label"] == "Active" else f" if {n} plays.")]
        a += [f"{x['label']}: {x['delta']:+.1f}." for x in sorted(T.get("why") or [], key=lambda x: -abs(x["delta"]))[:3] if x["delta"]] or ["Nothing about this game moves us off the average."]
        a.append(f"The usual range is {T['lo']:.0f} to {T['hi']:.0f}, so one game can land far from the estimate."); out.append({"q": f"What should I expect from {n} next game?", "a": a, "src": ["box", "model"]})
    if c and c.get("points"):
        k = c["points"]; f = lambda x: off(x['production_pct']) + " average"
        a = [f"For {low(c['what'])}, the first game back is {f(k[0])} ({k[0]['n']:,} returns)."] + ([f"By the third game back it is {f(k[2])}."] if len(k) > 2 else [])
        r = p.get("own_return")
        a.append(f"{n}'s own first games back were {f(r[0])} over {r[0]['n']} returns. That is a small sample." if r and r[0]["n"] >= 5 else f"{n} has too few past returns to compare with."); out.append({"q": f"How does {n} usually play in the first game back after {c.get('after') or 'missed games'}?", "a": a, "src": ["box", "inj"]})
    if w.get("gp") and o.get("gp"):
        a = [f"The team is {w['w']}-{w['l']} when {n} plays, by an average margin of {w['net']:+.1f}.", f"The team is {o['w']}-{o['l']} when {n} misses, by an average margin of {o['net']:+.1f}."]
        if p.get("fills_in"):
            f = p["fills_in"][0]; a.append(f"{f['name']} gains the most time, from {f['min_with']:.0f} to {f['min_without']:.0f} minutes.")
        few = min(w["gp"], o["gp"])
        if few < 20: a.append(f"One side of that is only {few} game{'s' if few != 1 else ''}, so this is a weak signal.")
        out.append({"q": f"What happens to the team when {n} misses games?", "a": a, "src": ["box"]})
    sp = p.get("splits") or {}; h, v = sp.get("home") or {}, sp.get("away") or {}; u = next((k for k in ("pts", "pass_yds", "rush_yds", "rec_yds") if h.get(k) is not None and v.get(k) is not None), None)
    U = {"pts": "points", "pass_yds": "passing yards", "rush_yds": "rushing yards", "rec_yds": "receiving yards"}
    if u and h.get("gp") and v.get("gp"):
        d = h[u] - v[u]; a = [f"{n} averages {h[u]:.1f} {U[u]} at home ({gm(h['gp'])}) and {v[u]:.1f} away ({gm(v['gp'])}).", f"That is {abs(d):.1f} more {'at home' if d > 0 else 'on the road'}." if abs(d) >= .05 else "That is no difference."]
        b = sp.get("rest0") or {}
        if b.get(u) is not None and b.get("gp"): a.append(f"With no rest days the average is {b[u]:.1f} over {b['gp']} game{'s' if b['gp'] != 1 else ''}.")
        if min(h["gp"], v["gp"]) < 20: a.append("These are small samples, so treat the gap as a weak signal.")
        out.append({"q": f"Is {n} better at home or on the road?", "a": a, "src": ["box"]})
    o = p.get("vs_opp") or {}; k = next((k for k in U if o.get(k) is not None), None)
    if k and o.get("gp") and (p.get("season") or {}).get(k) is not None:
        out.append({"q": f"How does {n} do against {names.get((p['league'], o['opp']), o['opp'])}?", "a": [f"{n} averages {o[k]:.1f} {U[k]} in {gm(o['gp'])} against {names.get((p['league'], o['opp']), o['opp'])} ({o['span']}).", f"The season average is {p['season'][k]:.1f}."] + (["Too few games to mean much. Rosters and roles change too."] if o["gp"] < 20 else []), "src": ["box"]})
    return out

def add_events(g, hits, tests):
    """Public events near the venue. Always 0.0 points: nothing we tested earned weight. About the event only, never about a player."""
    when = {"during": "same day", "day_before": "the day before it", "day_after": "the day after it"}
    d = ts(g["start"]).astimezone(S.ET).strftime("%m-%d"); key = {"12-31": "nye", "01-01": "nyd"}.get(d) or ("party_any" if any(e["city"] in ("New Orleans", "Miami", "Las Vegas", "Los Angeles") for e in hits) else None)
    t = next((t for t in tests if t["league"] == g["league"] and t["key"] == key and t["effect_pts"] is not None), None)
    for e in hits[:2]:
        ev = f"{e['note']} "
        if e["kind"] == "campus": ev += "Fewer students on campus could mean a quieter crowd. We have not measured that well enough to count it."
        elif t: ev += f"The closest test we ran ({t['label']}) moved results by {abs(t['effect_pts']):.1f} points over {t['n']:,} games, within normal luck. So it counts for nothing."
        else: ev += "We found no history strong enough to count this."
        g["chain"].append({"key": "event-" + e["id"], "stage": "context", "label": f"{e['name']} in {e['city']}" + ("" if e["kind"] == "campus" else f" ({when[e['when']]})"), "points_home": 0.0, "evidence": ev,
                           "n": None, "span": None, "strength": "none", "beat_spread": None, "kind": "stat", "src": ["event:" + e["src"]["name"] + "|" + e["src"]["url"]]})

# ---------- log ----------
VERSION = {l: (core.load_json(f"params_{l}.json") or {}).get("made") for l in LEAGUES}   # which trained model made the prediction
def add_alerts(g):
    """Plain warnings shown above the chain: sourced quarterback news (from the model), a big line move, a big gap."""
    al = g.setdefault("alerts", []); old = [x for x in al if re.search(r"as in the last (two|three|four|five|six|seven|eight|\d+) games", x["text"])]
    for x in al:
        if x not in old and x.get("src") and not x["text"].endswith("the change."): x["text"] += " Our number includes an estimate for the change."
    for x in old: al.remove(x); g["unknowns"].insert(0, x["text"])      # the new starter is not news any more, so it is a note, not a warning
    k = g.get("market") or {}; h = k.get("history") or []; a, b = h[0][1] if h else None, k.get("spread_home")
    if a is not None and b is not None and abs(b - a) >= 4: al.append({"text": f"The line has moved {pts(b - a)} toward {T(g, g['home'] if b < a else g['away'])} since we first saw it. A move that big usually means news. " + ("See the note above." if al else "Our number may not include it."), "src": None, "date": None})
    if (g["model"]["edge_pts"] or 0) >= 6: al.append({"text": f"We are {pts(g['model']['edge_pts'])} away from the betting line. When a gap is this big, our model is usually missing something.", "src": None, "date": None})

def update_log(log, games, now):
    ix = {r["id"]: r for r in log}
    for g in games:
        if ts(g["start"]) <= now: continue                      # started: never touch it
        m, mk = g["model"], g.get("market") or {}
        snap = {"at": now.strftime("%Y-%m-%dT%H:%MZ"), "margin": m["margin_home"], "p": round(m["p_home"], 4), "spread": mk.get("spread_home"), "ml": [mk.get("ml_home"), mk.get("ml_away")], "edge": m["edge_pts"], "side": m["edge_side"], "grade": m["grade"], "v": VERSION.get(g["league"])}
        r = ix.get(g["id"])
        if r is None:
            r = ix[g["id"]] = {"id": g["id"], "league": g["league"], "start": g["start"], "home": g["home"]["abbr"], "away": g["away"]["abbr"], "home_name": g["home"]["short"], "away_name": g["away"]["short"], "first": snap}
        r["start"] = g["start"]; r["final"] = snap
    return sorted(ix.values(), key=lambda r: r["start"])

def grade_log(log, now):
    """Fill in results once the open files have them. The files can lag a day or more, so we wait a long time before giving up. A result never changes afterwards."""
    need = defaultdict(list)
    for r in log:
        if "result" not in r and "void" not in r and ts(r["start"]) < now - timedelta(hours=2): need[r["league"]].append(r)
    for lg, rows in need.items():
        try: G = {g["id"]: g for g in S.games(lg)[0]}
        except Exception as e: print("RESULTS WAIT", lg, repr(e)[:200]); continue
        for r in rows:
            g = G.get(r["id"])
            if g and g["done"] and g["home"]["score"] is not None and g["away"]["score"] is not None:
                y = int(g["home"]["score"] - g["away"]["score"]); f = r["final"]
                r["result"] = {"home": int(g["home"]["score"]), "away": int(g["away"]["score"]), "margin": y, "won": (f["p"] >= 0.5) == (y > 0) if y else None,
                               "spread": core.beat(y, f["spread"], f["side"]) if f["spread"] is not None and f["side"] != "none" else None, "miss": round(abs(y - f["margin"]), 1)}
            elif g and g["status"] in ("STATUS_CANCELED", "STATUS_POSTPONED"): r["void"] = g["status"][7:].lower()
            elif now - ts(r["start"]) > timedelta(days=45): r["void"] = "no result found"
    return log

def record(log):
    """Summary of the live record only. Backtests are kept apart."""
    done = [r for r in log if "result" in r]
    def summ(rs):
        w = [r for r in rs if r["result"]["won"] is not None]; s = [r["result"]["spread"] for r in rs if r["result"]["spread"]]
        mk = [r for r in w if r["final"]["spread"]]
        return {"n": len(rs), "won": sum(r["result"]["won"] for r in w), "lost": sum(not r["result"]["won"] for r in w), "w": s.count("w"), "l": s.count("l"), "p": s.count("p"),
                "miss": round(sum(r["result"]["miss"] for r in rs) / len(rs), 1) if rs else None,
                "line_miss": round(sum(abs(r["result"]["margin"] + r["final"]["spread"]) for r in rs if r["final"]["spread"] is not None) / k, 1) if (k := sum(r["final"]["spread"] is not None for r in rs)) else None,
                "fav_won": [sum((r["final"]["spread"] < 0) == (r["result"]["margin"] > 0) for r in mk), len(mk)],
                "brier": round(sum((r["final"]["p"] - (r["result"]["margin"] > 0)) ** 2 for r in w) / len(w), 3) if w else None}
    cal = []
    for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
        b = [(max(r["final"]["p"], 1 - r["final"]["p"]), r["result"]["won"]) for r in done if r["result"]["won"] is not None]; b = [x for x in b if lo <= x[0] < lo + 0.1 + (lo == 0.9)]
        if b: cal.append({"lo": lo, "hi": round(lo + 0.1, 1), "p": round(sum(x[0] for x in b) / len(b), 3), "won": round(sum(x[1] for x in b) / len(b), 3), "n": len(b)})
    return {"since": min((r["first"]["at"] for r in log), default=None), "logged": len(log), "waiting": sum("result" not in r and "void" not in r for r in log), "void": sum("void" in r for r in log), "all": summ(done),
            "by_league": {l: summ([r for r in done if r["league"] == l]) for l in LEAGUES}, "by_grade": {x: summ([r for r in done if r["final"]["grade"] == x]) for x in "ABC"},
            "by_edge": [dict(lo=lo, hi=hi, **summ([r for r in done if r["final"]["edge"] is not None and lo <= r["final"]["edge"] < hi])) for lo, hi in ((0, 2), (2, 4), (4, 7), (7, 99))], "calibration": cal,
            "recent": [{k: r[k] for k in ("id", "league", "start", "home", "away", "home_name", "away_name", "final", "result")} for r in sorted(done, key=lambda r: r["start"], reverse=True)[:60]]}

# ---------- brief ----------
def brief(games, players, back, now, rec):
    ahead = [g for g in games if ts(g["start"]) > now] or games; soon = [g for g in ahead if ts(g["start"]) < now + timedelta(hours=30)] or ahead; cards = []
    vs = lambda g: f"{g['away']['short']} {'vs' if g['neutral'] else 'at'} {g['home']['short']}"
    ed = sorted((g for g in ([g for g in soon if g["model"]["edge_pts"]] or ahead) if g["model"]["edge_pts"]), key=lambda g: ("ABC".index(g["model"]["grade"]), -g["model"]["edge_pts"]))[:3]
    if ed:
        line = lambda g: "it even" if not g["market"]["spread_home"] else f"{T(g, g['home'] if g['market']['spread_home'] < 0 else g['away'])} by {abs(g['market']['spread_home']):g}"
        t = " ".join(f"{vs(g)}: we have {margin_txt(g, g['model']['margin_home'])}, the line has {line(g)}." for g in ed); r = rate(ed[0].get("similar"))
        t += " The betting line has been more accurate than our model" + (f", and gaps the size of the first one covered {round(100 * r)}% of the time in our backtest. Break-even is about 52.4%, so this is not a tip." if r is not None and r < .53 else ", so this is a question to ask, not a tip.")
        cards.append({"kind": "edge", "title": "Where we disagree with the line", "text": t, "games": [x["id"] for x in ed]})
    elif soon:
        g = min(soon, key=lambda g: abs(g["model"]["margin_home"])); cards.append({"kind": "edge", "title": "Closest game", "text": f"{vs(g)}: we have {margin_txt(g, g['model']['margin_home'])}. That is close to a coin flip. There is no open betting line for this league, so we cannot compare.", "games": [g["id"]]})
    def swing(stage, skip=("home",)):
        best = [(abs(c["points_home"]), g, c) for g in soon for c in g["chain"] if c["stage"] == stage and c["key"] not in skip and c["points_home"]]
        return max(best, key=lambda x: x[0], default=None)
    if x := swing("player"):
        _, g, c = x; cards.append({"kind": "injury", "title": "Biggest player swing", "text": f"{vs(g)}: {c['label']}. We count it as {pts(c['points_home'])} toward {T(g, helped(c, g))}. {c['evidence']}", "games": [g["id"]]})
    if x := swing("conditions"):
        _, g, c = x; cards.append({"kind": "travel", "title": "Biggest travel or environment spot", "text": f"{vs(g)}: {c['label']}. Worth {pts(c['points_home'])} to {T(g, helped(c, g))}. {c['evidence']}", "games": [g["id"]]})
    mv = [(abs(g["market"]["spread_home"] - g["market"]["history"][0][1]), g) for g in ahead if (g.get("market") or {}).get("history")]
    if mv and (b := max(mv, key=lambda x: x[0]))[0] >= 1.5:
        g = b[1]; k = g["market"]; o = k["history"][0][1]; to = g["home"] if k["spread_home"] < o else g["away"]
        cards.append({"kind": "line", "title": "Biggest line move", "text": f"{vs(g)}: {T(g, g['home'], 1)} went from {o:+g} when we first saw the line to {k['spread_home']:+g}. The move is {pts(b[0])} toward {T(g, to)}. It shows what the market thinks. It does not prove anything.", "games": [g["id"]]})
    a = rec["all"]; un = [g for g in soon if any("status" in w.lower() for w in g["model"]["grade_reasons"])]
    t = (f"{len(un)} game{'s have' if len(un) != 1 else ' has'} a key player whose status is not settled. Check the injury report before the game. " if un else "") + (
        f"Our live record at picking winners is {a['won']}-{a['lost']} over {a['n']} graded game{'s' if a['n'] != 1 else ''}." if a["n"] else "Our live record starts now, so there are no graded games yet.")
    cards.append({"kind": "watch", "title": "What to watch", "text": t, "games": [g["id"] for g in un[:3]]})
    return cards[:5]

# ---------- run ----------
DROP = ("chain", "qa", "players", "unknowns", "similar", "alerts")
MAIN = {"nba": "nba_sched_", "cbb": "cbb_sched_", "nfl": "games.csv", "cfb": "cfb_sched_"}            # the schedule file of each league
def sched_file(lg): return MAIN[lg] if lg == "nfl" else next((n for n in sorted(collect.META, reverse=True) if n.startswith(MAIN[lg])), "")

def jumped(lg, new, old):
    """The 25% rule for our own numbers: when most of a league's margins move a lot at once, something is wrong with a file. Wait until a later file says the same."""
    o = {g["id"]: g["model"]["margin_home"] for g in old}; d = sorted(abs(g["model"]["margin_home"] - o[g["id"]]) for g in new if g["id"] in o)
    key, ver = f"model:{lg}", collect.version(sched_file(lg)); wait = guard.S.pop(key, None)
    if len(d) < 4 or d[len(d) // 2] <= 2.5 or (wait and wait["ver"] != ver): return False
    guard.S[key] = wait or {"ver": ver, "at": core.now_iso()}; guard.USED.add(key)
    guard.HELD[key] = {"what": f"All {NAME[lg]} projections", "kept": None, "kept_from": guard.S[key]["at"], "new": None, "why": "Most of them moved at once. We wait for a second update to confirm it."}; return True

def hold_players(players, before):
    """The 25% rule for season averages. A held player keeps the whole old page, with its old date."""
    fl = {"pts": 2, "reb": 1.5, "ast": 1.5, "min": 5, "pass_yds": 25, "rush_yds": 8, "rec_yds": 8, "gp": 3}
    for i, p in list(players.items()):
        q = p.get("season") or {}
        if (q.get("gp") or 0) < 5: continue
        f = f"nba_pbox{str(core_season(p['league']))[2:]}.csv" if p["league"] == "nba" else f"inj_nfl_stat_{core_season(p['league'])}.csv"; ver = collect.version(f); at = collect.changed(f) or core.now_iso(); p["asof"] = at
        _, old_at, held = guard.check("player:" + i, {k: v for k, v in q.items() if isinstance(v, (int, float))}, fl, ver, at, f"Season averages, {p['name']}", lambda v: ", ".join(f"{v[k]:g} {n}" for k, n in (("pts", "points"), ("pass_yds", "passing yards"), ("rush_yds", "rushing yards"), ("rec_yds", "receiving yards")) if v.get(k) is not None))
        if held and i in before: players[i] = {**before[i], "asof": old_at, "held": True}
        elif held: del players[i]
def core_season(lg): return S.season(lg)

def run(only=None):
    t0 = time.time(); now = datetime.now(timezone.utc); issues = []; games = []; states = {}; L = core.load_json; leagues = {}
    was, was_why = L("board.json") or {"games": [], "leagues": {}}, L("why.json") or {}; before = {**(L("players_nba.json") or {}), **(L("players_nfl.json") or {})}; prev_status = L("status.json") or {}
    import context, injuries; tests = L("factors_context.json", [])
    def keep(lg, why):
        """Last good numbers for a league that could not be updated."""
        old = [{**g, **was_why.get(g["id"], {})} for g in was["games"] if g["league"] == lg and ts(g["start"]) > now and g["id"] in was_why]; a = (was.get("leagues") or {}).get(lg) or {}
        leagues[lg] = {**a, "kept": True}; issues.append(f"{NAME[lg][0].upper() + NAME[lg][1:]} could not be updated: {why}" + (" The numbers below are the last good ones." if old else "")); return old
    kept = []
    for lg in only or LEAGUES:
        t = time.time()
        try:
            sl = S.load(lg); src = {"asof": collect.changed(sched_file(lg)) or core.now_iso(), "through": S.through(lg), "kept": False}
            if not sl: leagues[lg] = {**src, "games": 0}; continue
            inj = injuries.load(None, sl, (lg,)); err = (inj.get("meta") or {}).get("errors", {}).get(lg)
            if err and lg in PRO: raise RuntimeError(f"player files: {err}")
            ctx = context.load(sl); mod = __import__("basketball" if lg in ("nba", "cbb") else "football"); gs = mod.project(lg, sl, inj, ctx); good = []
            for g in gs:
                add_events(g, ctx.get(g["id"], []), tests); g["chain"].sort(key=lambda c: STAGE.index(c["stage"])); bad = check(g)
                if bad: print("LEFT OFF", g["id"], bad); issues.append(f"One {NAME[lg]} game was left off because its numbers failed a check.")
                else: good.append(g)
            if len(good) < .5 * len(sl): raise RuntimeError(f"only {len(good)} of {len(sl)} games passed the checks")
            if jumped(lg, good, [g for g in was["games"] if g["league"] == lg]): kept += keep(lg, "its numbers jumped too far at once, so we are waiting for a second update."); continue
            states[lg] = inj; games += good; leagues[lg] = {**src, "games": len(good)}; print(f"{lg}: {len(good)} projected of {len(sl)} in {time.time() - t:.0f}s")
        except Exception as e: traceback.print_exc(); kept += keep(lg, "a source is down or changed.")
    try: players = injuries.build_players(games, states) if games else {}
    except Exception as e: players = {}; issues.append("Player pages could not be updated. The old ones are shown."); traceback.print_exc()
    names = {(g["league"], g[x]["abbr"]): T(g, g[x]) for g in games for x in ("home", "away")}
    for p in players.values(): p["qa"] = player_qa(p, names)
    hold_players(players, before); on = {(g["league"], g[x]["id"]) for g in games + kept for x in ("home", "away")}
    for i, p in before.items():                          # league or player step failed: keep the old pages for teams still on the board
        if i not in players and (p["league"], str(p["team_id"])) in on and (leagues.get(p["league"], {}).get("kept") or not any(q["league"] == p["league"] for q in players.values())): players[i] = p
    # line history, one point per change; the first point is the first line we saw, not the opening line
    lines = L("lines.json", {}); live = {g["id"] for g in games + kept}; lines = {k: v for k, v in lines.items() if k in live}
    for g in games:
        k = g.get("market")
        if k and k["spread_home"] is not None:
            h = lines.setdefault(g["id"], [])
            if not h or h[-1][1] != k["spread_home"]: h.append([k["asof"], k["spread_home"]])
            k["history"] = h
    facts = L("facts.json", []); back = {l: L(f"backtest_{l}.json") for l in LEAGUES}
    for g in games: add_alerts(g); g["players"] = [p for p in g.get("players", []) if p in players]; g["qa"] = qa(g, players, facts)
    for g in kept: g["players"] = [p for p in g.get("players") or [] if p in players]
    log = grade_log(update_log(L("log.json", []), games, now), now); rec = record(log)
    if "nba" in states and (L("rotations_nba.json") or {}).get("file") != (v := collect.version(f"nba_pbox{str(S.season('nba'))[2:]}.csv")):
        try:
            import basketball
            if basketball.rotations(): core.save_json("rotations_nba.json", {**L("rotations_nba.json"), "file": v})
        except Exception as e: issues.append("NBA rotation tables could not be updated. The old ones are shown."); traceback.print_exc()
    games = sorted(games + kept, key=lambda g: (g["start"], g["id"])); stamp = core.now_iso()
    board = {"asof": stamp, "leagues": leagues, "issues": issues, "games": [{k: v for k, v in g.items() if k not in DROP} | {"why": [c["label"] for c in sorted((c for c in g["chain"] if c["stage"] != "strength" and c["points_home"]), key=lambda c: -abs(c["points_home"]))[:2]], "alert": bool(g["alerts"])} for g in games]}
    core.save_json("board.json", board); core.save_json("why.json", {g["id"]: {k: g.get(k) for k in DROP} for g in games})
    for l in PRO: core.save_json(f"players_{l}.json", {i: p for i, p in players.items() if p["league"] == l})
    core.save_json("log.json", log); core.save_json("lines.json", lines); core.save_json("record.json", rec); core.save_json("brief.json", {"asof": stamp, "cards": brief(games, players, back, now, rec) if games else []})
    held = guard.finish(stamp); sources = collect.report(prev_status.get("sources") or []); collect.finish()
    core.save_json("status.json", {"checked": stamp, "tried": stamp, "ok": True, "every": 60, "leagues": leagues, "issues": issues, "held": held, "sources": sources})
    down = [x["name"] for x in sources if x["state"] == "failed"]
    print(f"done: {len(games)} games ({len(kept)} kept from before), {len(players)} players, {len(log)} logged, {rec['all']['n']} graded, {len(issues)} notices, {len(held)} held numbers, sources down: {down or 'none'}, {time.time() - t0:.0f}s"); return 0
if __name__ == "__main__": sys.exit(run([a for a in sys.argv[1:] if a in LEAGUES] or None))
