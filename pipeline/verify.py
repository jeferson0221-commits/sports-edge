"""Gate before publishing. Re-checks the written files from scratch. Prints OK or the list of problems (exit 1)."""
import sys, os, json, re
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from datetime import datetime, timezone, timedelta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, daily
def main(old_log=None):
    L = core.load_json; b, w, p, r, log, br = L("board.json"), L("why.json"), {**(L("players_nba.json") or {}), **(L("players_nfl.json") or {})}, L("record.json"), L("log.json"), L("brief.json"); bad = []
    now = datetime.now(timezone.utc)
    if now - daily.ts(b["asof"]) > timedelta(hours=1): bad.append("board.json is not fresh")
    ids = [g["id"] for g in b["games"]]
    if len(set(ids)) != len(ids): bad.append("duplicate games")
    for g in b["games"]:
        x = {**g, **w[g["id"]]}; bad += [f"{g['id']}: {m}" for m in daily.check(x)]
        n = len(x["qa"]);
        if not 3 <= n <= 5: bad.append(f"{g['id']}: {n} answers")
        for q in x["qa"]:
            if not 2 <= len(q["a"]) <= 5: bad.append(f"{g['id']}: answer length {len(q['a'])}: {q['q']}")
        if re.search(r"\b(nan|None|null|inf)\b", daily.ours(x)): bad.append(f"{g['id']}: empty value inside a sentence")
        for c in x["chain"]:
            if not c.get("evidence") or not c.get("src"): bad.append(f"{g['id']}: {c['key']} has no evidence or source")
            if c["strength"] == "none" and c["points_home"]: bad.append(f"{g['id']}: {c['key']} has points but no evidence strength")
        for i in x["players"]:
            if i not in p: bad.append(f"{g['id']}: missing player {i}")
    for lg in ("nba", "nfl"):                              # missing player files must stop the save, not empty the pages
        teams = {(g[s]["id"]) for g in b["games"] if g["league"] == lg for s in ("home", "away")}; have = {str(k["team_id"]) for k in p.values() if k["league"] == lg}
        if teams - have: bad.append(f"{lg}: no player pages for {len(teams - have)} of {len(teams)} teams")
    for k in p.values():
        t = k.get("tonight")
        if t and abs(t["avg"] + sum(y["delta"] for y in t.get("why") or []) - t["exp"]) > 0.11: bad.append(f"{k['id']}: expected total does not add up")
        if re.search(r"\b(nan|None|inf)\b", json.dumps(k.get("qa"))): bad.append(f"{k['id']}: empty value inside a sentence")
    for x in log:
        if daily.ts(x["final"]["at"]) > daily.ts(x["start"]): bad.append(f"{x['id']}: logged after the start")
    if old_log:                                            # games already started must be byte for byte the same prediction
        new = {x["id"]: x for x in log}
        for o in json.load(open(old_log)):
            if o["id"] not in new: bad.append(f"{o['id']}: vanished from the log")
            elif daily.ts(o["start"]) < now - timedelta(hours=1) and (o["final"], o["first"]) != (new[o["id"]]["final"], new[o["id"]]["first"]): bad.append(f"{o['id']}: logged prediction changed after the start")
            elif "result" in o and o["result"] != new[o["id"]].get("result"): bad.append(f"{o['id']}: result changed")
    stat = L("status.json") or {}
    if {x["id"] for x in stat.get("sources") or []} != set(daily.collect.GROUPS): bad.append("status.json does not list every source")
    if len(br["cards"]) > 5: bad.append("brief has more than five cards")
    for f in os.listdir(core.DATA):
        if os.path.getsize(os.path.join(core.DATA, f)) > 3_500_000: bad.append(f"{f} is too large")
    print("OK" if not bad else f"{len(bad)} problems:\n" + "\n".join(bad[:40])); return 1 if bad else 0
if __name__ == "__main__": sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
