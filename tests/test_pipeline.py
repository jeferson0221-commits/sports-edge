"""What happens when a site is down, changes its wording, or a number jumps. Every test works on its own copy of the project.
Usage: python3 tests/test_pipeline.py            (needs one finished run first; four tests run at a time)"""
import io, json, os, re, shutil, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) > 1:                                    # ---- one test, in its own process and folder
    name, home = sys.argv[1:3]; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.join(home, "pipeline"))
    import requests, pandas as pd, importlib, contextlib; time.sleep = lambda s: None; real = requests.get; J = lambda p: json.load(open(os.path.join(home, p))); bad = []; asked = []
    W = lambda n: os.path.join(home, "work", n)
    def T(what, ok, x=""): print(("  pass " if ok else "  FAIL ") + what + ("" if ok else f" [{str(x)[:300]}]")); bad.append(what) if not ok else None
    class Fake:                                          # what a site answers
        def __init__(s, body=b"", code=200, when="Fri, 01 Jan 2027 05:00:00 GMT"): s.b, s.status_code, s.headers, s.content = body, code, {"Last-Modified": when, "ETag": when}, body
        text = property(lambda s: s.b.decode())
        def __enter__(s): return s
        def __exit__(s, *a): return False
        def iter_content(s, n): yield s.b
        def raise_for_status(s):
            if s.status_code >= 400: e = requests.HTTPError(str(s.status_code)); e.response = s; raise e
    rules = []                                           # (part of the address, answer); no rule: the real site
    def get(url, **k):
        asked.append(url)
        for part, a in rules:
            if part in url:
                if isinstance(a, Exception): raise a
                return a
        return real(url, **k)
    requests.get = get; DOWN = requests.ConnectionError("test")
    def old():                                           # make every saved copy count as old, so the sites are asked again
        m = J("work/meta.json"); [x.update(t=1) for x in m.values()]; json.dump(m, open(W("meta.json"), "w"))
    def fresh():                                         # a new hourly run starts with nothing in memory
        for n in ("collect", "guard", "slate", "core", "football", "basketball", "injuries", "injuries_train", "context", "daily", "verify"): sys.modules.pop(n, None)
        old(); import daily; return daily
    def run():
        d = fresh(); out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out): d.run(["nfl"] if name in ("jump", "small_move", "result") else None); import verify; v = verify.main()
        T("result passes our own checks", v == 0, out.getvalue()[-500:]); return J("site/data/board.json"), J("site/data/status.json")
    def table(df, ext): b = io.BytesIO(); df.to_parquet(b) if ext == "parquet" else df.to_csv(b, index=False); return b.getvalue()
    state = lambda s, i: next(x for x in s["sources"] if x["id"] == i); lg = lambda b, l: {g["id"]: g for g in b["games"] if g["league"] == l}; B0, S0 = J("site/data/board.json"), J("site/data/status.json"); g0 = pd.read_csv(W("games.csv"), low_memory=False)
    nba = next(n for n in os.listdir(os.path.join(home, "work")) if re.fullmatch(r"nba_sched_\d+\.parquet", n)); n0 = pd.read_parquet(W(nba)); nfl_id = next(iter(lg(B0, "nfl"))); espn = int(nfl_id[4:]); m0 = lg(B0, "nfl")[nfl_id]["market"]
    if name == "down":
        rules[:] = [("nflverse-data", DOWN)]; b, s = run(); x = state(s, "nflverse"); T("NFL games are still there", len(lg(b, "nfl")) == len(lg(B0, "nfl"))); T("app says nflverse failed", x["state"] == "failed" and "did not answer" in x["why"], x)
        T("its old check time stays", x["checked"] == state(S0, "nflverse")["checked"], x); T("line keeps its old date", lg(b, "nfl")[nfl_id]["market"]["asof"] == m0["asof"]); T("other leagues still update", state(s, "sdv-nba")["state"] == "ok" and lg(b, "nba"))
    if name == "down_no_copy":
        for n in os.listdir(os.path.join(home, "work")):
            if re.match(r"games\.csv|inj_nfl|nfl_|fb_nfl", n): os.remove(W(n))
        rules[:] = [("nflverse-data", DOWN)]; b, s = run(); T("last good NFL numbers are shown", {i: g["model"] for i, g in lg(b, "nfl").items()} == {i: g["model"] for i, g in lg(B0, "nfl").items()}); T("league is marked as kept", b["leagues"]["nfl"]["kept"] and b["leagues"]["nfl"]["asof"] == B0["leagues"]["nfl"]["asof"])
        T("notice in plain words", any("NFL could not be updated" in i for i in b["issues"]), b["issues"]); T("NFL players are still there", len(J("site/data/players_nfl.json")) > 100); T("app says nflverse failed", state(s, "nflverse")["state"] == "failed")
    if name == "all_down":
        rules[:] = [("http", DOWN)]; b, s = run(); T("every game is still there", len(b["games"]) >= .9 * len(B0["games"]), len(b["games"])); T("every live source is marked as failed", all(state(s, i)["state"] == "failed" for i in ("sdv-nba", "sdv-cbb", "nflverse", "cfbfastr", "nws")), [(x["id"], x["state"]) for x in s["sources"]])
    if name == "words":
        d = n0.copy(); d["status_type_name"] = d.status_type_name.replace("STATUS_FINAL", "STATUS_COMPLETE"); h = pd.read_csv(W("games.csv"), low_memory=False).rename(columns={"spread_line": "line_spread"})
        rules[:] = [("nba_schedule_", Fake(table(d, "parquet"))), ("schedules/games.csv", Fake(table(h, "csv")))]; b, s = run(); x, y = state(s, "sdv-nba"), state(s, "nflverse")
        T("changed word is refused", x["state"] == "failed" and "STATUS_COMPLETE" in x["why"], x); T("renamed column is refused", y["state"] == "failed" and "spread_line" in y["why"], y); T("old NBA numbers stay", {i: g["home"]["record"] for i, g in lg(b, "nba").items()} == {i: g["home"]["record"] for i, g in lg(B0, "nba").items()}); T("old line stays", lg(b, "nfl")[nfl_id]["market"]["spread_home"] == m0["spread_home"])
    if name == "jump":
        def line(sp, total, extra): h = g0.copy(); h.loc[h.espn == espn, ["spread_line", "total_line"]] = [sp, total]; h.loc[h.espn == espn, "referee"] = f"Name {extra}"; return Fake(table(h, "csv"), when=f"Fri, 01 Jan 2027 0{extra}:00:00 GMT")
        far = -9.5 if m0["spread_home"] < 0 else 9.5; k = f"line:{g0[g0.espn == espn].game_id.iloc[0]}"
        rules[:] = [("schedules/games.csv", line(far, m0["total"], 1))]; b, s = run(); m = lg(b, "nfl")[nfl_id]["market"]; T("a line that jumps is not shown", m["spread_home"] == m0["spread_home"] and m["held"], m); T("it keeps its old date", m["asof"] == m0["asof"], m); T("the app lists it as on hold", [x["key"] for x in s["held"]] == [k] and "25%" in s["held"][0]["why"], s["held"])
        b, s = run(); T("the same file again does not release it", lg(b, "nfl")[nfl_id]["market"]["held"])
        rules[:] = [("schedules/games.csv", line(far, m0["total"], 2))]; b, s = run(); m = lg(b, "nfl")[nfl_id]["market"]; T("a second update releases it", m["spread_home"] == -far and not m["held"] and not s["held"], m)
    if name == "small_move":
        h = g0.copy(); h.loc[h.espn == espn, "spread_line"] += 1; h.loc[(h.season < 2003) & h.home_score.notna(), "referee"] = "x"; rules[:] = [("schedules/games.csv", Fake(table(h, "csv")))]; b, s = run(); m = lg(b, "nfl")[nfl_id]["market"]; T("a normal one-point move shows at once", m["spread_home"] == m0["spread_home"] - 1 and not m["held"], m); T("the history keeps both", len(m["history"]) == 2, m["history"])
    if name == "result":                                 # finish one logged game, and check that its prediction is frozen
        L = J("state/log.json"); r = next(x for x in L if x["league"] == "nfl"); r["start"] = "2026-12-29T01:00Z"; r["final"]["at"] = "2026-12-28T20:00Z"; r["first"]["at"] = r["final"]["at"]; json.dump(L, open(os.path.join(home, "state/log.json"), "w")); f = json.dumps(r["final"])
        h = g0.copy(); i = h.espn == int(r["id"][4:]); h.loc[i, ["home_score", "away_score", "result"]] = [31, 10, 21]; h.loc[i, "gameday"] = "2026-12-28"; rules[:] = [("schedules/games.csv", Fake(table(h, "csv")))]; run(); q = next(x for x in J("state/log.json") if x["id"] == r["id"]); R = J("site/data/record.json")
        T("result is graded", q.get("result", {}).get("margin") == 21, q); T("the prediction did not change", json.dumps(q["final"]) == f); T("the record counts it", R["all"]["n"] == 1, R["all"])
    if name == "parts":                                  # quick checks of single parts, no full run
        import collect, guard; shutil.copy(W("games.csv"), W("keep.csv")); url = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
        def ask(a): old(); collect.META.update(J("work/meta.json")); collect.SEEN.clear(); asked.clear(); rules[:] = [("games.csv", a)]; collect.fetch(url, "games.csv", 0); same = open(W("games.csv"), "rb").read() == open(W("keep.csv"), "rb").read(); return collect.SEEN["games.csv"], same
        for what, a, word in (("a web page instead of the file", Fake(b"<html><body>Please sign in</body></html>"), "column"), ("an empty answer", Fake(b""), "opened"), ("a file that lost half its rows", Fake(table(g0.iloc[len(g0) // 2:], "csv")), "rows"), ("scores that make no sense", Fake(table(g0.assign(home_score=g0.home_score * 3), "csv")), "score"), ("a file that vanished", Fake(code=404), "disappeared"), ("an error from the site", Fake(code=503), "503"), ("a site that is down", DOWN, "did not answer")):
            z, same = ask(a); T(what + ": refused, old copy kept", z["state"] == "failed" and same and word in z["why"], z)
        z, same = ask(Fake(code=403)); T("a refusal is respected: asked once, no way around it", z["state"] == "failed" and "refused us" in z["why"] and len(asked) == 1, (z, asked))
        guard.S.clear(); C = lambda v, ver, when: guard.check("k", v, {"temp": 5, "wind": 5}, ver, when, "Forecast"); C({"temp": 40, "wind": 8}, "a", "t1"); T("wind 8 to 10 passes", C({"temp": 41, "wind": 10}, "b", "t2")[0]["wind"] == 10); v, at, h = C({"temp": 41, "wind": 30}, "c", "t3"); T("wind 10 to 30 is held with its old date", v["wind"] == 10 and at == "t2" and h)
        T("a missing number keeps the old one", C(None, "d", "t4")[0]["wind"] == 10); T("confirmed by the next version", C({"temp": 41, "wind": 29}, "e", "t5")[0]["wind"] == 29)
        guard.S.clear(); import daily; P = {"nba-1": {"id": "nba-1", "league": "nba", "name": "A", "season": {"gp": 20, "min": 30.0, "pts": 20.0}, "x": "old"}}; daily.hold_players(P, {}); Q = {"nba-1": {**P["nba-1"], "season": {"gp": 21, "min": 30.0, "pts": 31.0}, "x": "new"}}; daily.hold_players(Q, P); T("a season average that jumps keeps the old page", Q["nba-1"]["x"] == "old" and Q["nba-1"]["held"], Q)
        a = [{"id": str(i), "model": {"margin_home": float(i)}} for i in range(8)]; b_ = [{"id": str(i), "model": {"margin_home": i + 9.0}} for i in range(8)]; collect.version = lambda n: "first"; T("a whole league that shifts is held", daily.jumped("nba", b_, a) is True); collect.version = lambda n: "later"; T("a later file that says the same releases it", daily.jumped("nba", b_, a) is False); T("a normal hour is not held", daily.jumped("nba", a, a) is False)
    if name == "season":                                 # the model belongs to another season: train again, or keep quiet about that league
        import core; P = core.load_json("params_nba.json"); P["season"] -= 1; core.save_json("params_nba.json", P); import retrain; T("a new season is noticed", retrain.due() == ["nba"], retrain.due()); b, s = run(); T("without training the old numbers stay, with a notice", b["leagues"]["nba"]["kept"] and any("NBA could not" in i for i in b["issues"]), b["issues"])
    if name == "crash":                                  # the hourly job itself: update crashes, last good numbers come back
        p = os.path.join(home, "pipeline/daily.py"); t = open(p).read(); open(p, "w").write(t.replace("    held = guard.finish(stamp)", "    raise SystemExit(3)\n    held = guard.finish(stamp)")); r = subprocess.run([sys.executable, os.path.join(home, "pipeline/run.py")], capture_output=True, text=True); s = J("site/data/status.json")
        T("the site stays safe to show", r.returncode == 0, r.stdout[-300:]); T("the last good numbers are back", J("site/data/board.json") == B0); T("the app says the update failed", s["ok"] is False and s["checked"] == S0["checked"] and "error" in s["why"], s)
    sys.exit(1 if bad else 0)
from concurrent.futures import ThreadPoolExecutor
def one(name):
    t = time.time(); d = tempfile.mkdtemp(prefix="se-test-"); home = os.path.join(d, "p"); shutil.copytree(ROOT, home, ignore=shutil.ignore_patterns(".git", "work", "refused", "__pycache__")); os.makedirs(home + "/work")
    for n in os.listdir(ROOT + "/work"):
        if os.path.isfile(f"{ROOT}/work/{n}"): shutil.copy2(f"{ROOT}/work/{n}", f"{home}/work/{n}") if os.path.getsize(f"{ROOT}/work/{n}") < 5e6 or n == "meta.json" else os.link(f"{ROOT}/work/{n}", f"{home}/work/{n}")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), name, home], capture_output=True, text=True, timeout=400); shutil.rmtree(d, ignore_errors=True); return name, r.returncode, r.stdout + (r.stderr[-1500:] if r.returncode else ""), time.time() - t
with ThreadPoolExecutor(4) as ex: R = list(ex.map(one, ["jump", "down", "down_no_copy", "words", "all_down", "small_move", "result", "crash", "season", "parts"]))
for n, c, out, s in R: print(f"{'OK  ' if not c else 'FAIL'} {n} ({s:.0f}s)\n{out.rstrip()}")
bad = [n for n, c, *_ in R if c]; print("ALL PASSED" if not bad else f"FAILED: {bad}"); sys.exit(1 if bad else 0)
