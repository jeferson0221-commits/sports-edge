"""The hourly job. Runs the update, checks the result, and if anything is wrong puts the last good numbers back and says so in the app.
Usage: python3 pipeline/run.py     Always leaves site/data in a state that is safe to show."""
import json, os, shutil, subprocess, sys, tempfile
from datetime import datetime, timezone
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DATA, STATE = os.path.join(ROOT, "site", "data"), os.path.join(ROOT, "state")
MADE = [f"site/data/{n}.json" for n in ("board", "why", "brief", "record", "players_nba", "players_nfl", "rotations_nba", "status")] + [f"state/{n}.json" for n in ("log", "lines", "numbers", "sources")]      # everything a run writes
def call(*a, limit): return subprocess.run([sys.executable, *a], cwd=ROOT, timeout=limit, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
def main():
    os.makedirs(STATE, exist_ok=True); now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"); back = tempfile.mkdtemp(prefix="before-")
    for f in MADE:
        if os.path.exists(os.path.join(ROOT, f)): os.makedirs(os.path.dirname(os.path.join(back, f)), exist_ok=True); shutil.copy2(os.path.join(ROOT, f), os.path.join(back, f))
    why = None; old = os.path.join(back, "state/log.json")
    try:
        r = call("pipeline/daily.py", limit=1200); print(r.stdout[-6000:])
        if r.returncode: why = "The update stopped with an error."
        else:
            v = call("pipeline/verify.py", *([old] if os.path.exists(old) else []), limit=300); print("CHECK:", v.stdout[-3000:])
            if v.returncode: why = "The new numbers did not pass our checks."
    except subprocess.TimeoutExpired: why = "The update took too long."
    if why:
        for f in MADE:
            a, b = os.path.join(back, f), os.path.join(ROOT, f)
            if os.path.exists(a): shutil.copy2(a, b)
            elif os.path.exists(b): os.remove(b)
        p = os.path.join(DATA, "status.json")
        if os.path.exists(p): s = json.load(open(p)); s.update(tried=now, ok=False, why=why); json.dump(s, open(p, "w"), separators=(",", ":"))
        print("KEPT THE LAST GOOD NUMBERS:", why)
    shutil.rmtree(back, ignore_errors=True)
    have = all(os.path.exists(os.path.join(DATA, n)) for n in ("status.json", "board.json"))
    if os.environ.get("GITHUB_OUTPUT"): open(os.environ["GITHUB_OUTPUT"], "a").write(f"good={'no' if why else 'yes'}\nhave={'yes' if have else 'no'}\n")
    return 0 if have else 1
if __name__ == "__main__": sys.exit(main())
