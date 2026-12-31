"""New season, new weights. The hourly job calls this first. It does nothing until a league has games in a season the model was not trained for.
Then it runs the same training as before on the open files of all past seasons. Usage: python3 pipeline/retrain.py [league ...] (naming a league forces it)"""
import os, subprocess, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, slate
HERE = os.path.dirname(os.path.abspath(__file__))
def due():
    out = []
    for l in slate.DAYS:
        try:
            if (core.load_json(f"params_{l}.json") or {}).get("season") != slate.season(l) and slate.load(l): out.append(l)
        except Exception as e: print("season check waits:", l, repr(e)[:200])
    return out
def main(force):
    todo = force or due()
    if not todo: print("Same season as before. Nothing to train."); return 0
    jobs = ([("NFL injury history", ["injuries.py", "train-nfl"])] if "nfl" in todo else []) + [(l, ["basketball.py" if l in ("nba", "cbb") else "football.py", "train", l]) for l in todo] + ([("player history", ["injuries_train.py", "memory"])] if {"nba", "nfl"} & set(todo) else []); bad = []
    for name, (f, *a) in jobs:
        r = subprocess.run([sys.executable, os.path.join(HERE, f), *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=2400); print(f"{name}: {'trained' if not r.returncode else 'FAILED'}\n{r.stdout[-1500:]}")
        if r.returncode: bad.append(name)
    return 1 if bad else 0
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
