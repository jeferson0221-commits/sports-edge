"""The 25% rule. A source number that moves by more than LIMIT since the last run is not shown yet: the old number stays, with its old date.
It is let through only when a LATER version of the same source repeats it. Every number that is being held is listed in the app."""
import json, os
import collect
LIMIT = 0.25; PATH = os.path.join(collect.STATE, "numbers.json"); KEEP_DAYS = 12
try: S = json.load(open(PATH))
except (OSError, ValueError): S = {}
HELD = {}; USED = set()

def big(old, new, floor): return abs(new - old) > LIMIT * abs(old) and abs(new - old) > floor
def moved(old, new, floors): return any(k in new and old.get(k) is not None and new[k] is not None and big(old[k], new[k], f) for k, f in floors.items())

def check(key, new, floors, version, when, what, show=None):
    """new = {name: number, ...} compared as one unit. floors = {name: smallest change worth stopping}; names without a floor travel along unchecked.
    Returns (numbers to use, their date, held?). version identifies the copy of the source the numbers came from."""
    USED.add(key); s = S.get(key)
    if s is None:
        if new is None: return None, None, False
        S[key] = {"v": new, "at": when}; return new, when, False
    if new is None:                                      # the source dropped a number it had: keep the old one and its date
        HELD[key] = {"what": what, "kept": show(s["v"]) if show else None, "kept_from": s["at"], "new": None, "why": "The source no longer lists it."}; return s["v"], s["at"], True
    if not moved(s["v"], new, floors): S[key] = {"v": new, "at": when}; return new, when, False
    p = s.get("wait")
    if p and p["ver"] != version and not moved(p["v"], new, floors): S[key] = {"v": new, "at": when}; return new, when, False      # a later copy says the same
    if not p or moved(p["v"], new, floors): s["wait"] = {"v": new, "ver": version, "since": when}
    HELD[key] = {"what": what, "kept": show(s["v"]) if show else None, "kept_from": s["at"], "new": show(new) if show else None, "why": "It moved more than 25% at once. We wait for a second update to confirm it."}
    return s["v"], s["at"], True

def finish(now):
    from datetime import datetime, timedelta
    old = (datetime.fromisoformat(now.replace("Z", "+00:00")) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%dT%H:%MZ")
    for k in [k for k, v in S.items() if k not in USED and v["at"] < old]: del S[k]
    with open(PATH, "w") as f: json.dump(S, f, separators=(",", ":"), sort_keys=True)
    return [{"key": k, **v} for k, v in sorted(HELD.items())]
