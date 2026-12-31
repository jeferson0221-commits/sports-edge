"""Opens the live site from the internet and compares it with what was sent. Usage: python3 tools/check_live.py https://.../ _site"""
import json, os, sys, time, requests
def main(url, out):
    url = url.rstrip("/") + "/"; want = json.load(open(os.path.join(out, "data", "status.json")))["tried"]; got = None
    for i in range(12):
        try: r = requests.get(f"{url}data/status.json?t={time.time():.0f}", timeout=20); got = r.json()["tried"] if r.ok else r.status_code
        except (requests.RequestException, ValueError, KeyError) as e: got = type(e).__name__
        if got == want: break
        time.sleep(10)
    print("newest numbers are live" if got == want else f"NOT LIVE: wanted {want}, got {got}"); bad = got != want
    for f in ("", "install.html", "sports-edge.mobileconfig", "manifest.webmanifest", "sw.js", "icons/icon-180.png", "data/board.json", "data/why.json", "data/players_nfl.json"):
        r = requests.get(url + f, timeout=30); same = r.ok and r.content == open(os.path.join(out, f or "index.html"), "rb").read(); print(f"{r.status_code} {'same' if same else 'DIFFERENT'} {r.headers.get('Content-Type')} {len(r.content)} bytes  {f or 'index.html'}"); bad |= not r.ok
    return 1 if bad else 0
if __name__ == "__main__": sys.exit(main(*sys.argv[1:3]))
