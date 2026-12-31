"""Public events near a game. No network. Events are background only and carry no points.

load(slate) -> {game_id: [events]}. slate: games with id, league, start (UTC iso) and venue {city, state} (contract shape).
An event matches when it is in the same metro area, applies to the league, and the game's local date is an event day,
the day before, or the day after. Campus breaks match on the break days only.
Each match is a copy of the event plus "when": "during" | "day_before" | "day_after"."""
import json, os
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site", "data", "context.json")

# metro -> places that count as the same area. A city that is not listed only matches itself.
METROS = {
    ("las vegas", "NV"): ["paradise", "henderson", "north las vegas"],
    ("los angeles", "CA"): ["inglewood", "pasadena", "beverly hills", "carson", "malibu", "long beach", "santa monica", "northridge"],
    ("miami", "FL"): ["miami gardens", "miami beach", "coral gables"],
    ("dallas", "TX"): ["arlington", "fort worth", "university park", "irving", "frisco"],
    ("phoenix", "AZ"): ["glendale", "tempe", "scottsdale"],
    ("new york", "NY"): ["brooklyn", "queens", "bronx", "manhattan", "elmont", ("east rutherford", "NJ"), ("newark", "NJ")],
    ("san francisco", "CA"): ["santa clara", "oakland", "berkeley", "san jose", "stanford", "moraga"],
    ("boston", "MA"): ["foxborough", "foxboro", "cambridge", "chestnut hill"],
    ("chicago", "IL"): ["evanston", "rosemont"],
    ("philadelphia", "PA"): ["villanova"],
}
METRO = {}
for hub, places in METROS.items():
    METRO[hub] = hub
    for p in places: METRO[p if isinstance(p, tuple) else (p, hub[1])] = hub

STATES = {"arizona": "AZ", "california": "CA", "colorado": "CO", "florida": "FL", "georgia": "GA", "illinois": "IL", "indiana": "IN", "kansas": "KS",
          "louisiana": "LA", "massachusetts": "MA", "nevada": "NV", "new jersey": "NJ", "new york": "NY", "north carolina": "NC", "pennsylvania": "PA",
          "tennessee": "TN", "texas": "TX"}
ZONES = {"AZ": "America/Phoenix", "HI": "Pacific/Honolulu", "AK": "America/Anchorage"}
ZONES.update(dict.fromkeys(("CA", "NV", "WA", "OR"), "America/Los_Angeles"))
ZONES.update(dict.fromkeys(("CO", "UT", "NM", "ID", "MT", "WY"), "America/Denver"))
ZONES.update(dict.fromkeys(("TX", "LA", "IL", "WI", "MN", "MO", "KS", "OK", "AR", "MS", "AL", "TN", "IA", "NE", "SD", "ND"), "America/Chicago"))


def area(city, state):
    """(city, state) in one spelling, folded into its metro area. None when the city is missing."""
    if not isinstance(city, str) or not isinstance(state, str) or not city.strip() or not state.strip(): return None
    c, s = city.strip().lower(), state.strip(); s = STATES.get(s.lower(), s.upper())
    return METRO.get((c, s), (c, s))


def local_date(start, state):
    """Calendar date at the venue. States with two time zones use the larger part, which only matters near midnight."""
    t = datetime.fromisoformat(start.replace("Z", "+00:00"))
    if t.tzinfo is None: t = t.replace(tzinfo=timezone.utc)
    s = (state or "").strip(); s = STATES.get(s.lower(), s.upper())
    return t.astimezone(ZoneInfo(ZONES.get(s, "America/New_York"))).date()


def matches(event, league, where, day):
    """"during", "day_before", "day_after" or None."""
    if league not in event["applies_to"] or where is None or area(event["city"], event["state"]) != where: return None
    a, b = date.fromisoformat(event["from"]), date.fromisoformat(event["to"])
    if a <= day <= b: return "during"
    if event["kind"] == "campus": return None
    return "day_before" if day == a - timedelta(days=1) else "day_after" if day == b + timedelta(days=1) else None


def load(slate, events=None):
    """Every game id is a key; games with nothing nearby, or with no known city or start, get an empty list."""
    if events is None:
        with open(FILE) as f: events = json.load(f)["events"]
    out = {}
    for g in slate:
        v, hits = g.get("venue") or {}, []
        where = area(v.get("city"), v.get("state"))
        if where and g.get("start"):
            day = local_date(g["start"], v["state"])
            for e in events:
                when = matches(e, g["league"], where, day)
                if when: hits.append({**e, "when": when})
        hits.sort(key=lambda e: (e["when"] != "during", e["from"], e["id"])); out[g["id"]] = hits
    return out
