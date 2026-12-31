# Sports Edge

A phone web app that shows win chances for NBA, college basketball, NFL and college football games, with every reason behind each number. Sports analytics education, not betting advice. No outcome is certain. Never risk money you can't afford to lose.

## How it works

1. `pipeline/` (Python) reads free, open files, checks them and calculates the numbers.
2. `site/` is the app: HTML, CSS, JavaScript and JSON files.
3. `.github/workflows/update.yml` runs every hour, saves the numbers on the `data` branch and puts the site on GitHub Pages. It uses no AI, no keys and no logins.

`history/log.json` is saved once a day. It holds every prediction made before a game and its result, misses included.

## Rules for the numbers

- If a source fails, looks different, or loses rows, the last good copy stays with its old date and the app says so.
- If a line, a forecast, a season average or a whole league's projections move more than 25% at once, the old value stays until a later update confirms the new one.
- A prediction never changes after the game starts.
- When a new season starts, `pipeline/retrain.py` trains the model again on all past seasons.

## Sources and credit

- Data: SportsDataverse (https://sportsdataverse.org), CC BY 4.0
- Data: nflverse (https://github.com/nflverse/nflverse-data), CC BY 4.0
- Forecasts: US National Weather Service
- Places: US Cities Database and airportsdata, MIT license
- Font: Barlow, SIL Open Font License (`site/fonts/OFL.txt`)

The files are combined and changed: the numbers in the app are our own calculations. This project is not connected to or approved by any league, team, school, broadcaster or data publisher.

## Run it yourself

    pip install -r requirements.txt
    python3 pipeline/run.py
    python3 tests/test_pipeline.py
    python3 -m http.server -d site
