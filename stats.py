"""Builds the contribution card: total for the past year, current and longest streak, and a heatmap.

Runs daily in .github/workflows/stats.yml and publishes stats-light.svg / stats-dark.svg to the `output`
branch. Data comes from the GraphQL API when GITHUB_TOKEN is set, otherwise from the public calendar page.
Run locally: python stats.py [--fixture days.json] [--out DIR]
"""
import argparse
import datetime as dt
import json
import os
import re
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

USER = os.environ.get("GH_USER", "sjfan910")
TZ = ZoneInfo(os.environ.get("TZ_NAME", "America/New_York"))
WIDTH, CELL, GAP = 806, 11, 3
FONT = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""

# Same palette as make_assets.py, so the card sits under the header without clashing.
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#0f172a", "muted": "#475569", "line": "#e2e8f0", "accent": "#c2410c",
              "ramp": ["#eef2f5", "#c7e7e5", "#81c9c4", "#3a9e98", "#1f6b6c"]},
    "dark": {"bg": "#0d1117", "ink": "#e6edf3", "muted": "#8b949e", "line": "#30363d", "accent": "#fb923c",
             "ramp": ["#161b22", "#123a3c", "#1d6763", "#2fa59b", "#4fd1c5"]},
}


# ---------- data ----------

def _get(url, body=None, token=None):
    headers = {"User-Agent": "profile-stats"}
    if token:
        headers["Authorization"] = f"bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode()


def fetch_graphql(token):
    q = '{user(login:"%s"){contributionsCollection{contributionYears}}}' % USER
    years = json.loads(_get("https://api.github.com/graphql", json.dumps({"query": q}).encode(), token))
    years = years["data"]["user"]["contributionsCollection"]["contributionYears"]
    parts = "".join(f'y{y}:contributionsCollection(from:"{y}-01-01T00:00:00Z",to:"{y}-12-31T23:59:59Z")'
                    "{contributionCalendar{weeks{contributionDays{date contributionCount}}}}" for y in years)
    res = json.loads(_get("https://api.github.com/graphql",
                          json.dumps({"query": '{user(login:"%s"){%s}}' % (USER, parts)}).encode(), token))
    days = {}
    for coll in res["data"]["user"].values():
        for week in coll["contributionCalendar"]["weeks"]:
            for d in week["contributionDays"]:
                days[d["date"]] = d["contributionCount"]
    return days


def fetch_public(first_year=2024):
    days = {}
    for y in range(first_year, dt.date.today().year + 1):
        html = _get(f"https://github.com/users/{USER}/contributions?from={y}-01-01&to={y}-12-31")
        tips = dict(re.findall(r'<tool-tip[^>]*for="([^"]+)"[^>]*>\s*([^<]*)', html))
        for date, cid in re.findall(r'data-date="(\d{4}-\d\d-\d\d)"[^>]*id="([^"]+)"', html):
            m = re.match(r"(\d+) contribution", tips.get(cid, ""))
            days[date] = int(m.group(1)) if m else 0
    return days


# ---------- the streak function ----------

def streaks(days, today):
    """Returns (current, longest), each as (length, start, end).

    A day counts if it has at least one contribution. Today with zero doesn't break the current
    streak yet (the day isn't over), so the count runs back from yesterday instead.
    """
    has = lambda d: days.get(d.isoformat(), 0) > 0
    end = today if has(today) else today - dt.timedelta(days=1)
    start = end
    while has(start):
        start -= dt.timedelta(days=1)
    current = ((end - start).days, start + dt.timedelta(days=1), end)

    longest, run_start, prev = (0, None, None), None, None
    for d in sorted(dt.date.fromisoformat(k) for k, v in days.items() if v > 0):
        run_start = d if prev is None or (d - prev).days != 1 else run_start
        if (d - run_start).days + 1 > longest[0]:
            longest = ((d - run_start).days + 1, run_start, d)
        prev = d
    return current, longest


# ---------- rendering ----------

def _span(s):
    n, a, b = s
    if n == 0:
        return "start one today"
    f = lambda d: f"{d:%b} {d.day}"
    return f(a) if n == 1 else f"{f(a)} – {f(b)}"


def card(theme, days, today):
    t = THEMES[theme]
    current, longest = streaks(days, today)
    year_ago = today - dt.timedelta(days=364)
    total = sum(v for k, v in days.items() if year_ago.isoformat() <= k <= today.isoformat())
    active = sum(1 for k, v in days.items() if v > 0 and year_ago.isoformat() <= k <= today.isoformat())

    stats = [(f"{total:,}", "contributions, past year", f"{active} active days"),
             (f"{current[0]} day{'s' * (current[0] != 1)}", "current streak", _span(current)),
             (f"{longest[0]} day{'s' * (longest[0] != 1)}", "longest streak", _span(longest))]
    col = (WIDTH - 48) / 3
    out = []
    for i, (big, label, sub) in enumerate(stats):
        x = 24 + i * col
        colour = t["accent"] if i == 1 and current[0] else t["ink"]
        out.append(f'<text x="{x:.0f}" y="52" fill="{colour}" font-size="28" font-weight="700" {FONT}>{big}</text>'
                   f'<text x="{x:.0f}" y="72" fill="{t["ink"]}" font-size="13" {FONT}>{label}</text>'
                   f'<text x="{x:.0f}" y="89" fill="{t["muted"]}" font-size="11.5" {FONT}>{sub}</text>')
        if i:
            out.append(f'<line x1="{x - 16:.0f}" y1="30" x2="{x - 16:.0f}" y2="92" stroke="{t["line"]}"/>')

    # Heatmap: 53 Sunday-first weeks ending this week, like GitHub's own.
    first = today - dt.timedelta(days=(today.weekday() + 1) % 7 + 52 * 7)
    peak = max([v for k, v in days.items() if k >= first.isoformat()] + [1])
    grid_w = 53 * (CELL + GAP) - GAP
    x0, y0 = (WIDTH - grid_w) / 2, 132
    in_streak = {current[1] + dt.timedelta(days=i) for i in range(current[0])}
    last_month = None
    for w in range(53):
        for dow in range(7):
            d = first + dt.timedelta(days=w * 7 + dow)
            if d > today:
                continue
            v = days.get(d.isoformat(), 0)
            level = 0 if v == 0 else 1 + min(3, 4 * v // (peak + 1))
            stroke = f' stroke="{t["accent"]}" stroke-width="1.2"' if d == today and v else ""
            out.append(f'<rect x="{x0 + w * (CELL + GAP):.1f}" y="{y0 + dow * (CELL + GAP)}" width="{CELL}" '
                       f'height="{CELL}" rx="2.5" fill="{t["ramp"][level]}"{stroke}>'
                       f'<title>{v} on {d:%b} {d.day}{" · streak" if d in in_streak else ""}</title></rect>')
        month = (first + dt.timedelta(days=w * 7)).month
        if month != last_month and w < 51:
            out.append(f'<text x="{x0 + w * (CELL + GAP):.1f}" y="{y0 - 8}" fill="{t["muted"]}" font-size="10.5" '
                       f'{FONT}>{dt.date(2000, month, 1):%b}</text>')
            last_month = month
    height = y0 + 7 * (CELL + GAP) + 26
    legend_x = x0 + grid_w - 5 * (CELL + GAP)
    out.append(f'<text x="{x0:.1f}" y="{height - 12}" fill="{t["muted"]}" font-size="10.5" {FONT}>'
               f'updated {today:%b} {today.day}, {today.year}</text>'
               f'<text x="{legend_x - 6:.1f}" y="{height - 12}" text-anchor="end" fill="{t["muted"]}" font-size="10.5" {FONT}>less</text>'
               + "".join(f'<rect x="{legend_x + i * (CELL + GAP):.1f}" y="{height - 21}" width="{CELL}" height="{CELL}" rx="2.5" fill="{c}"/>'
                         for i, c in enumerate(t["ramp"]))
               + f'<text x="{legend_x + 5 * (CELL + GAP) + 3:.1f}" y="{height - 12}" fill="{t["muted"]}" font-size="10.5" {FONT}>more</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}">'
            f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="10" fill="{t["bg"]}" stroke="{t["line"]}"/>'
            + "".join(out) + "</svg>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", help="JSON of {date: count} instead of fetching")
    ap.add_argument("--out", default="assets")
    ap.add_argument("--today", help="override today's date (YYYY-MM-DD)")
    a = ap.parse_args()
    if a.fixture:
        days = json.loads(Path(a.fixture).read_text())
    elif os.environ.get("GITHUB_TOKEN"):
        try:
            days = fetch_graphql(os.environ["GITHUB_TOKEN"])
        except Exception as e:  # token without the right scope, API hiccup: fall back to the public page
            print(f"GraphQL failed ({e}); using the public calendar")
            days = fetch_public()
    else:
        days = fetch_public()
    today = dt.date.fromisoformat(a.today) if a.today else dt.datetime.now(TZ).date()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (out / f"stats-{theme}.svg").write_text(card(theme, days, today))
    cur, lon = streaks(days, today)
    print(f"current streak {cur[0]}, longest {lon[0]}")


if __name__ == "__main__":
    main()
