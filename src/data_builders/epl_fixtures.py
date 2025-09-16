
import argparse, os, requests, pandas as pd, datetime as dt

TEAM_MAP = {
    "Man United": "Manchester United",
    "Man Utd": "Manchester United",
    "Manchester Utd": "Manchester United",
    "Man City": "Manchester City",
    "Wolves": "Wolverhampton",
    "Spurs": "Tottenham",
    "Leeds Utd": "Leeds",
    "Newcastle Utd": "Newcastle United",
    "West Brom": "West Bromwich Albion",
    "Nott'ham Forest": "Nottingham Forest",
    "Nottm Forest": "Nottingham Forest",
    "Sheffield Utd": "Sheffield United",
    "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "West Ham Utd": "West Ham United",
    "West Ham": "West Ham United",
}

def normalize_team(name: str) -> str:
    return TEAM_MAP.get(name, name)

def fetch_fixtures_football_data(token: str, date_from: str, date_to: str):
    headers = {"X-Auth-Token": token}
    url = f"https://api.football-data.org/v4/competitions/PL/matches"
    params = {"status": "SCHEDULED", "dateFrom": date_from, "dateTo": date_to}
    r = requests.get(url, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    rows = []
    for m in data.get("matches", []):
        utc = m.get("utcDate"); d = utc[:10] if utc else None
        home = normalize_team(m.get("homeTeam", {}).get("name",""))
        away = normalize_team(m.get("awayTeam", {}).get("name",""))
        if not d or not home or not away: continue
        rows.append({"date": d, "league": "Premier League", "home_team": home, "away_team": away})
    import pandas as pd
    return pd.DataFrame(rows).sort_values("date")

def main():
    ap = argparse.ArgumentParser(description="Fetch EPL fixtures into CSV")
    ap.add_argument("--out", default="data/football_fixtures.csv")
    ap.add_argument("--date_from", default=None, help="YYYY-MM-DD (default: today)")
    ap.add_argument("--date_to", default=None, help="YYYY-MM-DD (default: +21 days)")
    ap.add_argument("--token", default=None, help="Football-Data.org API token. If omitted, reads FOOTBALL_DATA_TOKEN env var.")
    args = ap.parse_args()

    token = args.token or os.environ.get("FOOTBALL_DATA_TOKEN")
    if not token:
        raise SystemExit("Missing API token. Pass --token or set FOOTBALL_DATA_TOKEN env var.")

    today = dt.date.today()
    date_from = args.date_from or today.strftime("%Y-%m-%d")
    date_to = args.date_to or (today + dt.timedelta(days=21)).strftime("%Y-%m-%d")

    df = fetch_fixtures_football_data(token, date_from, date_to)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote fixtures → {args.out} ({len(df)} matches)")

if __name__ == "__main__":
    main()
