
import argparse, asyncio, aiohttp, pandas as pd, numpy as np
from understat import Understat
from io import StringIO

FD_BASE = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"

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

def fd_code_for_season(season: int) -> str:
    yy = str(season)[-2:]; nxt = str(season+1)[-2:]
    return f"{yy}{nxt}"

async def fetch_understat_season(session, season: int) -> pd.DataFrame:
    u = Understat(session)
    results = await u.get_league_results("EPL", str(season))
    rows = []
    for m in results:
        rows.append({
            "date": m["datetime"][:10],
            "league": "Premier League",
            "home_team": normalize_team(m["h"]["title"]),
            "away_team": normalize_team(m["a"]["title"]),
            "home_goals": int(m["goals"]["h"]),
            "away_goals": int(m["goals"]["a"]),
            "home_xg": float(m["xG"]["h"]),
            "away_xg": float(m["xG"]["a"]),
            "season": season,
        })
    return pd.DataFrame(rows)

async def download_text(session, url: str) -> str:
    async with session.get(url) as resp:
        resp.raise_for_status(); return await resp.text()

def extract_fd_odds(df_fd: pd.DataFrame) -> pd.DataFrame:
    df_fd = df_fd.rename(columns={c:c.strip() for c in df_fd.columns})
    for c in ["HomeTeam","AwayTeam"]:
        if c in df_fd.columns:
            df_fd[c] = df_fd[c].astype(str).apply(normalize_team)
    candidates = [
        ("B365H","B365D","B365A"), ("BWH","BWD","BWA"), ("IWH","IWD","IWA"),
        ("PSH","PSD","PSA"), ("WHH","WHD","WHA"), ("VCH","VCD","VCA"),
        ("BSH","BSD","BSA")
    ]
    hs, ds, as_ = [], [], []
    for h,d,a in candidates:
        if h in df_fd and d in df_fd and a in df_fd:
            hs.append(df_fd[h]); ds.append(df_fd[d]); as_.append(df_fd[a])
    import numpy as np, pandas as pd
    H = pd.concat(hs, axis=1).astype(float).replace(0,np.nan).mean(axis=1, skipna=True) if hs else pd.Series([np.nan]*len(df_fd))
    D = pd.concat(ds, axis=1).astype(float).replace(0,np.nan).mean(axis=1, skipna=True) if ds else pd.Series([np.nan]*len(df_fd))
    A = pd.concat(as_, axis=1).astype(float).replace(0,np.nan).mean(axis=1, skipna=True) if as_ else pd.Series([np.nan]*len(df_fd))
    if "Date" in df_fd.columns:
        df_fd["date"] = pd.to_datetime(df_fd["Date"], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%d")
    else:
        df_fd["date"] = pd.NaT
    out = pd.DataFrame({
        "date": df_fd["date"],
        "home_team": df_fd["HomeTeam"].astype(str).apply(normalize_team),
        "away_team": df_fd["AwayTeam"].astype(str).apply(normalize_team),
        "home_odds": H, "draw_odds": D, "away_odds": A
    }).dropna(subset=["date","home_team","away_team"])
    return out

async def fetch_fd_season(session, season: int) -> pd.DataFrame:
    code = fd_code_for_season(season); url = FD_BASE.format(code=code)
    text = await download_text(session, url)
    from io import StringIO; import pandas as pd
    df = pd.read_csv(StringIO(text))
    df = extract_fd_odds(df); df["season"] = season
    return df

async def build(seasons, outpath, include_odds: bool):
    async with aiohttp.ClientSession() as session:
        understat_dfs = await asyncio.gather(*[fetch_understat_season(session, s) for s in seasons])
        udf = pd.concat(understat_dfs, ignore_index=True)
        if include_odds:
            fd_dfs = await asyncio.gather(*[fetch_fd_season(session, s) for s in seasons])
            fdf = pd.concat(fd_dfs, ignore_index=True)
            merged = udf.merge(fdf, on=["season","date","home_team","away_team"], how="left")
        else:
            merged = udf.copy(); merged["home_odds"] = np.nan; merged["draw_odds"] = np.nan; merged["away_odds"] = np.nan
    merged = merged[["date","league","home_team","away_team","home_goals","away_goals","home_xg","away_xg","home_odds","draw_odds","away_odds"]].sort_values("date")
    import os; os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    merged.to_csv(outpath, index=False); print(f"Wrote {outpath} with {len(merged)} rows.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", type=int, default=[2022, 2023, 2024])
    ap.add_argument("--out", default="data/football_history.csv")
    ap.add_argument("--include_odds", action="store_true")
    args = ap.parse_args()
    asyncio.run(build(args.seasons, args.out, args.include_odds))

if __name__ == "__main__":
    main()
