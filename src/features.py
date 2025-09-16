
import numpy as np
import pandas as pd
from typing import Tuple, Dict
from .models import EloModel, FootballPoissonModel, CricketBTModel
from .config import load_league_settings

def _estimate_team_hfa_points(df_hist: pd.DataFrame, scale: float = 25.0) -> Dict[str, float]:
    if df_hist.empty:
        return {}
    tmp = df_hist.copy()
    tmp['home_points'] = np.where(tmp['home_goals']>tmp['away_goals'], 3,
                           np.where(tmp['home_goals']==tmp['away_goals'], 1, 0))
    tmp['away_points'] = np.where(tmp['away_goals']>tmp['home_goals'], 3,
                           np.where(tmp['home_goals']==tmp['away_goals'], 1, 0))
    home = tmp.groupby('home_team')['home_points'].agg(['sum','count']).rename(columns={'sum':'hp','count':'hg'})
    away = tmp.groupby('away_team')['away_points'].agg(['sum','count']).rename(columns={'sum':'ap','count':'ag'})
    df = home.join(away, how='outer').fillna(0)
    df['ppg_home'] = df['hp'] / df['hg'].replace(0, np.nan)
    df['ppg_away'] = df['ap'] / df['ag'].replace(0, np.nan)
    df['ppg_home'].fillna(df['ppg_home'].mean(), inplace=True)
    df['ppg_away'].fillna(df['ppg_away'].mean(), inplace=True)
    diff = df['ppg_home'] - df['ppg_away']
    std = diff.std(ddof=0)
    z = (diff - diff.mean()) / (std if std>1e-6 else 1.0)
    return (z * scale).to_dict()

def _detect_league(df_hist: pd.DataFrame, fixtures: pd.DataFrame) -> str:
    for df in [fixtures, df_hist]:
        if 'league' in df.columns and df['league'].notna().any():
            return df['league'].dropna().mode().iloc[0]
    return 'Default'

def build_football_features(df_hist: pd.DataFrame, fixtures: pd.DataFrame, half_life_days: float = None) -> Tuple[pd.DataFrame, FootballPoissonModel, EloModel]:
    league = _detect_league(df_hist, fixtures)
    ls = load_league_settings(league)['football']
    if half_life_days is None:
        half_life_days = ls.get('half_life_days', 240)
    hfa_adj = _estimate_team_hfa_points(df_hist, scale=float(ls.get('hfa_team_scale', 25)))
    elo = EloModel(hfa_global=float(ls.get('hfa_global', 60)), hfa_team=hfa_adj)
    for _,r in df_hist.sort_values('date').iterrows():
        elo.update_match(r['home_team'], r['away_team'], int(r['home_goals']), int(r['away_goals']))
    pois = FootballPoissonModel(half_life_days=float(half_life_days))
    pois.fit(df_hist)
    rows = []
    for _,r in fixtures.iterrows():
        home, away = r['home_team'], r['away_team']
        eh = elo.match_prob(home, away)
        hp, dp, ap, lh, la = pois.probs(home, away)
        rows.append({
            'home_team': home, 'away_team': away,
            'elo_home_prob': eh,
            'pois_home_prob': hp, 'pois_draw_prob': dp, 'pois_away_prob': ap,
            'home_goals_mean': lh, 'away_goals_mean': la
        })
    X = pd.DataFrame(rows)
    return X, pois, elo

def build_football_training_matrix(df_hist: pd.DataFrame, half_life_days: float = None) -> Tuple[pd.DataFrame, np.ndarray]:
    league = _detect_league(df_hist, pd.DataFrame())
    ls = load_league_settings(league)['football']
    if half_life_days is None:
        half_life_days = ls.get('half_life_days', 240)
    df = df_hist.copy().sort_values('date').reset_index(drop=True)
    X_rows, y = [], []
    for i,r in df.iterrows():
        prior = df.iloc[:i]
        if len(prior) < 6: continue
        hfa_adj = _estimate_team_hfa_points(prior, scale=float(ls.get('hfa_team_scale', 25)))
        elo = EloModel(hfa_global=float(ls.get('hfa_global', 60)), hfa_team=hfa_adj)
        for _,rr in prior.iterrows():
            elo.update_match(rr['home_team'], rr['away_team'], int(rr['home_goals']), int(rr['away_goals']))
        pois = FootballPoissonModel(half_life_days=float(half_life_days))
        pois.fit(prior)
        eh = elo.match_prob(r['home_team'], r['away_team'])
        hp, dp, ap, lh, la = pois.probs(r['home_team'], r['away_team'])
        X_rows.append({
            'elo_home_prob': eh,
            'pois_home_prob': hp, 'pois_draw_prob': dp, 'pois_away_prob': ap,
            'home_goals_mean': lh, 'away_goals_mean': la
        })
        y.append(1 if r['home_goals']>r['away_goals'] else 0)
    X = pd.DataFrame(X_rows).fillna(0.5)
    return X, np.array(y)

def build_cricket_features(df_hist: pd.DataFrame, fixtures: pd.DataFrame):
    bt = CricketBTModel(); bt.fit(df_hist)
    rows = []
    for _,r in fixtures.iterrows():
        p = bt.prob_team1(r['team1'], r['team2'])
        rows.append({'team1': r['team1'], 'team2': r['team2'], 'bt_team1_prob': p})
    return pd.DataFrame(rows), bt

def build_cricket_training_matrix(df_hist: pd.DataFrame):
    df = df_hist.copy().sort_values('date').reset_index(drop=True)
    X_rows, y = [], []
    for i,r in df.iterrows():
        prior = df.iloc[:i]
        if len(prior) < 3: continue
        bt = CricketBTModel(); bt.fit(prior)
        if r['winner'] not in ['team1','team2']: continue
        p = bt.prob_team1(r['team1'], r['team2'])
        X_rows.append({'bt_team1_prob': p})
        y.append(1 if r['winner']=='team1' else 0)
    X = pd.DataFrame(X_rows).fillna(0.5)
    return X, np.array(y)
