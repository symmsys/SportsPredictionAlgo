
import argparse, os, pandas as pd, numpy as np
from .features import build_football_features, build_cricket_features
from .models import StackingEnsemble

def predict_football(hist_path: str, fixtures_path: str, out_path: str):
    df_hist = pd.read_csv(hist_path, parse_dates=['date'])
    fixtures = pd.read_csv(fixtures_path, parse_dates=['date'])
    X, pois, elo = build_football_features(df_hist, fixtures)
    model_path = 'models/football_ensemble.joblib'
    if os.path.exists(model_path):
        ens = StackingEnsemble().load(model_path)
        cols = ['elo_home_prob','pois_home_prob','pois_draw_prob','pois_away_prob','home_goals_mean','away_goals_mean']
        p_home = ens.predict_proba(X[cols])
        p_draw = X['pois_draw_prob'].values
        p_away = 1 - p_home - p_draw
    else:
        p_draw = X['pois_draw_prob'].values
        p_home = 0.6*X['pois_home_prob'].values + 0.4*X['elo_home_prob'].values * (1 - p_draw)
        p_away = 1 - p_home - p_draw
    out = fixtures.copy()
    out['home_win_prob'] = np.clip(p_home, 0.01, 0.98)
    out['draw_prob'] = np.clip(p_draw, 0.01, 0.98)
    out['away_win_prob'] = np.clip(p_away, 0.01, 0.98)
    out['home_goals_mean'] = X['home_goals_mean'].values
    out['away_goals_mean'] = X['away_goals_mean'].values
    out.to_csv(out_path, index=False); print(f'Wrote {out_path}')

def predict_cricket(hist_path: str, fixtures_path: str, out_path: str):
    df_hist = pd.read_csv(hist_path, parse_dates=['date'])
    fixtures = pd.read_csv(fixtures_path, parse_dates=['date'])
    X, bt = build_cricket_features(df_hist, fixtures)
    model_path = 'models/cricket_ensemble.joblib'
    if os.path.exists(model_path):
        ens = StackingEnsemble().load(model_path)
        p_team1 = ens.predict_proba(X[['bt_team1_prob']])
    else:
        p_team1 = X['bt_team1_prob'].values
    out = fixtures.copy()
    out['team1_win_prob'] = np.clip(p_team1, 0.01, 0.99)
    out['team2_win_prob'] = 1 - out['team1_win_prob']
    out.to_csv(out_path, index=False); print(f'Wrote {out_path}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sport', choices=['football','cricket'], required=True)
    ap.add_argument('--history', required=True)
    ap.add_argument('--fixtures', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.sport=='football':
        predict_football(args.history, args.fixtures, args.out)
    else:
        predict_cricket(args.history, args.fixtures, args.out)

if __name__ == '__main__':
    main()
