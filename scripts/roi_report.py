
import argparse, os, pandas as pd, numpy as np

def implied_probs_from_odds(h, d, a):
    arr = np.array([h, d, a], dtype=float)
    if np.any(arr<=0) or np.any(~np.isfinite(arr)):
        return np.array([np.nan, np.nan, np.nan])
    inv = 1.0/arr; over = inv.sum(); return inv/over if over>0 else np.array([np.nan, np.nan, np.nan])

def edge_table(preds: pd.DataFrame) -> pd.DataFrame:
    df = preds.copy()
    if not set(['home_odds','draw_odds','away_odds']).issubset(df.columns): return pd.DataFrame()
    imp = df.apply(lambda r: implied_probs_from_odds(r.get('home_odds'), r.get('draw_odds'), r.get('away_odds')), axis=1, result_type='expand')
    imp.columns = ['imp_home','imp_draw','imp_away']; df = pd.concat([df, imp], axis=1)
    df['edge_home'] = df['home_win_prob'] - df['imp_home']
    df['edge_draw'] = df['draw_prob'] - df['imp_draw']
    df['edge_away'] = df['away_win_prob'] - df['imp_away']
    long = df.melt(id_vars=['date','league','home_team','away_team','home_win_prob','draw_prob','away_win_prob','home_odds','draw_odds','away_odds','imp_home','imp_draw','imp_away'],
                   value_vars=['edge_home','edge_draw','edge_away'], var_name='bet', value_name='edge')
    def map_prob(row): return row['home_win_prob'] if row['bet']=='edge_home' else row['draw_prob'] if row['bet']=='edge_draw' else row['away_win_prob']
    def map_odds(row): return row['home_odds'] if row['bet']=='edge_home' else row['draw_odds'] if row['bet']=='edge_draw' else row['away_odds']
    long['model_prob'] = long.apply(map_prob, axis=1); long['price'] = long.apply(map_odds, axis=1)
    long['ev_per_unit'] = long['model_prob']*(long['price']-1) - (1 - long['model_prob'])
    return long.sort_values('ev_per_unit', ascending=False)

def summarize_edges(long: pd.DataFrame, top_n: int = 5) -> str:
    if long.empty: return "No odds found in predictions file; edge/ROI report skipped."
    head = long.head(top_n); lines = ["Top value picks (EV per 1 unit):"]
    for _,r in head.iterrows():
        fixture = f"{r['home_team']} vs {r['away_team']} ({str(r['date'])[:10]})"
        side = r['bet'].replace('edge_','').upper()
        lines.append(f"- {fixture} — {side}: price {r['price']:.2f}, model p {r['model_prob']:.2%}, EV/unit {r['ev_per_unit']:.2%}")
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True); ap.add_argument('--outdir', default='reports'); ap.add_argument('--top_n', type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    preds = pd.read_csv(args.preds, parse_dates=['date'])
    long = edge_table(preds)
    if not long.empty: long.to_csv(os.path.join(args.outdir, 'edges.csv'), index=False)
    summary = summarize_edges(long, top_n=args.top_n)
    with open(os.path.join(args.outdir, 'summary.txt'),'w') as f: f.write(summary)
    print(summary)

if __name__ == '__main__': main()
