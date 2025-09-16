
import argparse, os, pandas as pd, numpy as np, matplotlib.pyplot as plt

def implied_probs_from_odds(h, d, a):
    arr = np.array([h, d, a], dtype=float)
    if np.any(arr<=0) or np.any(~np.isfinite(arr)):
        return np.array([np.nan, np.nan, np.nan])
    inv = 1.0 / arr; over = inv.sum()
    return inv / over if over>0 else np.array([np.nan, np.nan, np.nan])

def brier(y_true, p): return np.mean((p - y_true)**2)
def logloss(y_true, p, eps=1e-12):
    p = np.clip(p, eps, 1-eps); return -np.mean(y_true*np.log(p) + (1-y_true)*np.log(1-p))

def reliability_curve(y_true, p, bins=10):
    edges = np.linspace(0,1,bins+1); idx = np.digitize(p, edges)-1
    out = []
    for b in range(bins):
        m = idx==b
        out.append(((edges[b]+edges[b+1])/2, np.nan if m.sum()==0 else y_true[m].mean(), m.sum()))
    return pd.DataFrame(out, columns=["bin_center","empirical","count"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--outdir", default="reports")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    hist = pd.read_csv(args.history, parse_dates=["date"])
    preds = pd.read_csv(args.preds, parse_dates=["date"])
    df = preds.merge(hist[["date","home_team","away_team","home_goals","away_goals","home_odds","draw_odds","away_odds"]],
                     on=["date","home_team","away_team"], how="left")
    y = (df["home_goals"] > df["away_goals"]).astype(int).values
    p_home = df["home_win_prob"].values
    print("Home-win LogLoss:", round(logloss(y, p_home),4))
    print("Home-win Brier:", round(brier(y, p_home),4))
    rc = reliability_curve(y, p_home, bins=10)
    rc.to_csv(os.path.join(args.outdir, "calibration_homewin_bins.csv"), index=False)
    plt.figure(); plt.plot([0,1],[0,1]); plt.scatter(rc["bin_center"], rc["empirical"]); plt.xlabel("Pred P(home)"); plt.ylabel("Empirical"); plt.title("Calibration — Home Win"); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "calibration_homewin.png"), dpi=160); plt.close()
    if df[["home_odds","draw_odds","away_odds"]].notna().any().any():
        imp = df.apply(lambda r: implied_probs_from_odds(r["home_odds"], r["draw_odds"], r["away_odds"]), axis=1, result_type="expand")
        imp.columns = ["imp_home","imp_draw","imp_away"]; df = pd.concat([df, imp], axis=1)
        comp = df[["date","home_team","away_team","home_win_prob","draw_prob","away_win_prob","imp_home","imp_draw","imp_away"]]
        comp.to_csv(os.path.join(args.outdir, "model_vs_market.csv"), index=False)
        plt.figure(); plt.scatter(comp["imp_home"], comp["home_win_prob"]); plt.xlabel("Market implied P(home)"); plt.ylabel("Model P(home)"); plt.title("Model vs Market — Home"); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "model_vs_market_home.png"), dpi=160); plt.close()

if __name__ == "__main__":
    main()
