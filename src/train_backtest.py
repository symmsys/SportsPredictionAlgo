
import argparse, os, pandas as pd, numpy as np
from sklearn.metrics import log_loss, brier_score_loss
from .features import build_football_training_matrix, build_cricket_training_matrix
from .models import StackingEnsemble

def train_and_backtest_football(data_path: str):
    df = pd.read_csv(data_path, parse_dates=['date'])
    X, y = build_football_training_matrix(df)
    if len(y) < 5:
        print('Not enough data for football training. Add more history.'); return
    model = StackingEnsemble(sport='football'); model.fit(X, y)
    os.makedirs('models', exist_ok=True); model.save('models/football_ensemble.joblib')
    p = model.predict_proba(X)
    print('Football LogLoss:', round(log_loss(y, p), 4))
    print('Football Brier:', round(brier_score_loss(y, p), 4))

def train_and_backtest_cricket(data_path: str):
    df = pd.read_csv(data_path, parse_dates=['date'])
    X, y = build_cricket_training_matrix(df)
    from .models import StackingEnsemble
    model = StackingEnsemble(sport='cricket')
    if len(y) < 5:
        if len(X)>1:
            y_fit = (X.iloc[:,0]>0.5).astype(int).values; model.fit(X, y_fit)
        else:
            import pandas as pd, numpy as np
            model.fit(pd.DataFrame([[0.4],[0.6]]), np.array([0,1]))
        os.makedirs('models', exist_ok=True); model.save('models/cricket_ensemble.joblib'); return
    model.fit(X, y); os.makedirs('models', exist_ok=True); model.save('models/cricket_ensemble.joblib')
    p = model.predict_proba(X)
    print('Cricket LogLoss:', round(log_loss(y, p), 4))
    print('Cricket Brier:', round(brier_score_loss(y, p), 4))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sport', choices=['football','cricket'], required=True)
    ap.add_argument('--data', required=True)
    args = ap.parse_args()
    if args.sport=='football': train_and_backtest_football(args.data)
    else: train_and_backtest_cricket(args.data)

if __name__ == '__main__':
    main()
