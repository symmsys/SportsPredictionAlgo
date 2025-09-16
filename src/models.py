
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import joblib

@dataclass
class EloModel:
    k: float = 20.0
    hfa_global: float = 60.0
    hfa_team: Dict[str, float] = field(default_factory=dict)
    ratings: Dict[str, float] = field(default_factory=dict)

    def get(self, team: str) -> float:
        return self.ratings.get(team, 1500.0)

    def get_hfa(self, home_team: str) -> float:
        return self.hfa_global + self.hfa_team.get(home_team, 0.0)

    def expected(self, ra: float, rb: float) -> float:
        return 1.0 / (1 + 10 ** (-(ra - rb) / 400))

    def update_match(self, home: str, away: str, home_goals: int, away_goals: int) -> None:
        ra = self.get(home) + self.get_hfa(home)
        rb = self.get(away)
        ea = self.expected(ra, rb)
        sa = 1.0 if home_goals > away_goals else 0.0 if home_goals < away_goals else 0.5
        delta = self.k * (sa - ea)
        self.ratings[home] = self.get(home) + delta
        self.ratings[away] = self.get(away) - delta

    def match_prob(self, home: str, away: str) -> float:
        ra = self.get(home) + self.get_hfa(home)
        rb = self.get(away)
        return self.expected(ra, rb)

@dataclass
class FootballPoissonModel:
    global_home_rate: float = 1.4
    global_away_rate: float = 1.1
    attack: Dict[str, float] = field(default_factory=dict)
    defense: Dict[str, float] = field(default_factory=dict)
    reg: float = 0.05
    half_life_days: float = 240.0

    def _weights(self, dates: pd.Series) -> np.ndarray:
        if not np.issubdtype(dates.dtype, np.datetime64):
            dates = pd.to_datetime(dates, errors="coerce")
        max_date = dates.max()
        age = (max_date - dates).dt.days.clip(lower=0).fillna(0)
        w = np.power(0.5, age / max(self.half_life_days, 1.0))
        return w.values

    def fit(self, df: pd.DataFrame):
        df = df.copy()
        w = self._weights(df["date"]) if "date" in df.columns else np.ones(len(df))
        teams = pd.unique(df[["home_team","away_team"]].values.ravel("K"))
        self.attack = {t: 1.0 for t in teams}
        self.defense = {t: 1.0 for t in teams}
        gh = max(np.average(df["home_goals"], weights=w), 0.1)
        ga = max(np.average(df["away_goals"], weights=w), 0.1)
        self.global_home_rate, self.global_away_rate = gh, ga
        df["_w"] = w
        home_scored = df.groupby("home_team").apply(lambda g: np.average(g["home_goals"], weights=g["_w"]))
        away_scored = df.groupby("away_team").apply(lambda g: np.average(g["away_goals"], weights=g["_w"]))
        home_conceded = df.groupby("home_team").apply(lambda g: np.average(g["away_goals"], weights=g["_w"]))
        away_conceded = df.groupby("away_team").apply(lambda g: np.average(g["home_goals"], weights=g["_w"]))
        for t in teams:
            att = ((home_scored.get(t, gh) / gh) + (away_scored.get(t, ga) / ga)) / 2
            dfn = ((home_conceded.get(t, ga) / ga) + (away_conceded.get(t, gh) / gh)) / 2
            self.attack[t] = (1 - self.reg) * att + self.reg * 1.0
            self.defense[t] = (1 - self.reg) * dfn + self.reg * 1.0

    def means(self, home: str, away: str) -> Tuple[float, float]:
        lh = self.global_home_rate * self.attack.get(home,1.0) * (2 - self.defense.get(away,1.0))
        la = self.global_away_rate * self.attack.get(away,1.0) * (2 - self.defense.get(home,1.0))
        return max(lh,0.05), max(la,0.05)

    def probs(self, home: str, away: str, max_goals: int = 10):
        lh, la = self.means(home, away)
        ks = np.arange(0, max_goals+1)
        ph = np.exp(-lh) * np.power(lh, ks) / np.maximum(1, np.array([np.math.factorial(k) for k in ks]))
        pa = np.exp(-la) * np.power(la, ks) / np.maximum(1, np.array([np.math.factorial(k) for k in ks]))
        home_prob = sum(ph[i] * sum(pa[:i]) for i in range(1, len(ph)))
        draw_prob = sum(ph[i] * pa[i] for i in range(len(ph)))
        away_prob = 1 - home_prob - draw_prob
        return float(home_prob), float(draw_prob), float(away_prob), float(lh), float(la)

@dataclass
class CricketBTModel:
    team_strength: Dict[str, float] = field(default_factory=dict)
    calibrator: IsotonicRegression = None

    def fit(self, df: pd.DataFrame):
        d = df[df["winner"].isin(["team1","team2"])].copy()
        if d.empty:
            self.team_strength = {}
            self.calibrator = None
            return
        teams = pd.unique(d[["team1","team2"]].values.ravel("K"))
        idx = {t:i for i,t in enumerate(teams)}
        s = np.zeros(len(teams))
        def sigmoid(x): return 1/(1+np.exp(-x))
        lr, iters = 0.1, 400
        for _ in range(iters):
            grad = np.zeros_like(s)
            for _,row in d.iterrows():
                a = idx[row["team1"]]; b = idx[row["team2"]]
                z = s[a] - s[b]; p = sigmoid(z)
                y = 1.0 if row["winner"]=="team1" else 0.0
                grad[a] += (y - p); grad[b] -= (y - p)
            s += lr * grad / max(1,len(d))
        self.team_strength = {t: s[idx[t]] for t in teams}
        xs, ys = [], []
        for _,row in d.iterrows():
            z = self.team_strength[row["team1"]] - self.team_strength[row["team2"]]
            p = sigmoid(z)
            xs.append(p); ys.append(1.0 if row["winner"]=="team1" else 0.0)
        if len(xs) >= 10:
            self.calibrator = IsotonicRegression(out_of_bounds="clip").fit(xs, ys)

    def prob_team1(self, team1: str, team2: str) -> float:
        s1 = self.team_strength.get(team1, 0.0)
        s2 = self.team_strength.get(team2, 0.0)
        z = s1 - s2
        p = 1/(1+np.exp(-z))
        if self.calibrator is not None:
            p = float(self.calibrator.transform([p])[0])
        return float(np.clip(p, 0.01, 0.99))

@dataclass
class StackingEnsemble:
    sport: str = "football"
    clf: LogisticRegression = field(default_factory=lambda: LogisticRegression(max_iter=1000))
    fitted: bool = False

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.clf.fit(X.values, y); self.fitted = True

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(X.values)[:,1]

    def save(self, path: str):
        joblib.dump({"sport": self.sport, "clf": self.clf, "fitted": self.fitted}, path)

    def load(self, path: str):
        obj = joblib.load(path)
        self.sport = obj["sport"]; self.clf = obj["clf"]; self.fitted = obj["fitted"]
        return self
