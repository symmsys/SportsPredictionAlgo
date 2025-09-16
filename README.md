
# Sports Predictor — EPL + Cricket

All-in-one package:
- Team-specific Elo (with per-team HFA) + Poisson with time-decay
- League config via YAML
- Understat xG + Football-Data odds builder (EPL)
- Fixtures fetcher (Football-Data.org)
- CLI (`python -m sports_predictor ...`)
- Dockerfile
- Calibration report
- GitHub Actions: **Daily run + Email CSV + ROI + Slack/Discord webhook**

## Quick start
```bash
pip install -r requirements.txt
# Build EPL history
python -m sports_predictor build-epl --seasons 2022 2023 2024 --include_odds --out data/football_history.csv
# Train
python -m sports_predictor train --sport football --data data/football_history.csv
# Fixtures (requires FOOTBALL_DATA_TOKEN env or --token)
python -m sports_predictor fetch-fixtures --out data/football_fixtures.csv
# Predict
python -m sports_predictor predict --sport football --history data/football_history.csv --fixtures data/football_fixtures.csv --out out_premierleague.csv
# Calibration
python -m sports_predictor calibrate --history data/football_history.csv --preds out_premierleague.csv --outdir reports
```

## Daily automation (GitHub Actions)
See `.github/workflows/epl_daily_email_roi_webhook.yml` and set repo secrets:
- `FOOTBALL_DATA_TOKEN`
- Email: `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `TO_EMAIL`, `FROM_EMAIL`
- Webhook: `WEBHOOK_URL` (Slack/Discord)

Outputs:
- `out_premierleague.csv`
- `reports/edges.csv`
- `reports/summary.txt`
