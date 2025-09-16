
import argparse, sys
from .data_builders.understat_epl import main as build_understat_main
from .data_builders.epl_fixtures import main as fixtures_main
from .train_backtest import main as train_main
from .predict import main as predict_main
from .calibration import main as calib_main

def main():
    parser = argparse.ArgumentParser(prog="sports-predictor", description="Sports Predictor CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sp_build = sub.add_parser("build-epl", help="Build EPL history from Understat (+ Football-Data odds)")
    sp_build.add_argument("--seasons", nargs="+", type=int, default=[2022, 2023, 2024])
    sp_build.add_argument("--out", default="data/football_history.csv")
    sp_build.add_argument("--include_odds", action="store_true")

    sp_fix = sub.add_parser("fetch-fixtures", help="Fetch EPL fixtures (Football-Data.org API)")
    sp_fix.add_argument("--out", default="data/football_fixtures.csv")
    sp_fix.add_argument("--date_from", default=None)
    sp_fix.add_argument("--date_to", default=None)
    sp_fix.add_argument("--token", default=None)

    sp_train = sub.add_parser("train", help="Train & backtest a model")
    sp_train.add_argument("--sport", choices=["football","cricket"], required=True)
    sp_train.add_argument("--data", required=True)

    sp_predict = sub.add_parser("predict", help="Score fixtures using a trained model")
    sp_predict.add_argument("--sport", choices=["football","cricket"], required=True)
    sp_predict.add_argument("--history", required=True)
    sp_predict.add_argument("--fixtures", required=True)
    sp_predict.add_argument("--out", required=True)

    sp_calib = sub.add_parser("calibrate", help="Generate calibration and market comparison reports")
    sp_calib.add_argument("--history", required=True)
    sp_calib.add_argument("--preds", required=True)
    sp_calib.add_argument("--outdir", default="reports")

    args, unknown = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + unknown

    if args.cmd == "build-epl":
        sys.argv = [sys.argv[0], "--out", args.out] + (["--include_odds"] if args.include_odds else []) + ["--seasons"] + list(map(str, args.seasons)); return build_understat_main()
    if args.cmd == "fetch-fixtures":
        sys.argv = [sys.argv[0], "--out", args.out] + ([] if args.date_from is None else ["--date_from", args.date_from]) + ([] if args.date_to is None else ["--date_to", args.date_to]) + ([] if args.token is None else ["--token", args.token]); return fixtures_main()
    if args.cmd == "train":
        sys.argv = [sys.argv[0], "--sport", args.sport, "--data", args.data]; return train_main()
    if args.cmd == "predict":
        sys.argv = [sys.argv[0], "--sport", args.sport, "--history", args.history, "--fixtures", args.fixtures, "--out", args.out]; return predict_main()
    if args.cmd == "calibrate":
        sys.argv = [sys.argv[0], "--history", args.history, "--preds", args.preds, "--outdir", args.outdir]; return calib_main()

if __name__ == "__main__":
    main()
