from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .generate import generate_dataset, save_dataset
from .pipeline import predict_latest, run_pipeline
from .multivariate import generate_all_sensor_dataset, load_all_sensor_config
from .multivariate_pipeline import predict_all_sensors, run_all_sensor_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="GROUND-LSTM offline synthetic threshold-exceedance prototype")
    parser.add_argument("--config", default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate"); generate.add_argument("--profile", choices=("small", "standard"), default="small"); generate.add_argument("--output", default="data/generated/synthetic_raw.csv")
    run = commands.add_parser("run"); run.add_argument("--profile", choices=("small", "standard"), default="small"); run.add_argument("--raw", default=None); run.add_argument("--output-dir", default=None)
    predict = commands.add_parser("predict"); predict.add_argument("--raw", required=True); predict.add_argument("--artifacts", default="artifacts"); predict.add_argument("--scenario-id", default=None)
    generate_all = commands.add_parser("generate-all-sensors"); generate_all.add_argument("--size-profile", choices=("small", "standard"), default="small"); generate_all.add_argument("--sampling-profile", choices=("demo_profile", "company_literal_profile"), default="demo_profile"); generate_all.add_argument("--output", default="data/generated/synthetic_all_sensors_raw.csv")
    run_all = commands.add_parser("run-all-sensors"); run_all.add_argument("--size-profile", choices=("small", "standard"), default="small"); run_all.add_argument("--sampling-profile", choices=("demo_profile", "company_literal_profile"), default="demo_profile"); run_all.add_argument("--raw", default=None); run_all.add_argument("--output-dir", default=None); run_all.add_argument("--all-config", default=None)
    predict_all = commands.add_parser("predict-all-sensors"); predict_all.add_argument("--raw", required=True); predict_all.add_argument("--artifacts", default="artifacts_all_sensors"); predict_all.add_argument("--scenario-id", default=None); predict_all.add_argument("--sampling-profile", choices=("demo_profile", "company_literal_profile"), default="demo_profile"); predict_all.add_argument("--all-config", default=None)
    args = parser.parse_args(); config = load_config(args.config)
    if args.command == "generate":
        path = save_dataset(generate_dataset(config, args.profile), args.output); print(path)
    elif args.command == "run":
        if args.output_dir: config["project"]["output_dir"] = args.output_dir
        path = run_pipeline(config, args.profile, args.raw); print(f"artifacts: {path}")
    elif args.command == "predict":
        result = predict_latest(Path(args.raw), Path(args.artifacts), config, args.scenario_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "generate-all-sensors":
        all_config = load_all_sensor_config()
        frame = generate_all_sensor_dataset(all_config, args.size_profile, args.sampling_profile)
        path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True); frame.to_csv(path, index=False); print(path)
    elif args.command == "run-all-sensors":
        all_config = load_all_sensor_config(args.all_config)
        if args.output_dir: all_config["project"]["output_dir"] = args.output_dir
        print(f"artifacts: {run_all_sensor_pipeline(all_config, args.size_profile, args.sampling_profile, args.raw)}")
    else:
        all_config = load_all_sensor_config(args.all_config)
        result = predict_all_sensors(Path(args.raw), Path(args.artifacts), all_config, args.sampling_profile, args.scenario_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
