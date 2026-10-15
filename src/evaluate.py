"""Print a previously generated evaluation report."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="artifacts/metrics.json")
    args = parser.parse_args()
    print(Path(args.metrics).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
