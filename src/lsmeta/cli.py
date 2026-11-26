"""Prepare the fixed split and train the two-stage LS-Meta recommender."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from lsmeta.config import project_root, resolve_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("train", help="Train the main LS-Meta model")
    run.add_argument("--dataset", default="gowalla", help="Gowalla, Yelp2020, or Amazon-Book")
    run.add_argument("--data-root", type=Path, default=project_root() / "data")
    run.add_argument("--output-dir", type=Path, help="New or empty run directory")
    run.add_argument("--seed", type=int, default=2024)
    run.add_argument("--ollama-url", help="Override the local Ollama endpoint")
    run.add_argument("--show-config", action="store_true", help="Print settings and exit before training")
    args = parser.parse_args()

    config = resolve_config(args.dataset)
    config["paths"]["data_root"] = str(args.data_root.resolve())
    if args.ollama_url:
        config["supervisor"]["llm"]["endpoint"] = args.ollama_url
    if args.show_config:
        print(json.dumps({"training_seed": args.seed, "config": config}, indent=2))
        return

    from lsmeta.training.pipeline import run_pipeline

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or project_root() / "runs" / config["dataset"]["name"] / f"seed_{args.seed}_{timestamp}"
    result = run_pipeline(config, args.seed, output)
    print(json.dumps({"output_dir": str(output.resolve()), "test_metrics": result}, indent=2))


if __name__ == "__main__":
    main()
