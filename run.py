"""
SupplyShield AI v2 — One-Command Pipeline Runner
Runs: Load Config -> Simulate Data -> 18-Rule & Leakage Audit -> Export Artifacts.
"""

import argparse
import os
import sys
import time

import yaml

from src.exporters import export_all_artifacts
from src.simulation import run_simulation
from src.validator import run_validation_and_audit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def print_progress(message: str, pct: float):
    """Prints a clean progress line to the terminal."""
    print(f"  [{int(pct * 100):3d}%] {message}")


def load_config(config_path: str) -> dict:
    """Loads YAML settings from disk."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="SupplyShield AI v2 — Run the complete supply chain data pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join("configs", "default.yaml"),
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--records",
        type=int,
        default=None,
        help="Optional override for number of rows (e.g., --records 350000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for random seed (e.g., --seed 42)",
    )
    parser.add_argument(
        "--excel",
        action="store_true",
        help="Include the 4-sheet Excel (.xlsx) workbook export",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join("outputs", "latest"),
        help="Folder where all generated files are saved (default: outputs/latest)",
    )
    args = parser.parse_args()

    start_time = time.time()
    config = load_config(args.config)

    # Apply any optional command-line overrides (in memory only)
    if args.records is not None:
        config["simulation"]["records"] = args.records
    if args.seed is not None:
        config["simulation"]["seed"] = args.seed
    if args.excel:
        config["export"]["excel"] = True

    output_dir = os.path.abspath(args.output_dir)

    print("=" * 72)
    print("SUPPLYSHIELD AI v2 — PIPELINE RUN")
    print("=" * 72)
    print(f"Config File : {os.path.abspath(args.config)}")
    print(f"Rows / Seed : {config['simulation']['records']:,} rows | seed={config['simulation']['seed']}")
    print(f"Output Dir  : {output_dir}")
    print("-" * 72)

    # Stage 1: Simulate
    print("Stage 1/3: Generating synthetic supply chain data...")
    df = run_simulation(config, progress_cb=print_progress)

    # Stage 2: Validate & Audit
    print("\nStage 2/3: Running 18-rule data quality & ML leakage audit...")
    audit_result = run_validation_and_audit(df, config)
    verdict = "PASS" if audit_result["all_passed"] else "FAIL"
    print(f"  Verdict: {verdict} ({audit_result['passed_count']}/{audit_result['total_rules']} rules passed)")

    # Show any failed rules clearly
    for rule in audit_result["rules"]:
        if not rule["passed"]:
            print(f"  [FAIL] {rule['rule_id']} — {rule['name']}: {rule['detail']}")

    # Stage 3: Export Files
    print("\nStage 3/3: Saving files to disk...")
    artifacts = export_all_artifacts(
        df=df,
        audit_result=audit_result,
        config=config,
        output_dir=output_dir,
        start_time=start_time,
        progress_cb=print_progress,
    )

    elapsed = time.time() - start_time
    print("\n" + "=" * 72)
    print(f"DONE in {elapsed:.2f}s | Status: {verdict}")
    print("Files saved to your computer:")
    for label, info in artifacts.items():
        if "size_mb" in info:
            print(f"  - {label:18s}: {info['path']} ({info['size_mb']:.2f} MB)")
        else:
            size_kb = os.path.getsize(info["path"]) / 1024
            print(f"  - {label:18s}: {info['path']} ({size_kb:.1f} KB)")
    print("=" * 72)

    if not audit_result["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()