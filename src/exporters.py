"""
SupplyShield AI v2 — Multi-Format Exporter & Provenance Manifest Writer
Writes Parquet, CSV, optional 4-sheet Excel, validation_report.txt, and generation_manifest.json
into a single clean output directory (outputs/latest/).
"""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd
import xlsxwriter

from src.validator import format_validation_report


def _compute_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        rows.append({
            "column_name": col,
            "dtype": str(df[col].dtype),
            "non_null_count": int(df[col].notnull().sum()),
            "unique_values": int(df[col].nunique()),
            "sample_value": str(df[col].iloc[0]) if len(df) > 0 else "",
        })
    return pd.DataFrame(rows)


def _build_validation_summary(audit_result: dict) -> pd.DataFrame:
    return pd.DataFrame(audit_result["rules"])[["rule_id", "name", "status", "detail"]]


def _build_risk_reference() -> pd.DataFrame:
    ref = [
        ("Supplier Risk Band", "Low Risk", "Composite Score: 0.00 - 29.99", "Standard terms, annual audit"),
        ("Supplier Risk Band", "Moderate Risk", "Composite Score: 30.00 - 54.99", "Quarterly risk review"),
        ("Supplier Risk Band", "High Risk", "Composite Score: 55.00 - 74.99", "Monthly monitoring, +15% safety stock"),
        ("Supplier Risk Band", "Critical Risk", "Composite Score: 75.00 - 100.00", "Executive escalation, dual-sourcing mandate"),
        ("Transport Mode", "Air", "2 - 6 planned days", "Fastest, highest cost, priority goods"),
        ("Transport Mode", "Ocean", "16 - 48 planned days", "Primary volume, susceptible to port bottlenecks"),
        ("Transport Mode", "Road", "2 - 12 planned days", "Continental trucking, border crossing friction"),
        ("Transport Mode", "Rail", "10 - 26 planned days", "Cross-country intermodal freight"),
        ("Transport Mode", "Multimodal", "14 - 34 planned days", "Sea-air / sea-rail hub transfer"),
    ]
    return pd.DataFrame(ref, columns=["domain", "code_or_band", "specification", "business_context"])


def _write_excel_workbook(df: pd.DataFrame, audit_result: dict, xlsx_path: str):
    workbook = xlsxwriter.Workbook(xlsx_path, {"constant_memory": True, "default_date_format": "yyyy-mm-dd"})
    hdr_main = workbook.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#1E3A8A", "border": 1})
    hdr_aux = workbook.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#0F766E", "border": 1})

    # Sheet 1: Supply_Chain_Risk_Data
    ws1 = workbook.add_worksheet("Supply_Chain_Risk_Data")
    ws1.freeze_panes(1, 0)
    ws1.write_row(0, 0, list(df.columns), hdr_main)
    for r_idx, row in enumerate(df.itertuples(index=False), start=1):
        ws1.write_row(r_idx, 0, row)
    ws1.autofilter(0, 0, len(df), len(df.columns) - 1)

    # Sheet 2: Data_Dictionary
    dict_df = _build_data_dictionary(df)
    ws2 = workbook.add_worksheet("Data_Dictionary")
    ws2.freeze_panes(1, 0)
    ws2.write_row(0, 0, list(dict_df.columns), hdr_aux)
    for r_idx, row in enumerate(dict_df.itertuples(index=False), start=1):
        ws2.write_row(r_idx, 0, row)

    # Sheet 3: Validation_Summary
    val_df = _build_validation_summary(audit_result)
    ws3 = workbook.add_worksheet("Validation_Summary")
    ws3.freeze_panes(1, 0)
    ws3.write_row(0, 0, list(val_df.columns), hdr_aux)
    for r_idx, row in enumerate(val_df.itertuples(index=False), start=1):
        ws3.write_row(r_idx, 0, row)

    # Sheet 4: Risk_Reference_Data
    ref_df = _build_risk_reference()
    ws4 = workbook.add_worksheet("Risk_Reference_Data")
    ws4.freeze_panes(1, 0)
    ws4.write_row(0, 0, list(ref_df.columns), hdr_aux)
    for r_idx, row in enumerate(ref_df.itertuples(index=False), start=1):
        ws4.write_row(r_idx, 0, row)

    workbook.close()


def export_all_artifacts(
    df: pd.DataFrame,
    audit_result: dict,
    config: dict,
    output_dir: str,
    start_time: float,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """Exports all enabled dataset formats, validation report, and JSON manifest."""
    os.makedirs(output_dir, exist_ok=True)
    export_cfg = config["export"]
    artifacts = {}

    if export_cfg.get("parquet", True):
        if progress_cb:
            progress_cb("Saving Parquet dataset...", 0.25)
        pq_path = os.path.join(output_dir, "supplyshield_dataset.parquet")
        df.to_parquet(pq_path, index=False, engine="pyarrow")
        artifacts["parquet"] = {
            "path": os.path.abspath(pq_path),
            "size_mb": round(os.path.getsize(pq_path) / (1024 * 1024), 2),
            "sha256": _compute_sha256(pq_path),
        }

    if export_cfg.get("csv", True):
        if progress_cb:
            progress_cb("Saving CSV dataset...", 0.55)
        csv_path = os.path.join(output_dir, "supplyshield_dataset.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8")
        artifacts["csv"] = {
            "path": os.path.abspath(csv_path),
            "size_mb": round(os.path.getsize(csv_path) / (1024 * 1024), 2),
            "sha256": _compute_sha256(csv_path),
        }

    if export_cfg.get("excel", False):
        if progress_cb:
            progress_cb("Streaming 4-sheet Excel workbook...", 0.80)
        xlsx_path = os.path.join(output_dir, "supplyshield_workbook.xlsx")
        _write_excel_workbook(df, audit_result, xlsx_path)
        artifacts["excel"] = {
            "path": os.path.abspath(xlsx_path),
            "size_mb": round(os.path.getsize(xlsx_path) / (1024 * 1024), 2),
            "sha256": _compute_sha256(xlsx_path),
        }

    # Always write validation_report.txt
    report_path = os.path.join(output_dir, "validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(format_validation_report(audit_result, df))
    artifacts["validation_report"] = {"path": os.path.abspath(report_path)}

    # Always write generation_manifest.json
    manifest_path = os.path.join(output_dir, "generation_manifest.json")
    manifest = {
        "dataset_name": config["project"]["name"],
        "version": config["project"]["version"],
        "generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_duration_seconds": round(time.time() - start_time, 2),
        "records": len(df),
        "columns": len(df.columns),
        "seed": int(config["simulation"]["seed"]),
        "validation_passed": audit_result["all_passed"],
        "rules_passed": f"{audit_result['passed_count']}/{audit_result['total_rules']}",
        "risk_band_distribution": df["supplier_risk_band"].value_counts().to_dict(),
        "key_metrics": {
            "total_po_value_usd": round(float(df["purchase_order_value_usd"].sum()), 2),
            "total_disruption_cost_usd": round(float(df["estimated_disruption_cost_usd"].sum()), 2),
            "late_delivery_rate_pct": round(float(df["late_delivery_flag"].mean() * 100), 2),
            "disruption_rate_pct": round(float(df["disruption_flag"].mean() * 100), 2),
            "stockout_rate_pct": round(float(df["stockout_risk_flag"].mean() * 100), 2),
        },
        "artifacts": artifacts,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    artifacts["manifest"] = {"path": os.path.abspath(manifest_path)}

    if progress_cb:
        progress_cb("All files exported!", 1.0)
    return artifacts