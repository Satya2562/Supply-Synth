"""
SupplyShield AI v2 — Automated 18-Rule Data Quality & ML Target Leakage Auditor
Runs directly in memory on the generated DataFrame and produces structured PASS/FAIL results.
"""

from datetime import datetime, timezone
import numpy as np
import pandas as pd

from src.simulation import SCHEMA_COLUMNS

ALLOWED_ENUMS = {
    "supplier_tier": {"Tier 1", "Tier 2", "Tier 3"},
    "supplier_criticality": {"Critical", "High", "Medium", "Low"},
    "industry_segment": {
        "Electronics and semiconductors", "Automotive components",
        "Industrial machinery", "Healthcare equipment", "Consumer goods", "Energy systems",
    },
    "transport_mode": {"Ocean", "Air", "Road", "Rail", "Multimodal"},
    "purchase_priority": {"Critical", "High", "Standard", "Low"},
    "incoterm": {"FOB", "CIF", "DDP", "EXW", "FCA", "CIP", "DAP"},
    "supplier_risk_band": {"Low Risk", "Moderate Risk", "High Risk", "Critical Risk"},
    "mitigation_action": {
        "None", "Expedited Air Freight", "Safety Stock Drawdown",
        "Secondary Supplier Sourcing", "Buffer Inventory Allocation",
        "Production Schedule Adjustment", "Customs Expedited Clearance",
    },
    "mitigation_status": {
        "Not Required", "Successfully Mitigated", "Partially Mitigated",
        "Mitigation Failed", "Unmitigated Impact",
    },
    "data_source_type": {
        "Enterprise ERP (SAP S/4HANA)", "Supplier EDI 856 (ASN)",
        "Global TMS (Oracle Logistics)", "IoT Telematics / Port Sensor",
        "Carrier API (Direct Ocean/Air)",
    },
    "data_quality_status": {
        "Verified / Gold Standard", "Validated / Conforming", "Audited / Reconciled",
    },
}

PRE_SHIPMENT_FEATURES = [
    "financial_risk_score", "operational_risk_score", "logistics_risk_score",
    "cyber_risk_score", "geopolitical_risk_score", "environmental_risk_score",
    "concentration_risk_score", "composite_supplier_risk_score",
    "predicted_late_delivery_probability", "shipment_disruption_probability",
]


def run_validation_and_audit(df: pd.DataFrame, config: dict) -> dict:
    """Executes all 18 Data Quality & ML Target Leakage checks in memory."""
    expected_records = int(config["simulation"]["records"])
    bands = config["risk_band_thresholds"]
    rules = []

    def record_rule(rule_id: str, name: str, passed: bool, detail: str):
        rules.append({
            "rule_id": rule_id,
            "name": name,
            "status": "PASS" if bool(passed) else "FAIL",
            "passed": bool(passed),
            "detail": detail,
        })

    # RULE-01: Row & Column Count
    r1 = (len(df) == expected_records) and (list(df.columns) == SCHEMA_COLUMNS)
    record_rule("RULE-01", "Row & Column Schema", r1, f"{len(df):,} rows x {len(df.columns)} cols")

    # RULE-02: record_id Uniqueness & Format
    r2 = (df["record_id"].nunique() == len(df)) and df["record_id"].str.match(r"^REC-\d{7}$").all()
    record_rule("RULE-02", "Record ID Uniqueness", r2, f"{df['record_id'].nunique():,} unique IDs")

    # RULE-03: shipment_id Uniqueness & Format
    r3 = (df["shipment_id"].nunique() == len(df)) and df["shipment_id"].str.match(r"^SHP-\d{7}$").all()
    record_rule("RULE-03", "Shipment ID Uniqueness", r3, f"{df['shipment_id'].nunique():,} unique IDs")

    # RULE-04: Referential Entity ID Formats
    r4 = (
        df["supplier_id"].str.match(r"^SUP-\d{4}$").all()
        and df["product_id"].str.match(r"^PRD-\d{4}$").all()
        and df["destination_site_id"].str.match(r"^SITE-\d{2}$").all()
        and df["route_id"].str.match(r"^RTE-\d{4}$").all()
        and df["purchase_order_id"].str.match(r"^PO-\d{4}-\d{6}$").all()
        and ((df["event_id"] == "") | df["event_id"].str.match(r"^EVT-\d{4}-\d{2}$")).all()
    )
    record_rule("RULE-04", "Referential ID Formats", r4, "All 6 entity ID schemas verified")

    # RULE-05: Probability Bounds [0, 1]
    p_dis = df["shipment_disruption_probability"]
    p_lat = df["predicted_late_delivery_probability"]
    r5 = ((p_dis >= 0.0) & (p_dis <= 1.0)).all() and ((p_lat >= 0.0) & (p_lat <= 1.0)).all()
    record_rule("RULE-05", "Probability Bounds [0, 1]", r5, f"Disrupt [{p_dis.min():.3f}, {p_dis.max():.3f}]")

    # RULE-06: Score & Percentage Bounds [0, 100]
    score_cols = [
        "supplier_financial_health_score", "supplier_cybersecurity_score", "supplier_esg_score",
        "supplier_quality_score", "supplier_historical_ontime_rate_pct", "supplier_single_source_dependency_pct",
        "route_congestion_score", "financial_risk_score", "operational_risk_score", "logistics_risk_score",
        "cyber_risk_score", "geopolitical_risk_score", "environmental_risk_score", "concentration_risk_score",
        "composite_supplier_risk_score",
    ]
    r6 = all(((df[c] >= 0.0) & (df[c] <= 100.0)).all() for c in score_cols)
    record_rule("RULE-06", "Score Bounds [0, 100]", r6, f"{len(score_cols)} score columns verified")

    # RULE-07: Non-Negative Quantities & Financials
    non_neg_cols = [
        "product_unit_cost_usd", "quantity_ordered", "quantity_shipped", "quantity_received",
        "purchase_order_value_usd", "supplier_annual_spend_usd", "route_distance_km",
        "inventory_on_hand_units", "daily_demand_units", "safety_stock_units",
        "supplier_lead_time_days", "days_of_inventory_cover", "estimated_disruption_cost_usd",
        "expedited_cost_usd", "estimated_lost_sales_usd", "estimated_production_downtime_hours",
    ]
    r7 = all((df[c] >= 0.0).all() for c in non_neg_cols)
    record_rule("RULE-07", "Non-Negative Financials", r7, f"{len(non_neg_cols)} numeric fields >= 0")

    # RULE-08: Quantity Hierarchy (received <= shipped <= ordered)
    r8 = ((df["quantity_received"] <= df["quantity_shipped"]) & (df["quantity_shipped"] <= df["quantity_ordered"])).all()
    record_rule("RULE-08", "Quantity Hierarchy", r8, "received <= shipped <= ordered")

    # RULE-09: Chronological Date Integrity
    dt_created = pd.to_datetime(df["record_created_date"])
    dt_planned = pd.to_datetime(df["planned_delivery_date"])
    dt_actual = pd.to_datetime(df["actual_delivery_date"])
    r9 = (dt_actual >= dt_created).all()
    record_rule("RULE-09", "Date Chronology", r9, f"{dt_created.min().date()} to {dt_actual.max().date()}")

    # RULE-10: Delay Calculation Precision
    r10 = (
        (df["delay_days"] == (df["actual_transit_days"] - df["planned_transit_days"])).all()
        and (df["delay_days"] == (dt_actual - dt_planned).dt.days).all()
    )
    record_rule("RULE-10", "Delay Days Precision", r10, "Matches transit delta & calendar delta")

    # RULE-11: Outcome Flags Logic
    exp_disrupt = (
        (df["severe_delay_flag"] == 1)
        | (df["stockout_risk_flag"] == 1)
        | ((df["shortage_flag"] == 1) & (df["quantity_shipped"] < 0.85 * df["quantity_ordered"]))
        | ((df["port_disruption_indicator"] == 1) & (df["delay_days"] >= 5))
    ).astype(int)
    r11 = (
        (df["late_delivery_flag"] == (df["delay_days"] > 0).astype(int)).all()
        and (df["severe_delay_flag"] == (df["delay_days"] >= 7).astype(int)).all()
        and (df["disruption_flag"] == exp_disrupt).all()
    )
    record_rule("RULE-11", "Outcome Flags Logic", r11, f"Late: {df['late_delivery_flag'].mean()*100:.1f}%, Disrupt: {df['disruption_flag'].mean()*100:.1f}%")

    # RULE-12: Risk Band Thresholds
    comp = df["composite_supplier_risk_score"]
    exp_band = np.select(
        [comp < bands["low_max"], comp < bands["moderate_max"], comp < bands["high_max"]],
        ["Low Risk", "Moderate Risk", "High Risk"],
        default="Critical Risk",
    )
    r12 = (df["supplier_risk_band"].values == exp_band).all()
    record_rule("RULE-12", "Risk Band Cutoffs", r12, f"{df['supplier_risk_band'].nunique()} bands active")

    # RULE-13: Zero Exact Duplicates
    dup_count = int(df.duplicated().sum())
    record_rule("RULE-13", "Zero Duplicate Rows", dup_count == 0, f"{dup_count} exact duplicates")

    # RULE-14: Completeness (Zero Nulls in 76 Mandatory Fields)
    mandatory_cols = [c for c in SCHEMA_COLUMNS if c != "event_id"]
    nulls = int(df[mandatory_cols].isnull().sum().sum() + (df[mandatory_cols] == "").sum().sum())
    record_rule("RULE-14", "Mandatory Completeness", nulls == 0, f"{nulls} missing values across 76 fields")

    # RULE-15: Categorical Enum Compliance
    bad_enums = [col for col, allowed in ALLOWED_ENUMS.items() if not set(df[col].unique()).issubset(allowed)]
    record_rule("RULE-15", "Taxonomy Enum Compliance", len(bad_enums) == 0, f"{len(ALLOWED_ENUMS)} enum columns verified")

    # RULE-16: Numeric Sanity (No NaN or Inf)
    num_vals = df.select_dtypes(include=[np.number]).values
    r16 = not (np.isnan(num_vals).any() or np.isinf(num_vals).any())
    record_rule("RULE-16", "Numeric Sanity (No NaN/Inf)", r16, f"{df.select_dtypes(include=[np.number]).shape[1]} numeric columns clean")

    # RULE-17: Business Formula Reconciliation
    po_match = np.isclose(df["purchase_order_value_usd"], np.round(df["quantity_ordered"] * df["product_unit_cost_usd"], 2), atol=0.05).all()
    cov_match = np.isclose(df["days_of_inventory_cover"], np.round(df["inventory_on_hand_units"] / df["daily_demand_units"], 2), atol=0.05).all()
    record_rule("RULE-17", "Business Formulas", bool(po_match and cov_match), "PO value & inventory cover reconciled")

    # RULE-18: ML Target Leakage Audit (All pre-shipment correlations |r| < 0.95)
    leakage_rows = []
    max_abs_corr = 0.0
    for feat in PRE_SHIPMENT_FEATURES:
        c_late = float(df[feat].corr(df["late_delivery_flag"]))
        c_dis = float(df[feat].corr(df["disruption_flag"]))
        max_abs_corr = max(max_abs_corr, abs(c_late), abs(c_dis))
        leakage_rows.append({
            "feature": feat,
            "corr_late_delivery": round(c_late, 4),
            "corr_disruption": round(c_dis, 4),
            "status": "CLEAN" if max(abs(c_late), abs(c_dis)) < 0.95 else "LEAKAGE",
        })
    r18 = max_abs_corr < 0.95
    record_rule("RULE-18", "Zero ML Target Leakage", r18, f"Max |r| = {max_abs_corr:.4f} (threshold < 0.95)")

    return {
        "all_passed": all(r["passed"] for r in rules),
        "passed_count": sum(1 for r in rules if r["passed"]),
        "total_rules": len(rules),
        "rules": rules,
        "leakage_audit": leakage_rows,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def format_validation_report(audit_result: dict, df: pd.DataFrame) -> str:
    """Formats the validation and leakage audit results into a clean text report."""
    lines = [
        "=" * 80,
        "SUPPLYSHIELD AI v2 — DATA QUALITY & ML LEAKAGE AUDIT REPORT",
        "=" * 80,
        f"Audit Timestamp (UTC) : {audit_result['timestamp_utc']}",
        f"Records Audited       : {len(df):,} rows x {len(df.columns)} columns",
        f"Overall Verdict       : {'PASS' if audit_result['all_passed'] else 'FAIL'} ({audit_result['passed_count']}/{audit_result['total_rules']} rules passed)",
        "-" * 80,
    ]
    for r in audit_result["rules"]:
        lines.append(f"[{r['status']}] {r['rule_id']} | {r['name']:28s} | {r['detail']}")
    lines.append("-" * 80)
    lines.append("ML TARGET LEAKAGE AUDIT (Pre-Shipment Features vs. Targets):")
    for row in audit_result["leakage_audit"]:
        lines.append(
            f"  • {row['feature']:36s} | r(late)={row['corr_late_delivery']:+.4f} | r(disrupt)={row['corr_disruption']:+.4f} | {row['status']}"
        )
    lines.append("=" * 80)
    return "\n".join(lines)