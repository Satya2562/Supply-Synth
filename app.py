"""
SupplyShield AI v2 — Interactive Local Control Panel (Streamlit)
Run with: streamlit run app.py
"""

import copy
import os
import time

import pandas as pd
import streamlit as st
import yaml

from src.exporters import export_all_artifacts
from src.simulation import run_simulation
from src.validator import run_validation_and_audit

st.set_page_config(
    page_title="SupplyShield AI v2 — Control Panel",
    page_icon="🛡️",
    layout="wide",
)


def load_default_config() -> dict:
    with open(os.path.join("configs", "default.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Header
st.title("🛡️ SupplyShield AI v2 — Data Pipeline Control Panel")
st.caption("Config-driven synthetic supply chain generator, 18-rule quality auditor, and multi-format exporter.")

base_config = load_default_config()

# -----------------------------------------------------------------------------
# SIDEBAR: SIMULATION & EXPORT CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Pipeline Settings")

    preset = st.selectbox(
        "Dataset Size Preset",
        options=["Fast Test (10,000 rows)", "Medium Batch (50,000 rows)", "Full Scale (350,000 rows)", "Custom"],
        index=0,
    )
    if preset == "Fast Test (10,000 rows)":
        records = 10_000
    elif preset == "Medium Batch (50,000 rows)":
        records = 50_000
    elif preset == "Full Scale (350,000 rows)":
        records = 350_000
    else:
        records = int(st.number_input("Custom Row Count", min_value=500, max_value=500_000, value=10_000, step=1_000))

    seed = int(st.number_input("Random Seed", min_value=1, max_value=999_999, value=int(base_config["simulation"]["seed"])))

    high_risk_share = st.slider(
        "High-Risk Supplier Share",
        min_value=0.05,
        max_value=0.35,
        value=float(base_config["catalogs"].get("high_risk_supplier_share", 0.14)),
        step=0.01,
        help="Controls the share of financially/operationally stressed suppliers so High & Critical risk bands are populated.",
    )

    st.divider()
    st.subheader("Export Formats")
    export_parquet = st.checkbox("Parquet (.parquet) — Fast ML/BI", value=bool(base_config["export"].get("parquet", True)))
    export_csv = st.checkbox("CSV (.csv) — Universal", value=bool(base_config["export"].get("csv", True)))
    export_excel = st.checkbox(
        "4-Sheet Excel (.xlsx)",
        value=bool(base_config["export"].get("excel", False)),
        help="Note: Writing 350,000 rows to Excel takes ~2-3 minutes. Keep unchecked for fast test runs.",
    )

    output_folder = st.text_input("Output Folder", value=os.path.join("outputs", "latest"))

    st.divider()
    run_clicked = st.button("🚀 Run Pipeline", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# PIPELINE EXECUTION
# -----------------------------------------------------------------------------
if run_clicked:
    run_cfg = copy.deepcopy(base_config)
    run_cfg["simulation"]["records"] = records
    run_cfg["simulation"]["seed"] = seed
    run_cfg["catalogs"]["high_risk_supplier_share"] = high_risk_share
    run_cfg["export"]["parquet"] = export_parquet
    run_cfg["export"]["csv"] = export_csv
    run_cfg["export"]["excel"] = export_excel

    abs_out_dir = os.path.abspath(output_folder)
    start_time = time.time()

    status_box = st.status("Running SupplyShield AI v2 Pipeline...", expanded=True)
    progress_bar = st.progress(0, text="Starting pipeline...")

    def sim_cb(msg: str, pct: float):
        progress_bar.progress(int(pct * 60), text=f"Stage 1/3 — {msg}")

    def exp_cb(msg: str, pct: float):
        progress_bar.progress(75 + int(pct * 25), text=f"Stage 3/3 — {msg}")

    with status_box:
        st.write(f"**Stage 1/3:** Simulating **{records:,}** shipments (seed={seed})...")
        df = run_simulation(run_cfg, progress_cb=sim_cb)

        progress_bar.progress(65, text="Stage 2/3 — Running 18-rule DQ & ML leakage audit...")
        st.write("**Stage 2/3:** Running 18-rule data quality & ML target leakage audit...")
        audit_result = run_validation_and_audit(df, run_cfg)

        st.write(f"**Stage 3/3:** Exporting files to `{abs_out_dir}`...")
        artifacts = export_all_artifacts(
            df=df,
            audit_result=audit_result,
            config=run_cfg,
            output_dir=abs_out_dir,
            start_time=start_time,
            progress_cb=exp_cb,
        )

        elapsed = round(time.time() - start_time, 2)
        progress_bar.progress(100, text=f"Pipeline complete in {elapsed}s!")
        status_box.update(
            label=f"Pipeline Complete in {elapsed}s — Verdict: {audit_result['passed_count']}/{audit_result['total_rules']} PASSED",
            state="complete" if audit_result["all_passed"] else "error",
            expanded=False,
        )

    # Save results in session state so tabs stay interactive without re-running
    st.session_state["last_run"] = {
        "df": df,
        "audit": audit_result,
        "artifacts": artifacts,
        "elapsed": elapsed,
        "output_dir": abs_out_dir,
    }

# -----------------------------------------------------------------------------
# RESULTS DASHBOARD
# -----------------------------------------------------------------------------
if "last_run" not in st.session_state:
    st.info("👈 Choose your settings in the left sidebar and click **🚀 Run Pipeline** to generate and audit your dataset.")
else:
    run = st.session_state["last_run"]
    df = run["df"]
    audit = run["audit"]
    artifacts = run["artifacts"]

    # Top KPI Strip
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Records Generated", f"{len(df):,}", f"{run['elapsed']}s runtime")
    c2.metric("Quality Audit", f"{audit['passed_count']}/{audit['total_rules']} PASS", "Zero Defects" if audit["all_passed"] else "Check Rules")
    c3.metric("Total PO Value", f"${df['purchase_order_value_usd'].sum() / 1e9:.2f}B")
    c4.metric("Late Delivery Rate", f"{df['late_delivery_flag'].mean() * 100:.1f}%")
    c5.metric("Disruption Rate", f"{df['disruption_flag'].mean() * 100:.1f}%")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Overview & Charts",
        "✅ 18-Rule & ML Leakage Audit",
        "🔍 Data Preview",
        "📁 Saved Files & Downloads",
    ])

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Supplier Risk Band Distribution")
            band_order = ["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"]
            band_counts = df["supplier_risk_band"].value_counts().reindex(band_order, fill_value=0)
            st.bar_chart(band_counts)

        with col_b:
            st.subheader("Shipments by Industry Segment")
            st.bar_chart(df["industry_segment"].value_counts())

        st.subheader("Shipments by Transport Mode")
        st.bar_chart(df["transport_mode"].value_counts())

    with tab2:
        st.subheader("Automated 18-Rule Data Quality Checks")
        rules_df = pd.DataFrame(audit["rules"])[["rule_id", "name", "status", "detail"]]
        st.dataframe(rules_df, use_container_width=True, hide_index=True)

        st.subheader("ML Target Leakage Audit (Pre-Shipment Features vs. Targets)")
        st.caption("All pre-shipment features must have |correlation| < 0.95 with realized targets to confirm zero target leakage.")
        leakage_df = pd.DataFrame(audit["leakage_audit"])
        st.dataframe(leakage_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Interactive Dataset Preview (First 100 Matching Rows)")
        selected_bands = st.multiselect(
            "Filter by Risk Band",
            options=["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"],
            default=["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"],
        )
        filtered = df[df["supplier_risk_band"].isin(selected_bands)]
        st.caption(f"Showing first 100 of **{len(filtered):,}** matching records across **{len(df.columns)}** columns.")
        st.dataframe(filtered.head(100), use_container_width=True)
    
    with tab4:
        st.subheader("Exact Output Location on Your Computer")
        st.code(run["output_dir"], language="text")

        file_rows = []
        for label, info in artifacts.items():
            path = info["path"]
            size_mb = info.get("size_mb", round(os.path.getsize(path) / (1024 * 1024), 4))
            file_rows.append({
                "Artifact": label,
                "Size (MB)": size_mb,
                "Full File Path": path,
                "SHA-256 (first 16 chars)": info.get("sha256", "-")[:16],
            })
        st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)

        st.subheader("Download All Generated Files")
        st.caption("Click any button below to save the file directly to your browser's Downloads folder.")

        # Row 1: Dataset files (shows buttons only for formats checked in the sidebar)
        ds_specs = [
            ("parquet", "⬇️ Download Parquet (.parquet)", "supplyshield_dataset.parquet", "application/octet-stream"),
            ("csv", "⬇️ Download CSV (.csv)", "supplyshield_dataset.csv", "text/csv"),
            ("excel", "⬇️ Download Excel (.xlsx)", "supplyshield_workbook.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ]
        available_ds = [spec for spec in ds_specs if spec[0] in artifacts]

        if available_ds:
            ds_cols = st.columns(len(available_ds))
            for col, (key, btn_label, fname, mime_type) in zip(ds_cols, available_ds):
                file_path = artifacts[key]["path"]
                with col:
                    with open(file_path, "rb") as f:
                        st.download_button(
                            label=f"{btn_label} ({artifacts[key]['size_mb']:.2f} MB)",
                            data=f,
                            file_name=fname,
                            mime=mime_type,
                            key=f"dl_{key}",
                            use_container_width=True,
                        )

        # Row 2: Audit report & manifest
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            report_path = artifacts["validation_report"]["path"]
            with open(report_path, "rb") as f:
                st.download_button(
                    "⬇️ Download validation_report.txt",
                    data=f,
                    file_name="validation_report.txt",
                    mime="text/plain",
                    key="dl_report",
                    use_container_width=True,
                )
        with dl_col2:
            manifest_path = artifacts["manifest"]["path"]
            with open(manifest_path, "rb") as f:
                st.download_button(
                    "⬇️ Download generation_manifest.json",
                    data=f,
                    file_name="generation_manifest.json",
                    mime="application/json",
                    key="dl_manifest",
                    use_container_width=True,
                )