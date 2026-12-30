# Supply-Synth

> A modular Python supply chain simulation and risk intelligence engine featuring a 7-pillar risk scoring model, 18 automated data-quality checks, leakage auditing, CLI execution, and an interactive Streamlit dashboard.

## Overview
**Supply-Synth** simulates multi-entity global supply chain operations (January 2022 – October 2026) and evaluates supplier and shipment risk deterministically (`seed=42`). Built with a config-driven modular architecture, it processes 350,000 shipments across 650 suppliers, 900 products, 45 manufacturing sites, and 599 trade routes in under a second (`~0.81s`), exporting audit-ready CSV, 4-sheet Excel workbooks, and summary reports.

## Key Features
- **7-Pillar Risk Scoring & Banding:** Evaluates and classifies supply chain entities into structured risk bands using configurable scoring weights.
- **Automated Validation & Leakage Audits:** Runs 18 data-quality checks and leakage audits before generating final outputs.
- **Modular, Config-Driven Architecture:** Separates catalog generation, simulation, validation, and exporting into dedicated Python modules.
- **Dual Execution Modes:** Run pipelines via the **CLI runner** or explore results and download reports directly from the **Streamlit web dashboard**.

## Tech Stack
- **Language:** Python 3.10+
- **Web Interface:** Streamlit
- **Data Processing & Export:** Pandas, OpenPyXL
- **Configuration:** PyYAML

## Project Structure
```text
Supply-Synth/
├── src/
│   ├── catalogs.py      # Supplier, product, site, and trade route catalog generation
│   ├── simulation.py    # Core shipment simulation & 7-pillar risk engine
│   ├── validator.py     # 18 data-quality checks & leakage auditing
│   └── exporters.py     # CSV, 4-sheet Excel workbook, and report generation
├── app.py               # Streamlit dashboard & browser download UI
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md

# Getting 
