"""
SupplyShield AI v2 — Vectorized Supply Chain Simulation & 7-Pillar Risk Engine
Zero row-by-row Python loops; config-driven weights, thresholds, and scenarios.
"""

from typing import Callable, Optional
import numpy as np
import pandas as pd

from src.catalogs import (
    build_supplier_master,
    build_destination_sites,
    build_product_master,
    build_logistics_routes,
    build_disruption_events,
)

SCHEMA_COLUMNS = [
    # Record identification
    "record_id", "shipment_id", "purchase_order_id", "supplier_id",
    "product_id", "destination_site_id", "route_id", "event_id",
    # Supplier profile
    "supplier_name", "supplier_country", "supplier_region", "supplier_tier",
    "supplier_criticality", "supplier_financial_health_score",
    "supplier_cybersecurity_score", "supplier_esg_score", "supplier_quality_score",
    "supplier_historical_ontime_rate_pct", "supplier_single_source_dependency_pct",
    "supplier_annual_spend_usd", "supplier_certification_status",
    # Product and procurement
    "product_category", "industry_segment", "product_unit_cost_usd",
    "quantity_ordered", "quantity_shipped", "quantity_received",
    "purchase_order_value_usd", "purchase_priority", "payment_terms_days", "incoterm",
    # Logistics and shipment
    "origin_country", "destination_country", "transport_mode",
    "planned_transit_days", "actual_transit_days", "planned_delivery_date",
    "actual_delivery_date", "delay_days", "route_distance_km",
    "border_crossings", "route_congestion_score", "port_disruption_indicator",
    "weather_disruption_indicator", "geopolitical_disruption_indicator",
    # Inventory and operational exposure
    "inventory_on_hand_units", "daily_demand_units", "safety_stock_units",
    "supplier_lead_time_days", "days_of_inventory_cover", "stockout_risk_flag",
    "shortage_flag", "damage_flag", "expedited_shipment_flag",
    # Risk analytics
    "financial_risk_score", "operational_risk_score", "logistics_risk_score",
    "cyber_risk_score", "geopolitical_risk_score", "environmental_risk_score",
    "concentration_risk_score", "composite_supplier_risk_score",
    "supplier_risk_band", "shipment_disruption_probability",
    "predicted_late_delivery_probability",
    # Outcomes and financial impact
    "late_delivery_flag", "severe_delay_flag", "disruption_flag",
    "estimated_disruption_cost_usd", "expedited_cost_usd",
    "estimated_lost_sales_usd", "estimated_production_downtime_hours",
    "mitigation_action", "mitigation_status",
    # Data governance
    "record_created_date", "data_source_type", "data_quality_status",
]


def _notify(cb: Optional[Callable[[str, float], None]], msg: str, pct: float):
    if cb:
        cb(msg, pct)


def run_simulation(
    config: dict,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> pd.DataFrame:
    """Runs the full vectorized supply chain simulation using settings from config."""
    sim_cfg = config["simulation"]
    cat_cfg = config["catalogs"]
    weights = config["risk_weights"]
    bands = config["risk_band_thresholds"]

    num_records = int(sim_cfg["records"])
    seed = int(sim_cfg["seed"])
    rng = np.random.default_rng(seed)

    # 1. Build Master Catalogs
    _notify(progress_cb, "Building master catalogs (suppliers, sites, products, routes, events)...", 0.10)
    suppliers_df = build_supplier_master(
        rng,
        num_suppliers=int(cat_cfg["num_suppliers"]),
        high_risk_share=float(cat_cfg.get("high_risk_supplier_share", 0.14)),
    )
    sites_df = build_destination_sites()
    products_df = build_product_master(rng, num_products=int(cat_cfg["num_products"]))
    routes_df = build_logistics_routes(suppliers_df, sites_df, rng)
    events_df = build_disruption_events()

    # 2. Vectorized Entity Sampling
    _notify(progress_cb, f"Sampling {num_records:,} shipments from master catalogs...", 0.22)
    spend_weights = suppliers_df["supplier_annual_spend_usd"].values
    spend_probs = spend_weights / spend_weights.sum()
    sampled_suppliers = suppliers_df.iloc[rng.choice(len(suppliers_df), size=num_records, p=spend_probs)].reset_index(drop=True)
    sampled_products = products_df.iloc[rng.choice(len(products_df), size=num_records)].reset_index(drop=True)
    sampled_sites = sites_df.iloc[rng.choice(len(sites_df), size=num_records)].reset_index(drop=True)

    orig_countries = sampled_suppliers["supplier_country"].values
    dest_countries = sampled_sites["destination_country"].values

    # 3. Vectorized Route Assignment (grouped by origin-destination pair)
    _notify(progress_cb, "Resolving trade routes and transport modes...", 0.35)
    mode_weight_map = {"Ocean": 0.48, "Air": 0.24, "Road": 0.16, "Rail": 0.08, "Multimodal": 0.04}
    route_groups = {
        key: grp.reset_index(drop=True)
        for key, grp in routes_df.groupby(["origin_country", "destination_country"])
    }

    route_ids = np.empty(num_records, dtype=object)
    transport_modes = np.empty(num_records, dtype=object)
    route_distances = np.empty(num_records, dtype=np.float32)
    border_crossings = np.empty(num_records, dtype=np.int32)
    planned_transit_days = np.empty(num_records, dtype=np.int32)
    base_congestions = np.empty(num_records, dtype=np.float32)

    pair_df = pd.DataFrame({"orig": orig_countries, "dest": dest_countries})
    for (orig, dest), idx_series in pair_df.groupby(["orig", "dest"]).groups.items():
        idxs = idx_series.to_numpy()
        cand = route_groups.get((orig, dest))
        if cand is None or len(cand) == 0:
            cand = routes_df[routes_df["origin_country"] == orig].reset_index(drop=True)
        w = np.array([mode_weight_map.get(m, 0.04) for m in cand["transport_mode"].values], dtype=float)
        w /= w.sum()
        chosen = rng.choice(len(cand), size=len(idxs), p=w)

        route_ids[idxs] = cand["route_id"].values[chosen]
        transport_modes[idxs] = cand["transport_mode"].values[chosen]
        route_distances[idxs] = cand["route_distance_km"].values[chosen]
        border_crossings[idxs] = cand["border_crossings"].values[chosen]
        planned_transit_days[idxs] = cand["planned_transit_days"].values[chosen]
        base_congestions[idxs] = cand["base_congestion"].values[chosen]

    # 4. Chronological Dispatch Schedule & Disruption Event Mapping
    _notify(progress_cb, "Mapping macro disruption events (2022–2026)...", 0.48)
    start_epoch = np.datetime64(sim_cfg["start_date"])
    end_epoch = np.datetime64(sim_cfg["end_date"])
    total_days_span = int((end_epoch - start_epoch).astype(int))

    ship_dates = start_epoch + rng.integers(0, total_days_span, size=num_records).astype("timedelta64[D]")
    record_created_dates = ship_dates - rng.integers(1, 4, size=num_records).astype("timedelta64[D]")

    assigned_event_id = np.full(num_records, "", dtype=object)
    port_indicator = np.zeros(num_records, dtype=np.int32)
    weather_indicator = np.zeros(num_records, dtype=np.int32)
    geo_indicator = np.zeros(num_records, dtype=np.int32)
    event_disruption_boost = np.zeros(num_records, dtype=np.float32)

    event_start_arr = events_df["start_dt"].values.astype("datetime64[D]")
    event_end_arr = events_df["end_dt"].values.astype("datetime64[D]")

    for ev_idx, ev in enumerate(events_df.itertuples()):
        t_mask = (ship_dates >= event_start_arr[ev_idx]) & (ship_dates <= event_end_arr[ev_idx])
        if not np.any(t_mask):
            continue
        aff_countries = [c.strip() for c in ev.affected_countries.split(",")]
        c_mask = np.isin(orig_countries, aff_countries) | np.isin(dest_countries, aff_countries)
        m_mask = np.isin(transport_modes, ev.affected_modes)
        unassigned_mask = assigned_event_id == ""
        matched_indices = np.where(t_mask & c_mask & m_mask & unassigned_mask)[0]
        if len(matched_indices) > 0:
            sub_indices = matched_indices[rng.random(size=len(matched_indices)) < 0.65]
            assigned_event_id[sub_indices] = ev.event_id
            port_indicator[sub_indices] = int(ev.is_port_disruption)
            weather_indicator[sub_indices] = int(ev.is_weather_disruption)
            geo_indicator[sub_indices] = int(ev.is_geopolitical_disruption)
            event_disruption_boost[sub_indices] = float(ev.severity_score)

    # 5. Pre-Shipment 7-Pillar Risk Analytics
    _notify(progress_cb, "Computing 7-pillar risk scores & calibrated probabilities...", 0.60)
    sup_fin = sampled_suppliers["supplier_financial_health_score"].values
    sup_cyber = sampled_suppliers["supplier_cybersecurity_score"].values
    sup_esg = sampled_suppliers["supplier_esg_score"].values
    sup_qual = sampled_suppliers["supplier_quality_score"].values
    sup_ontime = sampled_suppliers["supplier_historical_ontime_rate_pct"].values
    sup_single = sampled_suppliers["supplier_single_source_dependency_pct"].values
    sup_spend = sampled_suppliers["supplier_annual_spend_usd"].values
    sup_geo_base = sampled_suppliers["geo_base"].values

    financial_risk = np.clip(100.0 - sup_fin + rng.normal(0, 3.0, size=num_records), 0.0, 100.0)
    tier_weight = np.where(
        sampled_suppliers["supplier_tier"].values == "Tier 3", 8.0,
        np.where(sampled_suppliers["supplier_tier"].values == "Tier 2", 4.0, 0.0),
    )
    operational_risk = np.clip(
        100.0 - (0.50 * sup_qual + 0.50 * sup_ontime) + tier_weight + rng.normal(0, 2.5, size=num_records),
        0.0, 100.0,
    )

    mode_vuln = np.select(
        [transport_modes == "Ocean", transport_modes == "Multimodal", transport_modes == "Rail", transport_modes == "Road"],
        [25.0, 22.0, 18.0, 12.0],
        default=8.0,
    )
    dist_risk = np.clip((route_distances / 16000.0) * 35.0, 2.0, 35.0)
    border_risk = np.clip(border_crossings * 6.0, 0.0, 25.0)
    route_congestion_score = np.clip(
        base_congestions + (event_disruption_boost * 0.45) + rng.normal(0, 4.0, size=num_records),
        5.0, 99.5,
    )
    logistics_risk = np.clip(
        dist_risk + border_risk + mode_vuln * 0.5 + (route_congestion_score * 0.3) + rng.normal(0, 3.0, size=num_records),
        0.0, 100.0,
    )
    cyber_risk = np.clip(100.0 - sup_cyber + rng.normal(0, 3.0, size=num_records), 0.0, 100.0)
    geopolitical_risk = np.clip(sup_geo_base + (geo_indicator * 35.0) + rng.normal(0, 3.5, size=num_records), 0.0, 100.0)
    environmental_risk = np.clip((100.0 - sup_esg) * 0.65 + (weather_indicator * 32.0) + rng.normal(0, 3.0, size=num_records), 0.0, 100.0)
    spend_concentration = np.clip((sup_spend / 30_000_000.0) * 40.0, 5.0, 40.0)
    concentration_risk = np.clip((sup_single * 0.60) + spend_concentration + rng.normal(0, 2.5, size=num_records), 0.0, 100.0)

    composite_risk = np.round(np.clip(
        weights["financial"] * financial_risk
        + weights["operational"] * operational_risk
        + weights["logistics"] * logistics_risk
        + weights["cyber"] * cyber_risk
        + weights["geopolitical"] * geopolitical_risk
        + weights["environmental"] * environmental_risk
        + weights["concentration"] * concentration_risk,
        0.0, 100.0,
    ), 2)

    supplier_risk_band = np.select(
        [
            composite_risk < bands["low_max"],
            composite_risk < bands["moderate_max"],
            composite_risk < bands["high_max"],
        ],
        ["Low Risk", "Moderate Risk", "High Risk"],
        default="Critical Risk",
    )

    logit_late = -3.2 + (0.028 * logistics_risk) + (0.024 * operational_risk) - (0.025 * (sup_ontime - 80.0)) + (0.012 * route_congestion_score)
    pred_late_prob = np.clip(1.0 / (1.0 + np.exp(-logit_late)), 0.012, 0.985)

    has_event = (assigned_event_id != "").astype(np.float32)
    logit_disrupt = -3.8 + (0.032 * composite_risk) + (0.020 * logistics_risk) + (1.20 * has_event) + (0.015 * geopolitical_risk)
    disrupt_prob = np.clip(1.0 / (1.0 + np.exp(-logit_disrupt)), 0.005, 0.980)

    # 6. Physical Logistics Outcomes (Delays, Shortages, Damage, Stockouts)
    _notify(progress_cb, "Simulating transit delays, shortages, stockouts & financial impact...", 0.78)
    purchase_priority = rng.choice(["Standard", "High", "Critical", "Low"], size=num_records, p=[0.55, 0.25, 0.12, 0.08])
    expedite_base_prob = np.select(
        [purchase_priority == "Critical", purchase_priority == "High", purchase_priority == "Standard"],
        [0.25, 0.12, 0.04],
        default=0.01,
    )
    expedited_flag = (rng.random(size=num_records) < expedite_base_prob).astype(np.int32)

    is_delayed = rng.random(size=num_records) < pred_late_prob
    delay_days = np.zeros(num_records, dtype=np.int32)
    delayed_indices = np.where(is_delayed)[0]
    if len(delayed_indices) > 0:
        severe_thresh = np.where(has_event[delayed_indices] == 1.0, 0.40, 0.15)
        is_severe_mask = rng.random(size=len(delayed_indices)) < severe_thresh
        mod_idx = delayed_indices[~is_severe_mask]
        sev_idx = delayed_indices[is_severe_mask]
        delay_days[mod_idx] = rng.integers(1, 7, size=len(mod_idx))
        sev_base = rng.integers(7, 24, size=len(sev_idx))
        ev_boost = (event_disruption_boost[sev_idx] * 0.25).astype(np.int32)
        delay_days[sev_idx] = np.clip(sev_base + ev_boost, 7, 35)

    exp_delayed_idx = np.where((expedited_flag == 1) & (delay_days > 0))[0]
    if len(exp_delayed_idx) > 0:
        delay_days[exp_delayed_idx] = np.maximum(0, delay_days[exp_delayed_idx] - rng.integers(2, 7, size=len(exp_delayed_idx)))

    actual_transit_days = planned_transit_days + delay_days
    planned_delivery_dates = ship_dates + planned_transit_days.astype("timedelta64[D]")
    actual_delivery_dates = ship_dates + actual_transit_days.astype("timedelta64[D]")
    late_delivery_flag = (delay_days > 0).astype(np.int32)
    severe_delay_flag = (delay_days >= 7).astype(np.int32)

    # Vectorized quantity_ordered (replaces v1 Python loop)
    unit_costs = sampled_products["product_unit_cost_usd"].values
    daily_demands = sampled_products["daily_demand_units"].values
    safety_stocks = sampled_products["safety_stock_units"].values

    quantity_ordered = np.select(
        [unit_costs > 5000, unit_costs > 1000, unit_costs > 100],
        [
            rng.integers(20, 150, size=num_records),
            rng.integers(100, 800, size=num_records),
            rng.integers(400, 3500, size=num_records),
        ],
        default=rng.integers(2000, 35000, size=num_records),
    ).astype(np.int32)
    purchase_order_values = np.round(quantity_ordered * unit_costs, 2)

    shortage_prob = np.clip(operational_risk * 0.0015 + (1.0 - (sup_qual / 100.0)) * 0.08, 0.01, 0.22)
    shortage_flag = (rng.random(size=num_records) < shortage_prob).astype(np.int32)
    quantity_shipped = quantity_ordered.copy()
    short_idx = np.where(shortage_flag == 1)[0]
    quantity_shipped[short_idx] = np.maximum(1, np.floor(quantity_ordered[short_idx] * rng.uniform(0.75, 0.96, size=len(short_idx))).astype(np.int32))

    damage_prob = np.clip((logistics_risk / 100.0) * 0.06 + (border_crossings * 0.005), 0.005, 0.08)
    damage_flag = (rng.random(size=num_records) < damage_prob).astype(np.int32)
    quantity_received = quantity_shipped.copy()
    dmg_idx = np.where(damage_flag == 1)[0]
    quantity_received[dmg_idx] = np.maximum(0, np.floor(quantity_shipped[dmg_idx] * rng.uniform(0.88, 0.99, size=len(dmg_idx))).astype(np.int32))

    inventory_on_hand = (daily_demands * rng.uniform(12.0, 32.0, size=num_records)).astype(np.int32)
    days_of_inventory_cover = np.round(inventory_on_hand / daily_demands, 2)

    safety_buffer_days = np.maximum(2.0, days_of_inventory_cover - planned_transit_days)
    stockout_risk_flag = (
        (delay_days > safety_buffer_days)
        | ((shortage_flag == 1) & (quantity_shipped < 0.75 * quantity_ordered) & (days_of_inventory_cover < 8.0))
    ).astype(np.int32)

    disruption_flag = (
        (severe_delay_flag == 1)
        | (stockout_risk_flag == 1)
        | ((shortage_flag == 1) & (quantity_shipped < 0.85 * quantity_ordered))
        | ((port_indicator == 1) & (delay_days >= 5))
    ).astype(np.int32)

    # Financial Impacts
    expedited_cost = np.zeros(num_records, dtype=np.float64)
    exp_idx = np.where(expedited_flag == 1)[0]
    expedited_cost[exp_idx] = np.round(rng.uniform(2500, 18000, size=len(exp_idx)) * (route_distances[exp_idx] / 5000.0), 2)

    downtime_hours = np.zeros(num_records, dtype=np.float64)
    stockout_idx = np.where(stockout_risk_flag == 1)[0]
    if len(stockout_idx) > 0:
        stockout_gap = np.maximum(1, delay_days[stockout_idx] - safety_buffer_days[stockout_idx])
        downtime_hours[stockout_idx] = np.round(np.clip(stockout_gap * rng.uniform(4.0, 10.0, size=len(stockout_idx)), 2.0, 48.0), 1)

    lost_sales = np.zeros(num_records, dtype=np.float64)
    has_down = np.where(downtime_hours > 0)[0]
    if len(has_down) > 0:
        lost_sales[has_down] = np.round(
            downtime_hours[has_down] * unit_costs[has_down] * np.clip(daily_demands[has_down] / 24.0, 0.5, 5.0) * 0.8, 2
        )

    damage_val = (quantity_shipped - quantity_received) * unit_costs
    estimated_disruption_cost = np.round(
        expedited_cost + lost_sales + (downtime_hours * 8500.0) + damage_val + np.where(delay_days > 0, delay_days * 350.0, 0.0), 2
    )

    # Vectorized Mitigation Action & Status (replaces v1 Python loop)
    mitigation_actions = np.select(
        [
            expedited_flag == 1,
            (stockout_risk_flag == 1) & (downtime_hours < 12.0),
            stockout_risk_flag == 1,
            shortage_flag == 1,
            severe_delay_flag == 1,
            (border_crossings >= 2) & (delay_days > 2),
            delay_days > 0,
        ],
        [
            "Expedited Air Freight",
            "Safety Stock Drawdown",
            "Secondary Supplier Sourcing",
            "Buffer Inventory Allocation",
            "Production Schedule Adjustment",
            "Customs Expedited Clearance",
            "Production Schedule Adjustment",
        ],
        default="None",
    )

    mitigation_statuses = np.select(
        [
            (expedited_flag == 1) & (disruption_flag == 0),
            (expedited_flag == 1) & (downtime_hours == 0),
            expedited_flag == 1,
            (stockout_risk_flag == 1) & (downtime_hours < 12.0),
            stockout_risk_flag == 1,
            (shortage_flag == 1) & (delay_days <= 3),
            shortage_flag == 1,
            severe_delay_flag == 1,
            (border_crossings >= 2) & (delay_days > 2),
            delay_days > 0,
        ],
        [
            "Successfully Mitigated",
            "Partially Mitigated",
            "Mitigation Failed",
            "Partially Mitigated",
            "Mitigation Failed",
            "Partially Mitigated",
            "Mitigation Failed",
            "Partially Mitigated",
            "Successfully Mitigated",
            "Successfully Mitigated",
        ],
        default="Not Required",
    )

    # 7. Assemble Final 77-Column DataFrame
    _notify(progress_cb, "Assembling 77-column dataset...", 0.92)
    num_pos = max(1, int(num_records / 2.2))
    po_pool = np.array([f"PO-{2022 + (i % 5):04d}-{i+1:06d}" for i in range(num_pos)])
    assigned_po_ids = rng.choice(po_pool, size=num_records)

    data_dict = {
        "record_id": [f"REC-{i+1:07d}" for i in range(num_records)],
        "shipment_id": [f"SHP-{i+1:07d}" for i in range(num_records)],
        "purchase_order_id": assigned_po_ids,
        "supplier_id": sampled_suppliers["supplier_id"].values,
        "product_id": sampled_products["product_id"].values,
        "destination_site_id": sampled_sites["destination_site_id"].values,
        "route_id": route_ids,
        "event_id": assigned_event_id,
        "supplier_name": sampled_suppliers["supplier_name"].values,
        "supplier_country": sampled_suppliers["supplier_country"].values,
        "supplier_region": sampled_suppliers["supplier_region"].values,
        "supplier_tier": sampled_suppliers["supplier_tier"].values,
        "supplier_criticality": sampled_suppliers["supplier_criticality"].values,
        "supplier_financial_health_score": sup_fin,
        "supplier_cybersecurity_score": sup_cyber,
        "supplier_esg_score": sup_esg,
        "supplier_quality_score": sup_qual,
        "supplier_historical_ontime_rate_pct": sup_ontime,
        "supplier_single_source_dependency_pct": sup_single,
        "supplier_annual_spend_usd": sup_spend,
        "supplier_certification_status": sampled_suppliers["supplier_certification_status"].values,
        "product_category": sampled_products["product_category"].values,
        "industry_segment": sampled_products["industry_segment"].values,
        "product_unit_cost_usd": unit_costs,
        "quantity_ordered": quantity_ordered,
        "quantity_shipped": quantity_shipped,
        "quantity_received": quantity_received,
        "purchase_order_value_usd": purchase_order_values,
        "purchase_priority": purchase_priority,
        "payment_terms_days": rng.choice([30, 45, 60, 90, 120], size=num_records, p=[0.25, 0.35, 0.25, 0.12, 0.03]),
        "incoterm": rng.choice(["FOB", "CIF", "DDP", "EXW", "FCA", "CIP", "DAP"], size=num_records, p=[0.30, 0.22, 0.18, 0.10, 0.10, 0.05, 0.05]),
        "origin_country": orig_countries,
        "destination_country": dest_countries,
        "transport_mode": transport_modes,
        "planned_transit_days": planned_transit_days,
        "actual_transit_days": actual_transit_days,
        "planned_delivery_date": pd.Series(planned_delivery_dates).astype(str).values,
        "actual_delivery_date": pd.Series(actual_delivery_dates).astype(str).values,
        "delay_days": delay_days,
        "route_distance_km": np.round(route_distances, 1),
        "border_crossings": border_crossings,
        "route_congestion_score": np.round(route_congestion_score, 1),
        "port_disruption_indicator": port_indicator,
        "weather_disruption_indicator": weather_indicator,
        "geopolitical_disruption_indicator": geo_indicator,
        "inventory_on_hand_units": inventory_on_hand,
        "daily_demand_units": daily_demands,
        "safety_stock_units": safety_stocks,
        "supplier_lead_time_days": sampled_products["supplier_lead_time_days"].values,
        "days_of_inventory_cover": days_of_inventory_cover,
        "stockout_risk_flag": stockout_risk_flag,
        "shortage_flag": shortage_flag,
        "damage_flag": damage_flag,
        "expedited_shipment_flag": expedited_flag,
        "financial_risk_score": np.round(financial_risk, 1),
        "operational_risk_score": np.round(operational_risk, 1),
        "logistics_risk_score": np.round(logistics_risk, 1),
        "cyber_risk_score": np.round(cyber_risk, 1),
        "geopolitical_risk_score": np.round(geopolitical_risk, 1),
        "environmental_risk_score": np.round(environmental_risk, 1),
        "concentration_risk_score": np.round(concentration_risk, 1),
        "composite_supplier_risk_score": composite_risk,
        "supplier_risk_band": supplier_risk_band,
        "shipment_disruption_probability": np.round(disrupt_prob, 4),
        "predicted_late_delivery_probability": np.round(pred_late_prob, 4),
        "late_delivery_flag": late_delivery_flag,
        "severe_delay_flag": severe_delay_flag,
        "disruption_flag": disruption_flag,
        "estimated_disruption_cost_usd": estimated_disruption_cost,
        "expedited_cost_usd": expedited_cost,
        "estimated_lost_sales_usd": lost_sales,
        "estimated_production_downtime_hours": downtime_hours,
        "mitigation_action": mitigation_actions,
        "mitigation_status": mitigation_statuses,
        "record_created_date": pd.Series(record_created_dates).astype(str).values,
        "data_source_type": rng.choice(
            ["Enterprise ERP (SAP S/4HANA)", "Supplier EDI 856 (ASN)", "Global TMS (Oracle Logistics)", "IoT Telematics / Port Sensor", "Carrier API (Direct Ocean/Air)"],
            size=num_records, p=[0.38, 0.28, 0.18, 0.10, 0.06],
        ),
        "data_quality_status": rng.choice(
            ["Verified / Gold Standard", "Validated / Conforming", "Audited / Reconciled"],
            size=num_records, p=[0.70, 0.22, 0.08],
        ),
    }

    df = pd.DataFrame(data_dict, columns=SCHEMA_COLUMNS)
    _notify(progress_cb, "Simulation complete!", 1.0)
    return df
