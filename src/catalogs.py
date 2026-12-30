"""
SupplyShield AI v2 — Reference Entity Catalogs
Builds persistent master tables: Suppliers, Destination Sites, Products, Routes, and Disruption Events.
"""

import numpy as np
import pandas as pd


def build_supplier_master(
    rng: np.random.Generator,
    num_suppliers: int = 650,
    high_risk_share: float = 0.14,
) -> pd.DataFrame:
    """Builds persistent supplier entities with a realistic stressed/high-risk cohort."""
    countries_data = [
        ("India", "APAC", 0.14, 38.0),
        ("China", "APAC", 0.16, 52.0),
        ("Vietnam", "APAC", 0.08, 36.0),
        ("Japan", "APAC", 0.09, 18.0),
        ("South Korea", "APAC", 0.08, 26.0),
        ("Singapore", "APAC", 0.05, 12.0),
        ("Taiwan", "APAC", 0.06, 48.0),
        ("Malaysia", "APAC", 0.04, 32.0),
        ("Germany", "EMEA", 0.09, 20.0),
        ("Poland", "EMEA", 0.05, 28.0),
        ("United Kingdom", "EMEA", 0.03, 19.0),
        ("Netherlands", "EMEA", 0.03, 14.0),
        ("United States", "North America", 0.10, 16.0),
        ("Mexico", "North America", 0.08, 42.0),
        ("Brazil", "Latin America", 0.04, 46.0),
        ("UAE", "EMEA", 0.03, 30.0),
        ("Australia", "APAC", 0.02, 15.0),
    ]
    countries = [c[0] for c in countries_data]
    regions = {c[0]: c[1] for c in countries_data}
    country_probs = np.array([c[2] for c in countries_data], dtype=float)
    country_probs /= country_probs.sum()
    geo_bases = {c[0]: c[3] for c in countries_data}

    name_prefixes = {
        "India": ["Bharat", "Tata Advanced", "Mahindra", "Reliance Precision", "Infosys Micro", "Larsen & Toubro", "Apex Mechatronics", "Vanguard Ind", "Hindustan Systems", "Godrej"],
        "China": ["Shenzhen", "Suzhou", "Hengdian", "Guangdong", "Zhejiang", "Foxconn Industrial", "BYD Electronic", "SMIC Component", "Wuhan HighTech", "Ningbo"],
        "Vietnam": ["VinFast", "Viettronics", "Saigon Mechatronics", "Da Nang Micro", "Hanoi Precision", "Song Hong Tech", "Mekong Components", "Red River"],
        "Japan": ["Nippon", "Kyocera", "Murata Advanced", "Hitachi High-Tech", "Sumitomo Electric", "Denso Global", "Mitsui Mechatronics", "TDK Component", "Renesas Sys", "Omron"],
        "South Korea": ["Samsung SDI", "LG Innotek", "Hanwha Precision", "Doosan Industrial", "Hyundai Mobis", "SK Hynix Subsys", "Daewoo Micro", "Posco HighTech"],
        "Singapore": ["Vanguard Micro", "SingaTech", "Jurong Precision", "Temasek Mechatronics", "Pacific Crest Tech", "Keppel Industrial", "Apex SG Systems"],
        "Taiwan": ["TSMC Partner", "Hon Hai Precision", "MediaTek Component", "Pegatron Global", "Delta Electronics", "Quanta Subsystems", "Wistron Ind", "Compal Tech"],
        "Malaysia": ["Penang Mechatronics", "Inari Tech", "Kuala Lumpur Systems", "Carsem Subsystems", "Unisem Precision", "SilTerra Industrial"],
        "Germany": ["Bavaria", "Bosch Rexroth Partner", "Siemens Subsys", "Infineon Module", "Continental Mechatronik", "Stuttgart Precision AG", "Rheinmetall Ind", "Daimler Component"],
        "Poland": ["Silesia Precision Sp. z o.o.", "Wroclaw Micro Systems", "Krakow HighTech", "Warsaw Industrial", "Polonia Component", "Poznan Mechatronics"],
        "United Kingdom": ["Rolls Subsystems Ltd", "Cambridge Sensoric", "Midlands Precision", "Anglo Mechatronics", "Oxford Component", "Babcock HighTech"],
        "Netherlands": ["ASML Partner NV", "Eindhoven Precision", "Philips Mechatronics", "NXP Subsystems", "Rotterdam Industrial Systems"],
        "United States": ["Silicon Valley Micro", "Texas Dynamics", "Midwest Precision", "Rockwell Subsystems", "Honeywell Systems", "Raytheon Component", "General Mechatronics", "Apex USA"],
        "Mexico": ["Monterrey Assemblies", "Guadalajara Electronica", "Baja Precision", "Queretaro Mechatronics", "Toluca Componentes", "Juarez HighTech"],
        "Brazil": ["Embraer Subsystems", "WEG Industrial", "Sao Paulo Mechatronica", "Campinas HighTech", "Curitiba Precision"],
        "UAE": ["Emirates Precision Tech", "Dubai Advanced Systems", "Khalifa Mechatronics", "Mubadala HighTech"],
        "Australia": ["Sydney Precision Ind", "Melbourne HighTech", "Commonwealth Systems", "Brisbane Mechatronics"],
    }

    name_suffixes = [
        "Electronics Ltd", "Mechatronics Corp", "Precision Technologies", "Sensors & Actuators Inc",
        "Semiconductor Solutions", "Industrial Power Systems", "Components AG", "Robotics & Automation SpA",
        "Systems & Assemblies Co", "Materials & Microstructures", "Advanced Hardware Group", "Logistics & Manufacturing",
    ]

    tier_choices = ["Tier 1", "Tier 2", "Tier 3"]
    tier_probs = [0.35, 0.45, 0.20]
    criticality_choices = ["Critical", "High", "Medium", "Low"]
    cert_choices = [
        "ISO 9001 Certified", "IATF 16949 Certified", "ISO 14001 / 27001 Certified",
        "AS9100 / ISO 13485 Certified", "Audit Pending / Provisional", "Not Certified",
    ]
    cert_probs = [0.42, 0.28, 0.16, 0.08, 0.04, 0.02]

    suppliers = []
    used_names = set()

    for i in range(num_suppliers):
        sup_id = f"SUP-{i+1:04d}"
        cntry = str(rng.choice(countries, p=country_probs))
        region = regions[cntry]

        pfix = str(rng.choice(name_prefixes.get(cntry, ["Global"])))
        sfix = str(rng.choice(name_suffixes))
        candidate_name = f"{pfix} {sfix}"
        counter = 2
        while candidate_name in used_names:
            candidate_name = f"{pfix} {sfix} {counter}"
            counter += 1
        used_names.add(candidate_name)

        tier = str(rng.choice(tier_choices, p=tier_probs))
        if tier == "Tier 1":
            crit = str(rng.choice(criticality_choices, p=[0.40, 0.40, 0.15, 0.05]))
        elif tier == "Tier 2":
            crit = str(rng.choice(criticality_choices, p=[0.15, 0.45, 0.30, 0.10]))
        else:
            crit = str(rng.choice(criticality_choices, p=[0.05, 0.15, 0.50, 0.30]))

        # v2 Upgrade: Stressed/high-risk supplier cohort so High & Critical risk bands are populated
        is_stressed = rng.random() < high_risk_share
        if is_stressed:
            fin_health = np.clip(rng.beta(2.0, 5.5) * 65 + 5, 8.0, 52.0)
            cyber = np.clip(rng.beta(2.2, 5.0) * 65 + 10, 12.0, 58.0)
            esg = np.clip(rng.beta(2.2, 4.8) * 65 + 12, 15.0, 60.0)
            quality = np.clip(rng.beta(2.5, 4.5) * 55 + 25, 28.0, 72.0)
            ontime_pct = np.clip(rng.uniform(42.0, 74.0), 40.0, 75.0)
            single_src = np.clip(rng.beta(5.0, 1.8) * 65 + 35, 45.0, 99.5)
        else:
            fin_health = np.clip(rng.beta(7.0 if crit == "Critical" else 6.0, 2.5 if crit == "Critical" else 3.0) * 85 + 15, 15.0, 99.0)
            cyber = np.clip(rng.beta(6.5, 3.0) * 75 + 25, 25.0, 99.0)
            esg = np.clip(rng.beta(6.0, 3.2) * 70 + 30, 30.0, 99.0)
            quality = np.clip(rng.beta(8.0, 2.0) * 50 + 50, 50.0, 99.8)
            base_ontime = quality * 0.4 + fin_health * 0.3 + 30.0
            ontime_pct = np.clip(base_ontime + rng.normal(0, 4.0), 62.0, 99.5)
            if crit == "Critical":
                single_src = np.clip(rng.beta(4.0, 2.0) * 75 + 25, 25.0, 99.0)
            elif crit == "High":
                single_src = np.clip(rng.beta(3.0, 3.0) * 65 + 15, 15.0, 85.0)
            else:
                single_src = np.clip(rng.beta(2.0, 5.0) * 60 + 5, 5.0, 65.0)

        if tier == "Tier 1":
            spend = float(np.exp(rng.normal(16.5, 0.65)))
        elif tier == "Tier 2":
            spend = float(np.exp(rng.normal(15.2, 0.70)))
        else:
            spend = float(np.exp(rng.normal(14.0, 0.75)))
        spend = float(np.clip(spend, 500_000.0, 120_000_000.0))

        cert = str(rng.choice(cert_choices, p=cert_probs))

        suppliers.append({
            "supplier_id": sup_id,
            "supplier_name": candidate_name,
            "supplier_country": cntry,
            "supplier_region": region,
            "supplier_tier": tier,
            "supplier_criticality": crit,
            "supplier_financial_health_score": round(float(fin_health), 1),
            "supplier_cybersecurity_score": round(float(cyber), 1),
            "supplier_esg_score": round(float(esg), 1),
            "supplier_quality_score": round(float(quality), 1),
            "supplier_historical_ontime_rate_pct": round(float(ontime_pct), 1),
            "supplier_single_source_dependency_pct": round(float(single_src), 1),
            "supplier_annual_spend_usd": round(spend, 2),
            "supplier_certification_status": cert,
            "geo_base": geo_bases[cntry],
        })

    return pd.DataFrame(suppliers)


def build_destination_sites() -> pd.DataFrame:
    """Builds 45 persistent manufacturing, assembly, and distribution centers worldwide."""
    sites_data = [
        ("SITE-01", "Chennai Automotive Assembly Plant", "India", "APAC"),
        ("SITE-02", "Pune Heavy Mechatronics Facility", "India", "APAC"),
        ("SITE-03", "Bengaluru Micro-Robotics Hub", "India", "APAC"),
        ("SITE-04", "Sanand Electric Mobility Works", "India", "APAC"),
        ("SITE-05", "Noida Electronics Manufacturing Park", "India", "APAC"),
        ("SITE-06", "Hyderabad Biodevice Center", "India", "APAC"),
        ("SITE-07", "Austin Gigafactory Production Facility", "United States", "North America"),
        ("SITE-08", "Detroit Powertrain & Actuator Plant", "United States", "North America"),
        ("SITE-09", "Spartanburg Assembly Center", "United States", "North America"),
        ("SITE-10", "Columbus Industrial Machinery Works", "United States", "North America"),
        ("SITE-11", "Phoenix Semiconductor Integration Hub", "United States", "North America"),
        ("SITE-12", "Fremont Electric Vehicle Center", "United States", "North America"),
        ("SITE-13", "Chicago Healthcare Equipment Works", "United States", "North America"),
        ("SITE-14", "Savannah Maritime Assembly Yard", "United States", "North America"),
        ("SITE-15", "Munich Advanced Electronics Werk", "Germany", "EMEA"),
        ("SITE-16", "Stuttgart Automotive Systems Plant", "Germany", "EMEA"),
        ("SITE-17", "Leipzig Machinery Assembly Center", "Germany", "EMEA"),
        ("SITE-18", "Dresden Silicon Systems Fab", "Germany", "EMEA"),
        ("SITE-19", "Frankfurt Logistics & Integration Werk", "Germany", "EMEA"),
        ("SITE-20", "Wroclaw Mechatronics & Power Hub", "Poland", "EMEA"),
        ("SITE-21", "Gliwice Industrial Drive Systems", "Poland", "EMEA"),
        ("SITE-22", "Katowice Automotive Components Plant", "Poland", "EMEA"),
        ("SITE-23", "Gdansk Maritime Systems Facility", "Poland", "EMEA"),
        ("SITE-24", "Monterrey Electronics Complex", "Mexico", "North America"),
        ("SITE-25", "Queretaro Precision Machining Plant", "Mexico", "North America"),
        ("SITE-26", "Toluca Powertrain & Sensor Works", "Mexico", "North America"),
        ("SITE-27", "Tijuana Medical Device Facility", "Mexico", "North America"),
        ("SITE-28", "Saltillo Industrial Chassis Plant", "Mexico", "North America"),
        ("SITE-29", "Bac Ninh Microelectronics Campus", "Vietnam", "APAC"),
        ("SITE-30", "Hai Phong Advanced Robotics Hub", "Vietnam", "APAC"),
        ("SITE-31", "Binh Duong Consumer Goods Plant", "Vietnam", "APAC"),
        ("SITE-32", "Da Nang Sensor Technology Park", "Vietnam", "APAC"),
        ("SITE-33", "Suzhou Industrial Automation Werk", "China", "APAC"),
        ("SITE-34", "Chengdu Mechatronics Assembly Hub", "China", "APAC"),
        ("SITE-35", "Wuhan Advanced Powertrain Site", "China", "APAC"),
        ("SITE-36", "Shenzhen High-Density Electronics Works", "China", "APAC"),
        ("SITE-37", "Sao Bernardo Industrial Assembly", "Brazil", "Latin America"),
        ("SITE-38", "Campinas High-Tech Equipment Center", "Brazil", "Latin America"),
        ("SITE-39", "Curitiba Precision Machinery Facility", "Brazil", "Latin America"),
        ("SITE-40", "Jebel Ali Regional Energy Assembly Hub", "UAE", "EMEA"),
        ("SITE-41", "Abu Dhabi Advanced Logistics & Fab Center", "UAE", "EMEA"),
        ("SITE-42", "Nagoya Precision Systems Works", "Japan", "APAC"),
        ("SITE-43", "Yokohama Healthcare & Robotics Hub", "Japan", "APAC"),
        ("SITE-44", "Ulsan High-Voltage Energy Facility", "South Korea", "APAC"),
        ("SITE-45", "Melbourne Industrial Machinery Assembly", "Australia", "APAC"),
    ]
    return pd.DataFrame(
        sites_data,
        columns=["destination_site_id", "destination_site_name", "destination_country", "destination_region"],
    )


def build_product_master(rng: np.random.Generator, num_products: int = 900) -> pd.DataFrame:
    """Builds persistent product master across 6 industrial segments."""
    segments_config = [
        {
            "segment": "Electronics and semiconductors", "weight": 0.28,
            "categories": [
                ("Microcontrollers & ASICs", 12.0, 480.0), ("Power Management ICs", 6.5, 95.0),
                ("High-Density Memory Modules", 24.0, 650.0), ("RF Transceiver Front-Ends", 18.0, 320.0),
                ("MEMS Inertial Sensors", 8.0, 140.0), ("Multilayer Ceramic Capacitors", 3.0, 45.0),
                ("Optoelectronic Transceivers", 45.0, 850.0), ("Silicon Carbide (SiC) MOSFETs", 35.0, 520.0),
            ],
        },
        {
            "segment": "Automotive components", "weight": 0.22,
            "categories": [
                ("Automotive Power Inverters", 450.0, 3200.0), ("Electronic Braking Actuators", 180.0, 1100.0),
                ("Electric Drive Units (EDU)", 1200.0, 6800.0), ("ADAS Radar & Lidar Modules", 280.0, 2400.0),
                ("Battery Management Systems (BMS)", 150.0, 1450.0), ("Traction Motor Stators", 350.0, 2900.0),
                ("Precision Steering Sensors", 65.0, 480.0), ("High-Voltage Wiring Harnesses", 90.0, 750.0),
            ],
        },
        {
            "segment": "Industrial machinery", "weight": 0.18,
            "categories": [
                ("Precision Planetary Gearboxes", 650.0, 4500.0), ("Hydraulic Servo Proportional Valves", 380.0, 2800.0),
                ("CNC High-Speed Spindles", 1800.0, 9500.0), ("Industrial Robotic Harmonic Drives", 850.0, 5200.0),
                ("Linear Motion Bearings & Guides", 120.0, 850.0), ("Variable Frequency Drives (VFD)", 320.0, 2600.0),
                ("Pneumatic Multi-Axis Manifolds", 190.0, 1400.0),
            ],
        },
        {
            "segment": "Healthcare equipment", "weight": 0.12,
            "categories": [
                ("Surgical Robotic Joint Actuators", 2800.0, 14500.0), ("Ultrasound Piezo Transducers", 1200.0, 6500.0),
                ("Digital X-Ray Flat Panel Detectors", 4500.0, 18500.0), ("Patient Monitor Biosensor Boards", 240.0, 1800.0),
                ("Infusion Pump Micro-Valves", 85.0, 620.0), ("Hemodialysis Flow Control Assemblies", 420.0, 2900.0),
            ],
        },
        {
            "segment": "Consumer goods", "weight": 0.10,
            "categories": [
                ("High-Refresh OLED Display Assemblies", 45.0, 380.0), ("Miniaturized BLDC Fan Motors", 12.0, 75.0),
                ("Fast-Charging Battery Cell Packs", 18.0, 110.0), ("Acoustic Audio Transducer Modules", 8.0, 65.0),
                ("Smart Home Zigbee/Matter Modules", 14.0, 95.0),
            ],
        },
        {
            "segment": "Energy systems", "weight": 0.10,
            "categories": [
                ("Utility-Scale Solar Inverter Modules", 1500.0, 8900.0), ("Grid Power Distribution Transformers", 3200.0, 16500.0),
                ("Wind Turbine Pitch Control Actuators", 2100.0, 11200.0), ("Commercial BESS Battery Modules", 850.0, 5400.0),
                ("High-Voltage SF6-Free Switchgear", 1900.0, 9800.0),
            ],
        },
    ]

    segment_probs = [s["weight"] for s in segments_config]
    products = []

    for i in range(num_products):
        seg_cfg = segments_config[int(rng.choice(len(segments_config), p=segment_probs))]
        cat_name, min_cost, max_cost = seg_cfg["categories"][int(rng.integers(0, len(seg_cfg["categories"])))]
        unit_cost = float(rng.uniform(min_cost, max_cost))
        lead_time_days = int(np.clip(14 + (unit_cost / max_cost) * 75 + rng.integers(-5, 15), 10, 120))

        if unit_cost > 3000:
            daily_demand = int(rng.integers(5, 45))
            safety_stock = int(daily_demand * rng.integers(14, 35))
        elif unit_cost > 300:
            daily_demand = int(rng.integers(25, 180))
            safety_stock = int(daily_demand * rng.integers(12, 28))
        else:
            daily_demand = int(rng.integers(100, 800))
            safety_stock = int(daily_demand * rng.integers(10, 24))

        products.append({
            "product_id": f"PRD-{i+1:04d}",
            "product_category": cat_name,
            "industry_segment": seg_cfg["segment"],
            "product_unit_cost_usd": round(unit_cost, 2),
            "supplier_lead_time_days": lead_time_days,
            "daily_demand_units": daily_demand,
            "safety_stock_units": safety_stock,
        })

    return pd.DataFrame(products)


def build_logistics_routes(
    suppliers_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Builds trade corridors between origin and destination countries."""
    dist_matrix = {
        ("China", "United States"): 11500, ("China", "Germany"): 8800, ("China", "Poland"): 8200,
        ("China", "India"): 4500, ("China", "Vietnam"): 1800, ("China", "Mexico"): 12800,
        ("China", "Brazil"): 17500, ("China", "UAE"): 6200, ("China", "Australia"): 8500,
        ("India", "United States"): 13500, ("India", "Germany"): 6800, ("India", "Poland"): 6200,
        ("India", "Vietnam"): 3400, ("India", "Mexico"): 15500, ("India", "Brazil"): 14500,
        ("India", "UAE"): 2200, ("India", "Australia"): 9200, ("India", "Japan"): 6000,
        ("Japan", "United States"): 8800, ("Japan", "Germany"): 9400, ("Japan", "Poland"): 8800,
        ("Japan", "India"): 6000, ("Japan", "Vietnam"): 3600, ("Japan", "Mexico"): 10500,
        ("South Korea", "United States"): 9200, ("South Korea", "Germany"): 8900, ("South Korea", "India"): 5500,
        ("Taiwan", "United States"): 10800, ("Taiwan", "Germany"): 9200, ("Taiwan", "India"): 4800,
        ("Vietnam", "United States"): 12800, ("Vietnam", "Germany"): 9100, ("Vietnam", "Poland"): 8600,
        ("Germany", "United States"): 7200, ("Germany", "Poland"): 650, ("Germany", "India"): 6800,
        ("Germany", "Mexico"): 9500, ("Germany", "Brazil"): 10200, ("Germany", "UAE"): 4900,
        ("Poland", "United States"): 7600, ("Poland", "Germany"): 650, ("Poland", "Mexico"): 9800,
        ("United States", "Mexico"): 1800, ("United States", "Germany"): 7200, ("United States", "India"): 13500,
        ("Mexico", "United States"): 1800, ("Mexico", "Germany"): 9500, ("Mexico", "Brazil"): 7800,
        ("Brazil", "United States"): 7500, ("Brazil", "Germany"): 10200, ("UAE", "India"): 2200,
        ("UAE", "Germany"): 4900, ("Singapore", "United States"): 14200, ("Singapore", "Germany"): 10100,
        ("Malaysia", "United States"): 14000, ("Australia", "United States"): 12500,
    }

    routes = []
    r_idx = 1
    for orig in suppliers_df["supplier_country"].unique():
        for dest in sites_df["destination_country"].unique():
            if orig == dest:
                base_dist = int(rng.integers(250, 1800))
                modes = ["Road", "Rail"] if orig in ["United States", "Germany", "Poland", "India", "China"] else ["Road"]
            else:
                base_dist = int(dist_matrix.get((orig, dest), dist_matrix.get((dest, orig), rng.integers(6000, 16000))))
                if (orig, dest) in [("Germany", "Poland"), ("Poland", "Germany")]:
                    modes = ["Road", "Rail", "Air"]
                elif (orig, dest) in [("United States", "Mexico"), ("Mexico", "United States")]:
                    modes = ["Road", "Rail", "Air", "Ocean"]
                elif base_dist < 4000:
                    modes = ["Ocean", "Air", "Multimodal"]
                elif "China" in (orig, dest) and ("Germany" in (orig, dest) or "Poland" in (orig, dest)):
                    modes = ["Ocean", "Air", "Multimodal", "Rail"]
                else:
                    modes = ["Ocean", "Air", "Multimodal"]

            for mode in modes:
                if mode == "Air":
                    dist, crossings = float(base_dist), (0 if orig == dest or {orig, dest} == {"Germany", "Poland"} else int(rng.integers(1, 3)))
                    planned_days = int(np.clip(2 + (dist / 4000.0) + rng.integers(0, 2), 2, 6))
                elif mode == "Road":
                    dist, crossings = float(base_dist * 1.15), (0 if orig == dest else int(rng.integers(1, 3)))
                    planned_days = int(np.clip(2 + (dist / 450.0) + rng.integers(0, 3), 2, 12))
                elif mode == "Rail":
                    dist, crossings = float(base_dist * 1.20), (0 if orig == dest else int(rng.integers(2, 6)))
                    planned_days = int(np.clip(10 + (dist / 700.0) + rng.integers(0, 4), 10, 26))
                elif mode == "Ocean":
                    dist, crossings = float(base_dist * 1.35), (0 if orig == dest else int(rng.integers(1, 3)))
                    planned_days = int(np.clip(16 + (dist / 500.0) + rng.integers(0, 5), 16, 48))
                else:
                    dist, crossings = float(base_dist * 1.25), (1 if orig == dest else int(rng.integers(2, 5)))
                    planned_days = int(np.clip(12 + (dist / 550.0) + rng.integers(0, 4), 14, 34))

                routes.append({
                    "route_id": f"RTE-{r_idx:04d}",
                    "origin_country": orig,
                    "destination_country": dest,
                    "transport_mode": mode,
                    "route_distance_km": round(dist, 1),
                    "border_crossings": crossings,
                    "planned_transit_days": planned_days,
                    "base_congestion": float(rng.uniform(20.0, 65.0)),
                })
                r_idx += 1

    return pd.DataFrame(routes)


def build_disruption_events() -> pd.DataFrame:
    """Builds 35 historical macro supply chain disruption events (2022–2026)."""
    events_data = [
        ("EVT-2022-01", "Shanghai Port COVID-19 Lockdowns", "China", ["Ocean", "Air"], "2022-03-15", "2022-06-15", "Port Congestion", 35.0, 1, 0, 0),
        ("EVT-2022-02", "Ukraine War European Air & Rail Rerouting", "Germany,Poland,United Kingdom", ["Air", "Rail"], "2022-02-24", "2022-08-31", "Geopolitical Conflict", 45.0, 0, 0, 1),
        ("EVT-2022-03", "Shenzhen Electronics Industrial Stoppage", "China", ["Road", "Air"], "2022-03-10", "2022-04-10", "Operational Shutdown", 25.0, 0, 0, 0),
        ("EVT-2022-04", "Rhine River Record Low Water Transit Halts", "Germany,Netherlands", ["Ocean", "Multimodal"], "2022-07-01", "2022-09-30", "Severe Weather / Drought", 30.0, 1, 1, 0),
        ("EVT-2022-05", "US West Coast Port Labor Bottleneck", "United States", ["Ocean"], "2022-06-01", "2022-11-15", "Labor Strike / Congestion", 28.0, 1, 0, 0),
        ("EVT-2022-06", "Typhoon Hinnamnor East Asia Shipping Disruption", "Japan,South Korea,China", ["Ocean"], "2022-08-28", "2022-09-15", "Tropical Cyclone", 32.0, 1, 1, 0),
        ("EVT-2022-07", "North American Heavy Rail Strike Stoppages", "United States", ["Rail"], "2022-09-01", "2022-12-05", "Labor Strike", 24.0, 0, 0, 0),
        ("EVT-2022-08", "European Energy Gas Rationing Curtailment", "Germany,Poland", ["Road", "Rail"], "2022-10-01", "2022-12-31", "Energy Disruption", 22.0, 0, 0, 1),
        ("EVT-2023-01", "Texas Winter Freeze Logistics Outage", "United States,Mexico", ["Road", "Rail"], "2023-01-28", "2023-02-15", "Winter Freeze", 26.0, 0, 1, 0),
        ("EVT-2023-02", "Panama Canal Severe Drought Quotas", "United States,China,Japan", ["Ocean"], "2023-05-15", "2024-03-31", "Severe Drought", 42.0, 1, 1, 0),
        ("EVT-2023-03", "Typhoon Doksuri & Northern China Flooding", "China,Vietnam,Taiwan", ["Ocean", "Air"], "2023-07-25", "2023-08-20", "Tropical Storm / Flooding", 38.0, 1, 1, 0),
        ("EVT-2023-04", "Red Sea Maritime Attacks & Cape Diversions", "China,India,Vietnam,Singapore,Germany,Poland,Netherlands,United Kingdom,UAE", ["Ocean"], "2023-11-15", "2024-12-31", "Geopolitical Conflict", 55.0, 1, 0, 1),
        ("EVT-2023-05", "Bavaria & Danube Basin Rail Flash Floods", "Germany", ["Rail", "Road"], "2023-06-10", "2023-07-15", "Flash Flooding", 20.0, 0, 1, 0),
        ("EVT-2023-06", "Mexico-Texas Border Truck Inspection Delays", "Mexico,United States", ["Road"], "2023-09-15", "2023-10-31", "Border Congestion", 32.0, 0, 0, 1),
        ("EVT-2023-07", "Wroclaw-Silesian Rail Modernization Bottleneck", "Poland,Germany", ["Rail"], "2023-04-01", "2023-08-31", "Infrastructure Works", 16.0, 0, 0, 0),
        ("EVT-2023-08", "India Chennai Cyclone Michaung Flooding", "India", ["Ocean", "Road", "Air"], "2023-12-01", "2023-12-20", "Cyclone / Flooding", 34.0, 1, 1, 0),
        ("EVT-2024-01", "Baltimore Key Bridge Collapse & Harbor Closure", "United States", ["Ocean", "Road"], "2024-03-26", "2024-06-10", "Port Infrastructure Collapse", 40.0, 1, 0, 0),
        ("EVT-2024-02", "Global IT CrowdStrike Outage", "United States,Germany,India,Australia,Singapore", ["Air"], "2024-07-19", "2024-07-28", "Cyber Infrastructure Outage", 35.0, 0, 0, 0),
        ("EVT-2024-03", "US East & Gulf Coast ILA Dockworkers Strike", "United States", ["Ocean"], "2024-09-28", "2024-10-15", "Port Labor Strike", 48.0, 1, 0, 0),
        ("EVT-2024-04", "Typhoon Gaemi Taiwan Strait Suspensions", "Taiwan,China,Japan", ["Ocean", "Air"], "2024-07-22", "2024-08-05", "Typhoon Storm", 36.0, 1, 1, 0),
        ("EVT-2024-05", "Hurricane Helene Southeast US Corridor Damage", "United States", ["Road", "Rail"], "2024-09-26", "2024-10-25", "Hurricane / Infrastructure", 38.0, 0, 1, 0),
        ("EVT-2024-06", "Hurricane Milton Florida Freight Stoppages", "United States", ["Ocean", "Road"], "2024-10-08", "2024-10-22", "Hurricane Marine", 34.0, 1, 1, 0),
        ("EVT-2024-07", "Canadian Class I Railroad Lockout", "United States", ["Rail"], "2024-08-20", "2024-08-30", "Rail Labor Lockout", 30.0, 0, 0, 0),
        ("EVT-2024-08", "Malacca Strait Tanker Navigation Halts", "Singapore,Malaysia", ["Ocean"], "2024-05-10", "2024-05-28", "Strait Congestion", 22.0, 1, 0, 0),
        ("EVT-2025-01", "Taiwan Strait Maritime Inspection Exercises", "Taiwan,China,Japan", ["Ocean", "Air"], "2025-02-10", "2025-04-15", "Geopolitical Escalation", 46.0, 1, 0, 1),
        ("EVT-2025-02", "European Rail Cyber Signal Ransomware Outage", "Germany,Poland,Netherlands", ["Rail"], "2025-04-05", "2025-04-25", "Cyber Incident", 36.0, 0, 0, 0),
        ("EVT-2025-03", "Gulf of Mexico Tropical Offshore Port Closure", "United States,Mexico", ["Ocean"], "2025-06-15", "2025-07-10", "Tropical Storm", 28.0, 1, 1, 0),
        ("EVT-2025-04", "Vietnam Monsoon Industrial Grid Floods", "Vietnam", ["Road", "Air"], "2025-08-01", "2025-08-28", "Monsoon Floods", 30.0, 0, 1, 0),
        ("EVT-2025-05", "Middle East Strategic Strait Insurance Surcharge", "UAE,India", ["Ocean"], "2025-09-01", "2025-11-30", "Geopolitical Tension", 38.0, 1, 0, 1),
        ("EVT-2025-06", "German Automotive Tier 2 Hydraulic Stoppage", "Germany,Poland", ["Road"], "2025-10-10", "2025-11-20", "Component Shortage", 24.0, 0, 0, 0),
        ("EVT-2026-01", "Eurasian Northern Rail Customs Impasse", "China,Poland,Germany", ["Rail"], "2026-01-15", "2026-03-31", "Border Sanctions / Customs", 35.0, 0, 0, 1),
        ("EVT-2026-02", "East Asian Semiconductor Fab Water Scarcity", "Taiwan,South Korea", ["Air", "Ocean"], "2026-04-01", "2026-06-15", "Drought / Scarcity", 26.0, 0, 1, 0),
        ("EVT-2026-03", "South China Sea Intense Monsoon Alerts", "China,Vietnam", ["Ocean"], "2026-07-10", "2026-09-20", "Typhoon Marine", 34.0, 1, 1, 0),
        ("EVT-2026-04", "Singapore Tuas Mega-Port Sensor Calibration", "Singapore", ["Ocean"], "2026-08-15", "2026-09-10", "Port Automation Delay", 20.0, 1, 0, 0),
        ("EVT-2026-05", "North American Intermodal Drayage Stoppage", "United States,Mexico", ["Road", "Rail"], "2026-09-01", "2026-10-20", "Fuel Dispute / Drayage", 22.0, 0, 0, 0),
    ]
    cols = [
        "event_id", "event_name", "affected_countries", "affected_modes",
        "start_date", "end_date", "event_type", "severity_score",
        "is_port_disruption", "is_weather_disruption", "is_geopolitical_disruption",
    ]
    df = pd.DataFrame(events_data, columns=cols)
    df["start_dt"] = pd.to_datetime(df["start_date"])
    df["end_dt"] = pd.to_datetime(df["end_date"])
    return df