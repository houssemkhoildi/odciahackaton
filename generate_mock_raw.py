import pandas as pd
import numpy as np
from datetime import date, timedelta
from pathlib import Path

np.random.seed(42)

# ============================================================
# Generate Mock Raw Data
# ============================================================

OUTPUT_DIR = Path("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Config ----
N_SITES = 20
N_CELLS_PER_SITE = 3
N_CUSTOMERS = 5000
N_MONTHS = 12
N_DAYS_KPI = 60
N_DAYS_HOURLY = 30
N_DAYS_SMARTCARE = 15

# ---- Governorates and Delegations ----
GOVERNORATES = [
    'Tunis', 'Ariana', 'Ben Arous', 'Manouba', 'Nabeul', 'Zaghouan',
    'Bizerte', 'Beja', 'Jendouba', 'Kef', 'Siliana', 'Sousse',
    'Monastir', 'Mahdia', 'Sfax', 'Kairouan', 'Kasserine',
    'Sidi Bouzid', 'Gabes', 'Medenine', 'Tataouine', 'Gafsa',
    'Tozeur', 'Kebili'
]

DELEGATIONS = {g: [f"{g}_Del_{i}" for i in range(1, 4)] for g in GOVERNORATES}

# ---- 1. site_reference ----
print("Generating site_reference...")
sites = []
for i in range(N_SITES):
    gov = np.random.choice(GOVERNORATES)
    del_ = np.random.choice(DELEGATIONS[gov])
    for tech in ['2G', '3G', '4G', '5G']:
        for cell_idx in range(N_CELLS_PER_SITE):
            sites.append({
                'site_id': f'SITE_{i:03d}',
                'cell_id': f'SITE_{i:03d}_CELL_{cell_idx}_{tech}',
                'technology': tech,
                'site_name': f'Site {i}',
                'governorate': gov,
                'delegation': del_,
                'latitude': 33.5 + np.random.random() * 4,
                'longitude': 8.5 + np.random.random() * 3,
                'azimuth': np.random.randint(0, 360),
                'height': np.random.randint(20, 50),
                'bands': 'B1,B3,B7,B20,B38,B40'
            })
site_ref_df = pd.DataFrame(sites)
site_ref_df.to_parquet("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw/site_reference.parquet", index=False)
print(f"  {len(site_ref_df)} rows")

# ---- 2. kpi_reseau_daily (60 days) ----
print("Generating kpi_reseau_daily...")
kpi_daily = []
end_date = date.today()
for d in range(N_DAYS_KPI):
    dt = end_date - timedelta(days=N_DAYS_KPI - d)
    for i in range(N_SITES):
        site_id = f'SITE_{i:03d}'
        for cell_idx in range(N_CELLS_PER_SITE):
            cell_id = f'SITE_{i:03d}_CELL_{cell_idx}'
            for tech in ['2G', '3G', '4G', '5G']:
                row = {
                    'date': dt,
                    'site_id': site_id,
                    'cell_id': f'{cell_id}_{tech}',
                    'technology': tech,
                }
                # Add KPIs per technology
                if tech in ['2G', '3G']:
                    row['cssr'] = np.random.normal(98.5, 1.0)
                    row['drop_rate'] = np.random.exponential(0.5)
                    row['ho_sr'] = np.random.normal(97.5, 1.0)
                    row['cell_availability'] = np.random.normal(99.5, 0.3)
                if tech in ['3G', '4G', '5G']:
                    row['rrc_sr'] = np.random.normal(98.5, 0.8)
                if tech in ['4G', '5G']:
                    row['erab_sr'] = np.random.normal(99.2, 0.5)
                    row['dl_throughput'] = np.random.normal(50, 15)
                    row['prb_util_dl'] = np.random.normal(60, 15)
                    row['rsrp'] = np.random.normal(-95, 10)
                    row['rsrq'] = np.random.normal(-10, 3)
                    row['latency'] = np.random.exponential(30)
                if tech == '5G':
                    row['sinr'] = np.random.normal(15, 5)
                kpi_daily.append(row)

kpi_daily_df = pd.DataFrame(kpi_daily)
kpi_daily_df.to_parquet("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw/kpi_reseau_daily.parquet", index=False)
print(f"  {len(kpi_daily_df)} rows")

# ---- 3. kpi_reseau_hourly (30 days, 4G/5G only) ----
print("Generating kpi_reseau_hourly...")
kpi_hourly = []
for d in range(N_DAYS_HOURLY):
    dt = end_date - timedelta(days=N_DAYS_HOURLY - d)
    for h in range(24):
        dt_hour = pd.Timestamp(dt).replace(hour=h)
        for i in range(N_SITES):
            site_id = f'SITE_{i:03d}'
            for cell_idx in range(N_CELLS_PER_SITE):
                cell_id = f'SITE_{i:03d}_CELL_{cell_idx}'
                for tech in ['4G', '5G']:
                    row = {
                        'datetime': dt_hour,
                        'site_id': site_id,
                        'cell_id': f'{cell_id}_{tech}',
                        'technology': tech,
                        'cssr': np.random.normal(99.0, 0.5),
                        'rrc_sr': np.random.normal(98.5, 0.8),
                        'erab_sr': np.random.normal(99.0, 0.5),
                        'drop_rate': np.random.exponential(0.3),
                        'ho_sr': np.random.normal(99.0, 0.5),
                        'dl_throughput': np.random.normal(50, 15),
                        'prb_util_dl': np.random.normal(60, 15),
                        'rsrp': np.random.normal(-95, 10),
                        'rsrq': np.random.normal(-10, 3),
                        'latency': np.random.exponential(30),
                        'connected_users': np.random.poisson(50),
                    }
                    if tech == '5G':
                        row['sinr'] = np.random.normal(15, 5)
                    kpi_hourly.append(row)

kpi_hourly_df = pd.DataFrame(kpi_hourly)
kpi_hourly_df.to_parquet("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw/kpi_reseau_hourly.parquet", index=False)
print(f"  {len(kpi_hourly_df)} rows")

# ---- 4. client_bss_monthly (12 months) ----
print("Generating client_bss_monthly...")
client_bss = []
for i in range(N_CUSTOMERS):
    cust_id = f'CUST_{i:06d}'
    gov = np.random.choice(GOVERNORATES)
    del_ = np.random.choice(DELEGATIONS[gov])
    site_id = f'SITE_{np.random.randint(0, N_SITES):03d}'
    offer_type = np.random.choice(['Mobile', 'Maxbox'], p=[0.85, 0.15])
    if offer_type == 'Mobile':
        offer_name = np.random.choice(['Mobile Prepaid 10', 'Mobile Prepaid 20', 'Mobile Hybrid 30', 'Mobile Hybrid 50'])
    else:
        offer_name = np.random.choice(['Maxbox Fiber', 'Maxbox 4G'])
    activation = end_date - timedelta(days=np.random.randint(30, 1500))
    
    for m in range(N_MONTHS):
        dt = pd.Timestamp(date(end_date.year, end_date.month, 1)) - pd.DateOffset(months=N_MONTHS - 1 - m)
        dt = dt.date()
        lifetime = (dt - activation).days
        if lifetime < 0:
            continue
            
        row = {
            'customer_id': cust_id,
            'month': dt,
            'site_id': site_id,
            'governorate': gov,
            'delegation': del_,
            'offer_name': offer_name,
            'offer_type': offer_type,
            'status': np.random.choice(['Active', 'Suspended', 'Terminated'], p=[0.92, 0.05, 0.03]),
            'activation_date': activation,
            'lifetime_days': lifetime,
            'voice_minutes': np.random.exponential(200),
            'data_volume_gb': np.random.exponential(5),
            'sms_count': np.random.poisson(50),
            'session_count': np.random.poisson(100),
            'topup_amount': np.random.exponential(20),
            'topup_count': np.random.poisson(2),
            'arpu': np.random.exponential(15),
            'sos_credit_used': np.random.random() < 0.1,
            'sos_credit_amount': np.random.exponential(5) if np.random.random() < 0.1 else 0,
        }
        client_bss.append(row)

client_bss_df = pd.DataFrame(client_bss)
client_bss_df.to_parquet("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw/client_bss_monthly.parquet", index=False)
print(f"  {len(client_bss_df)} rows")

# ---- 5. smartcare_daily (15 days) ----
print("Generating smartcare_daily...")
smartcare = []
services = ['voice', 'browsing', 'video', 'maxbox']
for d in range(N_DAYS_SMARTCARE):
    dt = end_date - timedelta(days=N_DAYS_SMARTCARE - d)
    for i in range(min(N_CUSTOMERS, 2000)):  # subset for performance
        cust_id = f'CUST_{i:06d}'
        for service in services:
            row = {
                'customer_id': cust_id,
                'date': dt,
                'service': service,
                'eligible_events': np.random.randint(1, 20),
            }
            if service == 'voice':
                row['mos'] = np.random.normal(4.0, 0.5)
                row['call_setup_time'] = np.random.exponential(3)
                row['call_drop_rate'] = np.random.exponential(0.5)
            elif service == 'browsing':
                row['page_load_time'] = np.random.exponential(2)
                row['browsing_success_rate'] = np.random.normal(98, 1)
                row['browsing_throughput'] = np.random.exponential(10)
            elif service == 'video':
                row['video_start_time'] = np.random.exponential(1.5)
                row['rebuffer_ratio'] = np.random.exponential(0.3)
                row['resolution_quality'] = np.random.beta(5, 2)
                row['video_throughput'] = np.random.exponential(15)
            elif service == 'maxbox':
                row['maxbox_startup_time'] = np.random.exponential(2)
                row['freeze_ratio'] = np.random.exponential(0.2)
                row['bitrate'] = np.random.normal(20, 5)
                row['availability'] = np.random.normal(99.8, 0.2)
            smartcare.append(row)

smartcare_df = pd.DataFrame(smartcare)
smartcare_df.to_parquet("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw/smartcare_daily.parquet", index=False)
print(f"  {len(smartcare_df)} rows")

# ---- 6. reclamations_monthly (11 months) ----
print("Generating reclamations_monthly...")
reclamations = []
typologies = ['slow_internet', 'no_signal', 'billing_issue', 'drop_calls', 'promo_not_applied', 'cancel_request', 'data_not_working']
families = ['Technical', 'Technical', 'Commercial', 'Technical', 'Commercial', 'Cancellation', 'Technical']
for m in range(11):
    dt = date(end_date.year, end_date.month, 1) - pd.DateOffset(months=11 - m)
    for i in range(N_CUSTOMERS):
        if np.random.random() < 0.05:
            n_complaints = np.random.randint(1, 4)
            for _ in range(n_complaints):
                t_idx = np.random.randint(0, len(typologies))
                reclamations.append({
                    'customer_id': f'CUST_{i:06d}',
                    'month': dt,
                    'complaint_date': dt - timedelta(days=np.random.randint(0, 28)),
                    'reason': 'Customer reported issue',
                    'typology': typologies[t_idx],
                    'family': families[t_idx],
                    'resolved': np.random.random() < 0.8,
                    'resolution_days': np.random.randint(1, 10) if np.random.random() < 0.8 else None,
                })

reclamations_df = pd.DataFrame(reclamations)
reclamations_df.to_parquet("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw/reclamations_monthly.parquet", index=False)
print(f"  {len(reclamations_df)} rows")

# ---- 7. incidents (11 months) ----
print("Generating incidents...")
incidents = []
services_inc = ['voice', 'browsing', 'video', 'maxbox']
types = ['outage', 'degradation', 'maintenance']
severities = ['Low', 'Medium', 'High', 'Critical']
for m in range(11):
    dt = date(end_date.year, end_date.month, 1) - pd.DateOffset(months=11 - m)
    for i in range(N_CUSTOMERS):
        if np.random.random() < 0.02:
            incidents.append({
                'customer_id': f'CUST_{i:06d}',
                'date': dt - timedelta(days=np.random.randint(0, 28)),
                'service': np.random.choice(services_inc),
                'incident_type': np.random.choice(types),
                'severity': np.random.choice(severities, p=[0.4, 0.3, 0.2, 0.1]),
                'duration_minutes': np.random.exponential(60),
                'resolved': np.random.random() < 0.9,
            })

incidents_df = pd.DataFrame(incidents)
incidents_df.to_parquet("/home/houssem/Desktop/ODC/cx_pulse_2026/data/raw/incidents.parquet", index=False)
print(f"  {len(incidents_df)} rows")

print("\n✅ All mock raw data generated successfully!")
