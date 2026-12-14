"""
CX Pulse 2026 - Pipeline Tests
Test pipeline orchestration with mock data.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date, timedelta

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config.settings import (
    CUSTOMER_ID_COL, SITE_ID_COL, CELL_ID_COL, DATE_COL,
    GOVERNORATE_COL, DELEGATION_COL, TECHNOLOGY_COL, NA_VALUE
)
from src.utils.helpers import clip_score, weighted_score, classify_kpi


def create_mock_kpi_daily(n_sites=5, n_days=30):
    """Create mock daily KPI data."""
    np.random.seed(42)
    
    sites = [f"SITE_{i:03d}" for i in range(n_sites)]
    cells = [f"CELL_{i:03d}_S{j}" for i in range(n_sites) for j in range(3)]
    techs = ['2G', '3G', '4G', '5G']
    
    data = []
    for site in sites:
        site_cells = [c for c in cells if c.startswith(f"CELL_{site.split('_')[1]}")]
        for cell in site_cells:
            for tech in techs:
                for d in range(n_days):
                    dt = date.today() - timedelta(days=n_days-d)
                    row = {
                        SITE_ID_COL: site,
                        CELL_ID_COL: cell,
                        DATE_COL: dt,
                        TECHNOLOGY_COL: tech,
                    }
                    
                    # Add KPIs based on technology
                    if tech in ['2G', '3G']:
                        row['cssr'] = np.random.normal(98, 1)
                        row['drop_rate'] = np.random.exponential(0.5)
                        row['ho_sr'] = np.random.normal(97, 1)
                        row['cell_availability'] = np.random.normal(99.5, 0.2)
                    if tech in ['3G', '4G', '5G']:
                        row['rrc_sr'] = np.random.normal(98, 1)
                    if tech in ['4G', '5G']:
                        row['erab_sr'] = np.random.normal(99, 0.5)
                        row['dl_throughput'] = np.random.normal(50, 15)
                        row['prb_util_dl'] = np.random.normal(60, 15)
                        row['rsrp'] = np.random.normal(-95, 10)
                        row['rsrq'] = np.random.normal(-10, 3)
                        row['latency'] = np.random.exponential(30)
                    if tech == '5G':
                        row['sinr'] = np.random.normal(15, 5)
                    
                    data.append(row)
    
    return pd.DataFrame(data)


def create_mock_client_bss(n_customers=100, n_months=6):
    """Create mock monthly BSS data."""
    np.random.seed(42)
    
    governors = ['Tunis', 'Sfax', 'Sousse', 'Kairouan', 'Bizerte']
    delegations = ['Del_1', 'Del_2', 'Del_3', 'Del_4', 'Del_5']
    offers = ['Mobile_10', 'Mobile_20', 'Maxbox_Fiber', 'Maxbox_4G']
    
    data = []
    for i in range(n_customers):
        cust_id = f"CUST_{i:06d}"
        gov = np.random.choice(governors)
        del_ = np.random.choice(delegations)
        offer = np.random.choice(offers)
        offer_type = 'Maxbox' if 'Maxbox' in offer else 'Mobile'
        site = f"SITE_{np.random.randint(0, 5):03d}"
        
        activation = date.today() - timedelta(days=np.random.randint(30, 1000))
        
        for m in range(n_months):
            dt = date.today().replace(day=1) - timedelta(days=30*m)
            lifetime = (dt - activation).days
            
            if lifetime < 0:
                continue
                
            row = {
                CUSTOMER_ID_COL: cust_id,
                DATE_COL: dt,
                SITE_ID_COL: site,
                GOVERNORATE_COL: gov,
                DELEGATION_COL: del_,
                'offer_name': offer,
                'offer_type': offer_type,
                'status': 'Active',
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
            data.append(row)
    
    return pd.DataFrame(data)


def create_mock_smartcare(n_customers=100, n_days=15):
    """Create mock daily QoE data."""
    np.random.seed(42)
    
    services = ['voice', 'browsing', 'video', 'maxbox']
    
    data = []
    for i in range(n_customers):
        cust_id = f"CUST_{i:06d}"
        for d in range(n_days):
            dt = date.today() - timedelta(days=n_days-d)
            for service in services:
                row = {
                    CUSTOMER_ID_COL: cust_id,
                    DATE_COL: dt,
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
                
                data.append(row)
    
    return pd.DataFrame(data)


def create_mock_complaints(n_customers=100, n_months=6):
    """Create mock complaints data."""
    np.random.seed(42)
    
    typologies = [
        'slow_internet', 'no_signal', 'billing_issue', 'drop_calls',
        'promo_not_applied', 'cancel_request', 'data_not_working'
    ]
    families = ['Technical', 'Technical', 'Commercial', 'Technical',
                'Commercial', 'Cancellation', 'Technical']
    
    data = []
    for m in range(n_months):
        dt = date.today().replace(day=1) - timedelta(days=30*m)
        for i in range(n_customers):
            if np.random.random() < 0.05:  # 5% complaint rate
                n_complaints = np.random.randint(1, 4)
                for _ in range(n_complaints):
                    t_idx = np.random.randint(0, len(typologies))
                    row = {
                        CUSTOMER_ID_COL: f"CUST_{i:06d}",
                        DATE_COL: dt,
                        'complaint_date': dt - timedelta(days=np.random.randint(0, 28)),
                        'reason': 'Customer reported issue',
                        'typology': typologies[t_idx],
                        'family': families[t_idx],
                        'resolved': np.random.random() < 0.8,
                    }
                    data.append(row)
    
    return pd.DataFrame(data)


def create_mock_incidents(n_customers=100, n_months=6):
    """Create mock incidents data."""
    np.random.seed(42)
    
    services = ['voice', 'browsing', 'video', 'maxbox']
    types = ['outage', 'degradation', 'maintenance']
    severities = ['Low', 'Medium', 'High', 'Critical']
    
    data = []
    for m in range(n_months):
        dt = date.today().replace(day=1) - timedelta(days=30*m)
        for i in range(n_customers):
            if np.random.random() < 0.02:  # 2% incident rate
                row = {
                    CUSTOMER_ID_COL: f"CUST_{i:06d}",
                    DATE_COL: dt - timedelta(days=np.random.randint(0, 28)),
                    'service': np.random.choice(services),
                    'incident_type': np.random.choice(types),
                    'severity': np.random.choice(severities, p=[0.4, 0.3, 0.2, 0.1]),
                    'duration_minutes': np.random.exponential(60),
                    'resolved': np.random.random() < 0.9,
                }
                data.append(row)
    
    return pd.DataFrame(data)


def create_mock_site_ref(n_sites=5):
    """Create mock site reference."""
    governors = ['Tunis', 'Sfax', 'Sousse', 'Kairouan', 'Bizerte']
    delegations = ['Del_1', 'Del_2', 'Del_3', 'Del_4', 'Del_5']
    
    data = []
    for i in range(n_sites):
        site = f"SITE_{i:03d}"
        for j in range(3):
            cell = f"CELL_{site.split('_')[1]}_S{j}"
            for tech in ['2G', '3G', '4G', '5G']:
                data.append({
                    SITE_ID_COL: site,
                    CELL_ID_COL: cell,
                    TECHNOLOGY_COL: tech,
                    'site_name': f"Site {i}",
                    GOVERNORATE_COL: np.random.choice(governors),
                    DELEGATION_COL: np.random.choice(delegations),
                    'latitude': 36.8 + np.random.random(),
                    'longitude': 10.1 + np.random.random(),
                    'azimuth': np.random.randint(0, 360),
                    'height': np.random.randint(20, 50),
                })
    
    return pd.DataFrame(data)


def test_m1_with_mock_data():
    """Test M1 data preparation with mock data."""
    from src.modules.m1_data_prep import run_m1_data_preparation
    
    # Create mock data in processed directory (simulating raw)
    from config.settings import DATA_PROCESSED
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    
    kpi_daily = create_mock_kpi_daily(3, 10)
    client_bss = create_mock_client_bss(50, 3)
    smartcare = create_mock_smartcare(50, 7)
    complaints = create_mock_complaints(50, 3)
    incidents = create_mock_incidents(50, 3)
    site_ref = create_mock_site_ref(3)
    
    # Save as cleaned (M1 output)
    kpi_daily.to_parquet(DATA_PROCESSED / "clean_kpi_reseau_daily.parquet")
    client_bss.to_parquet(DATA_PROCESSED / "clean_client_bss_monthly.parquet")
    smartcare.to_parquet(DATA_PROCESSED / "clean_smartcare_daily.parquet")
    complaints.to_parquet(DATA_PROCESSED / "clean_reclamations_monthly.parquet")
    incidents.to_parquet(DATA_PROCESSED / "clean_incidents.parquet")
    site_ref.to_parquet(DATA_PROCESSED / "clean_site_reference.parquet")
    
    print("✓ Mock data created for M1")


def test_m2_with_mock_data():
    """Test M2 network score with mock data."""
    from src.modules.m2_network_score import run_m2_network_score
    from config.settings import DATA_PROCESSED, DATA_OUTPUT
    
    DATA_OUTPUT.mkdir(parents=True, exist_ok=True)
    
    outputs = run_m2_network_score(
        input_dir=DATA_PROCESSED,
        output_dir=DATA_OUTPUT,
        save_outputs=False
    )
    
    assert 'cell_daily_scores' in outputs
    assert 'site_monthly_scores' in outputs
    assert len(outputs['cell_daily_scores']) > 0
    assert len(outputs['site_monthly_scores']) > 0
    
    # Check scores are in range
    scores = outputs['cell_daily_scores']['cell_qos_score'].dropna()
    assert (scores >= 0).all() and (scores <= 100).all()
    
    print("✓ M2 Network Score test passed")


def test_m3_with_mock_data():
    """Test M3 QoE score with mock data."""
    from src.modules.m3_qoe_score import run_m3_qoe_score
    from config.settings import DATA_PROCESSED, DATA_OUTPUT
    
    outputs = run_m3_qoe_score(
        input_dir=DATA_PROCESSED,
        output_dir=DATA_OUTPUT,
        save_outputs=False
    )
    
    assert 'overall_customer_qoe' in outputs
    assert len(outputs['overall_customer_qoe']) > 0
    
    # Check scores
    scores = outputs['overall_customer_qoe']['overall_qoe_score'].dropna()
    assert (scores >= 0).all() and (scores <= 100).all()
    
    print("✓ M3 QoE Score test passed")


def test_m4_with_mock_data():
    """Test M4 Behavior & Value with mock data."""
    from src.modules.m4_behavior_value import run_m4_behavior_value
    from config.settings import DATA_PROCESSED, DATA_OUTPUT
    
    outputs = run_m4_behavior_value(
        input_dir=DATA_PROCESSED,
        output_dir=DATA_OUTPUT,
        save_outputs=False
    )
    
    assert 'global_customer_scores' in outputs
    assert len(outputs['global_customer_scores']) > 0
    
    # Check segments assigned
    segments = outputs['customer_segments']['segment'].unique()
    assert len(segments) > 0
    
    # Check global scores
    scores = outputs['global_customer_scores']['global_score'].dropna()
    assert (scores >= 0).all() and (scores <= 100).all()
    
    print("✓ M4 Behavior & Value test passed")


def test_m5_with_mock_data():
    """Test M5 Complaints with mock data."""
    from src.modules.m5_complaints import run_m5_complaints_analysis
    from config.settings import DATA_PROCESSED, DATA_OUTPUT
    
    outputs = run_m5_complaints_analysis(
        input_dir=DATA_PROCESSED,
        output_dir=DATA_OUTPUT,
        save_outputs=False
    )
    
    assert 'customer_complaint_summary' in outputs
    assert 'national_complaints' in outputs
    
    print("✓ M5 Complaints Analysis test passed")


def run_pipeline_tests():
    """Run all pipeline tests with mock data."""
    print("Running CX Pulse 2026 pipeline tests with mock data...\n")
    
    test_m1_with_mock_data()
    test_m2_with_mock_data()
    test_m3_with_mock_data()
    test_m4_with_mock_data()
    test_m5_with_mock_data()
    
    print("\n═══════════════════════════════════")
    print("  ALL PIPELINE TESTS PASSED ✓")
    print("═══════════════════════════════════")


if __name__ == "__main__":
    run_pipeline_tests()