"""
CX Pulse 2026 - Structure Tests
Verify project structure and imports.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def test_config_imports():
    """Test config modules can be imported."""
    from config import settings, schemas
    assert hasattr(settings, 'GLOBAL_SCORE_WEIGHTS')
    assert hasattr(settings, 'KPI_THRESHOLDS')
    assert hasattr(settings, 'QOE_INDICATORS')
    print("✓ Config imports successful")


def test_utils_imports():
    """Test utils modules can be imported."""
    from src.utils import io, logging, validation, helpers
    assert hasattr(io, 'load_dataset')
    assert hasattr(io, 'save_output')
    assert hasattr(logging, 'setup_logging')
    assert hasattr(validation, 'DataQualityChecker')
    assert hasattr(helpers, 'weighted_score')
    assert hasattr(helpers, 'classify_kpi')
    print("✓ Utils imports successful")


def test_modules_imports():
    """Test all module functions can be imported."""
    from src.modules import (
        run_m1_data_preparation,
        run_m2_network_score,
        run_m3_qoe_score,
        run_m4_behavior_value,
        run_m5_complaints_analysis,
        run_m6_churn_prediction,
        run_m7_degradation_prediction,
        run_m8_predictive_kpis,
        run_m9_curative_actions,
        run_m10_prioritization,
    )
    print("✓ All module imports successful")


def test_orchestrator_imports():
    """Test orchestrator can be imported."""
    from src.orchestrator import run_full_pipeline, PipelineState
    assert hasattr(run_full_pipeline, '__call__')
    assert hasattr(PipelineState, 'to_dict')
    print("✓ Orchestrator imports successful")


def test_settings_values():
    """Test key configuration values."""
    from config.settings import (
        GLOBAL_SCORE_WEIGHTS, ACTION_THRESHOLD, RATING_THRESHOLDS,
        KPI_THRESHOLDS, QOE_SERVICE_WEIGHTS
    )
    
    # Weights sum to 1.0
    assert abs(sum(GLOBAL_SCORE_WEIGHTS.values()) - 1.0) < 0.001
    
    # Action threshold is 65
    assert ACTION_THRESHOLD == 65.0
    
    # Rating thresholds exist
    assert 'very_good' in RATING_THRESHOLDS
    assert 'critical' in RATING_THRESHOLDS
    
    # KPI thresholds for all technologies
    for tech in ['2G', '3G', '4G', '5G']:
        assert tech in KPI_THRESHOLDS.get('cssr', {})
    
    # QoE weights sum to 1.0
    assert abs(sum(QOE_SERVICE_WEIGHTS.values()) - 1.0) < 0.001
    
    print("✓ Configuration values validated")


def test_helper_functions():
    """Test core helper functions."""
    from src.utils.helpers import (
        safe_divide, weighted_score, classify_kpi, 
        kpi_to_score, clip_score, rating_from_score
    )
    import pandas as pd
    import numpy as np
    
    # Safe divide
    assert safe_divide(10, 2) == 5.0
    assert pd.isna(safe_divide(10, 0))
    assert safe_divide(pd.Series([10, 20]), pd.Series([2, 0])).iloc[1] != np.inf
    
    # Weighted score
    scores = {'a': 80, 'b': 90}
    weights = {'a': 0.5, 'b': 0.5}
    assert weighted_score(scores, weights) == 85.0
    
    # NaN handling in weighted score
    scores_nan = {'a': 80, 'b': np.nan}
    assert weighted_score(scores_nan, weights) == 80.0
    
    # KPI classification
    assert classify_kpi(99.6, 'cssr', '4G') == 'Good'
    assert classify_kpi(97.0, 'cssr', '4G') == 'Degraded'
    assert classify_kpi(95.0, 'cssr', '4G') == 'Bad'
    assert classify_kpi(np.nan, 'cssr', '4G') == 'Not Evaluated'
    
    # KPI to score
    assert kpi_to_score(99.0, 'cssr', '4G') == 100.0
    assert kpi_to_score(97.0, 'cssr', '4G') == 50.0
    assert kpi_to_score(95.0, 'cssr', '4G') == 0.0
    assert pd.isna(kpi_to_score(np.nan, 'cssr', '4G'))
    
    # Clip score
    assert clip_score(150) == 100.0
    assert clip_score(-10) == 0.0
    assert pd.isna(clip_score(np.nan))
    
    # Rating from score
    assert rating_from_score(95) == 'Very Good'
    assert rating_from_score(85) == 'Satisfactory'
    assert rating_from_score(70) == 'Degraded'
    assert rating_from_score(55) == 'Heavily Degraded'
    assert rating_from_score(30) == 'Critical'
    assert rating_from_score(np.nan) == 'Not Evaluated'
    
    print("✓ Helper functions validated")


def run_all_tests():
    """Run all structure tests."""
    print("Running CX Pulse 2026 structure tests...\n")
    
    test_config_imports()
    test_utils_imports()
    test_modules_imports()
    test_orchestrator_imports()
    test_settings_values()
    test_helper_functions()
    
    print("\n═══════════════════════════════════")
    print("  ALL TESTS PASSED ✓")
    print("═══════════════════════════════════")


if __name__ == "__main__":
    run_all_tests()