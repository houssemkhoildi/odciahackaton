"""
CX Pulse 2026 - Pipeline Orchestrator
Runs the complete M1-M10 pipeline with state management and error handling.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime
import json
import logging
import traceback
import sys

from config.settings import (
    PROJECT_ROOT, DATA_RAW, DATA_PROCESSED, DATA_OUTPUT, LOGS_DIR,
    DB_CONFIG, EXPORT_FORMATS
)
from src.utils.io import (
    load_dataset, save_output, save_to_database, save_multiple_to_database,
    save_pipeline_state, load_pipeline_state, get_duckdb_connection
)
from src.utils.logging import setup_logging, get_logger, PipelineLogger
from src.utils.validation import save_quality_report

# Import all modules
from src.modules.m1_data_prep import run_m1_data_preparation
from src.modules.m2_network_score import run_m2_network_score
from src.modules.m3_qoe_score import run_m3_qoe_score
from src.modules.m4_behavior_value import run_m4_behavior_value
from src.modules.m5_complaints import run_m5_complaints_analysis
from src.modules.m6_churn_prediction import run_m6_churn_prediction
from src.modules.m7_degradation_prediction import run_m7_degradation_prediction
from src.modules.m8_predictive_kpis import run_m8_predictive_kpis
from src.modules.m9_curative_actions import run_m9_curative_actions
from src.modules.m10_prioritization import run_m10_prioritization


logger = get_logger('orchestrator')


# =============================================================================
# PIPELINE STATE
# =============================================================================

@dataclass
class ModuleResult:
    """Result of a single module execution."""
    module: str
    status: str  # 'success', 'failed', 'skipped'
    start_time: str
    end_time: Optional[str] = None
    duration_seconds: Optional[float] = None
    outputs: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineState:
    """Complete pipeline execution state."""
    pipeline_version: str = "1.0.0"
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    total_duration_seconds: Optional[float] = None
    status: str = "pending"  # pending, running, completed, failed
    modules: List[ModuleResult] = field(default_factory=list)
    config: Dict = field(default_factory=dict)
    summary: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'PipelineState':
        modules = [ModuleResult(**m) for m in data.get('modules', [])]
        return cls(
            pipeline_version=data.get('pipeline_version', '1.0.0'),
            start_time=data.get('start_time'),
            end_time=data.get('end_time'),
            total_duration_seconds=data.get('total_duration_seconds'),
            status=data.get('status', 'pending'),
            modules=modules,
            config=data.get('config', {}),
            summary=data.get('summary', {}),
        )


# =============================================================================
# MODULE REGISTRY
# =============================================================================

MODULE_REGISTRY: Dict[str, Callable] = {
    'm1': run_m1_data_preparation,
    'm2': run_m2_network_score,
    'm3': run_m3_qoe_score,
    'm4': run_m4_behavior_value,
    'm5': run_m5_complaints_analysis,
    'm6': run_m6_churn_prediction,
    'm7': run_m7_degradation_prediction,
    'm8': run_m8_predictive_kpis,
    'm9': run_m9_curative_actions,
    'm10': run_m10_prioritization,
}

MODULE_NAMES = {
    'm1': 'M1: Data Preparation & Quality',
    'm2': 'M2: Network Score (QoS)',
    'm3': 'M3: QoE Score',
    'm4': 'M4: Behavior & Value + Global Score',
    'm5': 'M5: Complaints Analysis',
    'm6': 'M6: Churn Prediction',
    'm7': 'M7: Service Degradation Prediction',
    'm8': 'M8: Predictive CX KPIs',
    'm9': 'M9: Curative Actions',
    'm10': 'M10: Prioritization',
}

MODULE_DEPENDENCIES = {
    'm1': [],
    'm2': ['m1'],
    'm3': ['m1'],
    'm4': ['m1', 'm2', 'm3'],
    'm5': ['m1'],
    'm6': ['m1', 'm3', 'm4', 'm5'],
    'm7': ['m1', 'm2'],
    'm8': ['m1', 'm5', 'm6'],
    'm9': ['m1', 'm2', 'm4'],
    'm10': ['m1', 'm4', 'm6', 'm9'],
}


# =============================================================================
# PIPELINE EXECUTION
# =============================================================================

def run_pipeline_step(
    module_key: str,
    state: PipelineState,
    input_dir: Path,
    output_dir: Path,
    **kwargs,
) -> ModuleResult:
    """
    Run a single pipeline module.
    
    Args:
        module_key: Module key (m1-m10).
        state: Current pipeline state.
        input_dir: Input data directory.
        output_dir: Output directory.
        **kwargs: Additional arguments passed to module function.
    
    Returns:
        ModuleResult with execution details.
    """
    module_func = MODULE_REGISTRY[module_key]
    module_name = MODULE_NAMES[module_key]
    
    result = ModuleResult(
        module=module_key,
        status='running',
        start_time=datetime.now().isoformat(),
    )
    
    logger.info(f"═══ Starting {module_name} ═══")
    
    # Filter kwargs based on module
    module_kwargs = {}
    if module_key in ['m6', 'm7'] and 'model_type' in kwargs:
        module_kwargs['model_type'] = kwargs['model_type']
    
    try:
        with PipelineLogger(module_name) as pl:
            # Execute module
            outputs = module_func(
                input_dir=input_dir,
                output_dir=output_dir,
                save_outputs=True,
                **module_kwargs
            )
            
            result.status = 'success'
            result.outputs = {k: v.shape if hasattr(v, 'shape') else str(type(v)) for k, v in outputs.items()}
            result.metrics = {'output_tables': len(outputs)}
            
            pl.log_metric("Output tables", len(outputs))
            for name, df in outputs.items():
                if hasattr(df, 'shape'):
                    pl.log_metric(f"  {name}", f"{df.shape[0]} rows × {df.shape[1]} cols")
        
    except Exception as e:
        result.status = 'failed'
        result.error = str(e)
        logger.error(f"{module_name} FAILED: {e}")
        logger.error(traceback.format_exc())
    
    result.end_time = datetime.now().isoformat()
    start_dt = datetime.fromisoformat(result.start_time)
    end_dt = datetime.fromisoformat(result.end_time)
    result.duration_seconds = (end_dt - start_dt).total_seconds()
    
    logger.info(f"═══ {module_name} {result.status.upper()} ({result.duration_seconds:.1f}s) ═══")
    
    return result


def check_dependencies(state: PipelineState, module_key: str) -> bool:
    """Check if all dependencies for a module are satisfied."""
    deps = MODULE_DEPENDENCIES.get(module_key, [])
    for dep in deps:
        dep_result = next((m for m in state.modules if m.module == dep), None)
        if not dep_result or dep_result.status != 'success':
            logger.warning(f"Dependency {dep} not satisfied for {module_key}")
            return False
    return True


def run_full_pipeline(
    modules: Optional[List[str]] = None,
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    resume: bool = False,
    skip_failed: bool = False,
    **kwargs,
) -> PipelineState:
    """
    Run the complete CX Pulse pipeline.
    
    Args:
        modules: List of module keys to run (default: all m1-m10).
        input_dir: Raw data input directory.
        output_dir: Output directory for results.
        resume: Resume from previous state if exists.
        skip_failed: Continue pipeline even if a module fails.
        **kwargs: Additional arguments passed to modules.
    
    Returns:
        PipelineState with execution results.
    """
    # Setup
    input_dir = input_dir or DATA_RAW
    output_dir = output_dir or DATA_OUTPUT
    
    # Ensure directories
    for d in [input_dir, output_dir, DATA_PROCESSED, LOGS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    setup_logging(log_file=f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logger.info("═══════════════════════════════════════")
    logger.info("  CX PULSE 2026 - CALCULATION ENGINE")
    logger.info("═══════════════════════════════════════")
    
    # Initialize or resume state
    if resume:
        state = load_pipeline_state()
        if state:
            state = PipelineState.from_dict(state)
            logger.info(f"Resuming from previous state: {state.status}")
        else:
            state = PipelineState()
    else:
        state = PipelineState()
    
    state.start_time = datetime.now().isoformat()
    state.status = 'running'
    state.config = {
        'modules': modules or list(MODULE_REGISTRY.keys()),
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        **kwargs,
    }
    
    # Determine modules to run
    if modules is None:
        modules = list(MODULE_REGISTRY.keys())
    
    # Save initial state
    save_pipeline_state(state.to_dict())
    
    # Run modules
    for module_key in modules:
        # Check dependencies
        if not check_dependencies(state, module_key):
            if skip_failed:
                logger.warning(f"Skipping {module_key} due to unsatisfied dependencies")
                result = ModuleResult(
                    module=module_key,
                    status='skipped',
                    start_time=datetime.now().isoformat(),
                    end_time=datetime.now().isoformat(),
                    error='Unsatisfied dependencies',
                )
                state.modules.append(result)
                continue
            else:
                state.status = 'failed'
                logger.error(f"Dependency check failed for {module_key}, stopping pipeline")
                break
        
        # Run module
        result = run_pipeline_step(module_key, state, input_dir, output_dir, **kwargs)
        state.modules.append(result)
        
        # Save state after each module
        save_pipeline_state(state.to_dict())
        
        # Stop on failure if not skip_failed
        if result.status == 'failed' and not skip_failed:
            state.status = 'failed'
            break
    
    # Finalize
    state.end_time = datetime.now().isoformat()
    start_dt = datetime.fromisoformat(state.start_time)
    end_dt = datetime.fromisoformat(state.end_time)
    state.total_duration_seconds = (end_dt - start_dt).total_seconds()
    
    if state.status == 'running':
        state.status = 'completed'
    
    # Generate summary
    state.summary = generate_pipeline_summary(state)
    
    # Save final state
    save_pipeline_state(state.to_dict())
    
    # Print summary
    print_pipeline_summary(state)
    
    logger.info(f"Pipeline {state.status.upper()} in {state.total_duration_seconds:.1f}s")
    
    return state


def generate_pipeline_summary(state: PipelineState) -> Dict:
    """Generate pipeline execution summary."""
    successful = [m for m in state.modules if m.status == 'success']
    failed = [m for m in state.modules if m.status == 'failed']
    skipped = [m for m in state.modules if m.status == 'skipped']
    
    total_outputs = sum(m.metrics.get('output_tables', 0) for m in successful)
    
    return {
        'total_modules': len(state.modules),
        'successful': len(successful),
        'failed': len(failed),
        'skipped': len(skipped),
        'total_output_tables': total_outputs,
        'total_duration_seconds': state.total_duration_seconds,
        'modules_detail': [
            {
                'module': m.module,
                'name': MODULE_NAMES.get(m.module, m.module),
                'status': m.status,
                'duration_seconds': m.duration_seconds,
                'output_tables': m.metrics.get('output_tables', 0),
                'error': m.error,
            }
            for m in state.modules
        ],
    }


def print_pipeline_summary(state: PipelineState):
    """Print pipeline summary to console."""
    print("\n" + "═" * 60)
    print("  CX PULSE 2026 - PIPELINE EXECUTION SUMMARY")
    print("═" * 60)
    print(f"Status: {state.status.upper()}")
    print(f"Duration: {state.total_duration_seconds:.1f}s")
    print(f"Modules: {state.summary['successful']} succeeded, {state.summary['failed']} failed, {state.summary['skipped']} skipped")
    print(f"Output tables generated: {state.summary['total_output_tables']}")
    print("-" * 60)
    
    for mod in state.summary['modules_detail']:
        status_icon = "✓" if mod['status'] == 'success' else "✗" if mod['status'] == 'failed' else "⊘"
        print(f"  {status_icon} {mod['name']}: {mod['status']} ({mod['duration_seconds']:.1f}s, {mod['output_tables']} tables)")
        if mod['error']:
            print(f"      Error: {mod['error']}")
    
    print("═" * 60)
    print(f"Results saved to: {DATA_OUTPUT}")
    print(f"Database: {DB_CONFIG['duckdb_path']}")
    print("═" * 60 + "\n")


# =============================================================================
# AGGREGATED OUTPUT GENERATION
# =============================================================================

def generate_final_aggregated_outputs(state: PipelineState, output_dir: Path) -> Dict[str, pd.DataFrame]:
    """
    Generate final aggregated tables for Frontend/API:
    National, Governorate, Delegation, Site, Customer levels.
    """
    logger.info("Generating final aggregated outputs...")
    
    outputs = {}
    
    # Load all module outputs
    all_data = {}
    for module_result in state.modules:
        if module_result.status == 'success':
            for name, shape_info in module_result.outputs.items():
                if isinstance(shape_info, tuple) and len(shape_info) == 2:
                    try:
                        df = load_dataset(name.replace('m', 'm'), path=output_dir)
                        all_data[name] = df
                    except:
                        pass
    
    # This would be expanded based on actual needs
    # For now, return empty dict
    return outputs


def create_final_database(state: PipelineState, output_dir: Path) -> Path:
    """
    Create final SQLite/DuckDB database with all tables ready for Frontend/API.
    """
    db_path = output_dir / "cx_pulse_final.duckdb"
    
    conn = get_duckdb_connection()
    
    try:
        # Create views for each aggregation level
        conn.execute("""
            CREATE OR REPLACE VIEW national_kpis AS
            SELECT * FROM m2_national_monthly_scores
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW governorate_kpis AS
            SELECT * FROM m2_governorate_monthly_scores
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW delegation_kpis AS
            SELECT * FROM m2_delegation_monthly_scores
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW site_kpis AS
            SELECT * FROM m2_site_monthly_scores
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW customer_scores AS
            SELECT * FROM m4_global_customer_scores
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW site_priority AS
            SELECT * FROM m10_site_priority
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW customer_priority AS
            SELECT * FROM m10_customer_priority
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW churn_predictions AS
            SELECT * FROM m6_churn_predictions
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW degradation_predictions AS
            SELECT * FROM m7_degradation_predictions
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW predictive_kpis AS
            SELECT * FROM m8_predictive_kpis
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW curative_actions AS
            SELECT * FROM m9_curative_actions
        """)
        
        conn.execute("""
            CREATE OR REPLACE VIEW data_quality_report AS
            SELECT * FROM data_quality_report
        """)
        
        logger.info(f"Final database created: {db_path}")
        
    finally:
        conn.close()
    
    return db_path


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def main():
    """Command line entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='CX Pulse 2026 Calculation Engine')
    parser.add_argument('--modules', nargs='+', choices=list(MODULE_REGISTRY.keys()),
                        help='Modules to run (default: all)')
    parser.add_argument('--input', type=Path, default=DATA_RAW, help='Input data directory')
    parser.add_argument('--output', type=Path, default=DATA_OUTPUT, help='Output directory')
    parser.add_argument('--resume', action='store_true', help='Resume from previous state')
    parser.add_argument('--skip-failed', action='store_true', help='Continue on module failure')
    parser.add_argument('--model-type', default='xgboost', choices=['xgboost', 'lightgbm', 'sklearn'],
                        help='ML model type for churn/degradation')
    parser.add_argument('--list-modules', action='store_true', help='List available modules')
    
    args = parser.parse_args()
    
    if args.list_modules:
        print("Available modules:")
        for key, name in MODULE_NAMES.items():
            deps = MODULE_DEPENDENCIES.get(key, [])
            print(f"  {key}: {name} (depends on: {', '.join(deps) if deps else 'none'})")
        return
    
    # Run pipeline
    state = run_full_pipeline(
        modules=args.modules,
        input_dir=args.input,
        output_dir=args.output,
        resume=args.resume,
        skip_failed=args.skip_failed,
        model_type=args.model_type,
    )
    
    # Generate final database
    if state.status == 'completed':
        create_final_database(state, args.output)
    
    # Exit code
    sys.exit(0 if state.status == 'completed' else 1)


if __name__ == "__main__":
    main()