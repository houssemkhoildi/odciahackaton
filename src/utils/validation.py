"""
CX Pulse 2026 - Data Validation & Quality Checking
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import json

from config.settings import NA_VALUE, CUSTOMER_ID_COL, SITE_ID_COL, DATE_COL, CELL_ID_COL, DELEGATION_COL, GOVERNORATE_COL, TECHNOLOGY_COL
from src.utils.logging import get_logger

logger = get_logger('validation')


class DataQualityChecker:
    """Comprehensive data quality analysis and reporting."""
    
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.metrics = {}
        self.issues = []
        self.warnings = []
    
    def check(self, df: pd.DataFrame, key_columns: Optional[List[str]] = None) -> Dict:
        """
        Run full data quality check on DataFrame.
        
        Args:
            df: DataFrame to check.
            key_columns: Columns that should be unique (for duplicate detection).
        
        Returns:
            Dictionary with quality metrics.
        """
        self.metrics = {
            'dataset': self.dataset_name,
            'timestamp': datetime.now().isoformat(),
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'memory_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'missing_rate_pct': 0.0,
            'duplicate_rows': 0,
            'column_stats': {},
            'date_range': None,
        }
        
        if len(df) == 0:
            self.warnings.append(f"Dataset '{self.dataset_name}' is empty")
            return self.metrics
        
        # Missing values
        total_cells = df.size
        missing_cells = df.isna().sum().sum()
        self.metrics['missing_rate_pct'] = (missing_cells / total_cells * 100) if total_cells > 0 else 0
        
        # Duplicates
        if key_columns:
            dup_mask = df.duplicated(subset=key_columns, keep=False)
            self.metrics['duplicate_rows'] = int(dup_mask.sum())
            if self.metrics['duplicate_rows'] > 0:
                self.issues.append(f"Found {self.metrics['duplicate_rows']} duplicate rows on keys {key_columns}")
        else:
            dup_mask = df.duplicated(keep=False)
            self.metrics['duplicate_rows'] = int(dup_mask.sum())
        
        # Column statistics
        for col in df.columns:
            col_stats = self._analyze_column(df[col])
            self.metrics['column_stats'][col] = col_stats
            
            # Flag high missing rate columns
            if col_stats['missing_pct'] > 50:
                self.warnings.append(f"Column '{col}' has {col_stats['missing_pct']:.1f}% missing values")
        
        # Date range detection
        date_cols = df.select_dtypes(include=['datetime64', 'datetime64[ns]', 'datetimetz']).columns
        if len(date_cols) > 0:
            for dcol in date_cols:
                if df[dcol].notna().any():
                    self.metrics['date_range'] = {
                        'column': dcol,
                        'min': df[dcol].min().isoformat() if pd.notna(df[dcol].min()) else None,
                        'max': df[dcol].max().isoformat() if pd.notna(df[dcol].max()) else None,
                    }
                    break
        
        logger.info(f"Data quality check for '{self.dataset_name}': "
                   f"{self.metrics['total_rows']} rows, "
                   f"{self.metrics['missing_rate_pct']:.2f}% missing, "
                   f"{self.metrics['duplicate_rows']} duplicates")
        
        return self.metrics
    
    def _analyze_column(self, series: pd.Series) -> Dict:
        """Analyze a single column."""
        stats = {
            'dtype': str(series.dtype),
            'missing_count': int(series.isna().sum()),
            'missing_pct': float(series.isna().mean() * 100),
            'unique_count': int(series.nunique()),
        }
        
        # Numeric stats
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                stats.update({
                    'min': float(non_null.min()),
                    'max': float(non_null.max()),
                    'mean': float(non_null.mean()),
                    'median': float(non_null.median()),
                    'std': float(non_null.std()),
                    'zeros_pct': float((non_null == 0).mean() * 100),
                })
        
        # String stats
        elif pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                stats.update({
                    'sample_values': non_null.unique()[:10].tolist(),
                    'avg_length': float(non_null.astype(str).str.len().mean()),
                })
        
        # Date stats
        elif pd.api.types.is_datetime64_any_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                stats.update({
                    'min': non_null.min().isoformat(),
                    'max': non_null.max().isoformat(),
                })
        
        return stats
    
    def check_join_rate(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        on: List[str],
        how: str = 'left',
    ) -> Tuple[pd.DataFrame, float]:
        """
        Check join rate between two DataFrames.
        
        Returns:
            Joined DataFrame and join rate percentage.
        """
        # Check if all join keys exist in both DataFrames
        missing_left = [col for col in on if col not in left.columns]
        missing_right = [col for col in on if col not in right.columns]
        
        if missing_left or missing_right:
            warning_msg = f"Missing join keys - left: {missing_left}, right: {missing_right}"
            self.warnings.append(warning_msg)
            logger.warning(f"Join rate check skipped for '{self.dataset_name}': {warning_msg}")
            return left, 0.0
        
        original_len = len(left)
        if original_len == 0:
            logger.info(f"Join rate for '{self.dataset_name}' on {on}: N/A (empty left DataFrame)")
            return left, 0.0
        
        joined = left.merge(right, on=on, how=how, indicator=True)
        matched = (joined['_merge'] == 'both').sum()
        join_rate = (matched / original_len * 100)
        
        self.metrics['join_rate_pct'] = join_rate
        
        if join_rate < 90:
            self.warnings.append(f"Low join rate ({join_rate:.1f}%) on keys {on}")
        
        logger.info(f"Join rate for '{self.dataset_name}' on {on}: {join_rate:.2f}%")
        
        return joined.drop(columns=['_merge']), join_rate
    
    def get_report(self) -> Dict:
        """Get complete quality report."""
        return {
            'metrics': self.metrics,
            'issues': self.issues,
            'warnings': self.warnings,
        }


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: List[str],
    dataset_name: str = "unknown",
    key_columns: Optional[List[str]] = None,
    date_column: Optional[str] = None,
    min_rows: int = 0,
) -> Dict:
    """
    Validate DataFrame structure and content.
    
    Args:
        df: DataFrame to validate.
        required_columns: Columns that must exist.
        dataset_name: Name for logging.
        key_columns: Columns that should uniquely identify rows.
        date_column: Column to check for date range.
        min_rows: Minimum expected rows.
    
    Returns:
        Validation report dictionary.
    """
    report = {
        'dataset': dataset_name,
        'valid': True,
        'errors': [],
        'warnings': [],
        'row_count': len(df),
        'column_count': len(df.columns),
    }
    
    # Check required columns
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        report['valid'] = False
        report['errors'].append(f"Missing required columns: {missing_cols}")
    
    # Check row count
    if len(df) < min_rows:
        report['valid'] = False
        report['errors'].append(f"Expected at least {min_rows} rows, got {len(df)}")
    
    # Check key columns uniqueness
    if key_columns and all(c in df.columns for c in key_columns):
        dup_count = df.duplicated(subset=key_columns).sum()
        if dup_count > 0:
            report['warnings'].append(f"Key columns {key_columns} have {dup_count} duplicate rows")
    
    # Check date column
    if date_column and date_column in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
            report['warnings'].append(f"Date column '{date_column}' is not datetime type")
        else:
            null_dates = df[date_column].isna().sum()
            if null_dates > 0:
                report['warnings'].append(f"Date column '{date_column}' has {null_dates} null values")
    
    # Check for all-NaN columns
    all_nan_cols = [c for c in df.columns if df[c].isna().all()]
    if all_nan_cols:
        report['warnings'].append(f"Columns with all NaN values: {all_nan_cols}")
    
    if report['errors']:
        logger.error(f"Validation failed for '{dataset_name}': {report['errors']}")
    elif report['warnings']:
        logger.warning(f"Validation warnings for '{dataset_name}': {report['warnings']}")
    else:
        logger.info(f"Validation passed for '{dataset_name}'")
    
    return report


def generate_quality_report(
    datasets: Dict[str, pd.DataFrame],
    join_checks: Optional[List[Dict]] = None,
) -> Dict:
    """
    Generate comprehensive data quality report for all datasets.
    
    Args:
        datasets: Dict of dataset_name -> DataFrame.
        join_checks: List of join check configs: {'left': 'df1', 'right': 'df2', 'on': ['col']}.
    
    Returns:
        Complete quality report dictionary.
    """
    report = {
        'timestamp': datetime.now().isoformat(),
        'datasets': {},
        'join_rates': {},
        'critical_issues': [],
        'warnings': [],
    }
    
    checkers = {}
    
    # Individual dataset checks
    for name, df in datasets.items():
        checker = DataQualityChecker(name)
        key_cols = _get_default_key_columns(name)
        checker.check(df, key_columns=key_cols)
        checkers[name] = checker
        report['datasets'][name] = checker.metrics
        report['critical_issues'].extend(checker.issues)
        report['warnings'].extend(checker.warnings)
    
    # Join checks
    if join_checks:
        for jc in join_checks:
            left_name = jc['left']
            right_name = jc['right']
            on = jc['on']
            
            if left_name in datasets and right_name in datasets:
                _, rate = checkers[left_name].check_join_rate(
                    datasets[left_name], datasets[right_name], on
                )
                report['join_rates'][f"{left_name} -> {right_name}"] = rate
    
    return report


def _get_default_key_columns(dataset_name: str) -> List[str]:
    """Get default key columns for each dataset."""
    key_map = {
        'kpi_reseau_daily': [SITE_ID_COL, CELL_ID_COL, DATE_COL, 'technology'],
        'kpi_reseau_hourly': [SITE_ID_COL, CELL_ID_COL, 'datetime', 'technology'],
        'client_bss_monthly': [CUSTOMER_ID_COL, DATE_COL],
        'smartcare_daily': [CUSTOMER_ID_COL, DATE_COL, 'service'],
        'reclamations_monthly': [CUSTOMER_ID_COL, DATE_COL, 'complaint_date', 'typology'],
        'incidents': [CUSTOMER_ID_COL, DATE_COL, 'service'],
        'site_reference': [SITE_ID_COL, CELL_ID_COL, 'technology'],
    }
    return key_map.get(dataset_name, [])


def save_quality_report(report: Dict, output_path: Optional[str] = None) -> str:
    """Save quality report as JSON."""
    if output_path is None:
        from config.settings import DATA_OUTPUT
        output_path = DATA_OUTPUT / "data_quality_report.json"
    
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    logger.info(f"Data quality report saved to {output_path}")
    return str(output_path)