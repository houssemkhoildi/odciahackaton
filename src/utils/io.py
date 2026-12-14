"""
CX Pulse 2026 - I/O Utilities
Data loading, saving, and database operations.
"""

import pandas as pd
import duckdb
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import json
from datetime import datetime
import logging

from config.settings import (
    DATA_RAW, DATA_PROCESSED, DATA_OUTPUT, DB_CONFIG,
    EXPORT_FORMATS, COMPRESSION, CUSTOMER_ID_COL, SITE_ID_COL, DATE_COL
)

logger = logging.getLogger(__name__)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_dataset(
    name: str,
    path: Optional[Union[str, Path]] = None,
    parse_dates: Optional[List[str]] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Load a dataset from raw or processed directory.
    
    Args:
        name: Dataset name (e.g., 'kpi_reseau_daily', 'client_bss_monthly')
        path: Optional explicit path. If None, searches in DATA_RAW then DATA_PROCESSED.
              If a directory is provided, searches for the file within that directory.
        parse_dates: Columns to parse as dates.
        **kwargs: Additional arguments passed to pd.read_parquet/csv.
    
    Returns:
        Loaded DataFrame.
    """
    path = Path(path) if path else None
    
    if path is None:
        # Try processed first (for intermediate outputs), then raw
        for base in [DATA_PROCESSED, DATA_RAW]:
            for ext in ['.parquet', '.csv', '.csv.gz']:
                candidate = base / f"{name}{ext}"
                if candidate.exists():
                    path = candidate
                    break
            if path:
                break
    elif path.is_dir():
        # Search for file within the directory
        for ext in ['.parquet', '.csv', '.csv.gz']:
            candidate = path / f"{name}{ext}"
            if candidate.exists():
                path = candidate
                break
    
    if path is None:
        raise FileNotFoundError(f"Dataset '{name}' not found in {DATA_RAW} or {DATA_PROCESSED}")
    
    path = Path(path)
    logger.info(f"Loading dataset: {path}")
    
    if path.suffix == '.parquet':
        df = pd.read_parquet(path, **kwargs)
    elif path.suffix in ['.csv', '.gz']:
        df = pd.read_csv(path, parse_dates=parse_dates, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")
    
    logger.info(f"Loaded {name}: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_all_raw_datasets(parse_dates_map: Optional[Dict[str, List[str]]] = None) -> Dict[str, pd.DataFrame]:
    """
    Load all 6 raw datasets + reference table.
    
    Args:
        parse_dates_map: Dict mapping dataset name to list of date columns.
    
    Returns:
        Dictionary of DataFrames.
    """
    default_parse_dates = {
        'kpi_reseau_daily': [DATE_COL],
        'kpi_reseau_hourly': ['datetime'],
        'client_bss_monthly': [DATE_COL, 'activation_date'],
        'smartcare_daily': [DATE_COL],
        'reclamations_monthly': [DATE_COL, 'complaint_date'],
        'incidents': [DATE_COL],
    }
    
    if parse_dates_map:
        default_parse_dates.update(parse_dates_map)
    
    datasets = {}
    dataset_names = [
        'kpi_reseau_daily',
        'kpi_reseau_hourly',
        'client_bss_monthly',
        'smartcare_daily',
        'reclamations_monthly',
        'incidents',
        'site_reference',
    ]
    
    for name in dataset_names:
        try:
            parse_dates = default_parse_dates.get(name, None)
            datasets[name] = load_dataset(name, parse_dates=parse_dates)
        except FileNotFoundError:
            logger.warning(f"Dataset '{name}' not found, skipping")
            datasets[name] = pd.DataFrame()
    
    return datasets


# =============================================================================
# DATA SAVING
# =============================================================================

def save_output(
    df: pd.DataFrame,
    name: str,
    output_dir: Optional[Union[str, Path]] = None,
    formats: Optional[List[str]] = None,
    compression: str = COMPRESSION,
    partition_cols: Optional[List[str]] = None,
) -> Dict[str, Path]:
    """
    Save DataFrame in multiple formats.
    
    Args:
        df: DataFrame to save.
        name: Base filename (without extension).
        output_dir: Output directory (defaults to DATA_OUTPUT).
        formats: List of formats ('parquet', 'csv').
        compression: Compression for parquet.
        partition_cols: Columns to partition by (parquet only).
    
    Returns:
        Dict mapping format to saved file path.
    """
    if output_dir is None:
        output_dir = DATA_OUTPUT
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if formats is None:
        formats = EXPORT_FORMATS
    
    saved = {}
    
    for fmt in formats:
        if fmt == 'parquet':
            path = output_dir / f"{name}.parquet"
            if partition_cols:
                df.to_parquet(path, compression=compression, partition_cols=partition_cols, index=False)
            else:
                df.to_parquet(path, compression=compression, index=False)
            saved['parquet'] = path
        
        elif fmt == 'csv':
            path = output_dir / f"{name}.csv"
            df.to_csv(path, index=False)
            saved['csv'] = path
        
        logger.info(f"Saved {name} as {fmt}: {path}")
    
    return saved


def save_json(data: dict, name: str, output_dir: Optional[Union[str, Path]] = None) -> Path:
    """Save dictionary as JSON."""
    if output_dir is None:
        output_dir = DATA_OUTPUT
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    path = output_dir / f"{name}.json"
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Saved JSON: {path}")
    return path


# =============================================================================
# DATABASE OPERATIONS
# =============================================================================

def get_duckdb_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Get DuckDB connection."""
    conn = duckdb.connect(DB_CONFIG['duckdb_path'], read_only=read_only)
    return conn


def get_sqlite_connection() -> sqlite3.Connection:
    """Get SQLite connection."""
    conn = sqlite3.connect(DB_CONFIG['sqlite_path'])
    conn.row_factory = sqlite3.Row
    return conn


def save_to_database(
    df: pd.DataFrame,
    table_name: str,
    if_exists: str = 'replace',
    db_type: str = 'duckdb',
    conn: Optional[Any] = None,
) -> None:
    """
    Save DataFrame to DuckDB or SQLite.
    
    Args:
        df: DataFrame to save.
        table_name: Target table name.
        if_exists: 'fail', 'replace', 'append'.
        db_type: 'duckdb' or 'sqlite'.
        conn: Optional existing connection.
    """
    close_conn = False
    
    if db_type == 'duckdb':
        if conn is None:
            conn = get_duckdb_connection()
            close_conn = True
        conn.execute(f"DROP TABLE IF EXISTS {table_name}") if if_exists == 'replace' else None
        conn.register('temp_df', df)
        conn.execute(f"CREATE TABLE {table_name} AS SELECT * FROM temp_df")
        conn.unregister('temp_df')
    
    elif db_type == 'sqlite':
        if conn is None:
            conn = get_sqlite_connection()
            close_conn = True
        df.to_sql(table_name, conn, if_exists=if_exists, index=False)
    
    else:
        raise ValueError(f"Unknown db_type: {db_type}")
    
    if close_conn:
        conn.close()
    
    logger.info(f"Saved {len(df)} rows to {db_type}.{table_name}")


def save_multiple_to_database(
    tables: Dict[str, pd.DataFrame],
    db_type: str = 'duckdb',
    if_exists: str = 'replace',
) -> None:
    """Save multiple DataFrames to database in one connection."""
    if db_type == 'duckdb':
        conn = get_duckdb_connection()
        try:
            for name, df in tables.items():
                if if_exists == 'replace':
                    conn.execute(f"DROP TABLE IF EXISTS {name}")
                conn.register('temp_df', df)
                conn.execute(f"CREATE TABLE {name} AS SELECT * FROM temp_df")
                conn.unregister('temp_df')
                logger.info(f"Saved {len(df)} rows to {db_type}.{name}")
        finally:
            conn.close()
    elif db_type == 'sqlite':
        conn = get_sqlite_connection()
        try:
            for name, df in tables.items():
                df.to_sql(name, conn, if_exists=if_exists, index=False)
                logger.info(f"Saved {len(df)} rows to {db_type}.{name}")
        finally:
            conn.close()
    else:
        raise ValueError(f"Unknown db_type: {db_type}")


def read_from_database(
    query: str,
    db_type: str = 'duckdb',
    params: Optional[List] = None,
) -> pd.DataFrame:
    """Execute query and return DataFrame."""
    if db_type == 'duckdb':
        conn = get_duckdb_connection(read_only=True)
        try:
            return conn.execute(query, params or []).df()
        finally:
            conn.close()
    elif db_type == 'sqlite':
        conn = get_sqlite_connection()
        try:
            return pd.read_sql_query(query, conn, params=params or [])
        finally:
            conn.close()
    else:
        raise ValueError(f"Unknown db_type: {db_type}")


# =============================================================================
# PIPELINE STATE MANAGEMENT
# =============================================================================

def save_pipeline_state(state: dict, name: str = "pipeline_state") -> Path:
    """Save pipeline execution state."""
    state['timestamp'] = datetime.now().isoformat()
    return save_json(state, name)


def load_pipeline_state(name: str = "pipeline_state") -> Optional[dict]:
    """Load pipeline execution state."""
    path = DATA_OUTPUT / f"{name}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None