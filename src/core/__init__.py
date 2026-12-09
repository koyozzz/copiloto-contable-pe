"""Núcleo de base de datos y generación de datos sintéticos para copiloto-contable-pe."""

from src.core.database import (
    DEFAULT_DB_PATH,
    connection_scope,
    ensure_pos_sales_table,
    ensure_sire_prediction_columns,
    fetch_company_purchase_counts,
    fetch_pcge_counts,
    get_connection,
    init_db,
    upsert_company,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "connection_scope",
    "ensure_pos_sales_table",
    "ensure_sire_prediction_columns",
    "fetch_company_purchase_counts",
    "fetch_pcge_counts",
    "get_connection",
    "init_db",
    "upsert_company",
]
