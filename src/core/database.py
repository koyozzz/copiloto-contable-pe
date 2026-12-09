"""Gestión de base de datos SQLite nativa para copiloto-contable-pe.

Separa toda la información multi-empresa mediante ``company_ruc`` y garantiza
unicidad de comprobantes en ``sire_purchases`` sobre
``(company_ruc, ruc_proveedor, tipo_cp, serie, numero)``.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "copiloto.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS companies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_ruc TEXT NOT NULL UNIQUE,
    razon_social TEXT NOT NULL,
    rubro TEXT NOT NULL,
    regimen_tributario TEXT NOT NULL DEFAULT 'REGIMEN_GENERAL',
    activo INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sire_purchases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_ruc TEXT NOT NULL,
    periodo TEXT NOT NULL,
    fecha_emision TEXT NOT NULL,
    fecha_vencimiento TEXT,
    tipo_cp TEXT NOT NULL,
    serie TEXT NOT NULL,
    numero TEXT NOT NULL,
    ruc_proveedor TEXT NOT NULL,
    razon_social_proveedor TEXT NOT NULL,
    moneda TEXT NOT NULL DEFAULT 'PEN',
    tipo_cambio REAL NOT NULL DEFAULT 1.0,
    base_imponible REAL NOT NULL,
    igv REAL NOT NULL DEFAULT 0.0,
    otros_tributos REAL NOT NULL DEFAULT 0.0,
    total_cp REAL NOT NULL,
    glosa_items TEXT NOT NULL,
    medio_pago TEXT,
    bancarizado INTEGER NOT NULL DEFAULT 1,
    cuenta_gasto_sugerida TEXT,
    cuenta_gasto_pred TEXT,
    cuenta_destino_pred TEXT,
    confianza_modelo REAL,
    confianza REAL,
    estado_revision TEXT,
    cuenta_gasto_final TEXT,
    estado_conciliacion TEXT NOT NULL DEFAULT 'PENDIENTE',
    is_anomaly INTEGER NOT NULL DEFAULT 0,
    anomaly_type TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (company_ruc) REFERENCES companies (company_ruc) ON DELETE CASCADE,
    UNIQUE (company_ruc, ruc_proveedor, tipo_cp, serie, numero)
);

CREATE TABLE IF NOT EXISTS bank_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_ruc TEXT NOT NULL,
    banco TEXT NOT NULL,
    numero_cuenta TEXT NOT NULL,
    fecha_operacion TEXT NOT NULL,
    numero_operacion TEXT NOT NULL,
    descripcion TEXT NOT NULL,
    ruc_contraparte TEXT,
    moneda TEXT NOT NULL DEFAULT 'PEN',
    tipo_movimiento TEXT NOT NULL,
    monto REAL NOT NULL,
    medio_pago TEXT,
    sire_purchase_id INTEGER,
    estado_conciliacion TEXT NOT NULL DEFAULT 'PENDIENTE',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (company_ruc) REFERENCES companies (company_ruc) ON DELETE CASCADE,
    FOREIGN KEY (sire_purchase_id) REFERENCES sire_purchases (id) ON DELETE SET NULL,
    UNIQUE (company_ruc, banco, numero_operacion, fecha_operacion, monto)
);

CREATE TABLE IF NOT EXISTS pos_sales (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_ruc TEXT NOT NULL,
    fecha_venta TEXT NOT NULL,
    canal TEXT NOT NULL CHECK (canal IN ('YAPE', 'PLIN', 'IZIPAY', 'NIUBIZ')),
    comprobante_ref TEXT NOT NULL,
    monto_bruto REAL NOT NULL,
    estado_conciliacion TEXT NOT NULL DEFAULT 'PENDIENTE',
    bank_transaction_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (company_ruc) REFERENCES companies (company_ruc) ON DELETE CASCADE,
    FOREIGN KEY (bank_transaction_id) REFERENCES bank_transactions (id) ON DELETE SET NULL,
    UNIQUE (company_ruc, comprobante_ref)
);

CREATE TABLE IF NOT EXISTS risk_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_ruc TEXT NOT NULL,
    sire_purchase_id INTEGER,
    bank_transaction_id INTEGER,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'MEDIUM',
    score REAL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    resolved_at TEXT,
    FOREIGN KEY (company_ruc) REFERENCES companies (company_ruc) ON DELETE CASCADE,
    FOREIGN KEY (sire_purchase_id) REFERENCES sire_purchases (id) ON DELETE CASCADE,
    FOREIGN KEY (bank_transaction_id) REFERENCES bank_transactions (id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_sire_company_periodo
    ON sire_purchases (company_ruc, periodo);

CREATE INDEX IF NOT EXISTS idx_sire_company_cuenta
    ON sire_purchases (company_ruc, cuenta_gasto_final);

CREATE INDEX IF NOT EXISTS idx_sire_company_proveedor
    ON sire_purchases (company_ruc, ruc_proveedor);

CREATE INDEX IF NOT EXISTS idx_sire_company_fecha
    ON sire_purchases (company_ruc, fecha_emision);

CREATE INDEX IF NOT EXISTS idx_bank_company_fecha
    ON bank_transactions (company_ruc, fecha_operacion);

CREATE INDEX IF NOT EXISTS idx_bank_company_purchase
    ON bank_transactions (company_ruc, sire_purchase_id);

CREATE INDEX IF NOT EXISTS idx_pos_company_fecha
    ON pos_sales (company_ruc, fecha_venta);

CREATE INDEX IF NOT EXISTS idx_pos_company_canal_estado
    ON pos_sales (company_ruc, canal, estado_conciliacion);

CREATE INDEX IF NOT EXISTS idx_alerts_company_status
    ON risk_alerts (company_ruc, status);
"""

DROP_TABLES_SQL = """
DROP TABLE IF EXISTS risk_alerts;
DROP TABLE IF EXISTS pos_sales;
DROP TABLE IF EXISTS bank_transactions;
DROP TABLE IF EXISTS sire_purchases;
DROP TABLE IF EXISTS companies;
"""


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resuelve la ruta del archivo SQLite y garantiza su directorio padre."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Abre una conexión sqlite3 con Row factory y llaves forenses activas."""
    resolved = resolve_db_path(db_path)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def connection_scope(
    db_path: Path | str | None = None,
) -> Iterator[sqlite3.Connection]:
    """Context manager transaccional que hace commit/rollback y cierra."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ensure_sire_prediction_columns(conn: sqlite3.Connection) -> None:
    """Agrega columnas de predicción en ``sire_purchases`` si faltan en una BD previa."""
    existing = {
        row["name"] for row in conn.execute("PRAGMA table_info(sire_purchases)")
    }
    migrations = (
        ("cuenta_gasto_sugerida", "TEXT"),
        ("cuenta_gasto_pred", "TEXT"),
        ("cuenta_destino_pred", "TEXT"),
        ("confianza_modelo", "REAL"),
        ("confianza", "REAL"),
        ("estado_revision", "TEXT"),
    )
    for col_name, col_type in migrations:
        if col_name not in existing:
            conn.execute(
                f"ALTER TABLE sire_purchases ADD COLUMN {col_name} {col_type}"
            )


def ensure_pos_sales_table(conn: sqlite3.Connection) -> None:
    """Crea la tabla ``pos_sales`` y sus índices si aún no existen en la BD."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS pos_sales (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_ruc TEXT NOT NULL,
            fecha_venta TEXT NOT NULL,
            canal TEXT NOT NULL CHECK (canal IN ('YAPE', 'PLIN', 'IZIPAY', 'NIUBIZ')),
            comprobante_ref TEXT NOT NULL,
            monto_bruto REAL NOT NULL,
            estado_conciliacion TEXT NOT NULL DEFAULT 'PENDIENTE',
            bank_transaction_id INTEGER,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (company_ruc) REFERENCES companies (company_ruc) ON DELETE CASCADE,
            FOREIGN KEY (bank_transaction_id) REFERENCES bank_transactions (id) ON DELETE SET NULL,
            UNIQUE (company_ruc, comprobante_ref)
        );

        CREATE INDEX IF NOT EXISTS idx_pos_company_fecha
            ON pos_sales (company_ruc, fecha_venta);

        CREATE INDEX IF NOT EXISTS idx_pos_company_canal_estado
            ON pos_sales (company_ruc, canal, estado_conciliacion);
        """
    )
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(pos_sales)")}
    if "bank_transaction_id" not in existing:
        conn.execute(
            "ALTER TABLE pos_sales ADD COLUMN bank_transaction_id INTEGER REFERENCES bank_transactions(id) ON DELETE SET NULL"
        )


def init_db(db_path: Path | str | None = None, *, reset: bool = False) -> Path:
    """Crea las tablas e índices del esquema en SQLite.

    Args:
        db_path: Ruta al archivo SQLite. Si es None, usa ``data/copiloto.db``.
        reset: Si es True, elimina las tablas existentes antes de crearlas.
    """
    resolved = resolve_db_path(db_path)
    with connection_scope(resolved) as conn:
        if reset:
            conn.executescript(DROP_TABLES_SQL)
        conn.executescript(SCHEMA_SQL)
        ensure_sire_prediction_columns(conn)
        ensure_pos_sales_table(conn)
    return resolved


def upsert_company(
    conn: sqlite3.Connection,
    *,
    company_ruc: str,
    razon_social: str,
    rubro: str,
    regimen_tributario: str = "REGIMEN_GENERAL",
    activo: int = 1,
) -> None:
    """Inserta o actualiza una empresa identificada por su RUC."""
    conn.execute(
        """
        INSERT INTO companies (company_ruc, razon_social, rubro, regimen_tributario, activo)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(company_ruc) DO UPDATE SET
            razon_social = excluded.razon_social,
            rubro = excluded.rubro,
            regimen_tributario = excluded.regimen_tributario,
            activo = excluded.activo
        """,
        (company_ruc, razon_social, rubro, regimen_tributario, activo),
    )


def fetch_company_purchase_counts(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Devuelve el conteo de compras y anomalías agrupado por empresa."""
    cursor = conn.execute(
        """
        SELECT
            c.company_ruc,
            c.razon_social,
            c.rubro,
            COUNT(sp.id) AS total_compras,
            COALESCE(SUM(sp.is_anomaly), 0) AS total_anomalias,
            COALESCE(ROUND(SUM(sp.total_cp), 2), 0.0) AS monto_total
        FROM companies c
        LEFT JOIN sire_purchases sp ON sp.company_ruc = c.company_ruc
        GROUP BY c.company_ruc, c.razon_social, c.rubro
        ORDER BY c.company_ruc
        """
    )
    return cursor.fetchall()


def fetch_pcge_counts(
    conn: sqlite3.Connection, company_ruc: str | None = None
) -> list[sqlite3.Row]:
    """Devuelve el conteo de compras por empresa y cuenta PCGE."""
    if company_ruc is not None:
        cursor = conn.execute(
            """
            SELECT
                sp.company_ruc,
                c.rubro,
                sp.cuenta_gasto_final,
                COUNT(*) AS cantidad,
                ROUND(SUM(sp.total_cp), 2) AS monto_total
            FROM sire_purchases sp
            JOIN companies c ON c.company_ruc = sp.company_ruc
            WHERE sp.company_ruc = ?
            GROUP BY sp.company_ruc, c.rubro, sp.cuenta_gasto_final
            ORDER BY sp.company_ruc, cantidad DESC, sp.cuenta_gasto_final
            """,
            (company_ruc,),
        )
    else:
        cursor = conn.execute(
            """
            SELECT
                sp.company_ruc,
                c.rubro,
                sp.cuenta_gasto_final,
                COUNT(*) AS cantidad,
                ROUND(SUM(sp.total_cp), 2) AS monto_total
            FROM sire_purchases sp
            JOIN companies c ON c.company_ruc = sp.company_ruc
            GROUP BY sp.company_ruc, c.rubro, sp.cuenta_gasto_final
            ORDER BY sp.company_ruc, cantidad DESC, sp.cuenta_gasto_final
            """
        )
    return cursor.fetchall()
