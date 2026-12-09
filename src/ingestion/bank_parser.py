"""Normalizador de extractos bancarios reales (BCP, BBVA, Interbank) en Excel/CSV.

Transforma archivos CSV o Excel (.xlsx) heterogéneos de bancos peruanos hacia
el esquema exacto de ``bank_transactions`` en ``src/core/database.py``.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
import io
from pathlib import Path
import re
import sqlite3
from typing import Any
import unicodedata

from openpyxl import load_workbook
import pandas as pd

from src.core.database import upsert_company

BANK_CANONICAL_COLUMNS: list[str] = [
    "company_ruc",
    "banco",
    "numero_cuenta",
    "fecha_operacion",
    "numero_operacion",
    "descripcion",
    "ruc_contraparte",
    "moneda",
    "tipo_movimiento",
    "monto",
    "medio_pago",
    "sire_purchase_id",
    "estado_conciliacion",
]

DEFAULT_BANK_ACCOUNTS: dict[str, str] = {
    "BCP": "191-0000000-0-00",
    "BBVA": "0011-0000-0100000000",
    "INTERBANK": "200-3000000000",
    "SCOTIABANK": "000-0000000",
}

SUMMARY_SKIP_KEYWORDS = (
    "SALDO ANTERIOR",
    "SALDO INICIAL",
    "SALDO FINAL",
    "SALDO CONTABLE",
    "TOTAL MOVIMIENTOS",
)

RUC_REGEX = re.compile(r"\b((?:10|15|17|20)\d{9})\b")
ACCOUNT_REGEX = re.compile(
    r"(?:cuenta(?:\s+(?:corriente|ahorros|de\s+ahorros|en\s+soles|en\s+dolares|en\s+dólares|soles|dolares|dólares))*|cta\.?(?:\s*cte\.?)?|nro\.?\s*cta\.?)\s*[:\-]?\s*([0-9][0-9\-]{6,24})",
    re.IGNORECASE,
)


def _normalize_header(text: str) -> str:
    clean = unicodedata.normalize("NFKD", str(text or ""))
    clean = "".join(ch for ch in clean if not unicodedata.combining(ch))
    clean = clean.lower().strip()
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    return clean


def _decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _detect_bank_from_text(text: str) -> str | None:
    up = str(text or "").upper()
    if "INTERBANK" in up or "IBK" in up:
        return "INTERBANK"
    if "BBVA" in up or "CONTINENTAL" in up:
        return "BBVA"
    if "BCP" in up or "CREDITO" in up or "CRÉDITO" in up:
        return "BCP"
    if "SCOTIABANK" in up:
        return "SCOTIABANK"
    return None


def _detect_currency_from_text(text: str) -> str | None:
    up = str(text or "").upper()
    if "USD" in up or "DOLAR" in up or "DÓLAR" in up:
        return "USD"
    if "PEN" in up or "SOLES" in up or "S/" in up:
        return "PEN"
    return None


def _parse_amount(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not pd.isna(value):
        return float(value)

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "-", "--"}:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    if text.endswith("-"):
        negative = True
        text = text[:-1].strip()

    text = (
        text.replace("S/", "")
        .replace("PEN", "")
        .replace("USD", "")
        .replace("$", "")
        .replace(" ", "")
    )
    # Soporta formatos "1,234.56" y "1.234,56"
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts[-1]) == 2:
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")

    try:
        val = float(text)
    except ValueError:
        return None
    return -abs(val) if negative else val


def _parse_date_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.isoformat()

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "-"}:
        return None

    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _infer_medio_pago(descripcion: str, canal_hint: str = "", explicit: str = "") -> str:
    if explicit.strip():
        return explicit.strip()
    combined = f"{descripcion} {canal_hint}".upper()
    if "CHEQUE" in combined or "CHQ" in combined:
        return "007"
    if "IZIPAY" in combined:
        return "005"
    if "NIUBIZ" in combined or "VISANET" in combined or "POS" in combined:
        return "006"
    if "DEPOSITO" in combined or "DEPÓSITO" in combined or "VENTANILLA" in combined:
        return "001"
    if (
        "TRANSF" in combined
        or "CCI" in combined
        or "YAPE" in combined
        or "PLIN" in combined
        or "BANCA" in combined
        or "DETRAC" in combined
    ):
        return "003"
    return "003"


def _read_raw_rows(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
) -> tuple[list[list[Any]], str]:
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No existe el extracto bancario: {path}")
        raw_bytes = path.read_bytes()
        eff_name = filename or path.name
    else:
        raw_bytes = bytes(source)
        eff_name = filename or "extracto.csv"

    is_excel = eff_name.lower().endswith((".xlsx", ".xlsm", ".xls")) or raw_bytes[:4] == b"PK\x03\x04"
    if is_excel:
        if eff_name.lower().endswith(".xls") and raw_bytes[:4] != b"PK\x03\x04":
            df_xls = pd.read_excel(io.BytesIO(raw_bytes), header=None)
            rows = df_xls.fillna("").values.tolist()
            return rows, eff_name
        wb = load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
        ws = wb.active
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
        return rows, eff_name

    text = _decode_bytes(raw_bytes)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], eff_name

    # Detecta delimitador en la línea más rica (encabezado de tabla)
    sample_block = "\n".join(lines[:20])
    if sample_block.count(";") >= sample_block.count(",") and sample_block.count(";") > 0:
        delim = ";"
    elif sample_block.count("|") > sample_block.count(","):
        delim = "|"
    else:
        delim = ","

    reader = csv.reader(lines, delimiter=delim)
    return [row for row in reader], eff_name


def _locate_table_header(rows: list[list[Any]]) -> tuple[int, dict[str, int]]:
    date_aliases = {
        "fecha_operacion",
        "fecha_de_operacion",
        "f_operacion",
        "fecha",
        "fec_operacion",
        "fecha_mov",
        "fecha_proceso",
    }
    desc_aliases = {
        "descripcion",
        "descripcion_operacion",
        "concepto",
        "movimiento",
        "detalle",
        "glosa",
        "descripcion_movimiento",
    }
    amount_aliases = {
        "monto",
        "importe",
        "cargo",
        "abono",
        "cargos",
        "abonos",
        "debe",
        "haber",
        "cargo_debe",
        "abono_haber",
        "retiro",
        "deposito",
    }

    best_idx = 0
    best_score = -1
    for idx, row in enumerate(rows[:25]):
        norm_cells = [_normalize_header(c) for c in row]
        has_date = any(c in date_aliases for c in norm_cells)
        has_desc = any(c in desc_aliases for c in norm_cells)
        has_amt = any(c in amount_aliases for c in norm_cells)
        score = int(has_date) + int(has_desc) + int(has_amt)
        if score > best_score:
            best_score = score
            best_idx = idx
        if score == 3:
            break

    header_row = rows[best_idx]
    col_map: dict[str, int] = {}
    alias_map: dict[str, tuple[str, ...]] = {
        "company_ruc": ("company_ruc", "ruc_empresa", "ruc_titular", "ruc"),
        "banco": ("banco", "entidad_bancaria"),
        "numero_cuenta": ("numero_cuenta", "nro_cuenta", "cuenta"),
        "fecha_operacion": tuple(date_aliases),
        "numero_operacion": (
            "numero_operacion",
            "nro_operacion",
            "nro_de_operacion",
            "n_operacion",
            "codigo_operacion",
            "operacion",
            "referencia",
            "nro_doc",
        ),
        "descripcion": tuple(desc_aliases),
        "ruc_contraparte": ("ruc_contraparte", "ruc_proveedor", "ruc_tercero"),
        "moneda": ("moneda", "divisa"),
        "tipo_movimiento": ("tipo_movimiento", "tipo_mov", "tipo", "naturaleza"),
        "monto": ("monto", "importe", "importe_movimiento", "valor"),
        "cargo": ("cargo", "cargos", "debe", "cargo_debe", "retiro", "debito"),
        "abono": ("abono", "abonos", "haber", "abono_haber", "deposito", "credito"),
        "medio_pago": ("medio_pago", "cod_medio_pago"),
        "canal": ("canal", "sucursal_agencia", "sucursal", "agencia"),
    }

    for col_idx, raw_col in enumerate(header_row):
        norm = _normalize_header(raw_col)
        if not norm:
            continue
        for canonical, aliases in alias_map.items():
            if norm in aliases and canonical not in col_map:
                col_map[canonical] = col_idx
                break

    return best_idx, col_map


def parse_bank_statement(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
    company_ruc: str | None = None,
    banco: str | None = None,
    numero_cuenta: str | None = None,
    moneda: str | None = None,
) -> pd.DataFrame:
    """Normaliza un extracto CSV o Excel (BCP, BBVA, Interbank) a ``bank_transactions``."""
    raw_rows, eff_name = _read_raw_rows(source, filename=filename)
    if not raw_rows:
        return pd.DataFrame(columns=BANK_CANONICAL_COLUMNS)

    header_idx, col_map = _locate_table_header(raw_rows)
    preamble_text = "\n".join(
        " ".join(str(cell) for cell in row if cell is not None)
        for row in raw_rows[: header_idx + 1]
    )

    # Metadatos por defecto desde preámbulo o nombre de archivo
    detected_bank = (
        banco
        or _detect_bank_from_text(preamble_text)
        or _detect_bank_from_text(eff_name)
        or "BCP"
    ).upper()
    detected_moneda = (
        moneda
        or _detect_currency_from_text(preamble_text)
        or "PEN"
    ).upper()

    detected_ruc = company_ruc
    if not detected_ruc:
        m_ruc = RUC_REGEX.search(preamble_text)
        if m_ruc:
            detected_ruc = m_ruc.group(1)

    detected_cuenta = numero_cuenta
    if not detected_cuenta:
        m_cta = ACCOUNT_REGEX.search(preamble_text)
        if m_cta:
            detected_cuenta = m_cta.group(1).strip()

    def cell(row: list[Any], key: str) -> Any:
        idx = col_map.get(key)
        if idx is None or idx >= len(row):
            return None
        return row[idx]

    records: list[dict[str, Any]] = []
    for row_num, row in enumerate(raw_rows[header_idx + 1 :], start=1):
        if not any(c is not None and str(c).strip() != "" for c in row):
            continue

        fecha_op = _parse_date_iso(cell(row, "fecha_operacion"))
        if fecha_op is None:
            continue

        desc_raw = str(cell(row, "descripcion") or "").strip()
        if not desc_raw:
            continue
        if any(kw in desc_raw.upper() for kw in SUMMARY_SKIP_KEYWORDS):
            continue

        row_tipo = str(cell(row, "tipo_movimiento") or "").strip().upper()
        cargo_val = _parse_amount(cell(row, "cargo"))
        abono_val = _parse_amount(cell(row, "abono"))
        monto_val = _parse_amount(cell(row, "monto"))

        tipo_movimiento: str
        monto_abs: float

        if cargo_val is not None and abs(cargo_val) > 0:
            tipo_movimiento = "CARGO"
            monto_abs = round(abs(cargo_val), 2)
        elif abono_val is not None and abs(abono_val) > 0:
            tipo_movimiento = "ABONO"
            monto_abs = round(abs(abono_val), 2)
        elif monto_val is not None and abs(monto_val) > 0:
            if row_tipo in {"CARGO", "DEBITO", "DÉBITO", "RETIRO", "SALIDA", "DR"}:
                tipo_movimiento = "CARGO"
            elif row_tipo in {"ABONO", "CREDITO", "CRÉDITO", "DEPOSITO", "DEPÓSITO", "INGRESO", "CR"}:
                tipo_movimiento = "ABONO"
            else:
                tipo_movimiento = "CARGO" if monto_val < 0 else "ABONO"
            monto_abs = round(abs(monto_val), 2)
        else:
            continue

        row_ruc = str(cell(row, "company_ruc") or detected_ruc or "").strip()
        if not row_ruc:
            raise ValueError(
                "No se pudo determinar company_ruc en el extracto bancario. "
                "Indica company_ruc en el archivo o parámetro."
            )

        row_banco = str(cell(row, "banco") or detected_bank).strip().upper()
        row_cuenta = str(
            cell(row, "numero_cuenta")
            or detected_cuenta
            or DEFAULT_BANK_ACCOUNTS.get(row_banco, "000-0000000")
        ).strip()
        row_moneda = str(cell(row, "moneda") or detected_moneda).strip().upper()
        if row_moneda in {"SOLES", "S/"}:
            row_moneda = "PEN"
        elif row_moneda in {"DOLARES", "DÓLARES", "US$"}:
            row_moneda = "USD"

        nro_op = str(cell(row, "numero_operacion") or "").strip()
        if not nro_op:
            nro_op = f"OP-{row_banco[:3]}-{fecha_op.replace('-', '')}-{row_num:04d}"

        ruc_cp_raw = str(cell(row, "ruc_contraparte") or "").strip()
        if not ruc_cp_raw:
            m_cp = RUC_REGEX.search(desc_raw)
            if m_cp and m_cp.group(1) != row_ruc:
                ruc_cp_raw = m_cp.group(1)
        ruc_contraparte = ruc_cp_raw or None

        canal_hint = str(cell(row, "canal") or "").strip()
        explicit_mp = str(cell(row, "medio_pago") or "").strip()
        medio_pago = _infer_medio_pago(desc_raw, canal_hint=canal_hint, explicit=explicit_mp)

        records.append(
            {
                "company_ruc": row_ruc,
                "banco": row_banco,
                "numero_cuenta": row_cuenta,
                "fecha_operacion": fecha_op,
                "numero_operacion": nro_op,
                "descripcion": desc_raw,
                "ruc_contraparte": ruc_contraparte,
                "moneda": row_moneda,
                "tipo_movimiento": tipo_movimiento,
                "monto": monto_abs,
                "medio_pago": medio_pago,
                "sire_purchase_id": None,
                "estado_conciliacion": "PENDIENTE",
            }
        )

    if not records:
        return pd.DataFrame(columns=BANK_CANONICAL_COLUMNS)
    return pd.DataFrame(records, columns=BANK_CANONICAL_COLUMNS)


def insert_bank_transactions(
    conn: sqlite3.Connection,
    bank_df: pd.DataFrame,
    *,
    default_rubro: str = "COMERCIO_GENERAL",
) -> tuple[pd.DataFrame, int]:
    """Inserta movimientos normalizados en ``bank_transactions`` sin duplicar."""
    if bank_df.empty:
        return bank_df.copy(), 0

    work = bank_df.copy()
    existing_companies = {
        row["company_ruc"]
        for row in conn.execute("SELECT company_ruc FROM companies").fetchall()
    }
    for ruc in sorted(set(work["company_ruc"].astype(str))):
        if ruc not in existing_companies:
            upsert_company(
                conn,
                company_ruc=ruc,
                razon_social=f"EMPRESA {ruc}",
                rubro=default_rubro,
            )

    before_cnt = conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]
    records = work[BANK_CANONICAL_COLUMNS].to_dict(orient="records")
    conn.executemany(
        """
        INSERT OR IGNORE INTO bank_transactions (
            company_ruc, banco, numero_cuenta, fecha_operacion,
            numero_operacion, descripcion, ruc_contraparte, moneda,
            tipo_movimiento, monto, medio_pago, sire_purchase_id,
            estado_conciliacion
        )
        VALUES (
            :company_ruc, :banco, :numero_cuenta, :fecha_operacion,
            :numero_operacion, :descripcion, :ruc_contraparte, :moneda,
            :tipo_movimiento, :monto, :medio_pago, :sire_purchase_id,
            :estado_conciliacion
        )
        """,
        records,
    )
    after_cnt = conn.execute("SELECT COUNT(*) FROM bank_transactions").fetchone()[0]

    fetched_rows: list[dict[str, Any]] = []
    for rec in records:
        row = conn.execute(
            """
            SELECT *
            FROM bank_transactions
            WHERE company_ruc = ?
              AND banco = ?
              AND numero_operacion = ?
              AND fecha_operacion = ?
              AND ABS(monto - ?) < 0.005
            """,
            (
                rec["company_ruc"],
                rec["banco"],
                rec["numero_operacion"],
                rec["fecha_operacion"],
                float(rec["monto"]),
            ),
        ).fetchone()
        if row is not None:
            fetched_rows.append(dict(row))

    return pd.DataFrame(fetched_rows), after_cnt - before_cnt
