"""Normalizador endurecido de extractos bancarios reales (BCP, BBVA, Interbank) en Excel/CSV.

Transforma archivos CSV o Excel (.xlsx/.xls) reales de bancos peruanos hacia el
esquema exacto de ``bank_transactions`` en ``src/core/database.py``:
- Auto-detección de codificación (``utf-8-sig``, ``utf-16``, ``utf-8``, ``cp1252``, ``latin-1``)
  y limpieza profunda de caracteres extraños, mojibake y fórmulas Excel (``="00123"``).
- Detección automática de la fila real de encabezados tras 4 a 8+ filas de metadata
  de cuenta en extractos de BCP (Telecrédito / Banca por Internet), BBVA (Net Cash)
  e Interbank (Banca Empresas).
- Normalización de fechas (``DD/MM/YYYY``, ``YYYY-MM-DD``, meses en español ``07-Dic-2026``
  y seriales numéricos de Excel) y signos ``Cargo`` / ``Abono`` (columnas separadas,
  importe con signo, paréntesis contables, sufijos ``-`` / ``D`` / ``C``).
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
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
    "SALDO DISPONIBLE",
    "TOTAL MOVIMIENTOS",
    "TOTAL CARGOS",
    "TOTAL ABONOS",
    "FIN DE ESTADO",
)

RUC_REGEX = re.compile(r"\b((?:10|15|16|17|20)\d{9})\b")
ACCOUNT_LABEL_REGEX = re.compile(
    r"(?:n(?:ro|um|úm|°|º)?\.?\s*(?:de\s*)?cuenta|cuenta(?:\s+(?:corriente|ahorros|de\s+ahorros|maestra|empresa|en\s+soles|en\s+dolares|en\s+dólares|soles|dolares|dólares))*|cta\.?(?:\s*cte\.?|\s*ahorros)?|c[oó]digo\s+de\s+cuenta)"
    r"[\s:\-]*([0-9][0-9\-\s]{6,26}[0-9])",
    re.IGNORECASE,
)
BANK_ACCOUNT_PATTERN_FALLBACK = re.compile(
    r"\b(?:19[1-4]-\d{7,8}-\d-\d{2}|0011-\d{4}-\d{10}|[12]00-\d{9,10})\b"
)

EXCEL_WRAP_PATTERN = re.compile(r'^="(.*)"$')
CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
ZERO_WIDTH_PATTERN = re.compile(r"[\ufeff\u200b-\u200f\u2060\xad\ufffd]")

MOJIBAKE_MAP: tuple[tuple[str, str], ...] = (
    ("Ã±", "ñ"),
    ("Ã‘", "Ñ"),
    ("Ã¡", "á"),
    ("Ã©", "é"),
    ("Ã­", "í"),
    ("Ã³", "ó"),
    ("Ãº", "ú"),
    ("Ã ", "Á"),
    ("Ã‰", "É"),
    ("Ã“", "Ó"),
    ("Ãš", "Ú"),
    ("Â°", "°"),
    ("Âº", "º"),
)

SPANISH_MONTHS: dict[str, str] = {
    "ene": "01",
    "enero": "01",
    "feb": "02",
    "febrero": "02",
    "mar": "03",
    "marzo": "03",
    "abr": "04",
    "abril": "04",
    "may": "05",
    "mayo": "05",
    "jun": "06",
    "junio": "06",
    "jul": "07",
    "julio": "07",
    "ago": "08",
    "agosto": "08",
    "sep": "09",
    "set": "09",
    "sept": "09",
    "septiembre": "09",
    "setiembre": "09",
    "oct": "10",
    "octubre": "10",
    "nov": "11",
    "noviembre": "11",
    "dic": "12",
    "diciembre": "12",
}

SPANISH_DATE_REGEX = re.compile(
    r"^(\d{1,2})[\-/.\s]+([a-zA-ZáéíóúÁÉÍÓÚ]{3,10})[\-/.\s]+(\d{2,4})"
)

DATE_HEADER_ALIASES = {
    "fecha_operacion",
    "fecha_de_operacion",
    "f_operacion",
    "f_de_operacion",
    "fecha",
    "fec_operacion",
    "fecha_mov",
    "fecha_movimiento",
    "fecha_de_movimiento",
    "fecha_proceso",
    "fecha_contable",
    "f_contable",
}

DESC_HEADER_ALIASES = {
    "descripcion",
    "descripcion_operacion",
    "descripcion_de_operacion",
    "descripcion_del_movimiento",
    "descripcion_movimiento",
    "concepto",
    "movimiento",
    "movimientos",
    "detalle",
    "glosa",
    "transaccion",
    "observaciones",
}

AMOUNT_SINGLE_ALIASES = {
    "monto",
    "importe",
    "importe_movimiento",
    "monto_operacion",
    "monto_movimiento",
    "cargo_abono",
    "valor",
}

CARGO_HEADER_ALIASES = {
    "cargo",
    "cargos",
    "debe",
    "cargo_debe",
    "retiro",
    "retiros",
    "debito",
    "debitos",
    "salida",
}

ABONO_HEADER_ALIASES = {
    "abono",
    "abonos",
    "haber",
    "abono_haber",
    "deposito",
    "depositos",
    "credito",
    "creditos",
    "ingreso",
}

ALL_AMOUNT_ALIASES = (
    AMOUNT_SINGLE_ALIASES | CARGO_HEADER_ALIASES | ABONO_HEADER_ALIASES
)


def clean_bank_text(value: Any) -> str:
    """Limpia caracteres de control, basura Unicode, mojibake y envoltorios Excel."""
    if value is None:
        return ""
    text = str(value)
    text = ZERO_WIDTH_PATTERN.sub("", text)
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    text = CONTROL_CHARS_PATTERN.sub(" ", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    for bad, good in MOJIBAKE_MAP:
        if bad in text:
            text = text.replace(bad, good)
    text = text.strip()
    m_excel = EXCEL_WRAP_PATTERN.match(text)
    if m_excel:
        text = m_excel.group(1).strip()
    elif text.startswith("'") and len(text) > 1:
        text = text[1:].strip()
    # Remueve asteriscos/tildes repetidas de impresoras matriciales bancarias pero preserva texto útil
    text = re.sub(r"[`~^|\\]{2,}", " ", text)
    return " ".join(text.split())


def _normalize_header(text: Any) -> str:
    raw = clean_bank_text(text).replace("º", "o").replace("°", "")
    clean = unicodedata.normalize("NFKD", raw)
    clean = "".join(ch for ch in clean if not unicodedata.combining(ch))
    clean = clean.lower().strip()
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    # Remueve sufijos de moneda frecuentes en encabezados bancarios: "Importe (S/)", "Cargo USD", "Monto S/."
    clean = re.sub(r"_(s|soles|pen|us|usd|dolares|mn|me)$", "", clean)
    return clean


def _decode_bytes(raw: bytes) -> str:
    if not raw:
        return ""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _detect_bank_from_text(text: str) -> str | None:
    up = clean_bank_text(text).upper()
    if "INTERBANK" in up or "BANCO INTERNACIONAL DEL PERU" in up or re.search(r"\bIBK\b", up):
        return "INTERBANK"
    if "BBVA" in up or "CONTINENTAL" in up or "NET CASH" in up:
        return "BBVA"
    if "BCP" in up or "BANCO DE CREDITO" in up or "BANCO DE CRÉDITO" in up or "TELECREDITO" in up or "TELECRÉDITO" in up:
        return "BCP"
    if "SCOTIABANK" in up:
        return "SCOTIABANK"
    return None


def _detect_currency_from_text(text: str) -> str | None:
    up = clean_bank_text(text).upper()
    if "USD" in up or "US$" in up or "DOLAR" in up or "DÓLAR" in up or "MONEDA EXTRANJERA" in up:
        return "USD"
    if "PEN" in up or "SOLES" in up or "S/" in up or "MONEDA NACIONAL" in up:
        return "PEN"
    return None


def _parse_amount_with_hint(value: Any) -> tuple[float | None, str | None]:
    """Parsea un monto bancario y devuelve ``(valor_con_signo, pista_tipo_CR_DR)``."""
    if value is None:
        return None, None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and not pd.isna(value):
        return float(value), None

    text = clean_bank_text(value)
    if not text or text.lower() in {"nan", "none", "null", "-", "--", "---"}:
        return None, None

    negative = False
    type_hint: str | None = None

    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    # Sufijos contables tipo "1,250.00-", "1,250.00 DR", "1,250.00 CR", "1,250.00 D", "1,250.00 H"
    m_suffix = re.search(r"\s*(CR|DR|AB|CA|[+\-CDHA])$", text, flags=re.IGNORECASE)
    if m_suffix:
        tok = m_suffix.group(1).upper()
        text = text[: m_suffix.start()].strip()
        if tok in {"-", "DR", "D", "C", "CA"}:
            negative = True
            type_hint = "CARGO"
        elif tok in {"+", "CR", "H", "A", "AB"}:
            type_hint = "ABONO"

    # Prefijos de signo antes o después del símbolo de moneda: "- S/ 1,250.00" o "S/ -1,250.00"
    text = (
        text.replace("S/.", "")
        .replace("S/", "")
        .replace("PEN", "")
        .replace("US$", "")
        .replace("USD", "")
        .replace("$", "")
        .strip()
    )
    if text.startswith("-"):
        negative = True
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()

    text = text.replace(" ", "")
    if not text:
        return None, None

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts[-1]) == 2 and len(parts) == 2:
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")

    try:
        val = float(text)
    except ValueError:
        return None, None

    signed = -abs(val) if negative else val
    return signed, type_hint


def _parse_amount(value: Any) -> float | None:
    val, _ = _parse_amount_with_hint(value)
    return val


def _parse_date_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (int, float)) and not isinstance(value, bool) and not pd.isna(value):
        serial = int(value)
        if 30000 <= serial <= 60000:
            return (date(1899, 12, 30) + timedelta(days=serial)).isoformat()
        return None

    text = clean_bank_text(value)
    if not text or text.lower() in {"nan", "none", "null", "-", "--"}:
        return None

    first_token = text.split("T")[0].split()[0]
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y", "%Y/%m/%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(first_token, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    m_es = SPANISH_DATE_REGEX.match(text)
    if m_es:
        day_s, mon_s, year_s = m_es.group(1), m_es.group(2).lower(), m_es.group(3)
        mon_clean = "".join(
            ch for ch in unicodedata.normalize("NFKD", mon_s) if not unicodedata.combining(ch)
        )
        mon_num = SPANISH_MONTHS.get(mon_clean) or SPANISH_MONTHS.get(mon_clean[:3])
        if mon_num:
            yr = int(year_s) + 2000 if len(year_s) == 2 else int(year_s)
            try:
                return date(yr, int(mon_num), int(day_s)).isoformat()
            except ValueError:
                pass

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
    if "DEPOSITO" in combined or "DEPÓSITO" in combined or "VENTANILLA" in combined or "EFECTIVO" in combined:
        return "001"
    return "003"


def _score_header_cells(norm_cells: list[str]) -> int:
    non_empty = [c for c in norm_cells if c]
    if len(non_empty) < 3:
        return 0
    has_date = any(c in DATE_HEADER_ALIASES for c in non_empty)
    has_desc = any(c in DESC_HEADER_ALIASES for c in non_empty)
    has_amt = any(c in ALL_AMOUNT_ALIASES for c in non_empty)
    score = int(has_date) * 2 + int(has_desc) * 2 + int(has_amt) * 2
    if has_date and has_desc and has_amt:
        score += 4
    return score


def _detect_csv_delimiter(lines: list[str]) -> str:
    """Elige el delimitador que mejor estructura la fila de encabezados reales tras la metadata."""
    candidates = (",", ";", "\t", "|")
    best_delim = ","
    best_score = -1
    best_cols = 0

    probe = lines[:40]
    for delim in candidates:
        try:
            parsed_rows = list(csv.reader(probe, delimiter=delim))
        except csv.Error:
            continue
        max_row_score = 0
        max_cols = 0
        for row in parsed_rows:
            if len(row) < 2:
                continue
            norm_cells = [_normalize_header(c) for c in row]
            sc = _score_header_cells(norm_cells)
            if sc > max_row_score:
                max_row_score = sc
                max_cols = len([c for c in norm_cells if c])
        if (max_row_score, max_cols) > (best_score, best_cols):
            best_score = max_row_score
            best_cols = max_cols
            best_delim = delim

    if best_score > 0:
        return best_delim

    sample_block = "\n".join(probe)
    counts = {d: sample_block.count(d) for d in candidates}
    top_d, top_c = max(counts.items(), key=lambda kv: kv[1])
    return top_d if top_c > 0 else ","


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

    is_zip_xlsx = raw_bytes[:4] == b"PK\x03\x04"
    is_ole_xls = raw_bytes[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    ext_lower = eff_name.lower()

    if is_zip_xlsx or (ext_lower.endswith((".xlsx", ".xlsm")) and is_zip_xlsx):
        wb = load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
        # Escoge la primera hoja que tenga contenido tabular
        chosen_rows: list[list[Any]] = []
        for ws in wb.worksheets:
            sheet_rows = [list(r) for r in ws.iter_rows(values_only=True)]
            if any(any(c is not None and str(c).strip() != "" for c in r) for r in sheet_rows):
                chosen_rows = sheet_rows
                break
        wb.close()
        return chosen_rows, eff_name

    if is_ole_xls:
        df_xls = pd.read_excel(io.BytesIO(raw_bytes), header=None)
        return df_xls.fillna("").values.tolist(), eff_name

    # Algunos bancos exportan texto/CSV con extensión .xls; lo leemos como texto delimitado
    text = _decode_bytes(raw_bytes)
    lines = [
        ln
        for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if clean_bank_text(ln) != ""
    ]
    if not lines:
        return [], eff_name

    delim = _detect_csv_delimiter(lines)
    reader = csv.reader(lines, delimiter=delim)
    return [row for row in reader], eff_name


def _locate_table_header(rows: list[list[Any]]) -> tuple[int, dict[str, int]]:
    """Localiza la cabecera de la tabla de movimientos saltando 4 a 8+ filas de metadata."""
    best_idx = 0
    best_score = -1

    for idx, row in enumerate(rows[:40]):
        norm_cells = [_normalize_header(c) for c in row]
        sc = _score_header_cells(norm_cells)
        if sc > best_score:
            best_score = sc
            best_idx = idx
        if sc >= 10:
            break

    header_row = rows[best_idx]
    col_map: dict[str, int] = {}
    alias_map: dict[str, tuple[str, ...]] = {
        "company_ruc": ("company_ruc", "ruc_empresa", "ruc_titular", "ruc_cliente", "ruc"),
        "banco": ("banco", "entidad_bancaria", "entidad"),
        "numero_cuenta": ("numero_cuenta", "nro_cuenta", "no_cuenta", "n_cuenta", "cuenta"),
        "fecha_operacion": tuple(DATE_HEADER_ALIASES),
        "numero_operacion": (
            "numero_operacion",
            "numero_de_operacion",
            "nro_operacion",
            "nro_de_operacion",
            "no_operacion",
            "no_de_operacion",
            "n_operacion",
            "n_de_operacion",
            "num_operacion",
            "num_de_operacion",
            "operacion_hora",
            "codigo_operacion",
            "cod_operacion",
            "operacion",
            "referencia",
            "nro_doc",
            "nro_documento",
            "utc",
        ),
        "descripcion": tuple(DESC_HEADER_ALIASES),
        "ruc_contraparte": ("ruc_contraparte", "ruc_proveedor", "ruc_tercero", "doc_beneficiario"),
        "moneda": ("moneda", "divisa", "cod_moneda"),
        "tipo_movimiento": (
            "tipo_movimiento",
            "tipo_de_movimiento",
            "tipo_mov",
            "tipo",
            "naturaleza",
            "signo",
            "ind_cargo_abono",
        ),
        "monto": tuple(AMOUNT_SINGLE_ALIASES),
        "cargo": tuple(CARGO_HEADER_ALIASES),
        "abono": tuple(ABONO_HEADER_ALIASES),
        "medio_pago": ("medio_pago", "cod_medio_pago"),
        "canal": ("canal", "sucursal_agencia", "sucursal", "agencia", "oficina", "tienda"),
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


def _extract_account_from_preamble(preamble_text: str) -> str | None:
    m_cta = ACCOUNT_LABEL_REGEX.search(preamble_text)
    if m_cta:
        candidate = re.sub(r"\s+", "", m_cta.group(1)).strip("-")
        if sum(ch.isdigit() for ch in candidate) >= 7:
            return candidate
    m_pat = BANK_ACCOUNT_PATTERN_FALLBACK.search(preamble_text)
    if m_pat:
        return m_pat.group(0).strip()
    return None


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
    preamble_lines = [
        " ".join(clean_bank_text(c) for c in row if c is not None and clean_bank_text(c) != "")
        for row in raw_rows[: header_idx + 1]
    ]
    preamble_text = "\n".join(ln for ln in preamble_lines if ln)
    header_raw_text = " ".join(
        clean_bank_text(c) for c in raw_rows[header_idx] if c is not None
    )

    detected_bank = (
        clean_bank_text(banco)
        or _detect_bank_from_text(preamble_text)
        or _detect_bank_from_text(eff_name)
        or "BCP"
    ).upper()
    detected_moneda = (
        clean_bank_text(moneda)
        or _detect_currency_from_text(preamble_text)
        or _detect_currency_from_text(header_raw_text)
        or "PEN"
    ).upper()

    detected_ruc = clean_bank_text(company_ruc) or None
    if not detected_ruc:
        m_ruc = RUC_REGEX.search(preamble_text)
        if m_ruc:
            detected_ruc = m_ruc.group(1)

    detected_cuenta = clean_bank_text(numero_cuenta) or None
    if not detected_cuenta:
        detected_cuenta = _extract_account_from_preamble(preamble_text)

    def cell(row: list[Any], key: str) -> Any:
        idx = col_map.get(key)
        if idx is None or idx >= len(row):
            return None
        return row[idx]

    records: list[dict[str, Any]] = []
    for row_num, row in enumerate(raw_rows[header_idx + 1 :], start=1):
        if not any(c is not None and clean_bank_text(c) != "" for c in row):
            continue

        fecha_op = _parse_date_iso(cell(row, "fecha_operacion"))
        if fecha_op is None:
            continue

        desc_raw = clean_bank_text(cell(row, "descripcion"))
        if not desc_raw:
            continue
        desc_up = desc_raw.upper()
        if any(kw in desc_up for kw in SUMMARY_SKIP_KEYWORDS):
            continue

        row_tipo = clean_bank_text(cell(row, "tipo_movimiento")).upper()
        cargo_val, _ = _parse_amount_with_hint(cell(row, "cargo"))
        abono_val, _ = _parse_amount_with_hint(cell(row, "abono"))
        monto_val, monto_hint = _parse_amount_with_hint(cell(row, "monto"))

        tipo_movimiento: str
        monto_abs: float

        has_cargo = cargo_val is not None and abs(cargo_val) > 0
        has_abono = abono_val is not None and abs(abono_val) > 0

        if has_cargo and not has_abono:
            tipo_movimiento = "CARGO"
            monto_abs = round(abs(cargo_val), 2)
        elif has_abono and not has_cargo:
            tipo_movimiento = "ABONO"
            monto_abs = round(abs(abono_val), 2)
        elif has_cargo and has_abono:
            # Si una columna vale > 0 y la otra no, o toma la mayor magnitud
            if abs(cargo_val) >= abs(abono_val):
                tipo_movimiento = "CARGO"
                monto_abs = round(abs(cargo_val), 2)
            else:
                tipo_movimiento = "ABONO"
                monto_abs = round(abs(abono_val), 2)
        elif monto_val is not None and abs(monto_val) > 0:
            if row_tipo in {
                "CARGO",
                "C",
                "D",
                "DEBE",
                "DEBITO",
                "DÉBITO",
                "RETIRO",
                "SALIDA",
                "DR",
                "-",
            }:
                tipo_movimiento = "CARGO"
            elif row_tipo in {
                "ABONO",
                "A",
                "H",
                "HABER",
                "CREDITO",
                "CRÉDITO",
                "DEPOSITO",
                "DEPÓSITO",
                "INGRESO",
                "CR",
                "+",
            }:
                tipo_movimiento = "ABONO"
            elif monto_hint in {"CARGO", "ABONO"}:
                tipo_movimiento = monto_hint
            else:
                tipo_movimiento = "CARGO" if monto_val < 0 else "ABONO"
            monto_abs = round(abs(monto_val), 2)
        else:
            continue

        row_ruc = clean_bank_text(cell(row, "company_ruc") or detected_ruc)
        if row_ruc.endswith(".0") and row_ruc[:-2].isdigit():
            row_ruc = row_ruc[:-2]
        if not row_ruc:
            raise ValueError(
                "No se pudo determinar company_ruc en el extracto bancario. "
                "Indica company_ruc en el archivo o parámetro."
            )

        row_banco = clean_bank_text(cell(row, "banco") or detected_bank).upper()
        row_cuenta = clean_bank_text(
            cell(row, "numero_cuenta")
            or detected_cuenta
            or DEFAULT_BANK_ACCOUNTS.get(row_banco, "000-0000000")
        )
        row_moneda = clean_bank_text(cell(row, "moneda") or detected_moneda).upper()
        if row_moneda in {"SOLES", "S/", "S/.", "MN"}:
            row_moneda = "PEN"
        elif row_moneda in {"DOLARES", "DÓLARES", "US$", "ME"}:
            row_moneda = "USD"

        nro_op = clean_bank_text(cell(row, "numero_operacion"))
        if nro_op.endswith(".0") and nro_op[:-2].isdigit():
            nro_op = nro_op[:-2]
        if not nro_op:
            nro_op = f"OP-{row_banco[:3]}-{fecha_op.replace('-', '')}-{row_num:04d}"

        ruc_cp_raw = clean_bank_text(cell(row, "ruc_contraparte"))
        if ruc_cp_raw.endswith(".0") and ruc_cp_raw[:-2].isdigit():
            ruc_cp_raw = ruc_cp_raw[:-2]
        if not ruc_cp_raw:
            m_cp = RUC_REGEX.search(desc_raw)
            if m_cp and m_cp.group(1) != row_ruc:
                ruc_cp_raw = m_cp.group(1)
        ruc_contraparte = ruc_cp_raw if RUC_REGEX.fullmatch(ruc_cp_raw) else None

        canal_hint = clean_bank_text(cell(row, "canal"))
        explicit_mp = clean_bank_text(cell(row, "medio_pago"))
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
