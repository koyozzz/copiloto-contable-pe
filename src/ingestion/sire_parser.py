"""Ingesta real endurecida de Propuesta RCE del SIRE (.txt/.zip) y XML UBL 2.1 de SUNAT.

Soporta escenarios reales peruanos:
- Detección automática de codificación (``utf-8-sig``, ``utf-8``, ``cp1252`` / ``latin-1``,
  ``utf-16``) en archivos ``.txt`` o ``.zip`` del RCE SIRE de SUNAT.
- Ambos formatos habituales de exportación SIRE: Anexo 11 completo de SUNAT (38–41
  columnas separadas por ``|``, con o sin encabezado, incluyendo palote final) y
  variantes simplificadas, ignorando líneas en blanco/resúmenes y validando RUCs de 11 dígitos.
- Notas de Crédito (``tipo_cp == '07'``) y Notas de Débito (``'08'``), conservando y
  normalizando signos negativos en notas de crédito para su inversión Debe/Haber en CONCAR.
- Comprobantes XML UBL 2.1 (``Invoice``, ``CreditNote``, ``DebitNote``) con ``lxml``,
  extrayendo ``<cbc:Description>`` por línea y ``<cbc:Note>`` de cabecera, tolerando
  XMLs sin ítems detallados.
"""

from __future__ import annotations

import csv
from datetime import datetime
import io
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence
import unicodedata
import zipfile

from lxml import etree
import pandas as pd

from src.core.database import upsert_company

UBL_NAMESPACES: dict[str, str] = {
    "inv": "urn:oasis:names:specification:ubl:schema:xsd:Invoice-2",
    "cn": "urn:oasis:names:specification:ubl:schema:xsd:CreditNote-2",
    "dn": "urn:oasis:names:specification:ubl:schema:xsd:DebitNote-2",
    "cbc": "urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2",
    "cac": "urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2",
    "ext": "urn:oasis:names:specification:ubl:schema:xsd:CommonExtensionComponents-2",
    "sac": "urn:sunat:names:specification:ubl:peru:schema:xsd:SunatAggregateComponents-1",
}

NON_BANCARIZED_MEDIOS = {"008", "009", "EFECTIVO", "10"}
RUC_11_PATTERN = re.compile(r"^\d{11}$")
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
    ("Ã", "Á"),
    ("Ã‰", "É"),
    ("Ã", "Í"),
    ("Ã“", "Ó"),
    ("Ãš", "Ú"),
    ("Â°", "°"),
    ("Âº", "º"),
)

SIRE_CANONICAL_COLUMNS: list[str] = [
    "company_ruc",
    "periodo",
    "fecha_emision",
    "fecha_vencimiento",
    "tipo_cp",
    "serie",
    "numero",
    "ruc_proveedor",
    "razon_social_proveedor",
    "moneda",
    "tipo_cambio",
    "base_imponible",
    "igv",
    "otros_tributos",
    "total_cp",
    "glosa_items",
    "medio_pago",
    "bancarizado",
    "cuenta_gasto_final",
    "estado_conciliacion",
    "is_anomaly",
    "anomaly_type",
]


def _clean_text(value: Any) -> str:
    """Limpia caracteres invisibles, envoltorios Excel y mojibake frecuente."""
    if value is None:
        return ""
    text = str(value)
    text = ZERO_WIDTH_PATTERN.sub("", text)
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    text = CONTROL_CHARS_PATTERN.sub(" ", text)
    for bad, good in MOJIBAKE_MAP:
        if bad in text:
            text = text.replace(bad, good)
    text = text.strip()
    m_excel = EXCEL_WRAP_PATTERN.match(text)
    if m_excel:
        text = m_excel.group(1).strip()
    elif text.startswith("'") and len(text) > 1 and text[1:].replace("-", "").isdigit():
        text = text[1:].strip()
    return " ".join(text.split())


def _normalize_header(text: str) -> str:
    raw = _clean_text(text).replace("º", "o").replace("°", "")
    clean = unicodedata.normalize("NFKD", raw)
    clean = "".join(ch for ch in clean if not unicodedata.combining(ch))
    clean = clean.lower().strip()
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    return clean


def detect_and_decode_bytes(raw: bytes) -> tuple[str, str]:
    """Detecta automáticamente la codificación de un archivo SIRE y decodifica a texto."""
    if not raw:
        return "", "utf-8"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"

    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1"


def _decode_bytes(raw: bytes) -> str:
    text, _ = detect_and_decode_bytes(raw)
    return text


def normalize_ruc(value: Any) -> str:
    """Normaliza un RUC limpiando espacios o sufijos numéricos de exportación Excel."""
    text = _clean_text(value)
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def is_valid_ruc(ruc: Any, *, verify_checksum: bool = False) -> bool:
    """Valida que un RUC tenga exactamente 11 dígitos numéricos (y dígito módulo 11 opcional)."""
    clean = normalize_ruc(ruc)
    if not RUC_11_PATTERN.fullmatch(clean):
        return False
    if not verify_checksum:
        return True
    weights = (5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
    total = sum(int(d) * w for d, w in zip(clean[:10], weights))
    rem = 11 - (total % 11)
    check = 0 if rem == 10 else (1 if rem == 11 else rem)
    return int(clean[10]) == check


def validate_ruc(ruc: Any, *, field_name: str = "RUC") -> str:
    """Normaliza y exige RUC peruano de 11 dígitos."""
    clean = normalize_ruc(ruc)
    if not is_valid_ruc(clean):
        raise ValueError(
            f"{field_name} inválido ({ruc!r}): se esperaba un RUC numérico de 11 dígitos."
        )
    return clean


def _parse_date_iso(value: Any, *, allow_none: bool = False) -> str | None:
    text = _clean_text(value)
    if not text or text.lower() in {"nan", "none", "null", "-", "00/00/0000", "01/01/0001"}:
        if allow_none:
            return None
        raise ValueError(f"Fecha de emisión vacía o inválida: {value!r}")

    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%y"):
        try:
            token = text.split()[0]
            return datetime.strptime(token, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        if allow_none:
            return None
        raise ValueError(f"No se pudo interpretar la fecha SIRE: {value!r}")
    return parsed.strftime("%Y-%m-%d")


def _parse_float(value: Any, default: float = 0.0) -> float:
    """Parsea montos SIRE soportando signos negativos (-x, x-, (x)) y separadores."""
    if value is None:
        return default
    text = _clean_text(value)
    if not text or text.lower() in {"nan", "none", "null", "-", "--"}:
        return default

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    elif text.endswith("-"):
        negative = True
        text = text[:-1].strip()
    elif text.startswith("-"):
        negative = True
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()

    text = (
        text.replace("S/", "")
        .replace("PEN", "")
        .replace("USD", "")
        .replace("US$", "")
        .replace("$", "")
        .replace(" ", "")
    )
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts[-1]) in (2, 3) and len(parts) == 2:
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")

    try:
        val = float(text)
    except ValueError:
        return default
    return -abs(val) if negative else val


def _normalize_tipo_cp(value: Any) -> str:
    text = _clean_text(value)
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if not text:
        return "01"
    return text.zfill(2) if text.isdigit() and len(text) <= 2 else text.upper()


def _normalize_numero_match(value: Any) -> str:
    text = _clean_text(value).upper()
    stripped = text.lstrip("0")
    return stripped if stripped else ("0" if text else "")


def _infer_bancarizado(medio_pago: str | None, *, explicit_val: Any = None) -> int:
    if explicit_val is not None and _clean_text(explicit_val) != "":
        try:
            return 1 if int(float(_clean_text(explicit_val))) == 1 else 0
        except ValueError:
            pass
    if medio_pago is None:
        return 1
    code = _clean_text(medio_pago).upper()
    return 0 if code in NON_BANCARIZED_MEDIOS else 1


def _extract_sire_texts_from_input(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
) -> list[str]:
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No existe el archivo SIRE: {path}")
        raw_bytes = path.read_bytes()
        eff_name = filename or path.name
    else:
        raw_bytes = bytes(source)
        eff_name = filename or ""

    is_zip = eff_name.lower().endswith(".zip") or raw_bytes[:4] == b"PK\x03\x04"
    if not is_zip:
        return [_decode_bytes(raw_bytes)]

    texts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        for member in zf.infolist():
            if member.is_dir() or "__MACOSX" in member.filename:
                continue
            if member.filename.lower().endswith((".txt", ".csv")):
                raw_member = zf.read(member)
                if raw_member.strip():
                    texts.append(_decode_bytes(raw_member))
    if not texts:
        raise ValueError(
            f"El archivo ZIP {eff_name or '<bytes>'} no contiene archivos .txt/.csv del SIRE con datos."
        )
    return texts


def _map_headered_columns(headers: list[str]) -> dict[str, list[int]]:
    """Mapea encabezados estándar SUNAT SIRE RCE (38+ cols) y variantes simplificadas."""
    norm_headers = [_normalize_header(h) for h in headers]
    mapping: dict[str, list[int]] = {}

    alias_rules: list[tuple[str, tuple[str, ...]]] = [
        (
            "company_ruc",
            (
                "company_ruc",
                "ruc_empresa",
                "ruc_contribuyente",
                "ruc_generador",
                "ruc_cliente",
                "nro_ruc",
                "ruc",
            ),
        ),
        ("periodo", ("periodo", "periodo_tributario", "period", "mes_periodo")),
        (
            "fecha_emision",
            (
                "fecha_de_emision",
                "fecha_emision",
                "fec_emision",
                "fec_de_emision",
                "f_emision",
            ),
        ),
        (
            "fecha_vencimiento",
            (
                "fecha_vcto_pago",
                "fecha_vencimiento",
                "fecha_de_vencimiento",
                "fecha_vcto",
                "fec_vcto",
                "f_vencimiento",
            ),
        ),
        (
            "tipo_cp",
            (
                "tipo_cp_doc",
                "tipo_cp",
                "tipo_comprobante",
                "cod_tipo_cdp",
                "tipo_cdp",
                "tipo_doc",
            ),
        ),
        (
            "serie",
            (
                "serie_del_cdp",
                "nro_serie_cdp",
                "serie_cp",
                "serie_cdp",
                "serie_comprobante",
                "serie",
            ),
        ),
        (
            "numero",
            (
                "nro_cp_o_doc_nro_inicial_rango",
                "nro_cp_o_doc",
                "nro_cdp",
                "numero_cdp",
                "nro_cp",
                "numero_cp",
                "nro_comprobante",
                "numero_comprobante",
                "numero",
            ),
        ),
        (
            "ruc_proveedor",
            (
                "nro_doc_identidad",
                "nro_documento_identidad",
                "numero_doc_identidad",
                "ruc_proveedor",
                "nro_doc_identidad_proveedor",
                "nro_doc_proveedor",
                "ruc_prov",
            ),
        ),
        (
            "razon_social_proveedor",
            (
                "razon_social_proveedor",
                "razon_social_prov",
                "nombre_proveedor",
                "apellidos_nombres_razon_social",
                "apellidos_y_nombres_razon_social",
                "apellidos_y_nombres_o_razon_social",
                "razon_social",
            ),
        ),
        (
            "bi_gravado_dg",
            (
                "bi_gravado_dg",
                "bi_gravada_dg",
                "base_imponible_gravada",
                "base_imponible",
                "bi_gravada",
            ),
        ),
        ("bi_gravado_dgng", ("bi_gravado_dgng", "bi_gravada_dgng")),
        ("bi_gravado_dng", ("bi_gravado_dng", "bi_gravada_dng")),
        (
            "valor_adq_ng",
            (
                "valor_adq_ng",
                "valor_no_gravado",
                "adquisiciones_no_gravadas",
                "inafecto",
                "exonerado",
            ),
        ),
        ("igv_dg", ("igv_ipm_dg", "igv", "monto_igv", "impuesto_igv")),
        ("igv_dgng", ("igv_ipm_dgng",)),
        ("igv_dng", ("igv_ipm_dng",)),
        ("isc", ("isc",)),
        ("icbper", ("icbper",)),
        (
            "otros_tributos",
            ("otros_trib_cargos", "otros_tributos_y_cargos", "otros_tributos", "otros_cargos"),
        ),
        ("total_cp", ("total_cp", "importe_total", "monto_total", "total")),
        ("moneda", ("moneda", "cod_moneda", "codigo_moneda")),
        ("tipo_cambio", ("tipo_de_cambio", "tipo_cambio", "tc")),
        ("tipo_cp_mod", ("tipo_cp_modificado",)),
        ("serie_cp_mod", ("serie_cp_modificado",)),
        ("nro_cp_mod", ("nro_cp_modificado",)),
        ("glosa_items", ("glosa_items", "glosa", "descripcion", "detalle", "concepto")),
        ("medio_pago", ("medio_pago", "cod_medio_pago")),
        ("bancarizado", ("bancarizado",)),
        ("cuenta_gasto_final", ("cuenta_gasto_final", "cuenta_contable")),
    ]

    for idx, col in enumerate(norm_headers):
        if not col:
            continue
        for canonical, aliases in alias_rules:
            if col in aliases:
                mapping.setdefault(canonical, []).append(idx)
                break

    return mapping


def _is_headerless_sire_row(fields: list[str]) -> bool:
    """Detecta fila de datos Anexo 11 RCE SIRE sin cabecera (38+ o 25+ columnas)."""
    if len(fields) < 14:
        return False
    first = normalize_ruc(fields[0])
    third = _clean_text(fields[2])
    return is_valid_ruc(first) and third.isdigit() and len(third) == 6


def _is_blank_or_footer_row(fields: list[str], header_signature: list[str] | None) -> bool:
    cleaned = [_clean_text(c) for c in fields]
    non_empty = [c for c in cleaned if c != ""]
    if not non_empty:
        return True
    if header_signature is not None and [_normalize_header(c) for c in cleaned[:6]] == header_signature[:6]:
        return True
    first_up = non_empty[0].upper()
    if len(non_empty) <= 4 and first_up.startswith(("TOTAL", "RESUMEN", "FIN DE")):
        return True
    if first_up in {"TOTAL", "TOTALES", "TOTAL GENERAL"} and not is_valid_ruc(first_up):
        return True
    return False


def _normalize_note_amounts(
    tipo_cp: str,
    base_imponible: float,
    igv: float,
    otros_tributos: float,
    total_cp: float,
) -> tuple[float, float, float, float]:
    """Conserva y asegura signos contables coherentes para NC ('07') y ND ('08').

    - Nota de Crédito (``07``): conserva/normaliza montos en negativo (disminuye gasto/IGV/CxP).
    - Nota de Débito (``08``): conserva signo (positivo por aumento de valor, o negativo si viniera explícito).
    """
    if tipo_cp == "07":
        base_imponible = -abs(base_imponible) if base_imponible != 0 else 0.0
        igv = -abs(igv) if igv != 0 else 0.0
        otros_tributos = -abs(otros_tributos) if otros_tributos != 0 else 0.0
        total_cp = -abs(total_cp) if total_cp != 0 else 0.0
    elif tipo_cp == "08":
        # En Notas de Débito los importes son positivos salvo ajuste explícito
        if total_cp == 0.0:
            total_cp = round(base_imponible + igv + otros_tributos, 2)
    return (
        round(base_imponible, 2),
        round(igv, 2),
        round(otros_tributos, 2),
        round(total_cp, 2),
    )


def _detect_sire_delimiter(non_empty_lines: list[str]) -> str:
    sample = non_empty_lines[0]
    counts = {d: sample.count(d) for d in ("|", ";", "\t", ",")}
    best_delim, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_delim if best_cnt > 0 else "|"


def _parse_sire_text_block(
    text: str,
    *,
    default_company_ruc: str | None = None,
    strict_ruc: bool = True,
) -> list[dict[str, Any]]:
    raw_lines = [
        ln for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if _clean_text(ln).strip("|;,\t ") != ""
    ]
    if not raw_lines:
        return []

    delimiter = _detect_sire_delimiter(raw_lines)
    reader = csv.reader(raw_lines, delimiter=delimiter)
    rows = [row for row in reader if any(_clean_text(cell) for cell in row)]
    if not rows:
        return []

    first_row = [_clean_text(c) for c in rows[0]]
    headerless = _is_headerless_sire_row(first_row)

    if headerless:
        # Formato posicional estándar Anexo 11 Propuesta RCE SUNAT (38–41 columnas)
        has_dam_col = len(first_row) >= 40
        col_map: dict[str, list[int]] = {
            "company_ruc": [0],
            "periodo": [2],
            "fecha_emision": [4],
            "fecha_vencimiento": [5],
            "tipo_cp": [6],
            "serie": [7],
            "numero": [9],
            "ruc_proveedor": [12],
            "razon_social_proveedor": [13],
            "bi_gravado_dg": [14],
            "igv_dg": [15],
            "bi_gravado_dgng": [16],
            "igv_dgng": [17],
            "bi_gravado_dng": [18],
            "igv_dng": [19],
            "valor_adq_ng": [20],
            "isc": [21],
            "icbper": [22],
            "otros_tributos": [23],
            "total_cp": [24],
            "moneda": [25],
            "tipo_cambio": [26],
            "tipo_cp_mod": [28],
            "serie_cp_mod": [29],
            "nro_cp_mod": [31 if has_dam_col else 30],
        }
        data_rows = rows
        header_sig: list[str] | None = None
    else:
        col_map = _map_headered_columns(first_row)
        data_rows = rows[1:]
        header_sig = [_normalize_header(c) for c in first_row]

    ruc_prov_idx = col_map.get("ruc_proveedor", [-1])[0]

    def get_val(row: list[str], key: str, *, after_col: int | None = None) -> str:
        idxs = col_map.get(key)
        if not idxs:
            return ""
        idx = idxs[0]
        if after_col is not None and after_col >= 0:
            after_candidates = [i for i in idxs if i > after_col]
            idx = after_candidates[0] if after_candidates else idxs[-1]
        return _clean_text(row[idx]) if idx < len(row) else ""

    parsed_records: list[dict[str, Any]] = []
    for row in data_rows:
        if _is_blank_or_footer_row(row, header_sig):
            continue

        raw_company_ruc = get_val(row, "company_ruc") or (default_company_ruc or "")
        if not raw_company_ruc:
            raise ValueError(
                "No se encontró RUC de la empresa en el archivo SIRE y no se especificó default_company_ruc."
            )
        if strict_ruc:
            company_ruc = validate_ruc(raw_company_ruc, field_name="RUC empresa")
        else:
            company_ruc = normalize_ruc(raw_company_ruc)
            if not is_valid_ruc(company_ruc):
                continue

        raw_ruc_prov = get_val(row, "ruc_proveedor")
        if strict_ruc:
            ruc_proveedor = validate_ruc(raw_ruc_prov, field_name="RUC proveedor")
        else:
            ruc_proveedor = normalize_ruc(raw_ruc_prov)
            if not is_valid_ruc(ruc_proveedor):
                continue

        fecha_emision = _parse_date_iso(get_val(row, "fecha_emision"))
        assert fecha_emision is not None
        fecha_vencimiento = _parse_date_iso(
            get_val(row, "fecha_vencimiento"), allow_none=True
        )
        periodo = get_val(row, "periodo") or fecha_emision[:7].replace("-", "")
        tipo_cp = _normalize_tipo_cp(get_val(row, "tipo_cp"))
        serie = get_val(row, "serie").upper()
        numero = get_val(row, "numero")
        razon_social_proveedor = get_val(
            row, "razon_social_proveedor", after_col=ruc_prov_idx
        )

        base_imponible = round(
            _parse_float(get_val(row, "bi_gravado_dg"))
            + _parse_float(get_val(row, "bi_gravado_dgng"))
            + _parse_float(get_val(row, "bi_gravado_dng"))
            + _parse_float(get_val(row, "valor_adq_ng")),
            2,
        )
        igv = round(
            _parse_float(get_val(row, "igv_dg"))
            + _parse_float(get_val(row, "igv_dgng"))
            + _parse_float(get_val(row, "igv_dng")),
            2,
        )
        otros_tributos = round(
            _parse_float(get_val(row, "isc"))
            + _parse_float(get_val(row, "icbper"))
            + _parse_float(get_val(row, "otros_tributos")),
            2,
        )
        total_raw = get_val(row, "total_cp")
        total_cp = (
            round(_parse_float(total_raw), 2)
            if total_raw != ""
            else round(base_imponible + igv + otros_tributos, 2)
        )

        # Si solo total_cp vino negativo en NC '07' o es '07', armonizamos signos
        if total_cp < 0 and base_imponible > 0:
            base_imponible = -abs(base_imponible)
            igv = -abs(igv)
            otros_tributos = -abs(otros_tributos)

        base_imponible, igv, otros_tributos, total_cp = _normalize_note_amounts(
            tipo_cp, base_imponible, igv, otros_tributos, total_cp
        )

        moneda = (get_val(row, "moneda") or "PEN").upper()
        if moneda in {"SOLES", "S/"}:
            moneda = "PEN"
        elif moneda in {"DOLARES", "DÓLARES", "US$"}:
            moneda = "USD"

        tc_val = _parse_float(get_val(row, "tipo_cambio"), default=1.0)
        if tc_val <= 0.0:
            tc_val = 1.0
        tipo_cambio = 1.0 if moneda == "PEN" else round(tc_val, 3)

        medio_pago_raw = get_val(row, "medio_pago")
        medio_pago = medio_pago_raw if medio_pago_raw else "003"
        bancarizado = _infer_bancarizado(
            medio_pago, explicit_val=get_val(row, "bancarizado")
        )

        glosa = get_val(row, "glosa_items")
        if not glosa:
            doc_label = (
                "Nota Crédito"
                if tipo_cp == "07"
                else ("Nota Débito" if tipo_cp == "08" else "Compra")
            )
            serie_mod = get_val(row, "serie_cp_mod")
            nro_mod = get_val(row, "nro_cp_mod")
            ref_mod = f" (Ref. {serie_mod}-{nro_mod})" if (serie_mod and nro_mod) else ""
            glosa = f"{doc_label} {tipo_cp} {serie}-{numero}{ref_mod} - {razon_social_proveedor}".strip()

        cuenta_final = get_val(row, "cuenta_gasto_final") or None

        parsed_records.append(
            {
                "company_ruc": company_ruc,
                "periodo": periodo,
                "fecha_emision": fecha_emision,
                "fecha_vencimiento": fecha_vencimiento,
                "tipo_cp": tipo_cp,
                "serie": serie,
                "numero": numero,
                "ruc_proveedor": ruc_proveedor,
                "razon_social_proveedor": razon_social_proveedor,
                "moneda": moneda,
                "tipo_cambio": tipo_cambio,
                "base_imponible": base_imponible,
                "igv": igv,
                "otros_tributos": otros_tributos,
                "total_cp": total_cp,
                "glosa_items": glosa,
                "medio_pago": medio_pago,
                "bancarizado": bancarizado,
                "cuenta_gasto_final": cuenta_final,
                "estado_conciliacion": "PENDIENTE",
                "is_anomaly": 0,
                "anomaly_type": None,
            }
        )

    return parsed_records


def parse_sire_rce(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
    default_company_ruc: str | None = None,
    strict_ruc: bool = True,
) -> pd.DataFrame:
    """Lee una propuesta RCE del SIRE (.txt o .zip separado por '|') a DataFrame."""
    texts = _extract_sire_texts_from_input(source, filename=filename)
    records: list[dict[str, Any]] = []
    for txt in texts:
        records.extend(
            _parse_sire_text_block(
                txt,
                default_company_ruc=default_company_ruc,
                strict_ruc=strict_ruc,
            )
        )
    if not records:
        return pd.DataFrame(columns=SIRE_CANONICAL_COLUMNS)
    return pd.DataFrame(records, columns=SIRE_CANONICAL_COLUMNS)


def parse_ubl_xml(xml_source: Path | str | bytes) -> dict[str, Any]:
    """Extrae metadatos, líneas ``<cbc:Description>`` y notas ``<cbc:Note>`` UBL 2.1 SUNAT."""
    if isinstance(xml_source, (Path, str)):
        raw_bytes = Path(xml_source).read_bytes()
    else:
        raw_bytes = bytes(xml_source)

    raw_bytes = raw_bytes.lstrip()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raw_bytes = raw_bytes[3:].lstrip()

    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    root = etree.fromstring(raw_bytes, parser=parser)
    local_root = etree.QName(root).localname

    def xpath_nodes(expr_ns: str, expr_local: str | None = None) -> list[Any]:
        nodes = root.xpath(expr_ns, namespaces=UBL_NAMESPACES)
        if not nodes and expr_local:
            nodes = root.xpath(expr_local)
        return list(nodes)

    def xpath_first(expr_ns: str, expr_local: str | None = None) -> str:
        for node in xpath_nodes(expr_ns, expr_local):
            if isinstance(node, str):
                val = _clean_text(node)
            else:
                val = _clean_text("".join(node.itertext()))
            if val:
                return val
        return ""

    doc_id = xpath_first("./cbc:ID", "./*[local-name()='ID']")
    if "-" in doc_id:
        serie_raw, numero_raw = doc_id.split("-", 1)
    else:
        serie_raw, numero_raw = "", doc_id

    # En UBL 2.1 Perú: CreditNote siempre es tipo_cp='07' y DebitNote siempre es '08'
    # (CreditNoteTypeCode/DebitNoteTypeCode contienen Catálogo 09/10 de motivo, NO Catálogo 01).
    if local_root == "CreditNote":
        tipo_cp = "07"
        line_ns_xpath = ".//cac:CreditNoteLine//cbc:Description"
        line_local_xpath = ".//*[local-name()='CreditNoteLine']//*[local-name()='Description']"
    elif local_root == "DebitNote":
        tipo_cp = "08"
        line_ns_xpath = ".//cac:DebitNoteLine//cbc:Description"
        line_local_xpath = ".//*[local-name()='DebitNoteLine']//*[local-name()='Description']"
    else:
        tipo_code = xpath_first(
            "./cbc:InvoiceTypeCode",
            "./*[local-name()='InvoiceTypeCode']",
        )
        tipo_cp = _normalize_tipo_cp(tipo_code or "01")
        line_ns_xpath = ".//cac:InvoiceLine//cbc:Description"
        line_local_xpath = ".//*[local-name()='InvoiceLine']//*[local-name()='Description']"

    ruc_proveedor = normalize_ruc(
        xpath_first(
            "./cac:AccountingSupplierParty//cac:PartyIdentification/cbc:ID",
            "./*[local-name()='AccountingSupplierParty']//*[local-name()='PartyIdentification']/*[local-name()='ID']",
        )
    )
    razon_social_proveedor = xpath_first(
        "./cac:AccountingSupplierParty//cac:PartyLegalEntity/cbc:RegistrationName",
        "./*[local-name()='AccountingSupplierParty']//*[local-name()='PartyLegalEntity']/*[local-name()='RegistrationName']",
    ) or xpath_first(
        "./cac:AccountingSupplierParty//cac:PartyName/cbc:Name",
        "./*[local-name()='AccountingSupplierParty']//*[local-name()='PartyName']/*[local-name()='Name']",
    )
    company_ruc = normalize_ruc(
        xpath_first(
            "./cac:AccountingCustomerParty//cac:PartyIdentification/cbc:ID",
            "./*[local-name()='AccountingCustomerParty']//*[local-name()='PartyIdentification']/*[local-name()='ID']",
        )
    )
    fecha_emision = xpath_first(
        "./cbc:IssueDate",
        "./*[local-name()='IssueDate']",
    )
    moneda = (
        xpath_first(
            "./cbc:DocumentCurrencyCode",
            "./*[local-name()='DocumentCurrencyCode']",
        )
        or "PEN"
    )
    medio_pago = xpath_first(
        "./cac:PaymentMeans/cbc:PaymentMeansCode",
        "./*[local-name()='PaymentMeans']/*[local-name()='PaymentMeansCode']",
    )

    # 1. Descripciones detalladas de cada línea (<cac:InvoiceLine>, <cac:CreditNoteLine>, <cac:DebitNoteLine>)
    line_descriptions: list[str] = []
    for node in xpath_nodes(line_ns_xpath, line_local_xpath):
        txt = _clean_text("".join(node.itertext()))
        if txt and txt not in line_descriptions:
            line_descriptions.append(txt)

    # 2. Notas de cabecera (<cbc:Note>) y motivo de nota (<cac:DiscrepancyResponse>/<cbc:Description>)
    header_notes: list[str] = []
    for note_node in xpath_nodes("./cbc:Note", "./*[local-name()='Note']"):
        locale_id = _clean_text(note_node.get("languageLocaleID", ""))
        txt = _clean_text("".join(note_node.itertext()))
        if not txt:
            continue
        # Ignorar únicamente la leyenda automática Catálogo 52 "1000" (monto en letras "SON: ...")
        if locale_id == "1000" and txt.upper().startswith("SON"):
            continue
        if txt not in header_notes and txt not in line_descriptions:
            header_notes.append(txt)

    if local_root in ("CreditNote", "DebitNote"):
        for disc_node in xpath_nodes(
            "./cac:DiscrepancyResponse/cbc:Description",
            "./*[local-name()='DiscrepancyResponse']/*[local-name()='Description']",
        ):
            txt = _clean_text("".join(disc_node.itertext()))
            if txt and txt not in header_notes and txt not in line_descriptions:
                header_notes.append(txt)

    combined_parts = [*line_descriptions, *header_notes]
    glosa_items = " | ".join(combined_parts)

    return {
        "company_ruc": company_ruc,
        "ruc_proveedor": ruc_proveedor,
        "razon_social_proveedor": razon_social_proveedor,
        "tipo_cp": tipo_cp,
        "serie": serie_raw.strip().upper(),
        "numero": numero_raw.strip(),
        "fecha_emision": fecha_emision,
        "moneda": moneda.upper(),
        "medio_pago": medio_pago or None,
        "line_descriptions": line_descriptions,
        "header_notes": header_notes,
        "glosa_items": glosa_items,
        "items_count": len(line_descriptions),
    }


def enrich_sire_with_xmls(
    sire_df: pd.DataFrame,
    xml_sources: Sequence[Path | str | bytes],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cruza comprobantes XML UBL 2.1 por (ruc_proveedor, tipo_cp, serie, numero)."""
    work = sire_df.copy()
    if work.empty or not xml_sources:
        return work, {"xml_parsed": 0, "xml_matched": 0}

    exact_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    norm_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    parsed_count = 0

    for src in xml_sources:
        xml_data = parse_ubl_xml(src)
        parsed_count += 1
        ruc_p = normalize_ruc(xml_data["ruc_proveedor"])
        t_cp = _normalize_tipo_cp(xml_data["tipo_cp"])
        ser = str(xml_data["serie"]).strip().upper()
        num = str(xml_data["numero"]).strip()
        exact_index[(ruc_p, t_cp, ser, num)] = xml_data
        norm_index[(ruc_p, t_cp, ser, _normalize_numero_match(num))] = xml_data

    matched_count = 0
    for idx, row in work.iterrows():
        ruc_p = normalize_ruc(row["ruc_proveedor"])
        t_cp = _normalize_tipo_cp(row["tipo_cp"])
        ser = str(row["serie"]).strip().upper()
        num = str(row["numero"]).strip()

        xml_match = exact_index.get((ruc_p, t_cp, ser, num))
        if xml_match is None:
            xml_match = norm_index.get(
                (ruc_p, t_cp, ser, _normalize_numero_match(num))
            )
        if xml_match is None:
            continue

        matched_count += 1
        if xml_match["glosa_items"]:
            work.at[idx, "glosa_items"] = xml_match["glosa_items"]
        if not str(row.get("razon_social_proveedor") or "").strip() and xml_match["razon_social_proveedor"]:
            work.at[idx, "razon_social_proveedor"] = xml_match["razon_social_proveedor"]
        if xml_match.get("medio_pago"):
            mp = str(xml_match["medio_pago"]).strip()
            work.at[idx, "medio_pago"] = mp
            work.at[idx, "bancarizado"] = _infer_bancarizado(mp)

    return work, {"xml_parsed": parsed_count, "xml_matched": matched_count}


def upsert_sire_purchases(
    conn: sqlite3.Connection,
    sire_df: pd.DataFrame,
    *,
    default_rubro: str = "COMERCIO_GENERAL",
) -> pd.DataFrame:
    """Inserta o actualiza compras SIRE en SQLite y devuelve el DataFrame con sus IDs."""
    if sire_df.empty:
        return sire_df.copy()

    work = sire_df.copy()
    existing_companies = {
        row["company_ruc"]
        for row in conn.execute("SELECT company_ruc FROM companies").fetchall()
    }
    for company_ruc in sorted(set(work["company_ruc"].astype(str))):
        if company_ruc not in existing_companies:
            upsert_company(
                conn,
                company_ruc=company_ruc,
                razon_social=f"EMPRESA {company_ruc}",
                rubro=default_rubro,
            )

    records = work[SIRE_CANONICAL_COLUMNS].to_dict(orient="records")
    conn.executemany(
        """
        INSERT INTO sire_purchases (
            company_ruc, periodo, fecha_emision, fecha_vencimiento,
            tipo_cp, serie, numero, ruc_proveedor, razon_social_proveedor,
            moneda, tipo_cambio, base_imponible, igv, otros_tributos,
            total_cp, glosa_items, medio_pago, bancarizado,
            cuenta_gasto_final, estado_conciliacion, is_anomaly, anomaly_type
        )
        VALUES (
            :company_ruc, :periodo, :fecha_emision, :fecha_vencimiento,
            :tipo_cp, :serie, :numero, :ruc_proveedor, :razon_social_proveedor,
            :moneda, :tipo_cambio, :base_imponible, :igv, :otros_tributos,
            :total_cp, :glosa_items, :medio_pago, :bancarizado,
            :cuenta_gasto_final, :estado_conciliacion, :is_anomaly, :anomaly_type
        )
        ON CONFLICT(company_ruc, ruc_proveedor, tipo_cp, serie, numero) DO UPDATE SET
            periodo = excluded.periodo,
            fecha_emision = excluded.fecha_emision,
            fecha_vencimiento = excluded.fecha_vencimiento,
            razon_social_proveedor = excluded.razon_social_proveedor,
            moneda = excluded.moneda,
            tipo_cambio = excluded.tipo_cambio,
            base_imponible = excluded.base_imponible,
            igv = excluded.igv,
            otros_tributos = excluded.otros_tributos,
            total_cp = excluded.total_cp,
            glosa_items = excluded.glosa_items,
            medio_pago = excluded.medio_pago,
            bancarizado = excluded.bancarizado
        """,
        records,
    )

    fetched_rows: list[dict[str, Any]] = []
    for rec in records:
        row = conn.execute(
            """
            SELECT sp.*, c.rubro
            FROM sire_purchases sp
            JOIN companies c ON c.company_ruc = sp.company_ruc
            WHERE sp.company_ruc = ?
              AND sp.ruc_proveedor = ?
              AND sp.tipo_cp = ?
              AND sp.serie = ?
              AND sp.numero = ?
            """,
            (
                rec["company_ruc"],
                rec["ruc_proveedor"],
                rec["tipo_cp"],
                rec["serie"],
                rec["numero"],
            ),
        ).fetchone()
        if row is not None:
            fetched_rows.append(dict(row))

    return pd.DataFrame(fetched_rows)
