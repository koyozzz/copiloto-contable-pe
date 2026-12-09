"""Generador de archivos reales de muestra (SIRE RCE, XML UBL 2.1 e Interbank).

Crea en ``tests/sample_real_files/``:
- ``sire_propuesta_20603378459_202612.txt``: Propuesta RCE SIRE real separada por '|' (5 compras).
- ``20100055237-01-F015-00099001.xml``: Comprobante XML UBL 2.1 SUNAT (Alicorp).
- ``20100154308-01-F008-00099002.xml``: Comprobante XML UBL 2.1 SUNAT (San Fernando).
- ``estado_cuenta_interbank_202612.csv``: Extracto bancario Interbank para probar el flujo completo.
"""

from __future__ import annotations

from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent

SIRE_TXT_FILENAME = "sire_propuesta_20603378459_202612.txt"
XML_1_FILENAME = "20100055237-01-F015-00099001.xml"
XML_2_FILENAME = "20100154308-01-F008-00099002.xml"
BANK_CSV_FILENAME = "estado_cuenta_interbank_202612.csv"


def _build_sire_txt_content() -> str:
    headers = "|".join(
        [
            "RUC",
            "Apellidos y Nombres o Razón Social",
            "Periodo",
            "CAR SUNAT",
            "Fecha de emisión",
            "Fecha Vcto/Pago",
            "Tipo CP/Doc.",
            "Serie del CDP",
            "Año",
            "Nro CP o Doc. Nro Inicial (Rango)",
            "Nro Final (Rango)",
            "Tipo Doc Identidad",
            "Nro Doc Identidad",
            "Apellidos Nombres/ Razón Social",
            "BI Gravado DG",
            "IGV / IPM DG",
            "BI Gravado DGNG",
            "IGV / IPM DGNG",
            "BI Gravado DNG",
            "IGV / IPM DNG",
            "Valor Adq. NG",
            "ISC",
            "ICBPER",
            "Otros Trib/ Cargos",
            "Total CP",
            "Moneda",
            "Tipo de Cambio",
        ]
    )

    rows = [
        # 1. Alicorp (enriquecida por XML #1, pago exacto en banco)
        [
            "20603378459",
            "SABORES DEL PERU GASTRONOMIA S.A.C.",
            "202612",
            "2010005523701F0150000099001",
            "05/12/2026",
            "20/12/2026",
            "01",
            "F015",
            "2026",
            "00099001",
            "",
            "6",
            "20100055237",
            "ALICORP S.A.A.",
            "1250.00",
            "225.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "1475.00",
            "PEN",
            "1.000",
        ],
        # 2. San Fernando (enriquecida por XML #2, pago con ITF/comisión +S/ 5.50)
        [
            "20603378459",
            "SABORES DEL PERU GASTRONOMIA S.A.C.",
            "202612",
            "2010015430801F0080000099002",
            "10/12/2026",
            "25/12/2026",
            "01",
            "F008",
            "2026",
            "00099002",
            "",
            "6",
            "20100154308",
            "SAN FERNANDO S.A.",
            "2200.00",
            "396.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "2596.00",
            "PEN",
            "1.000",
        ],
        # 3. Agencia Creativa Impulso Digital (sin XML, pago neto tras detracción 12% = 88%)
        [
            "20603378459",
            "SABORES DEL PERU GASTRONOMIA S.A.C.",
            "202612",
            "2060582193701F0010000099003",
            "12/12/2026",
            "27/12/2026",
            "01",
            "F001",
            "2026",
            "00099003",
            "",
            "6",
            "20605821937",
            "AGENCIA CREATIVA IMPULSO DIGITAL S.A.C.",
            "2500.00",
            "450.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "2950.00",
            "PEN",
            "1.000",
        ],
        # 4. Makro Supermayorista (monto atípico ~10x para disparo ML Módulo 3, pago en banco)
        [
            "20603378459",
            "SABORES DEL PERU GASTRONOMIA S.A.C.",
            "202612",
            "2049209231301F0010000099004",
            "18/12/2026",
            "31/12/2026",
            "01",
            "F001",
            "2026",
            "00099004",
            "",
            "6",
            "20492092313",
            "MAKRO SUPERMAYORISTA S.A.",
            "16500.00",
            "2970.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "19470.00",
            "PEN",
            "1.000",
        ],
        # 5. Sodimac Peru (>= S/ 2,000 bancarizado en SIRE pero sin pago en extracto -> SIN_CRUCE_BANCARIO)
        [
            "20603378459",
            "SABORES DEL PERU GASTRONOMIA S.A.C.",
            "202612",
            "2038923072401F0020000099005",
            "22/12/2026",
            "31/12/2026",
            "01",
            "F002",
            "2026",
            "00099005",
            "",
            "6",
            "20389230724",
            "SODIMAC PERU S.A.",
            "2100.00",
            "378.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "0.00",
            "2478.00",
            "PEN",
            "1.000",
        ],
    ]
    return "\n".join([headers, *("|".join(r) for r in rows)]) + "\n"


def _build_ubl_invoice_xml(
    *,
    doc_id: str,
    issue_date: str,
    supplier_ruc: str,
    supplier_name: str,
    customer_ruc: str,
    customer_name: str,
    currency: str,
    payment_means_code: str,
    lines: list[tuple[str, str, str, str]],
    tax_amount: str,
    line_extension_amount: str,
    payable_amount: str,
) -> str:
    line_blocks = []
    for idx, (qty, unit_code, desc, line_amt) in enumerate(lines, start=1):
        line_blocks.append(
            f"""  <cac:InvoiceLine>
    <cbc:ID>{idx}</cbc:ID>
    <cbc:InvoicedQuantity unitCode="{unit_code}">{qty}</cbc:InvoicedQuantity>
    <cbc:LineExtensionAmount currencyID="{currency}">{line_amt}</cbc:LineExtensionAmount>
    <cac:Item>
      <cbc:Description><![CDATA[{desc}]]></cbc:Description>
    </cac:Item>
  </cac:InvoiceLine>"""
        )

    lines_xml = "\n".join(line_blocks)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Invoice xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2"
         xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2"
         xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2">
  <cbc:UBLVersionID>2.1</cbc:UBLVersionID>
  <cbc:CustomizationID>2.0</cbc:CustomizationID>
  <cbc:ID>{doc_id}</cbc:ID>
  <cbc:IssueDate>{issue_date}</cbc:IssueDate>
  <cbc:InvoiceTypeCode listID="0101">01</cbc:InvoiceTypeCode>
  <cbc:DocumentCurrencyCode>{currency}</cbc:DocumentCurrencyCode>
  <cac:AccountingSupplierParty>
    <cac:Party>
      <cac:PartyIdentification>
        <cbc:ID schemeID="6">{supplier_ruc}</cbc:ID>
      </cac:PartyIdentification>
      <cac:PartyLegalEntity>
        <cbc:RegistrationName><![CDATA[{supplier_name}]]></cbc:RegistrationName>
      </cac:PartyLegalEntity>
    </cac:Party>
  </cac:AccountingSupplierParty>
  <cac:AccountingCustomerParty>
    <cac:Party>
      <cac:PartyIdentification>
        <cbc:ID schemeID="6">{customer_ruc}</cbc:ID>
      </cac:PartyIdentification>
      <cac:PartyLegalEntity>
        <cbc:RegistrationName><![CDATA[{customer_name}]]></cbc:RegistrationName>
      </cac:PartyLegalEntity>
    </cac:Party>
  </cac:AccountingCustomerParty>
  <cac:PaymentMeans>
    <cbc:PaymentMeansCode>{payment_means_code}</cbc:PaymentMeansCode>
  </cac:PaymentMeans>
  <cac:TaxTotal>
    <cbc:TaxAmount currencyID="{currency}">{tax_amount}</cbc:TaxAmount>
  </cac:TaxTotal>
  <cac:LegalMonetaryTotal>
    <cbc:LineExtensionAmount currencyID="{currency}">{line_extension_amount}</cbc:LineExtensionAmount>
    <cbc:PayableAmount currencyID="{currency}">{payable_amount}</cbc:PayableAmount>
  </cac:LegalMonetaryTotal>
{lines_xml}
</Invoice>
"""


def _build_interbank_csv_content() -> str:
    return "\n".join(
        [
            "BANCO INTERBANK DEL PERU - ESTADO DE CUENTA CORRIENTE",
            "RUC Titular: 20603378459 | Razon Social: SABORES DEL PERU GASTRONOMIA S.A.C.",
            "Cuenta: 200-3004125890 | Moneda: SOLES (PEN)",
            "",
            "Fecha de operación,Nro. de operación,Movimiento,Cargo,Abono,Saldo contable,Canal",
            "07/12/2026,IBK-990101,TRANSF PROV ALICORP S.A.A.,1475.00,,48525.00,BANCA_EMPRESAS",
            "11/12/2026,IBK-990102,TRANSF PROV + ITF/COM SAN FERNANDO S.A.,2601.50,,45923.50,BANCA_EMPRESAS",
            "14/12/2026,IBK-990103,PAGO NETO DETRAC AGENCIA CREATIVA IMPULSO DIGITAL S.A.C.,2596.00,,43327.50,BANCA_EMPRESAS",
            "19/12/2026,IBK-990104,PAGO PROV MAKRO SUPERMAYORISTA S.A.,19470.00,,23857.50,BANCA_EMPRESAS",
        ]
    ) + "\n"


def generate_sample_real_files(output_dir: Path | str = SAMPLE_DIR) -> dict[str, Path]:
    """Genera los archivos reales de muestra (SIRE TXT, 2 XML UBL 2.1 e Interbank CSV)."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    sire_path = target_dir / SIRE_TXT_FILENAME
    sire_path.write_text(_build_sire_txt_content(), encoding="utf-8")

    xml1_path = target_dir / XML_1_FILENAME
    xml1_path.write_text(
        _build_ubl_invoice_xml(
            doc_id="F015-00099001",
            issue_date="2026-12-05",
            supplier_ruc="20100055237",
            supplier_name="ALICORP S.A.A.",
            customer_ruc="20603378459",
            customer_name="SABORES DEL PERU GASTRONOMIA S.A.C.",
            currency="PEN",
            payment_means_code="003",
            lines=[
                ("10", "NIU", "Aceite vegetal comestible Primor bidon 20L", "750.00"),
                ("15", "NIU", "Fideos tallarin Don Vittorio paquete x 24 unidades", "500.00"),
            ],
            tax_amount="225.00",
            line_extension_amount="1250.00",
            payable_amount="1475.00",
        ),
        encoding="utf-8",
    )

    xml2_path = target_dir / XML_2_FILENAME
    xml2_path.write_text(
        _build_ubl_invoice_xml(
            doc_id="F008-00099002",
            issue_date="2026-12-10",
            supplier_ruc="20100154308",
            supplier_name="SAN FERNANDO S.A.",
            customer_ruc="20603378459",
            customer_name="SABORES DEL PERU GASTRONOMIA S.A.C.",
            currency="PEN",
            payment_means_code="003",
            lines=[
                ("25", "KGM", "Pechuga de pollo fresca refrigerada bandeja 10 kg", "1400.00"),
                ("8", "NIU", "Pavo entero congelado categoria primera", "800.00"),
            ],
            tax_amount="396.00",
            line_extension_amount="2200.00",
            payable_amount="2596.00",
        ),
        encoding="utf-8",
    )

    bank_path = target_dir / BANK_CSV_FILENAME
    bank_path.write_text(_build_interbank_csv_content(), encoding="utf-8")

    return {
        "sire_txt": sire_path,
        "xml_1": xml1_path,
        "xml_2": xml2_path,
        "bank_csv": bank_path,
    }


if __name__ == "__main__":
    generated = generate_sample_real_files()
    for key, path in generated.items():
        print(f"{key}: {path}")
