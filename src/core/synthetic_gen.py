"""Generador sintético de compras SIRE (2026) para 3 empresas peruanas.

Genera 3,000 compras realistas distribuidas entre:
1. Comercio / Ferretería (COMERCIO_FERRETERIA)
2. Consultora (CONSULTORA)
3. Restaurante (RESTAURANTE)

Incluye:
- Proveedores peruanos realistas (varios compartidos entre los 3 rubros).
- Mapeo contextual de un mismo proveedor a distintas cuentas PCGE según el rubro
  y el contenido de la compra (ej. ferretería -> 6011 en comercio vs. 6343/6561
  en consultora/restaurante).
- Ruido realista en ``glosa_items`` (abreviaturas, mayúsculas/minúsculas, errores
  de tipeo y referencias de guías/órdenes).
- 3% exacto de anomalías (90 de 3,000): montos 5x, compras > S/ 2,000 sin
  bancarización y duplicados que eluden la clave única literal.
- Exportación a ``data/synthetic/sire_purchases_synthetic.csv`` e inserción de
  movimientos bancarios en ``bank_transactions`` para operaciones bancarizadas.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import random
import sqlite3
from typing import Any

from src.core.database import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    connection_scope,
    init_db,
    upsert_company,
)

DEFAULT_SYNTHETIC_CSV_PATH = (
    PROJECT_ROOT / "data" / "synthetic" / "sire_purchases_synthetic.csv"
)

PCGE_ACCOUNT_NAMES: dict[str, str] = {
    "6011": "Mercaderías",
    "6021": "Materias primas",
    "6031": "Materiales auxiliares",
    "6032": "Suministros",
    "6311": "Transporte",
    "6321": "Asesoría y consultoría administrativa",
    "6322": "Asesoría legal y tributaria",
    "6323": "Auditoría y contable",
    "6343": "Mantenimiento y reparaciones",
    "6352": "Alquileres de edificaciones",
    "6361": "Energía eléctrica",
    "6363": "Agua",
    "6364": "Teléfono e internet",
    "6371": "Publicidad y publicaciones",
    "6391": "Otros servicios prestados por terceros",
    "6511": "Seguros",
    "6561": "Suministros diversos",
}

MEDIOS_PAGO_BANCARIOS = ("001", "003", "005", "006")
BANCOS_PERU = ("BCP", "BBVA", "INTERBANK", "SCOTIABANK")


def build_valid_ruc(prefix10: str) -> str:
    """Calcula el dígito verificador SUNAT (módulo 11) para un RUC de 11 dígitos."""
    if len(prefix10) != 10 or not prefix10.isdigit():
        raise ValueError(f"Se esperaba un prefijo numérico de 10 dígitos: {prefix10!r}")
    weights = (5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
    total = sum(int(digit) * weight for digit, weight in zip(prefix10, weights))
    remainder = 11 - (total % 11)
    check_digit = 0 if remainder == 10 else (1 if remainder == 11 else remainder)
    return f"{prefix10}{check_digit}"


@dataclass(frozen=True)
class CompanyProfile:
    company_ruc: str
    razon_social: str
    rubro: str
    regimen_tributario: str
    banco: str
    numero_cuenta: str


@dataclass(frozen=True)
class PurchaseTemplate:
    cuenta_pcge: str
    weight: int
    amount_range: tuple[float, float]
    tipo_cp: str
    serie: str
    igv_rate: float
    items: tuple[str, ...]
    allow_usd: bool = False


@dataclass(frozen=True)
class SupplierSpec:
    ruc: str
    razon_social: str
    rules_by_rubro: dict[str, tuple[PurchaseTemplate, ...]]


COMPANIES: tuple[CompanyProfile, ...] = (
    CompanyProfile(
        company_ruc=build_valid_ruc("2060451289"),
        razon_social="FERRETERIA Y MATERIALES EL CONSTRUCTOR S.A.C.",
        rubro="COMERCIO_FERRETERIA",
        regimen_tributario="REGIMEN_GENERAL",
        banco="BCP",
        numero_cuenta="191-2458910-0-45",
    ),
    CompanyProfile(
        company_ruc=build_valid_ruc("2060893412"),
        razon_social="ANDINA ESTRATEGIA & CONSULTORIA S.A.C.",
        rubro="CONSULTORA",
        regimen_tributario="MYPE_TRIBUTARIO",
        banco="BBVA",
        numero_cuenta="0011-0185-0100045218",
    ),
    CompanyProfile(
        company_ruc=build_valid_ruc("2060337845"),
        razon_social="SABORES DEL PERU GASTRONOMIA S.A.C.",
        rubro="RESTAURANTE",
        regimen_tributario="MYPE_TRIBUTARIO",
        banco="INTERBANK",
        numero_cuenta="200-3004125890",
    ),
)


SUPPLIERS: tuple[SupplierSpec, ...] = (
    # --- Proveedores compartidos multi-rubro (clave para validar contexto por empresa) ---
    SupplierSpec(
        ruc=build_valid_ruc("2038923072"),
        razon_social="SODIMAC PERU S.A.",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=95,
                    amount_range=(380.0, 2900.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Cemento Portland Tipo I 42.5 kg bolsa x 40 unidades",
                        "Fierro corrugado 1/2 pulgada por 9 metros paquete",
                        "Tubo PVC desague 4 pulgadas por 3 metros lote",
                        "Pintura latex satinado blanco balde 4 litros",
                        "Taladro percutor industrial 750W caja",
                        "Cerradura sobreponer acero inoxidable puerta",
                        "Cable electrico THW 14 AWG rollo 100 metros",
                        "Juego llaves mixtas cromo vanadio 12 piezas",
                        "Porcelanato gris rectificado 60x60 caja",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=8,
                    amount_range=(150.0, 620.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Servicio mantenimiento estanteria metalica almacen",
                        "Reparacion luminaria LED exhibidor tienda",
                    ),
                ),
            ),
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=20,
                    amount_range=(160.0, 890.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Pintura y rodillo mantenimiento sala de reuniones oficina",
                        "Repuesto cerradura chapa puerta principal oficina",
                        "Luminaria panel LED empotrable reparacion techo oficina",
                        "Silicona estructural y sellador reparacion mampara vidrio",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=22,
                    amount_range=(65.0, 390.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Extension electrica supresor de picos 6 tomas oficina",
                        "Focos LED luz fria 12W paquete para oficinas",
                        "Cinta aislante, pilas alcalinas y precintos archivo",
                        "Organizador plastico apilable escritorio administrativo",
                    ),
                ),
            ),
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=22,
                    amount_range=(180.0, 980.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Repuesto trampa de grasa y tuberia PVC cocina",
                        "Pintura epoxica lavable pared area preparacion cocina",
                        "Reparacion griferia industrial lavadero cocina",
                        "Filtro y accesorios mantenimiento campana extractora",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=18,
                    amount_range=(75.0, 410.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Escobas industriales, jalador de agua y baldes cocina",
                        "Focos LED calidos salon comedor y barra",
                        "Candados de seguridad para almacen de insumos",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2053655785"),
        razon_social="HOMECENTERS PERUANOS S.A. (PROMART)",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=75,
                    amount_range=(350.0, 2650.0),
                    tipo_cp="01",
                    serie="F002",
                    igv_rate=0.18,
                    items=(
                        "Plancha drywall standard 1.22x2.44 paquete",
                        "Ceramico piso antideslizante 45x45 caja",
                        "Llave termomagnetica bifasica 32A tablero",
                        "Manguera reforzada jardin 1/2 pulgada por 25 metros",
                        "Bisagra cazoleta acero inoxidable caja x 20",
                        "Disco corte diamante 4.5 pulgadas paquete",
                    ),
                ),
            ),
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=16,
                    amount_range=(140.0, 780.0),
                    tipo_cp="01",
                    serie="F002",
                    igv_rate=0.18,
                    items=(
                        "Repuestos gasfiteria y valvula bano oficina",
                        "Materiales arreglo zocalo y tomacorriente sala juntas",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=18,
                    amount_range=(60.0, 360.0),
                    tipo_cp="01",
                    serie="F002",
                    igv_rate=0.18,
                    items=(
                        "Cajas organizadoras archivo y cinta embalaje",
                        "Focos LED y alargador electrico escritorios",
                    ),
                ),
            ),
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=16,
                    amount_range=(170.0, 860.0),
                    tipo_cp="01",
                    serie="F002",
                    igv_rate=0.18,
                    items=(
                        "Ceramico blanco pared y fragua reparacion cocina",
                        "Valvula check y accesorios tuberia desague cocina",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=16,
                    amount_range=(70.0, 390.0),
                    tipo_cp="01",
                    serie="F002",
                    igv_rate=0.18,
                    items=(
                        "Contenedores hermeticos almacenamiento cocina",
                        "Escobillas, recogedores y guantes limpieza salon",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2051284491"),
        razon_social="FERRETERIA DISTRIBUIDORA CENTRAL LIMA S.A.C.",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=95,
                    amount_range=(420.0, 3100.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Clavos acero con cabeza 3 pulgadas caja 25 kilogramos",
                        "Tornillos drywall autoperforantes negro millar",
                        "Alambre negro recocido N16 rollo 50 kilogramos",
                        "Valvula esferica bronce pesada 1/2 pulgada caja",
                        "Thinner acrilico refinado galonera caja x 4",
                        "Lija al agua grano 120 pliegos paquete x 50",
                    ),
                ),
            ),
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=18,
                    amount_range=(110.0, 620.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Reparacion bisagra y cerradura puerta gerencia",
                        "Tarugos, pernos y cemento contacto reparacion piso oficina",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=18,
                    amount_range=(55.0, 290.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Herramientas menores mantenimiento oficina desarmadores",
                        "Cinta embalaje, teflon y focos LED oficina",
                    ),
                ),
            ),
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=16,
                    amount_range=(130.0, 710.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Manguera gas alta presion y abrazaderas cocina industrial",
                        "Reparacion bisagra puerta camara frigorifica",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=15,
                    amount_range=(60.0, 320.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Candado acero seguridad almacen y guantes nitrilo",
                        "Focos LED y pilas balanza digital cocina",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2049209231"),
        razon_social="MAKRO SUPERMAYORISTA S.A.",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6021",
                    weight=100,
                    amount_range=(420.0, 3200.0),
                    tipo_cp="01",
                    serie="F010",
                    igv_rate=0.18,
                    items=(
                        "Arroz superior extra saco 50 kilogramos cocina",
                        "Aceite vegetal comestible bidon 20 litros",
                        "Pollo entero fresco eviscerado jabas",
                        "Lomo fino vacuno enfriado cortes kilogramos",
                        "Queso mozzarella barra 5 kilogramos cocina",
                        "Harina pastelera preparada saco 25 kilogramos",
                        "Leche evaporada entera caja x 48 latas",
                        "Azucar rubia domestica saco 50 kilogramos",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6031",
                    weight=32,
                    amount_range=(150.0, 840.0),
                    tipo_cp="01",
                    serie="F010",
                    igv_rate=0.18,
                    items=(
                        "Envases taper biodegradable 1000ml paquete x 100",
                        "Servilletas interfoliadas mesa caja x 24 paquetes",
                        "Papel film PVC grado alimenticio rollo 300 metros",
                        "Bolsas polipropileno delivery paquete x 500",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=22,
                    amount_range=(110.0, 520.0),
                    tipo_cp="01",
                    serie="F010",
                    igv_rate=0.18,
                    items=(
                        "Detergente industrial granulado bolsa 15 kilogramos limpieza",
                        "Lejia desinfectante concentrada galonera 5 litros",
                        "Papel toalla bobina institucional paquete x 6",
                    ),
                ),
            ),
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=32,
                    amount_range=(95.0, 540.0),
                    tipo_cp="01",
                    serie="F010",
                    igv_rate=0.18,
                    items=(
                        "Cafe tostado molido y azucar cafeteria oficina",
                        "Bidones agua de mesa y vasos descartables reuniones",
                        "Papel higienico y papel toalla institucional bano oficina",
                        "Detergente liquido, alcohol y desinfectante limpieza oficina",
                    ),
                ),
            ),
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=28,
                    amount_range=(90.0, 490.0),
                    tipo_cp="01",
                    serie="F010",
                    igv_rate=0.18,
                    items=(
                        "Agua embotellada personal almacen y despacho",
                        "Articulos limpieza piso, detergente y desinfectante tienda",
                        "Cafe soluble y azucar comedor trabajadores",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010007097"),
        razon_social="SUPERMERCADOS PERUANOS S.A. (PLAZA VEA)",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6021",
                    weight=55,
                    amount_range=(180.0, 1450.0),
                    tipo_cp="01",
                    serie="F004",
                    igv_rate=0.18,
                    items=(
                        "Crema de leche, mantequilla y quesos frescos cocina",
                        "Especias, vinagre balsamico y salsas cocina",
                        "Frutas seleccionadas maracuya, fresas y limones barra",
                    ),
                ),
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=28,
                    amount_range=(220.0, 1380.0),
                    tipo_cp="01",
                    serie="F004",
                    igv_rate=0.18,
                    items=(
                        "Bebidas gaseosas y aguas minerales botella para venta salon",
                        "Jugos envasados y bebidas rehidratantes para reventa",
                    ),
                ),
            ),
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=22,
                    amount_range=(75.0, 420.0),
                    tipo_cp="01",
                    serie="F004",
                    igv_rate=0.18,
                    items=(
                        "Insumos cafeteria infusiones y galletas sala directorio",
                        "Productos limpieza y ambientadores oficina",
                    ),
                ),
            ),
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=18,
                    amount_range=(70.0, 380.0),
                    tipo_cp="01",
                    serie="F004",
                    igv_rate=0.18,
                    items=(
                        "Utiles aseo tienda, trapeadores y desinfectante",
                        "Agua de mesa bidon personal ventas",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010004918"),
        razon_social="TAI LOY S.A.",
        rules_by_rubro={
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=58,
                    amount_range=(120.0, 960.0),
                    tipo_cp="01",
                    serie="F005",
                    igv_rate=0.18,
                    items=(
                        "Papel bond A4 75gr caja por 5 millares oficina",
                        "Toner original impresora laser multifuncional",
                        "Archivadores palanca lomo ancho caja x 12",
                        "Lapiceros, plumones pizarra acrilica y notas adhesivas",
                        "Folders manila, micas A4 y sobres manila archivo",
                    ),
                ),
            ),
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=24,
                    amount_range=(85.0, 470.0),
                    tipo_cp="01",
                    serie="F005",
                    igv_rate=0.18,
                    items=(
                        "Rollos papel termico 80mm boletas y facturas POS",
                        "Plumones indelebles, etiquetas precio y cinta embalaje",
                        "Cuadernos control inventario almacen y lapiceros",
                    ),
                ),
            ),
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=24,
                    amount_range=(75.0, 410.0),
                    tipo_cp="01",
                    serie="F005",
                    igv_rate=0.18,
                    items=(
                        "Rollos termicos impresora comandas cocina y caja",
                        "Lapiceros atencion mozos y talonarios comandas",
                        "Micas portamenus y papel bond administracion",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2021233137"),
        razon_social="CORPORACION DELTRON S.A.",
        rules_by_rubro={
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=28,
                    amount_range=(160.0, 1100.0),
                    tipo_cp="01",
                    serie="F003",
                    igv_rate=0.18,
                    items=(
                        "Mouse inalambrico ergonomico, teclado USB y cables HDMI",
                        "Memoria USB 64GB y adaptador multipuerto USB-C",
                        "Audifonos diadema USB videoconferencias equipo",
                    ),
                    allow_usd=True,
                ),
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=18,
                    amount_range=(280.0, 1450.0),
                    tipo_cp="01",
                    serie="F003",
                    igv_rate=0.18,
                    items=(
                        "Repuesto unidad SSD y memoria RAM mantenimiento laptop",
                        "Bateria reemplazo UPS y fuente poder servidor oficina",
                    ),
                    allow_usd=True,
                ),
            ),
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=14,
                    amount_range=(140.0, 760.0),
                    tipo_cp="01",
                    serie="F003",
                    igv_rate=0.18,
                    items=(
                        "Lector codigo de barras laser USB caja registradora",
                        "Tintas impresora sistema continuo y cable red UTP",
                    ),
                ),
            ),
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6561",
                    weight=12,
                    amount_range=(150.0, 790.0),
                    tipo_cp="01",
                    serie="F003",
                    igv_rate=0.18,
                    items=(
                        "Impresora termica Ethernet comandas cocina",
                        "Soporte tablet caja y cableado red salon",
                    ),
                ),
            ),
        },
    ),
    # --- Servicios básicos, logística, asesoría, alquiler, seguros, publicidad ---
    SupplierSpec(
        ruc=build_valid_ruc("2033189800"),
        razon_social="LUZ DEL SUR S.A.A.",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6361",
                    weight=16,
                    amount_range=(320.0, 1850.0)
                    if rubro == "RESTAURANTE"
                    else (210.0, 980.0),
                    tipo_cp="14",
                    serie="S001",
                    igv_rate=0.18,
                    items=(
                        "Servicio suministro energia electrica mes corriente",
                        "Consumo electricidad tarifa comercial BT5B recibo mensual",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010015235"),
        razon_social="SERVICIO DE AGUA POTABLE Y ALCANTARILLADO DE LIMA - SEDAPAL",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6363",
                    weight=14,
                    amount_range=(140.0, 780.0)
                    if rubro == "RESTAURANTE"
                    else (75.0, 290.0),
                    tipo_cp="14",
                    serie="S002",
                    igv_rate=0.18,
                    items=(
                        "Servicio agua potable y alcantarillado periodo mensual",
                        "Consumo agua potable medidor comercial recibo mensual",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2046753402"),
        razon_social="AMERICA MOVIL PERU S.A.C. (CLARO)",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6364",
                    weight=22,
                    amount_range=(180.0, 890.0)
                    if rubro == "CONSULTORA"
                    else (130.0, 520.0),
                    tipo_cp="14",
                    serie="S003",
                    igv_rate=0.18,
                    items=(
                        "Servicio internet fibra optica empresarial mensual",
                        "Plan telefonia movil corporativa y datos periodo mensual",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010068681"),
        razon_social="OLVA COURIER S.A.C.",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6311",
                    weight=24,
                    amount_range=(80.0, 690.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Servicio transporte y envio encomienda repuestos provincia",
                        "Flete courier despacho paquetes ferreteria clientes",
                    ),
                ),
            ),
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6311",
                    weight=24,
                    amount_range=(35.0, 280.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Servicio mensajeria entrega contratos y expedientes",
                        "Envio courier documentacion licitacion clientes",
                    ),
                ),
            ),
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6311",
                    weight=18,
                    amount_range=(45.0, 340.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Servicio traslado encomienda insumos regionales cocina",
                        "Courier envio muestras y documentacion proveedores",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010004195"),
        razon_social="RIMAC SEGUROS Y REASEGUROS",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6511",
                    weight=14,
                    amount_range=(280.0, 1450.0),
                    tipo_cp="01",
                    serie="F012",
                    igv_rate=0.18,
                    items=(
                        "Poliza seguro SCTR salud y pension trabajadores mensual",
                        "Seguro multiriesgo incendio y robo local comercial",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2050741298"),
        razon_social="INMOBILIARIA PARQUE CENTRAL S.A.C.",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6352",
                    weight=16,
                    amount_range=(2200.0, 4800.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Alquiler mensual local comercial y almacen segun contrato",
                        "Arrendamiento oficina administrativa piso 4 periodo mensual",
                    )
                    if rubro != "CONSULTORA"
                    else (
                        "Alquiler oficina administrativa piso 6 periodo mensual",
                        "Arrendamiento local consultora y estacionamientos mes",
                    ),
                    allow_usd=True,
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2054198204"),
        razon_social="ESTUDIO CONTABLE & TRIBUTARIO VARGAS S.A.C.",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6323",
                    weight=26 if rubro == "CONSULTORA" else 16,
                    amount_range=(850.0, 2400.0),
                    tipo_cp="01",
                    serie="E001",
                    igv_rate=0.18,
                    items=(
                        "Servicio asesoria contable mensual y declaraciones SUNAT SIRE",
                        "Auditoria tributaria preventiva y revision libros electronicos",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2055231947"),
        razon_social="ESTUDIO JURIDICO QUISPE & ASOCIADOS S.C.R.L.",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6322",
                    weight=30 if rubro == "CONSULTORA" else 12,
                    amount_range=(750.0, 2600.0),
                    tipo_cp="01",
                    serie="E001",
                    igv_rate=0.18,
                    items=(
                        "Asesoria legal laboral, contratos y cumplimiento normativo",
                        "Patrocinio y absolucion consultas legales societarias",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2060194827"),
        razon_social="SOLUCIONES INTEGRALES DE MANTENIMIENTO PERU S.A.C.",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6343",
                    weight=22,
                    amount_range=(290.0, 1650.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Servicio mantenimiento preventivo equipo aire acondicionado",
                        "Reparacion sistema electrico tablero y pozo a tierra",
                        "Mantenimiento correctivo puerta enrollable y chapa seguridad",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2060582193"),
        razon_social="AGENCIA CREATIVA IMPULSO DIGITAL S.A.C.",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6371",
                    weight=26 if rubro in ("CONSULTORA", "RESTAURANTE") else 16,
                    amount_range=(350.0, 1950.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Servicio gestion campana publicidad digital redes sociales",
                        "Diseno e impresion material publicitario y folleteria",
                        "Produccion contenido promocional y pauta comercial mes",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2034119821"),
        razon_social="NUBEFACT & POS SOLUCIONES S.A.C.",
        rules_by_rubro={
            rubro: (
                PurchaseTemplate(
                    cuenta_pcge="6391",
                    weight=28 if rubro == "CONSULTORA" else 20,
                    amount_range=(120.0, 790.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Suscripcion plataforma facturacion electronica OSE mensual",
                        "Servicio soporte sistema punto de venta POS y pasarela",
                        "Licencia software gestion comercial y respaldo nube",
                    ),
                ),
            )
            for rubro in ("COMERCIO_FERRETERIA", "CONSULTORA", "RESTAURANTE")
        },
    ),
    # --- Proveedores específicos por rubro ---
    SupplierSpec(
        ruc=build_valid_ruc("2037014699"),
        razon_social="CORPORACION ACEROS AREQUIPA S.A.",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=95,
                    amount_range=(1200.0, 6800.0),
                    tipo_cp="01",
                    serie="F010",
                    igv_rate=0.18,
                    items=(
                        "Fierro corrugado ASTM A615 1/2 pulgada x 9m paquete",
                        "Angulo estructural acero 1x1x1/8 x 6 metros lote",
                        "Platina acero laminado y alambre negro N8 rollos",
                        "Malla electrosoldada 6mm 2.40x6.00m planchas",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010013739"),
        razon_social="UNACEM PERU S.A.",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=90,
                    amount_range=(1100.0, 5600.0),
                    tipo_cp="01",
                    serie="F020",
                    igv_rate=0.18,
                    items=(
                        "Cemento Sol Portland Tipo I 42.5kg pallet x 80 bolsas",
                        "Cemento Andino Ultra HS antisalitre 42.5kg lote",
                        "Mortero seco embolsado 40kg para tarrajeo pallet",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010002837"),
        razon_social="MEXICHEM PERU S.A. (PAVCO WAVIN)",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=75,
                    amount_range=(680.0, 3900.0),
                    tipo_cp="01",
                    serie="F003",
                    igv_rate=0.18,
                    items=(
                        "Tuberia PVC agua fria roscada 1/2 pulgada x 5m paquete",
                        "Codos, tees y reducciones PVC desague caja surtida",
                        "Pegamento PVC dorado lata 1/4 galon caja x 12",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010007372"),
        razon_social="CPPQ S.A. (PINTURAS VENCEDOR)",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=65,
                    amount_range=(550.0, 3200.0),
                    tipo_cp="01",
                    serie="F002",
                    igv_rate=0.18,
                    items=(
                        "Pintura latex Supermate blanco galones caja x 4",
                        "Esmalte sintetico brillante negro y rojo galonera",
                        "Imprimante blanco para muros balde 4 galones",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2051948321"),
        razon_social="TRANSPORTES CARGO SUR S.A.C.",
        rules_by_rubro={
            "COMERCIO_FERRETERIA": (
                PurchaseTemplate(
                    cuenta_pcge="6311",
                    weight=28,
                    amount_range=(280.0, 1400.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Servicio flete transporte mercaderia planta a almacen",
                        "Transporte carga pesada fierro y cemento Lima Sur",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("1042187349"),
        razon_social="MENDOZA RUIZ LUIS ALBERTO",
        rules_by_rubro={
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6321",
                    weight=65,
                    amount_range=(900.0, 3800.0),
                    tipo_cp="02",
                    serie="E001",
                    igv_rate=0.0,
                    items=(
                        "Honorarios consultoria especializada modelamiento financiero proyecto",
                        "Servicio asesoria estrategia comercial y KPIs directorio",
                        "Elaboracion diagnostico procesos y arquitectura operativa",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("1045892310"),
        razon_social="TORRES SALAZAR MARIA ELENA",
        rules_by_rubro={
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6321",
                    weight=58,
                    amount_range=(850.0, 3400.0),
                    tipo_cp="02",
                    serie="E001",
                    igv_rate=0.0,
                    items=(
                        "Honorarios consultoria transformacion digital y gestion cambio",
                        "Dictado taller capacitacion ejecutiva equipo gerencial",
                        "Consultoria analisis datos y automatizacion reportes",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2060941283"),
        razon_social="DATACLOUD LATAM S.A.C.",
        rules_by_rubro={
            "CONSULTORA": (
                PurchaseTemplate(
                    cuenta_pcge="6391",
                    weight=50,
                    amount_range=(320.0, 1950.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Suscripcion licencias cloud BI y almacenamiento corporativo",
                        "Servicio servidor virtual VPS y base datos analitica mes",
                        "Licenciamiento suite colaboracion y correo empresarial",
                    ),
                    allow_usd=True,
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010015430"),
        razon_social="SAN FERNANDO S.A.",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6021",
                    weight=75,
                    amount_range=(450.0, 2900.0),
                    tipo_cp="01",
                    serie="F008",
                    igv_rate=0.18,
                    items=(
                        "Pechuga de pollo fresca sin hueso cajas kilogramos",
                        "Pierna con encuentro y alitas frescas cocina",
                        "Pavita trozada y embutidos seleccionados parrilla",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010005523"),
        razon_social="ALICORP S.A.A.",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6021",
                    weight=70,
                    amount_range=(380.0, 2600.0),
                    tipo_cp="01",
                    serie="F015",
                    igv_rate=0.18,
                    items=(
                        "Aceite vegetal Primor cocina industrial bidon 20L",
                        "Fideos tallarin, spaghetti y harinas saco cocina",
                        "Salsa soya, mayonesa foodservice y margarina industrial",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2054829104"),
        razon_social="DISTRIBUIDORA AGROPECUARIA SANTA ANITA S.A.C.",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6021",
                    weight=70,
                    amount_range=(260.0, 1850.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.0,
                    items=(
                        "Cebolla roja, tomate italiano y limon fresco jabas",
                        "Papa amarilla, camote y yuca seleccionada sacos",
                        "Aji amarillo, rocoto, culantro y verduras frescas cocina",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010011361"),
        razon_social="UNION DE CERVECERIAS PERUANAS BACKUS Y JOHNSTON S.A.A.",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6011",
                    weight=55,
                    amount_range=(450.0, 2850.0),
                    tipo_cp="01",
                    serie="F030",
                    igv_rate=0.18,
                    items=(
                        "Cerveza Pilsen y Cusquena botella 620ml cajas para venta",
                        "Agua San Mateo y gaseosa Guarana botellas reventa salon",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2060219834"),
        razon_social="ECOPACK ENVASES BIODEGRADABLES S.A.C.",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6031",
                    weight=48,
                    amount_range=(220.0, 1280.0),
                    tipo_cp="01",
                    serie="F001",
                    igv_rate=0.18,
                    items=(
                        "Envases bagazo cana azucar con tapa para delivery x 200",
                        "Bolsas papel kraft asas reforzadas impresion logo",
                        "Vasos descartables biodegradables y cubiertos madera",
                    ),
                ),
            ),
        },
    ),
    SupplierSpec(
        ruc=build_valid_ruc("2010017645"),
        razon_social="SOLGAS S.A.",
        rules_by_rubro={
            "RESTAURANTE": (
                PurchaseTemplate(
                    cuenta_pcge="6032",
                    weight=36,
                    amount_range=(260.0, 1350.0),
                    tipo_cp="01",
                    serie="F007",
                    igv_rate=0.18,
                    items=(
                        "Recarga balon gas GLP industrial 45 kilogramos cocina",
                        "Suministro gas licuado GLP cilindros area parrilla",
                    ),
                ),
            ),
        },
    ),
)

ABBREVIATIONS: dict[str, tuple[str, ...]] = {
    "servicio": ("SERV.", "SRV", "SVCIO"),
    "mantenimiento": ("MANT.", "MTTO", "MANTENIM."),
    "reparacion": ("REP.", "REPARAC."),
    "kilogramos": ("KG", "KGS"),
    "litros": ("LT", "LTS"),
    "metros": ("MT", "MTS"),
    "pulgadas": ("PULG", "PLG"),
    "pulgada": ("PULG", '"'),
    "paquete": ("PAQ", "PQT"),
    "unidades": ("UND", "U."),
    "oficina": ("OFIC.", "OF."),
    "administrativo": ("ADM.", "ADMIN"),
    "electrico": ("ELECT.", "ELEC"),
    "industrial": ("IND.", "INDUST."),
    "almacen": ("ALM.", "ALMAC."),
    "mensual": ("MENS.", "MES"),
    "comercial": ("COMERC.", "COM."),
    "limpieza": ("LIMP.", "ASEO"),
    "seguridad": ("SEG.", "SEGUR."),
    "bolsa": ("BLS", "BL"),
    "caja": ("CJA", "CJ"),
    "botella": ("BOT.", "BT"),
    "botellas": ("BOTS.", "BTS"),
}


def _apply_typo(word: str, rng: random.Random) -> str:
    """Introduce un error de tipeo realista en español para simular captura/OCR."""
    if len(word) < 5 or not word.isalpha():
        return word
    strategy = rng.choice(("swap", "drop", "double", "phonetic"))
    if strategy == "swap":
        idx = rng.randint(1, len(word) - 2)
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    if strategy == "drop":
        idx = rng.randint(1, len(word) - 2)
        return word[:idx] + word[idx + 1 :]
    if strategy == "double":
        idx = rng.randint(1, len(word) - 2)
        return word[:idx] + word[idx] + word[idx:]
    lower = word.lower()
    for src, dst in (("b", "v"), ("v", "b"), ("s", "c"), ("c", "s"), ("ll", "y")):
        if src in lower[1:]:
            pos = lower.find(src, 1)
            repl = dst.upper() if word[pos].isupper() else dst
            return word[:pos] + repl + word[pos + len(src) :]
    return word


def inject_glosa_noise(clean_text: str, rng: random.Random, fecha: date) -> str:
    """Aplica ruido realista en ``glosa_items`` (abreviaturas, mayúsculas, typos)."""
    tokens = clean_text.split()
    noisy_tokens: list[str] = []

    for token in tokens:
        stripped = token.strip(",.;:")
        punct = token[len(stripped) :]
        key = stripped.lower()
        if key in ABBREVIATIONS and rng.random() < 0.55:
            replacement = rng.choice(ABBREVIATIONS[key])
            noisy_tokens.append(f"{replacement}{punct}")
        else:
            noisy_tokens.append(token)

    # Error de tipeo en 1 palabra aleatoria (~32% de comprobantes)
    if rng.random() < 0.32 and noisy_tokens:
        candidate_indices = [
            i
            for i, tok in enumerate(noisy_tokens)
            if len(tok) >= 5 and tok.isalpha()
        ]
        if candidate_indices:
            target_idx = rng.choice(candidate_indices)
            noisy_tokens[target_idx] = _apply_typo(noisy_tokens[target_idx], rng)

    text = " ".join(noisy_tokens)

    # Sufijos/referencias de guías, órdenes de compra o códigos internos (~42%)
    if rng.random() < 0.42:
        ref_kind = rng.choice(
            (
                f"S/G OC-2026-{rng.randint(10, 899):04d}",
                f"GR T001-{rng.randint(100, 9999):04d}",
                f"COD.{rng.randint(1000, 9999)}",
                f"PER.{fecha.month:02d}/2026",
                f"REF.SUC-{rng.randint(1, 3)}",
            )
        )
        sep = rng.choice((" - ", " / ", " "))
        text = f"{text}{sep}{ref_kind}"

    # Variación de mayúsculas / minúsculas
    case_roll = rng.random()
    if case_roll < 0.55:
        return text.upper()
    if case_roll < 0.78:
        return text.lower()
    return text.title()


def _random_date_2026(rng: random.Random) -> date:
    start = date(2026, 1, 1)
    return start + timedelta(days=rng.randint(0, 364))


def _weighted_rules_for_rubro(
    rubro: str,
) -> tuple[list[tuple[SupplierSpec, PurchaseTemplate]], list[int]]:
    pairs: list[tuple[SupplierSpec, PurchaseTemplate]] = []
    weights: list[int] = []
    for supplier in SUPPLIERS:
        rules = supplier.rules_by_rubro.get(rubro, ())
        for rule in rules:
            pairs.append((supplier, rule))
            weights.append(rule.weight)
    return pairs, weights


def _allocate_numero(
    rng: random.Random,
    seen_keys: set[tuple[str, str, str, str, str]],
    company_ruc: str,
    ruc_proveedor: str,
    tipo_cp: str,
    serie: str,
    counters: dict[tuple[str, str, str, str], int],
) -> str:
    counter_key = (company_ruc, ruc_proveedor, tipo_cp, serie)
    next_num = counters.get(counter_key, rng.randint(100, 5000))
    while True:
        next_num += rng.randint(1, 7)
        numero = f"{next_num:08d}"
        full_key = (company_ruc, ruc_proveedor, tipo_cp, serie, numero)
        if full_key not in seen_keys:
            counters[counter_key] = next_num
            seen_keys.add(full_key)
            return numero


def _allocate_duplicate_key(
    orig: dict[str, Any],
    seen_keys: set[tuple[str, str, str, str, str]],
    rng: random.Random,
) -> tuple[str, str]:
    """Genera una variación de serie o numero para simular un comprobante duplicado
    respetando la restricción UNIQUE(company_ruc, ruc_proveedor, tipo_cp, serie, numero).
    """
    company_ruc = orig["company_ruc"]
    ruc_proveedor = orig["ruc_proveedor"]
    tipo_cp = orig["tipo_cp"]
    serie = orig["serie"]
    numero = orig["numero"]

    candidates: list[tuple[str, str]] = []
    stripped_num = numero.lstrip("0") or "0"
    if stripped_num != numero:
        candidates.append((serie, stripped_num))

    if serie.startswith("F00") and len(serie) == 4:
        candidates.append((f"F0{serie[3]}", numero))
        candidates.append((f"FE0{serie[3]}", numero))
    elif serie.startswith("S00") and len(serie) == 4:
        candidates.append((f"S0{serie[3]}", numero))
    elif serie.startswith("E00") and len(serie) == 4:
        candidates.append((f"E0{serie[3]}", numero))

    next_consecutive = f"{int(stripped_num) + 1:08d}" if stripped_num.isdigit() else f"{numero}-2"
    candidates.append((serie, next_consecutive))
    candidates.append((serie, f"{numero}-DUP"))

    rng.shuffle(candidates)
    for cand_serie, cand_numero in candidates:
        key = (company_ruc, ruc_proveedor, tipo_cp, cand_serie, cand_numero)
        if key not in seen_keys:
            seen_keys.add(key)
            return cand_serie, cand_numero

    raise RuntimeError("No se pudo asignar una clave única para el registro duplicado.")


def generate_synthetic_dataset(
    total_purchases: int = 3000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construye compras sintéticas (2026) y movimientos bancarios asociados."""
    if total_purchases % len(COMPANIES) != 0:
        raise ValueError(
            f"total_purchases ({total_purchases}) debe ser divisible entre {len(COMPANIES)} empresas."
        )

    rng = random.Random(seed)
    per_company = total_purchases // len(COMPANIES)
    anomalies_per_company = round(per_company * 0.03)
    each_anomaly = anomalies_per_company // 3
    rem_anomaly = anomalies_per_company - 3 * each_anomaly
    n_monto_5x = each_anomaly + (1 if rem_anomaly > 0 else 0)
    n_sin_banc = each_anomaly + (1 if rem_anomaly > 1 else 0)
    n_duplicados = each_anomaly
    n_normales = per_company - (n_monto_5x + n_sin_banc + n_duplicados)

    seen_keys: set[tuple[str, str, str, str, str]] = set()
    seen_normal_signatures: set[tuple[str, str, str, float]] = set()
    counters: dict[tuple[str, str, str, str], int] = {}

    all_purchases: list[dict[str, Any]] = []
    all_bank_txs: list[dict[str, Any]] = []
    bank_op_counter = 100000

    for company in COMPANIES:
        pairs, weights = _weighted_rules_for_rubro(company.rubro)
        normal_rows_company: list[dict[str, Any]] = []

        def make_purchase(
            supplier: SupplierSpec,
            rule: PurchaseTemplate,
            base_imponible: float,
            fecha: date,
            *,
            medio_pago: str,
            bancarizado: int,
            is_anomaly: int,
            anomaly_type: str | None,
            moneda: str = "PEN",
            tipo_cambio: float = 1.0,
            glosa_override: str | None = None,
            serie_override: str | None = None,
            numero_override: str | None = None,
        ) -> dict[str, Any]:
            serie = serie_override or rule.serie
            if numero_override is not None:
                numero = numero_override
            else:
                numero = _allocate_numero(
                    rng,
                    seen_keys,
                    company.company_ruc,
                    supplier.ruc,
                    rule.tipo_cp,
                    serie,
                    counters,
                )

            base_val = round(base_imponible, 2)
            igv_val = round(base_val * rule.igv_rate, 2)
            total_val = round(base_val + igv_val, 2)
            fecha_venc = fecha + timedelta(days=rng.choice((0, 15, 30)))
            glosa = glosa_override or inject_glosa_noise(
                rng.choice(rule.items), rng, fecha
            )

            return {
                "company_ruc": company.company_ruc,
                "rubro": company.rubro,
                "periodo": fecha.strftime("%Y%m"),
                "fecha_emision": fecha.isoformat(),
                "fecha_vencimiento": fecha_venc.isoformat(),
                "tipo_cp": rule.tipo_cp,
                "serie": serie,
                "numero": numero,
                "ruc_proveedor": supplier.ruc,
                "razon_social_proveedor": supplier.razon_social,
                "moneda": moneda,
                "tipo_cambio": tipo_cambio,
                "base_imponible": base_val,
                "igv": igv_val,
                "otros_tributos": 0.0,
                "total_cp": total_val,
                "glosa_items": glosa,
                "medio_pago": medio_pago,
                "bancarizado": bancarizado,
                "cuenta_gasto_sugerida": None,
                "confianza_modelo": None,
                "cuenta_gasto_final": rule.cuenta_pcge,
                "estado_conciliacion": "PENDIENTE",
                "is_anomaly": is_anomaly,
                "anomaly_type": anomaly_type,
            }

        # 1) Compras normales
        for _ in range(n_normales):
            supplier, rule = rng.choices(pairs, weights=weights, k=1)[0]
            while True:
                fecha = _random_date_2026(rng)
                moneda = "USD" if (rule.allow_usd and rng.random() < 0.25) else "PEN"
                tipo_cambio = round(rng.uniform(3.68, 3.82), 3) if moneda == "USD" else 1.0
                low, high = rule.amount_range
                base_pen = rng.uniform(low, high)
                base_amt = round(base_pen / tipo_cambio, 2) if moneda == "USD" else round(base_pen, 2)
                est_total_pen = round(base_amt * (1.0 + rule.igv_rate) * tipo_cambio, 2)
                sig = (company.company_ruc, supplier.ruc, fecha.isoformat(), est_total_pen)
                if sig not in seen_normal_signatures:
                    seen_normal_signatures.add(sig)
                    break

            total_est = round(base_amt * (1.0 + rule.igv_rate), 2)
            total_pen_equiv = total_est * tipo_cambio
            if total_pen_equiv > 1800.0 or moneda == "USD":
                medio_pago = rng.choice(MEDIOS_PAGO_BANCARIOS)
                bancarizado = 1
            elif rng.random() < 0.72:
                medio_pago = rng.choice(MEDIOS_PAGO_BANCARIOS)
                bancarizado = 1
            else:
                medio_pago = "008"
                bancarizado = 0

            row = make_purchase(
                supplier,
                rule,
                base_amt,
                fecha,
                medio_pago=medio_pago,
                bancarizado=bancarizado,
                is_anomaly=0,
                anomaly_type=None,
                moneda=moneda,
                tipo_cambio=tipo_cambio,
            )
            normal_rows_company.append(row)
            all_purchases.append(row)

        # 2) Anomalía tipo MONTO_5X (monto ~5x sobre rango normal, en PEN y bancarizado)
        for _ in range(n_monto_5x):
            supplier, rule = rng.choices(pairs, weights=weights, k=1)[0]
            low, high = rule.amount_range
            typical_base = rng.uniform(max(low, high * 0.65), high)
            inflated_base = round(typical_base * rng.uniform(4.8, 5.4), 2)
            fecha = _random_date_2026(rng)
            row = make_purchase(
                supplier,
                rule,
                inflated_base,
                fecha,
                medio_pago=rng.choice(("001", "003")),
                bancarizado=1,
                is_anomaly=1,
                anomaly_type="MONTO_5X",
            )
            all_purchases.append(row)

        # 3) Anomalía tipo SIN_BANCARIZACION (compras > S/ 2,000 en efectivo / sin medio bancario)
        for _ in range(n_sin_banc):
            supplier, rule = rng.choices(pairs, weights=weights, k=1)[0]
            min_base_for_over_2000 = round(2150.0 / (1.0 + rule.igv_rate), 2)
            max_base = max(min_base_for_over_2000 + 2500.0, rule.amount_range[1] * 1.4)
            base_amt = round(rng.uniform(min_base_for_over_2000, max_base), 2)
            fecha = _random_date_2026(rng)
            row = make_purchase(
                supplier,
                rule,
                base_amt,
                fecha,
                medio_pago="009",
                bancarizado=0,
                is_anomaly=1,
                anomaly_type="SIN_BANCARIZACION",
            )
            all_purchases.append(row)

        # 4) Anomalía tipo DUPLICADO (mismo proveedor, fecha, monto y glosa con variación de clave)
        candidates_for_dup = [
            r for r in normal_rows_company if r["moneda"] == "PEN"
        ]
        dup_sources = rng.sample(candidates_for_dup, k=n_duplicados)
        for orig in dup_sources:
            dup_serie, dup_numero = _allocate_duplicate_key(orig, seen_keys, rng)
            dup_row = dict(orig)
            dup_row["serie"] = dup_serie
            dup_row["numero"] = dup_numero
            dup_row["is_anomaly"] = 1
            dup_row["anomaly_type"] = "DUPLICADO"
            all_purchases.append(dup_row)

        # 5) Movimientos bancarios sintéticos para operaciones bancarizadas
        company_purchases = [
            p for p in all_purchases if p["company_ruc"] == company.company_ruc
        ]
        for purchase in company_purchases:
            if purchase["bancarizado"] != 1 or purchase["anomaly_type"] == "DUPLICADO":
                continue
            total_pen = purchase["total_cp"] * purchase["tipo_cambio"]
            must_have_tx = total_pen > 2000.0
            if not must_have_tx and rng.random() > 0.85:
                continue

            bank_op_counter += rng.randint(1, 13)
            op_date = date.fromisoformat(purchase["fecha_emision"]) + timedelta(
                days=rng.randint(0, 2)
            )
            if op_date.year > 2026:
                op_date = date(2026, 12, 31)
            all_bank_txs.append(
                {
                    "company_ruc": company.company_ruc,
                    "banco": company.banco,
                    "numero_cuenta": company.numero_cuenta,
                    "fecha_operacion": op_date.isoformat(),
                    "numero_operacion": f"OP-{bank_op_counter:07d}",
                    "descripcion": (
                        f"PAGO PROV {purchase['razon_social_proveedor'][:28]} "
                        f"{purchase['serie']}-{purchase['numero']}"
                    ),
                    "ruc_contraparte": purchase["ruc_proveedor"],
                    "moneda": purchase["moneda"],
                    "tipo_movimiento": "CARGO",
                    "monto": purchase["total_cp"],
                    "medio_pago": purchase["medio_pago"],
                    "sire_purchase_id": None,
                    "estado_conciliacion": "PENDIENTE",
                }
            )

    # Ordenar cronológicamente para simular secuencia realista del ejercicio 2026
    all_purchases.sort(key=lambda r: (r["fecha_emision"], r["company_ruc"], r["ruc_proveedor"]))
    all_bank_txs.sort(key=lambda r: (r["fecha_operacion"], r["company_ruc"], r["numero_operacion"]))
    return all_purchases, all_bank_txs


def export_purchases_csv(
    purchases: list[dict[str, Any]],
    csv_path: Path | str = DEFAULT_SYNTHETIC_CSV_PATH,
) -> Path:
    """Exporta las compras sintéticas a CSV UTF-8."""
    resolved = Path(csv_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "company_ruc",
        "rubro",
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
        "is_anomaly",
        "anomaly_type",
    ]
    with resolved.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(purchases)
    return resolved


def seed_synthetic_data(
    db_path: Path | str | None = None,
    csv_path: Path | str = DEFAULT_SYNTHETIC_CSV_PATH,
    *,
    total_purchases: int = 3000,
    seed: int = 42,
    reset: bool = True,
) -> dict[str, Any]:
    """Inicializa la BD, inserta empresas/compras/bancos y exporta el CSV sintético."""
    resolved_db = init_db(db_path or DEFAULT_DB_PATH, reset=reset)
    purchases, bank_txs = generate_synthetic_dataset(
        total_purchases=total_purchases, seed=seed
    )

    with connection_scope(resolved_db) as conn:
        for company in COMPANIES:
            upsert_company(
                conn,
                company_ruc=company.company_ruc,
                razon_social=company.razon_social,
                rubro=company.rubro,
                regimen_tributario=company.regimen_tributario,
            )

        conn.executemany(
            """
            INSERT INTO sire_purchases (
                company_ruc, periodo, fecha_emision, fecha_vencimiento,
                tipo_cp, serie, numero, ruc_proveedor, razon_social_proveedor,
                moneda, tipo_cambio, base_imponible, igv, otros_tributos,
                total_cp, glosa_items, medio_pago, bancarizado,
                cuenta_gasto_sugerida, confianza_modelo, cuenta_gasto_final,
                estado_conciliacion, is_anomaly, anomaly_type
            )
            VALUES (
                :company_ruc, :periodo, :fecha_emision, :fecha_vencimiento,
                :tipo_cp, :serie, :numero, :ruc_proveedor, :razon_social_proveedor,
                :moneda, :tipo_cambio, :base_imponible, :igv, :otros_tributos,
                :total_cp, :glosa_items, :medio_pago, :bancarizado,
                :cuenta_gasto_sugerida, :confianza_modelo, :cuenta_gasto_final,
                :estado_conciliacion, :is_anomaly, :anomaly_type
            )
            """,
            purchases,
        )

        conn.executemany(
            """
            INSERT INTO bank_transactions (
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
            bank_txs,
        )

    exported_csv = export_purchases_csv(purchases, csv_path=csv_path)
    return {
        "db_path": resolved_db,
        "csv_path": exported_csv,
        "companies_count": len(COMPANIES),
        "purchases_count": len(purchases),
        "bank_transactions_count": len(bank_txs),
        "anomalies_count": sum(p["is_anomaly"] for p in purchases),
    }
