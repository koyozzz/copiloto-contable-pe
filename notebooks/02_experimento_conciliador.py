import re
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Cargar datos desde SQLite
conn = sqlite3.connect("data/copiloto.db")
purchases = pd.read_sql("SELECT * FROM sire_purchases", conn)
bank = pd.read_sql("SELECT * FROM bank_transactions", conn)

purchases["fecha_emision"] = pd.to_datetime(purchases["fecha_emision"])
bank["fecha_operacion"] = pd.to_datetime(bank["fecha_operacion"])
purchases["ruc_proveedor"] = purchases["ruc_proveedor"].fillna("").astype(str)
bank["ruc_contraparte"] = bank["ruc_contraparte"].fillna("").astype(str)

# Filtrar salidas de dinero (pagos a proveedores)
cargos = bank[bank["tipo_movimiento"].str.upper() == "CARGO"].copy()

# 2. Extraer etiqueta real (ground truth) para evaluar, pero ocultarla de las features
patron_cp = re.compile(r"([FEBS]\d{3}-\d+)")
cargos["cp_ref"] = cargos["descripcion"].str.extract(patron_cp, expand=False)
purchases["cp_key"] = purchases["serie"].astype(str) + "-" + purchases["numero"].astype(str)

# Simular glosa bancaria real sin el código exacto del comprobante
cargos["desc_realista"] = (
    cargos["descripcion"]
    .str.replace(patron_cp, "", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# 3. Blocking: generar pares candidatos (misma empresa, misma moneda, ventana -2 a +15 días)
print("Generando pares candidatos (compra <-> movimiento bancario)...")
pares = pd.merge(
    purchases[[
        "id", "company_ruc", "fecha_emision", "ruc_proveedor",
        "razon_social_proveedor", "moneda", "total_cp", "medio_pago", "cp_key"
    ]],
    cargos[[
        "id", "company_ruc", "fecha_operacion", "ruc_contraparte",
        "desc_realista", "moneda", "monto", "medio_pago", "cp_ref"
    ]],
    on=["company_ruc", "moneda"],
    suffixes=("_comp", "_bank"),
)

pares["diff_dias"] = (pares["fecha_operacion"] - pares["fecha_emision"]).dt.days
pares = pares[(pares["diff_dias"] >= -2) & (pares["diff_dias"] <= 15)].copy()

pares["is_match"] = (
    (pares["cp_key"] == pares["cp_ref"]) & (pares["ruc_proveedor"] == pares["ruc_contraparte"])
).astype(int)

print(f"Pares candidatos generados: {len(pares):,} | Matches reales: {pares['is_match'].sum():,}\n")

# 4. Ingeniería de características por par
pares["diff_monto_abs"] = (pares["total_cp"] - pares["monto"]).abs()
pares["ratio_monto"] = pares["monto"] / pares["total_cp"].replace(0, np.nan)
pares["diff_monto_pct"] = pares["diff_monto_abs"] / pares["total_cp"].replace(0, np.nan)

pares["es_monto_exacto"] = (pares["diff_monto_abs"] <= 0.05).astype(int)
pares["es_posible_detraccion"] = (
    np.isclose(pares["ratio_monto"], 0.88, atol=0.01)
    | np.isclose(pares["ratio_monto"], 0.90, atol=0.01)
).astype(int)
pares["es_diferencia_comision"] = (
    (pares["diff_monto_abs"] > 0.05) & (pares["diff_monto_abs"] <= 15.0)
).astype(int)

pares["fuzz_token_set"] = [
    fuzz.token_set_ratio(str(prov).upper(), str(desc).upper()) / 100.0
    for prov, desc in zip(pares["razon_social_proveedor"], pares["desc_realista"])
]
pares["fuzz_partial"] = [
    fuzz.partial_ratio(str(prov).upper(), str(desc).upper()) / 100.0
    for prov, desc in zip(pares["razon_social_proveedor"], pares["desc_realista"])
]
pares["mismo_medio_pago"] = (
    pares["medio_pago_comp"].astype(str) == pares["medio_pago_bank"].astype(str)
).astype(int)

# 5. División TEMPORAL (Meses 1-9 entrenan, Meses 10-12 prueban)
train = pares[pares["fecha_emision"].dt.month <= 9].copy()
test = pares[pares["fecha_emision"].dt.month >= 10].copy()

features = [
    "diff_dias",
    "diff_monto_abs",
    "diff_monto_pct",
    "es_monto_exacto",
    "es_posible_detraccion",
    "es_diferencia_comision",
    "fuzz_token_set",
    "fuzz_partial",
    "mismo_medio_pago",
]

X_train, y_train = train[features], train["is_match"]
X_test, y_test = test[features], test["is_match"]

# MODELO 0: REGLA EXACTA (Estilo Excel)
pred_regla = (
    (test["es_monto_exacto"] == 1)
    & (test["fuzz_token_set"] >= 0.80)
    & (test["diff_dias"].between(0, 5))
).astype(int)

# MODELO 1: REGRESIÓN LOGÍSTICA SOBRE PARES
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])
pipe_lr.fit(X_train, y_train)
pred_lr = pipe_lr.predict(X_test)

# MODELO 2: LIGHTGBM SOBRE PARES
clf_lgbm = LGBMClassifier(
    n_estimators=150,
    learning_rate=0.05,
    num_leaves=15,
    class_weight="balanced",
    random_state=42,
    verbose=-1,
)
clf_lgbm.fit(X_train, y_train)
pred_lgbm = clf_lgbm.predict(X_test)

def evaluar_conciliador(nombre, y_true, y_pred):
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print(f"=== {nombre} ===")
    print(f"Precisión (evita falsos cruces) : {p:.2%}")
    print(f"Recall (cruces encontrados)     : {r:.2%}")
    print(f"F1-Score                        : {f1:.2%}\n")

evaluar_conciliador("Regla Exacta (Estilo Excel)", y_test, pred_regla)
evaluar_conciliador("ML: Regresión Logística (Pares)", y_test, pred_lr)
evaluar_conciliador("ML: LightGBM (Pares)", y_test, pred_lgbm)

importancia = pd.Series(clf_lgbm.feature_importances_, index=features).sort_values(ascending=False)
print("--- Importancia de variables en LightGBM ---")
print(importancia.to_string())