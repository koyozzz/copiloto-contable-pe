import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import RobustScaler

# 1. Cargar datos desde SQLite
conn = sqlite3.connect("data/copiloto.db")
df = pd.read_sql("SELECT * FROM sire_purchases", conn)

if "rubro" not in df.columns:
    companies = pd.read_sql("SELECT * FROM companies", conn)
    key_col = "company_ruc" if "company_ruc" in companies.columns else "ruc"
    companies = companies[[key_col, "rubro"]].rename(columns={key_col: "company_ruc"})
    df = df.merge(companies, on="company_ruc", how="left")

df["fecha_emision"] = pd.to_datetime(df["fecha_emision"])
df["total_pen"] = np.where(
    df["moneda"] == "PEN",
    df["total_cp"],
    df["total_cp"] * df["tipo_cambio"].fillna(1.0),
)

# Usamos la cuenta predicha por el Módulo 1 si existe; si no, la final
cuenta_col = (
    "cuenta_gasto_pred"
    if "cuenta_gasto_pred" in df.columns and df["cuenta_gasto_pred"].notna().any()
    else "cuenta_gasto_final"
)
df["cuenta_activa"] = df[cuenta_col].fillna(df["cuenta_gasto_final"]).astype(str)

# ==============================================================================
# CAPA 1: REGLAS TRIBUTARIAS SUNAT (DETERMINISTAS)
# ==============================================================================
# Regla A: Bancarización (Ley N° 28194: >= S/ 2,000 o >= USD 500 sin medio bancarizado)
umbral_bancarizacion = np.where(df["moneda"] == "USD", 500.0, 2000.0)
df["alerta_bancarizacion"] = (
    (df["total_cp"] >= umbral_bancarizacion) & (df["bancarizado"].fillna(0) == 0)
).astype(int)

# Regla B: Posible duplicado (misma empresa, proveedor, fecha y monto exacto)
df["monto_redondeado"] = df["total_cp"].round(2)
dup_counts = df.groupby(
    ["company_ruc", "ruc_proveedor", "fecha_emision", "monto_redondeado"]
)["id"].transform("count")
df["orden_dup"] = df.groupby(
    ["company_ruc", "ruc_proveedor", "fecha_emision", "monto_redondeado"]
).cumcount()
df["alerta_duplicado"] = ((dup_counts > 1) & (df["orden_dup"] >= 1)).astype(int)

# ==============================================================================
# CAPA 2: FEATURE ENGINEERING CONTEXTUAL + ISOLATION FOREST (NO SUPERVISADO)
# ==============================================================================
grupo_cuenta = df.groupby(["company_ruc", "cuenta_activa"])["total_pen"]
mediana_cuenta = grupo_cuenta.transform("median")
q75_cuenta = grupo_cuenta.transform(lambda s: s.quantile(0.75))
q25_cuenta = grupo_cuenta.transform(lambda s: s.quantile(0.25))
iqr_cuenta = (
    (q75_cuenta - q25_cuenta)
    .replace(0, np.nan)
    .fillna(mediana_cuenta * 0.25)
    .replace(0, 1.0)
)

grupo_prov = df.groupby(["company_ruc", "ruc_proveedor"])["total_pen"]
mediana_prov = grupo_prov.transform("median")

df["ratio_vs_cuenta"] = df["total_pen"] / mediana_cuenta.replace(0, 1.0)
df["z_robusto_cuenta"] = (df["total_pen"] - mediana_cuenta) / iqr_cuenta
df["ratio_vs_prov"] = df["total_pen"] / mediana_prov.replace(0, 1.0)
df["log_monto_pen"] = np.log1p(df["total_pen"].clip(lower=0))

features_ml = ["ratio_vs_cuenta", "z_robusto_cuenta", "ratio_vs_prov", "log_monto_pen"]
X_scaled = RobustScaler().fit_transform(df[features_ml].fillna(0))

iso = IsolationForest(
    n_estimators=200,
    contamination=0.015,
    random_state=42,
)
df["iso_pred"] = iso.fit_predict(X_scaled)          # -1 = anomalía, 1 = normal
df["iso_score"] = -iso.decision_function(X_scaled)  # Mayor score = más anómalo
df["alerta_ml_monto"] = (df["iso_pred"] == -1).astype(int)

# ==============================================================================
# FUSIÓN HÍBRIDA Y EVALUACIÓN CONTRA GROUND TRUTH OCULTO
# ==============================================================================
df["pred_solo_reglas"] = (
    (df["alerta_bancarizacion"] == 1) | (df["alerta_duplicado"] == 1)
).astype(int)
df["pred_hibrido"] = (
    (df["alerta_bancarizacion"] == 1)
    | (df["alerta_duplicado"] == 1)
    | (df["alerta_ml_monto"] == 1)
).astype(int)

y_true = df["is_anomaly"].astype(int)

def evaluar_auditor(nombre, y_real, y_est):
    p = precision_score(y_real, y_est, zero_division=0)
    r = recall_score(y_real, y_est, zero_division=0)
    f1 = f1_score(y_real, y_est, zero_division=0)
    print(f"=== {nombre} ===")
    print(f"Alertas disparadas : {y_est.sum()} (reales: {y_real.sum()})")
    print(f"Precisión          : {p:.2%}")
    print(f"Recall (atrapadas) : {r:.2%}")
    print(f"F1-Score           : {f1:.2%}\n")

evaluar_auditor("1. Solo Reglas Tributarias SUNAT", y_true, df["pred_solo_reglas"])
evaluar_auditor("2. Solo Isolation Forest (ML)", y_true, df["alerta_ml_monto"])
evaluar_auditor("3. Sistema Híbrido (Reglas SUNAT + Isolation Forest)", y_true, df["pred_hibrido"])

print("--- Cobertura por tipo real de anomalía (Sistema Híbrido) ---")
desglose = df.groupby("anomaly_type").agg(
    total=("id", "count"),
    detectadas=("pred_hibrido", "sum"),
    por_bancarizacion=("alerta_bancarizacion", "sum"),
    por_duplicado=("alerta_duplicado", "sum"),
    por_ml_monto=("alerta_ml_monto", "sum"),
)
desglose["tasa_deteccion_%"] = (desglose["detectadas"] / desglose["total"] * 100).round(1)
print(desglose.to_string())