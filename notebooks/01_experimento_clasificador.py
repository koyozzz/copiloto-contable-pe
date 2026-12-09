import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Cargar datos y asegurar tipos correctos
df = pd.read_csv("data/synthetic/sire_purchases_synthetic.csv")
df["fecha_emision"] = pd.to_datetime(df["fecha_emision"])
df["company_ruc"] = df["company_ruc"].astype(str)
df["ruc_proveedor"] = df["ruc_proveedor"].astype(str)
df["cuenta_gasto_final"] = df["cuenta_gasto_final"].astype(str)

# 2. Feature engineering básico (sin usar is_anomaly ni anomaly_type para evitar fuga de datos)
df["texto_completo"] = (
    df["razon_social_proveedor"].fillna("") + " " + df["glosa_items"].fillna("")
).str.lower()

df["total_pen"] = np.where(
    df["moneda"] == "PEN",
    df["total_cp"],
    df["total_cp"] * df["tipo_cambio"].fillna(1.0),
)
df["log_monto_pen"] = np.log1p(df["total_pen"].clip(lower=0))

# 3. División TEMPORAL: meses 1-9 entrenan, meses 10-12 prueban
train = df[df["fecha_emision"].dt.month <= 9].copy()
test = df[df["fecha_emision"].dt.month >= 10].copy()

print(f"Train (Ene-Sep): {len(train)} compras | Test (Oct-Dic): {len(test)} compras\n")

# ==============================================================================
# MODELO 0: BASELINE (Regla fija Empresa + RUC Proveedor -> Cuenta más frecuente)
# ==============================================================================
moda_global = train["cuenta_gasto_final"].mode()[0]
mapa_ruc = (
    train.groupby(["company_ruc", "ruc_proveedor"])["cuenta_gasto_final"]
    .agg(lambda s: s.mode()[0])
    .to_dict()
)

pred_baseline = [
    mapa_ruc.get((emp, prov), moda_global)
    for emp, prov in zip(test["company_ruc"], test["ruc_proveedor"])
]

# ==============================================================================
# PREPROCESADOR COMPARTIDO
# ==============================================================================
cat_cols = ["company_ruc", "rubro", "ruc_proveedor", "tipo_cp"]
features = ["texto_completo", "log_monto_pen"] + cat_cols

preprocessor = ColumnTransformer(
    transformers=[
        (
            "texto",
            TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2),
            "texto_completo",
        ),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), ["log_monto_pen"]),
    ]
)

X_train, y_train = train[features], train["cuenta_gasto_final"]
X_test, y_test = test[features], test["cuenta_gasto_final"]

# ==============================================================================
# MODELO 1: TF-IDF + REGRESIÓN LOGÍSTICA
# ==============================================================================
pipe_lr = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
pipe_lr.fit(X_train, y_train)
pred_lr = pipe_lr.predict(X_test)
proba_lr = pipe_lr.predict_proba(X_test).max(axis=1)

# ==============================================================================
# MODELO 2: TF-IDF + LIGHTGBM
# ==============================================================================
pipe_lgbm = Pipeline([
    ("prep", preprocessor),
    (
        "clf",
        LGBMClassifier(
            n_estimators=200,
            learning_rate=0.08,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        ),
    ),
])
pipe_lgbm.fit(X_train, y_train)
pred_lgbm = pipe_lgbm.predict(X_test)
proba_lgbm = pipe_lgbm.predict_proba(X_test).max(axis=1)

# ==============================================================================
# COMPARACIÓN DE RESULTADOS
# ==============================================================================
def evaluar(nombre, y_true, y_pred, probas=None, umbral=0.85):
    acc = accuracy_score(y_true, y_pred)
    f1_m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"=== {nombre} ===")
    print(f"Accuracy global : {acc:.2%}")
    print(f"F1-Score Macro  : {f1_m:.2%}")
    if probas is not None:
        mask_auto = probas >= umbral
        cobertura = mask_auto.mean()
        acc_auto = accuracy_score(y_true[mask_auto], y_pred[mask_auto]) if mask_auto.any() else 0
        print(
            f"Auto-aprobados (>= {umbral:.0%}): {cobertura:.1%} de facturas "
            f"| Precisión en auto: {acc_auto:.2%}"
        )
    print()

evaluar("Baseline (Regla fija por RUC)", y_test, pred_baseline)
evaluar("TF-IDF + Regresión Logística", y_test, pred_lr, proba_lr)
evaluar("TF-IDF + LightGBM", y_test, pred_lgbm, proba_lgbm)

print("--- Detalle por cuenta PCGE (Regresión Logística) ---")
print(classification_report(y_test, pred_lr, zero_division=0))