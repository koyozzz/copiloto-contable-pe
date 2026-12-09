# Copiloto Contable PE

Plataforma modular de Machine Learning para estudios contables en Perú sobre SQLite (data/copiloto.db).

## Estado actual
- **Core & Seed (src/core/):** Esquema SQLite (companies, sire_purchases, ank_transactions, isk_alerts) con 3,000 compras sintéticas de 3 rubros y movimientos bancarios.
- **Módulo 1 (src/ml/classifier/model.py + src/export/concar_export.py):** Clasificador TF-IDF (palabras + caracteres) + LogisticRegression entrenado (data/models/pcge_classifier.joblib) y exportador de asientos cuadrados a Excel CONCAR (data/exports/).
- **Módulo 2 (src/ml/reconciler/):** Conciliador bancario probabilístico (pagos 1 a 1, detracciones, comisiones y liquidaciones agrupadas de Yape/POS).
- **Módulo 3 (src/ml/auditor/):** Detector de anomalías y riesgo tributario.
