# Proyecto integrador: IBM Telco Churn

Continuidad de Sesión 1. `models/modelo_churn.pkl` es copia byte a byte del artefacto inspeccionado en `1_CLASE/modelo_churn.pkl`. Incluye imputación mediana y StandardScaler para `tenure`, `MonthlyCharges`, `TotalCharges`; imputación por moda y OneHotEncoder para `Contract`, `InternetService`, `PaymentMethod`, `TechSupport`; y RandomForestClassifier. X son esas siete columnas; y es `Churn` (No=0, Yes=1). La API no entrena al recibir solicitudes.

## Ejecución local

Python 3.11 y scikit-learn 1.6.1 (versión declarada por el artefacto):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Ejecuta desde esta carpeta. Swagger: `http://127.0.0.1:8000/docs`.

POST `/predict`:

```json
{"tenure":12,"MonthlyCharges":70.35,"TotalCharges":845.5,"Contract":"Month-to-month","InternetService":"Fiber optic","PaymentMethod":"Electronic check","TechSupport":"No"}
```

GET `/health` confirma disponibilidad; GET `/model-info` informa objetivo, columnas, estimador y versión.

El artefacto ya se entrega, por lo que no hay que reentrenar para iniciar. `python src/train.py` reproduce opcionalmente la receta original y requiere Internet. Carga solo archivos Joblib confiables.
