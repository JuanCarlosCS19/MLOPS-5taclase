"""Regeneración opcional de la receta de Sesión 1; API no la necesita."""
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService", "PaymentMethod", "TechSupport"]
NUMERIC = FEATURES[:3]
CATEGORICAL = FEATURES[3:]
df = pd.read_csv(URL)
X = df[FEATURES].copy()
X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
y = df["Churn"].map({"No": 0, "Yes": 1})
if y.isna().any():
    raise ValueError("Etiquetas Churn desconocidas")
numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
pipe = Pipeline([("preprocessor", prep), ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1))])
X_train, _, y_train, _ = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
pipe.fit(X_train, y_train)
joblib.dump({"model": pipe, "features": FEATURES, "target": "Churn", "positive_class": 1,
             "sklearn_version": sklearn.__version__}, ROOT / "models" / "modelo_churn.pkl")
print("Artefacto actualizado en models/modelo_churn.pkl")
