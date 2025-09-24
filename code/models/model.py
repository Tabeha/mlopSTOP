
# Исправленный скрипт для Jupyter (fix: совместимость mean_squared_error без 'squared' arg)
import sys
import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
import pandas.api.types as ptypes

warnings.filterwarnings("ignore")

print("Python:", sys.version.splitlines()[0])
print("pandas:", pd.__version__, "sklearn:", sklearn.__version__)

# --------------------------
# Настройки
CSV_PATH = "code/datasets/Tech_Use_Stress_Wellness.csv"            # поменяйте при необходимости
TARGET = "weekly_anxiety_score"                      # целевая переменная
EXCLUDE = {"user_id"}                                # столбцы, которые нужно исключить из фич

# --------------------------
# Загрузка данных
df = pd.read_csv(CSV_PATH)
print(f"Загружено строк: {len(df)}, столбцов: {len(df.columns)}")
if TARGET not in df.columns:
    raise ValueError(f"Целевой столбец '{TARGET}' не найден в {CSV_PATH}. Доступные столбцы: {list(df.columns)}")

# Нормализация булевых/текстовых индикаторов (опционально)
bool_map = {"yes": 1, "no": 0, "Yes": 1, "No": 0, "true": 1, "false": 0, "True": 1, "False": 0}
for col in ["uses_wellness_apps", "eats_healthy"]:
    if col in df.columns and df[col].dtype == object:
        df[col] = df[col].map(bool_map).fillna(df[col])

# --------------------------
# Формирование списков фич
all_cols = [c for c in df.columns if c not in EXCLUDE and c != TARGET]
categorical_cols = [c for c in all_cols if df[c].dtype == "object" or ptypes.is_bool_dtype(df[c])]
numeric_cols = [c for c in all_cols if c not in categorical_cols]

print("Числовые признаки:", numeric_cols)
print("Категориальные признаки:", categorical_cols)

# --------------------------
# OneHotEncoder kwargs для совместимости sklearn
sklearn_ver = tuple(map(int, sklearn.__version__.split('.')[:2]))
ohe_kwargs = {"handle_unknown": "ignore"}
if sklearn_ver >= (1, 2):
    ohe_kwargs["sparse_output"] = False
else:
    ohe_kwargs["sparse"] = False

# Трансформеры
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(**ohe_kwargs))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ],
    remainder="drop"
)

# --------------------------
# Разбивка на X, y и train/test
X = df[all_cols].copy()
y = pd.to_numeric(df[TARGET], errors="coerce")
valid_idx = y.dropna().index
X = X.loc[valid_idx]
y = y.loc[valid_idx]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Train / Test:", X_train.shape[0], X_test.shape[0])

# --------------------------
# Pipeline: предобработка + Ridge
pipe_ridge = Pipeline(steps=[
    ("preproc", preprocessor),
    ("model", Ridge(alpha=1.0))
])

# --------------------------
# Обучение Ridge
print("Training Ridge...")
pipe_ridge.fit(X_train, y_train)

# --------------------------
# Оценка
def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    y_arr = np.asarray(y_test)
    preds_arr = np.asarray(preds)
    mae = mean_absolute_error(y_arr, preds_arr)
    mse = mean_squared_error(y_arr, preds_arr)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_arr, preds_arr)
    print(f"\n=== {name} ===")
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2:   {r2:.6f}")
    return preds_arr

preds_ridge = evaluate("Ridge", pipe_ridge, X_test, y_test)

# --------------------------
# Попытка получить имена фич после предобработки и коэффициенты Ridge
feature_names = list(numeric_cols)  # базовые числовые имена

try:
    preproc = pipe_ridge.named_steps['preproc']
    if categorical_cols:
        ohe = preproc.named_transformers_['cat'].named_steps['onehot']
        # несколько fallback-способов получить имена
        try:
            ohe_feature_names = list(ohe.get_feature_names_out(categorical_cols))
        except Exception:
            try:
                ohe_feature_names = list(ohe.get_feature_names(categorical_cols))
            except Exception:
                if hasattr(ohe, "categories_"):
                    names = []
                    for col, cats in zip(categorical_cols, ohe.categories_):
                        for cat in cats:
                            names.append(f"{col}_{cat}")
                    ohe_feature_names = names
                else:
                    ohe_feature_names = []
        feature_names += ohe_feature_names
except Exception as e:
    print("Warning: не удалось получить имена one-hot признаков:", e)

# коэффициенты модели
ridge_model = pipe_ridge.named_steps['model']
if hasattr(ridge_model, "coef_"):
    coefs = np.asarray(ridge_model.coef_).ravel()
    if len(coefs) == len(feature_names):
        coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
        coef_df["abs_coef"] = coef_df["coef"].abs()
        coef_df = coef_df.sort_values("abs_coef", ascending=False).reset_index(drop=True)
        print("\nTop coefficients (by absolute value):")
        print(coef_df.head(20).to_string(index=False))
    else:
        print("\nWARN: длина коэффициентов != длине имён признаков.")
        print("len(coefs) =", len(coefs), "len(feature_names) =", len(feature_names))
        # покажем первые несколько коэффициентов
        nshow = min(20, len(coefs))
        for i in range(nshow):
            fname = feature_names[i] if i < len(feature_names) else f"f_{i}"
            print(f"{i+1:2d}. {fname:30} -> coef {coefs[i]:.6f}")
else:
    print("Модель Ridge не имеет атрибута coef_ (возможно не обучена).")

print("\nIntercept:", float(ridge_model.intercept_))

# --------------------------
# Сохранение только Ridge-пайплайна
joblib.dump(pipe_ridge, "/home/makar/Documents/inno/DMLDL/Ass1/mlopSTOP/models/anxiety_ridge_pipeline.joblib")
print("\nМодель сохранена: anxiety_ridge_pipeline.joblib")

# --------------------------
# Дополнительно: бинаризация (высокая тревожность) по 75-му перцентилю
threshold = np.percentile(df[TARGET].dropna(), 75)
print(f"\nПорог верхнего квартиля для high_anxiety = {threshold:.3f}")
df["high_anxiety"] = (df[TARGET] >= threshold).astype(int)

# Конец скрипта
