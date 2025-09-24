"""
train.py
Главный скрипт: загрузка CSV, фичеинжиниринг, обучение, оценка, логирование в MLflow,
сохранение модели в models/.

Пример запуска:
    python code/models/train.py --csv code/datasets/Tech_Use_Stress_Wellness.csv
"""

import argparse
from pathlib import Path
import json
import time
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import infer_feature_lists, build_preprocessor, get_feature_names_from_preprocessor

def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}

def main(args):
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    target = args.target
    exclude = set(args.exclude or [])
    random_state = args.random_state

    # Настройка MLflow tracking uri (по умолчанию local mlruns в корне)
    if args.mlflow_tracking_uri:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    else:
        mlflow.set_tracking_uri("file://" + str(Path.cwd() / "mlruns"))

    # Загрузка данных
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows, columns: {len(df.columns)}")

    # Опциональные простые маппинги булевых строк -> 0/1
    bool_map = {"yes": 1, "no": 0, "Yes": 1, "No": 0, "true": 1, "false": 0, "True": 1, "False": 0}
    for col in df.columns:
        if df[col].dtype == object:
            # лёгкая нормализация: если колонка содержит только yes/no/true/false-like -> map
            uniq = pd.Series(df[col].dropna().unique()).astype(str).str.strip().head(10).tolist()
            if all(str(x) in bool_map for x in uniq):
                df[col] = df[col].map(bool_map)

    # Формирование списков фич
    numeric_cols, categorical_cols = infer_feature_lists(df, target=target, exclude=list(exclude))
    print("numeric:", numeric_cols)
    print("categorical:", categorical_cols)

    # Отфильтровать строки с пустой целевой
    y = pd.to_numeric(df[target], errors="coerce")
    valid_idx = y.dropna().index
    X = df.loc[valid_idx, numeric_cols + categorical_cols].copy()
    y = y.loc[valid_idx].copy()

    # Разбивка
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=random_state
    )
    print("Train / Test:", X_train.shape[0], X_test.shape[0])

    # Построить препроцессор
    preproc = build_preprocessor(numeric_cols, categorical_cols)

    # Выбрать модель
    if args.model == "ridge":
        model = Ridge(alpha=float(args.alpha), random_state=random_state)
    elif args.model == "rf":
        model = RandomForestRegressor(
            n_estimators=int(args.n_estimators),
            max_depth=(None if args.max_depth is None else int(args.max_depth)),
            random_state=random_state,
            n_jobs=-1
        )
    else:
        raise ValueError("Unknown model: " + args.model)

    pipeline = Pipeline(steps=[("preproc", preproc), ("model", model)])

    # MLflow run
    run_name = f"{args.model}_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    with mlflow.start_run(run_name=run_name) as run:
        # log params
        mlflow.log_param("model", args.model)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        if args.model == "ridge":
            mlflow.log_param("alpha", float(args.alpha))
        else:
            mlflow.log_param("n_estimators", int(args.n_estimators))
            mlflow.log_param("max_depth", args.max_depth)

        # fit
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - t0
        mlflow.log_metric("fit_time_sec", fit_time)

        # predict & evaluate
        preds = pipeline.predict(X_test)
        metrics = evaluate(y_test, preds)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        print("Metrics:", metrics)

        # try to get feature names
        feature_names = []
        try:
            feature_names = get_feature_names_from_preprocessor(pipeline.named_steps["preproc"], numeric_cols, categorical_cols)
            # save feature names as artifact
            tmp = Path("models")
            tmp.mkdir(parents=True, exist_ok=True)
            (tmp / "feature_names.json").write_text(json.dumps(feature_names, indent=2, ensure_ascii=False))
            mlflow.log_artifact(str(tmp / "feature_names.json"), artifact_path="feature_info")
        except Exception as e:
            print("Could not extract feature names:", e)

        # Log model with mlflow.sklearn (this will log the whole pipeline including preprocessor)
        mlflow.sklearn.log_model(pipeline, artifact_path="sklearn_pipeline")

        # Also save a local joblib file into models/
        out_dir = Path("models")
        out_dir.mkdir(parents=True, exist_ok=True)
        model_fname = out_dir / f"anxiety_model_{run.info.run_id}.joblib"
        joblib.dump(pipeline, model_fname)
        mlflow.log_artifact(str(model_fname), artifact_path="saved_model")

        print("Model saved to:", model_fname)

    # печать run info
    print("MLflow run:", run.info.run_id, "artifact_uri:", mlflow.get_artifact_uri())
    print("Done.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, required=True, help="Path to CSV dataset")
    p.add_argument("--target", type=str, default="weekly_anxiety_score", help="Target column")
    p.add_argument("--exclude", nargs="*", default=["user_id"], help="Columns to exclude from features")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--model", type=str, default="ridge", choices=["ridge", "rf"])
    p.add_argument("--alpha", type=float, default=1.0, help="Ridge alpha")
    p.add_argument("--n-estimators", type=int, default=200, help="RF n_estimators")
    p.add_argument("--max-depth", type=int, default=None, help="RF max_depth")
    p.add_argument("--mlflow-tracking-uri", type=str, default=None, help="MLflow tracking URI (optional)")
    args = p.parse_args()
    main(args)
