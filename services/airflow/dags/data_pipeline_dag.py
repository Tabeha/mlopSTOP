# services/airflow/dags/data_pipeline_dag.py
from datetime import datetime
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from airflow import DAG
from airflow.decorators import task

# Путь относительно рабочей директории контейнера/хоста.
RAW_DIR = Path("/opt/airflow/data/raw")        # если используешь docker-compose, монтируй сюда host/data/raw
PROCESSED_DIR = Path("/opt/airflow/data/processed")

default_args = {
    "owner": "you",
}

with DAG(
    dag_id="data_engineering_pipeline",
    default_args=default_args,
    start_date=datetime(2023, 1, 1),
    schedule_interval=None,   # manual trigger; поменяй на "0 2 * * *" или т.д. если нужно по расписанию
    catchup=False,
    tags=["stage1", "data"],
) as dag:

    @task()
    def read_raw() -> str:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        all_files = sorted(RAW_DIR.glob("*.csv"))
        if not all_files:
            raise FileNotFoundError(f"No CSV files found in {RAW_DIR}. Place dataset CSV(s) there.")
        # читаем и конкатенируем
        dfs = [pd.read_csv(p) for p in all_files]
        df = pd.concat(dfs, ignore_index=True)
        tmp_path = PROCESSED_DIR / "tmp_raw_combined.csv"
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(tmp_path, index=False)
        return str(tmp_path)

    @task()
    def clean_data(tmp_raw_path: str) -> str:
        df = pd.read_csv(tmp_raw_path)
        # --- Примеры очистки (адаптируй под свой датасет) ---
        # 1) удалить дубли
        df = df.drop_duplicates().reset_index(drop=True)

        # 2) простой map булевых строк "yes"/"no" -> 1/0, если такие колонки есть
        bool_map = {"yes": 1, "no": 0, "Yes": 1, "No": 0, "true": 1, "false": 0, "True": 1, "False": 0}
        for col in df.select_dtypes(include="object").columns:
            # пробуем мапить, если много совпадений
            sample_vals = df[col].dropna().astype(str).head(50).unique()
            matches = sum(1 for v in sample_vals if v in bool_map)
            if matches >= 1 and len(sample_vals) <= 50:
                df[col] = df[col].map(bool_map).fillna(df[col])

        # 3) привести числовые колонки
        for col in df.columns:
            # безопасное преобразование чисел
            try:
                df[col] = pd.to_numeric(df[col], errors="ignore")
            except Exception:
                pass

        cleaned_path = PROCESSED_DIR / "cleaned.csv"
        df.to_csv(cleaned_path, index=False)
        return str(cleaned_path)

    @task()
    def split_data(cleaned_path: str, test_size: float = 0.2, random_state: int = 42) -> dict:
        df = pd.read_csv(cleaned_path)
        # Если есть колонка целевой переменной 'weekly_anxiety_score' — используем её, иначе просто случайный split
        if "weekly_anxiety_score" in df.columns:
            y = df["weekly_anxiety_score"]
            X = df.drop(columns=["weekly_anxiety_score"])
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            train = pd.concat([X_train, y_train], axis=1)
            test = pd.concat([X_test, y_test], axis=1)
        else:
            train, test = train_test_split(df, test_size=test_size, random_state=random_state)

        train_path = PROCESSED_DIR / "train.csv"
        test_path = PROCESSED_DIR / "test.csv"
        train.to_csv(train_path, index=False)
        test.to_csv(test_path, index=False)
        return {"train": str(train_path), "test": str(test_path)}

    # задача pipeline
    raw_tmp = read_raw()
    cleaned = clean_data(raw_tmp)
    splitted = split_data(cleaned)

    # явные зависимости (TaskFlow автоматически подставит зависимости)
    cleaned  # noqa
    splitted  # noqa
