from datetime import datetime
from pathlib import Path
import os
import sys
import subprocess
import logging
import glob
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from airflow import DAG
from airflow.decorators import task
from airflow.operators.bash import BashOperator  

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = Path(os.getenv("DATA_RAW_PATH", REPO_ROOT / "data" / "raw"))
PROCESSED_DIR = Path(os.getenv("DATA_PROCESSED_PATH", REPO_ROOT / "data" / "processed"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", REPO_ROOT / "models"))
MLRUNS_DIR = Path(os.getenv("MLRUNS_DIR", REPO_ROOT / "mlruns"))
DOCKER_DEPLOY_DIR = Path(os.getenv("DOCKER_DEPLOY_DIR", REPO_ROOT / "code" / "deployment"))
DOCKER_USE_SUDO = os.getenv("DOCKER_USE_SUDO", "0") == "1"
PROJECT_DIR = DOCKER_DEPLOY_DIR.parent

default_args = {
    "owner": "you",
}

with DAG(
    dag_id="data_engineering_pipeline",
    default_args=default_args,
    schedule='0/5 * * * *',
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["stage1", "data", "training"],
) as dag:

    @task()
    def read_raw() -> str:
        logging.info("REPO_ROOT=%s", REPO_ROOT)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        all_files = sorted(RAW_DIR.glob("*.csv"))
        if not all_files:
            raise FileNotFoundError(f"No CSV files found in {RAW_DIR}. Place dataset CSV(s) there.")
        dfs = [pd.read_csv(p) for p in all_files]
        df = pd.concat(dfs, ignore_index=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = PROCESSED_DIR / "tmp_raw_combined.csv"
        df.to_csv(tmp_path, index=False)
        logging.info("Saved combined raw to %s", tmp_path)
        return str(tmp_path)

    @task()
    def clean_data(tmp_raw_path: str) -> str:
        df = pd.read_csv(tmp_raw_path)
        df = df.drop_duplicates().reset_index(drop=True)
        bool_map = {"yes": 1, "no": 0, "Yes": 1, "No": 0, "true": 1, "false": 0, "True": 1, "False": 0}
        for col in df.select_dtypes(include="object").columns:
            sample_vals = df[col].dropna().astype(str).head(50).unique()
            matches = sum(1 for v in sample_vals if v in bool_map)
            if matches >= 1 and len(sample_vals) <= 50:
                df[col] = df[col].map(bool_map).fillna(df[col])
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors="ignore")
            except Exception:
                pass
        cleaned_path = PROCESSED_DIR / "cleaned.csv"
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cleaned_path, index=False)
        logging.info("Saved cleaned data to %s", cleaned_path)
        return str(cleaned_path)

    @task()
    def split_data(cleaned_path: str, test_size: float = 0.2, random_state: int = 42) -> dict:
        df = pd.read_csv(cleaned_path)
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
        logging.info("Saved train to %s and test to %s", train_path, test_path)
        return {"train": str(train_path), "test": str(test_path)}

    @task()
    def train_model(cleaned_path: str,
                    model: str = "ridge",
                    mlflow_tracking_uri: str | None = None,
                    extra_args: str = "") -> str:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        train_py = REPO_ROOT / "code" / "models" / "train.py"
        if not train_py.exists():
            raise FileNotFoundError(f"train.py not found at {train_py}")
        cmd = [
            sys.executable,
            str(train_py),
            "--csv", str(cleaned_path),
            "--model", model,
            "--mlflow-tracking-uri", f"file://{MLRUNS_DIR}"
        ]
        if extra_args:
            cmd += extra_args.split()
        logging.info("Running training command: %s", " ".join(cmd))
        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            logging.info("Train stdout:\n%s", proc.stdout)
            logging.info("Train stderr:\n%s", proc.stderr)
        except subprocess.CalledProcessError as e:
            logging.error("Training failed. stdout:\n%s", e.stdout)
            logging.error("Training failed. stderr:\n%s", e.stderr)
            raise
        pattern = str(MODELS_DIR / "anxiety_model_*.joblib")
        files = glob.glob(pattern)
        if not files:
            files = glob.glob(str(MODELS_DIR / "*.joblib"))
        if not files:
            raise FileNotFoundError(f"No model files found in {MODELS_DIR} after training. Searched pattern: {pattern}")
        latest = max(files, key=os.path.getmtime)
        logging.info("Found trained model: %s", latest)
        return str(latest)

    @task()
    def verify_model(model_path: str) -> dict:
        import joblib
        info = {"model_path": model_path, "exists": False, "size_bytes": None, "smoke_ok": False}
        p = Path(model_path)
        info["exists"] = p.exists()
        if info["exists"]:
            info["size_bytes"] = p.stat().st_size
            try:
                m = joblib.load(model_path)
                if hasattr(m, "named_steps"):
                    info["smoke_ok"] = True
                    info["pipeline_steps"] = list(m.named_steps.keys())
                else:
                    info["smoke_ok"] = True
            except Exception as e:
                logging.warning("Smoke test failed: %s", e)
                info["smoke_ok"] = False
        logging.info("Model verify info: %s", info)
        return info


    deploy_task = BashOperator(
        task_id="deploy_task",
        bash_command=f"""\
if [ "${{RUN_DOCKER_COMPOSE:-0}}" != "1" ]; then
  echo "Skipping docker compose (set RUN_DOCKER_COMPOSE=1 to enable)"
  exit 0
fi

DEPLOY_DIR="{str(DOCKER_DEPLOY_DIR)}"
COMPOSE_FILE="docker-compose.yml"

cd "$DEPLOY_DIR" || {{ echo "Deploy dir not found: $DEPLOY_DIR"; exit 1; }}

if [ ! -f "$COMPOSE_FILE" ]; then
  echo "Compose file not found: $COMPOSE_FILE"
  exit 1
fi

# use sudo if DOCKER_USE_SUDO was True at DAG-parse time
{"sudo " if DOCKER_USE_SUDO else ""}docker compose -f "$COMPOSE_FILE" up -d --build
""",
        dag=dag,
    )


    raw_tmp = read_raw()
    cleaned = clean_data(raw_tmp)
    splitted = split_data(cleaned)
    trained_model_path = train_model(cleaned, model="ridge")
    verified = verify_model(trained_model_path)


    verified >> deploy_task

    deployed = deploy_task
