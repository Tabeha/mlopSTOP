# services/airflow/dags/data_pipeline_dag.py
from datetime import datetime
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from airflow import DAG
from airflow.decorators import task
from pathlib import Path
print("cwd:", Path.cwd())


RAW_DIR = Path("data/raw")        # если используешь docker-compose, монтируй сюда host/data/raw
PROCESSED_DIR = Path("data/processed")
all_files = sorted(RAW_DIR.glob("*.csv"))
if not all_files:
    raise FileNotFoundError(f"No CSV files found in {RAW_DIR}. Place dataset CSV(s) there.")

else :
    print("Found CSV files:", [p.name for p in all_files])