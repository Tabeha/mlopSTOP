# app.py
import streamlit as st
import requests
import os

API_URL_BASE = os.environ.get("API_URL", "http://api:8000")
FEATURES_ENDPOINT = f"{API_URL_BASE}/features"
PREDICT_ENDPOINT = f"{API_URL_BASE}/predict"

st.title("Anxiety prediction")

st.write("Подключение к API:", API_URL_BASE)

# Попробуем получить список фичей
try:
    resp = requests.get(FEATURES_ENDPOINT, timeout=5)
    resp.raise_for_status()
    feature_names = resp.json().get("feature_names", [])
except Exception as e:
    st.warning(f"Не удалось получить список фичей от API: {e}")
    feature_names = []

values = {}
if feature_names:
    st.write("Введите значения признаков:")
    for fn in feature_names:
        # простая эвристика: числовой ввод
        val = st.text_input(fn, value="")
        values[fn] = val
else:
    st.info("API не вернул список имен признаков. Введите пары name:value (JSON) или список значений в порядке.")
    raw = st.text_area("named_features (json) пример: {\"age\": 30, \"uses_wellness_apps\": \"yes\"}", height=120)
    values = None
    raw_list = st.text_input("features (comma-separated) пример: 1.0,2.0,3.0", "")

if st.button("Predict"):
    try:
        if feature_names and values is not None:
            # конвертим пустые строки в None
            payload = {"named_features": {k: (v if v != "" else None) for k, v in values.items()}}
        else:
            if raw.strip():
                import json
                payload = {"named_features": json.loads(raw)}
            else:
                # используем список
                arr = [float(x.strip()) for x in raw_list.split(",") if x.strip() != ""]
                payload = {"features": arr}

        r = requests.post(PREDICT_ENDPOINT, json=payload, timeout=10)
        r.raise_for_status()
        data = r.json()
        st.success(f"Prediction: {data['prediction']}")
    except Exception as e:
        st.error(f"Ошибка при предсказании: {e}")
