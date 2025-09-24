"""
features.py
Функции для формирования признаков и создания sklearn ColumnTransformer / Pipeline.

Usage:
    from features import build_preprocessor, get_feature_lists
"""
from typing import List, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
import sklearn
import pandas.api.types as ptypes
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

def _ohe_kwargs():
    ver = tuple(map(int, sklearn.__version__.split(".")[:2]))
    kwargs = {"handle_unknown": "ignore"}
    if ver >= (1, 2):
        kwargs["sparse_output"] = False
    else:
        kwargs["sparse"] = False
    return kwargs

def infer_feature_lists(df: pd.DataFrame, target: str, exclude: List[str] = None
                       ) -> Tuple[List[str], List[str]]:
    """
    Возвращает (numeric_cols, categorical_cols) на основе dtypes и исключений.
    exclude - список колонок (ids etc) которые следует исключить.
    """
    exclude = set(exclude or [])
    all_cols = [c for c in df.columns if c not in exclude and c != target]
    categorical_cols = [c for c in all_cols if df[c].dtype == "object" or ptypes.is_bool_dtype(df[c])]
    numeric_cols = [c for c in all_cols if c not in categorical_cols]
    return numeric_cols, categorical_cols

def build_preprocessor(numeric_cols: list, categorical_cols: list):
    """
    Возвращает sklearn ColumnTransformer, готовый для использования в Pipeline.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(**_ohe_kwargs()))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"
    )
    return preprocessor

def get_feature_names_from_preprocessor(preproc, numeric_cols, categorical_cols):
    """
    Попытаться извлечь имена фичей после ColumnTransformer.
    Возвращает список имён (в порядке, как они соответствуют трансформированным признакам).
    """
    feature_names = list(numeric_cols)  # numeric first
    try:
        cat_transformer = preproc.named_transformers_['cat']
        ohe = cat_transformer.named_steps['onehot']
        # call get_feature_names_out if available
        try:
            names = list(ohe.get_feature_names_out(categorical_cols))
        except Exception:
            try:
                names = list(ohe.get_feature_names(categorical_cols))
            except Exception:
                # fallback: build from categories_
                if hasattr(ohe, "categories_"):
                    names = []
                    for col, cats in zip(categorical_cols, ohe.categories_):
                        for cat in cats:
                            names.append(f"{col}_{cat}")
                else:
                    names = []
        feature_names += names
    except Exception:
        # если не получилось — вернуть только numeric_cols
        pass
    return feature_names
