"""
comparacion_ensembles.py
Comparación Predictiva: Regresión Logística (línea base) vs Ensamblajes en Complicaciones Quirúrgicas

Requisitos:
- Dataset sintético (n=300)
- One-Hot Encoding para Tipo_Cirugia
- Split 70/30
- DecisionTreeClassifier (max_depth=3) + plot_tree guardado
- LogisticRegression + AUC test
- RandomForestClassifier (n_estimators=100) + AUC test
- Gráfico de feature_importances_ guardado

Ejecutar:
  python comparacion_ensembles.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

SEED = 42


def make_synthetic_dataset(n: int = 300, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    edad = np.clip(rng.normal(58, 12, n), 18, 90)
    comorb = np.clip(rng.normal(4.2, 2.4, n), 0, 10)
    tipo = rng.choice([1, 2, 3], size=n, p=[0.35, 0.40, 0.25])  # 1=Menor, 2=Media, 3=Mayor
    estancia = np.clip(rng.gamma(shape=2.2, scale=2.0, size=n), 0, 25)

    tipo_mayor = (tipo == 3).astype(int)
    tipo_media = (tipo == 2).astype(int)

    # Interacciones (no linealidad efectiva)
    logit = (
        -4.2
        + 0.03 * (edad - 55)
        + 0.35 * (comorb - 4)
        + 0.10 * (estancia - 4)
        + 0.75 * tipo_media
        + 1.25 * tipo_mayor
        + 0.02 * (edad - 55) * tipo_mayor
        + 0.08 * (comorb - 4) * tipo_mayor
    )

    p = 1 / (1 + np.exp(-logit))
    complicacion = rng.binomial(1, p)

    return pd.DataFrame(
        {
            "Edad": edad.round(0).astype(int),
            "Comorbilidades_Indice": comorb.round(1),
            "Tipo_Cirugia": tipo.astype(int),
            "Estancia_Previa": estancia.round(1),
            "Complicacion": complicacion.astype(int),
        }
    )


def main() -> None:
    out_dir = Path(".")  # ejecutar dentro del repo
    df = make_synthetic_dataset(n=300, seed=SEED)

    X = df.drop(columns=["Complicacion"])
    y = df["Complicacion"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )

    cat_features = ["Tipo_Cirugia"]
    num_features = ["Edad", "Comorbilidades_Indice", "Estancia_Previa"]

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", "passthrough", num_features),
        ],
        remainder="drop"
    )

    preprocess.fit(X_train)
    ohe = preprocess.named_transformers_["cat"]
    cat_names = ohe.get_feature_names_out(cat_features).tolist()
    feature_names = cat_names + num_features

    # A) Árbol de decisión (max_depth=3) + figura
    tree_pipe = Pipeline(steps=[
        ("prep", preprocess),
        ("clf", DecisionTreeClassifier(max_depth=3, random_state=SEED))
    ])
    tree_pipe.fit(X_train, y_train)

    tree_png = out_dir / "decision_tree_maxdepth3.png"
    plt.figure(figsize=(16, 8))
    plot_tree(
        tree_pipe.named_steps["clf"],
        feature_names=feature_names,
        class_names=["No", "Si"],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True
    )
    plt.tight_layout()
    plt.savefig(tree_png, dpi=200)
    plt.close()

    # B) Logística (línea base)
    log_pipe = Pipeline(steps=[
        ("prep", preprocess),
        ("clf", LogisticRegression(max_iter=3000, solver="lbfgs"))
    ])
    log_pipe.fit(X_train, y_train)
    proba_log = log_pipe.predict_proba(X_test)[:, 1]
    auc_log = roc_auc_score(y_test, proba_log)

    # C) Ensamblaje: Random Forest
    rf_pipe = Pipeline(steps=[
        ("prep", preprocess),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1))
    ])
    rf_pipe.fit(X_train, y_train)
    proba_rf = rf_pipe.predict_proba(X_test)[:, 1]
    auc_rf = roc_auc_score(y_test, proba_rf)

    # D) Importancias + figura
    rf = rf_pipe.named_steps["clf"]
    importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)

    imp_png = out_dir / "feature_importances_random_forest.png"
    plt.figure(figsize=(10, 6))
    importances.head(12).sort_values().plot(kind="barh")
    plt.tight_layout()
    plt.savefig(imp_png, dpi=200)
    plt.close()

    print("\n=== Resultados ===")
    print("Prevalencia Complicacion=1:", f"{y.mean():.3f}")
    print(f"AUC LogisticRegression (test): {auc_log:.3f}")
    print(f"AUC RandomForest (test): {auc_rf:.3f}")
    print("\nFiguras guardadas:")
    print(" -", tree_png)
    print(" -", imp_png)
    print("\nTop 5 importancias:")
    print(importances.head(5))


if __name__ == "__main__":
    main()
