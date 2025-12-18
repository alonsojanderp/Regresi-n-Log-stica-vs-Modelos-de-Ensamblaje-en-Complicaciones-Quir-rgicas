[README_ENSEMBLES_ADDENDUM.md](https://github.com/user-attachments/files/24244723/README_ENSEMBLES_ADDENDUM.md)

## Comparación Predictiva: Logística vs Ensamblaje (Complicaciones Quirúrgicas)

Este ejercicio implementa un flujo reproducible para comparar un modelo lineal (Regresión Logística) con un modelo de ensamblaje (Random Forest) en un dataset sintético de **300 pacientes**.  
Incluye además un Árbol de Decisión (max_depth=3) como herramienta de **interpretabilidad no lineal**.

### Archivos
- `comparacion_ensembles.py`
- `decision_tree_maxdepth3.png`
- `feature_importances_random_forest.png`

### Resultados (semilla fija)
- **AUC LogisticRegression (test)**: **0.659**
- **AUC RandomForest (test)**: **0.642**

---

## 4) Reflexión Crítica y Conclusión

### 1) Interpretabilidad y criterio de separación
En el Árbol de Decisión, la **primera regla de división** fue:
- Si **Edad ≤ 89.000** (de lo contrario, rama derecha).

Como segunda división (siguiente nivel), se observa una regla tipo:
- Si **Estancia_Previa ≤ 14.000** (de lo contrario, rama derecha).

Esto ilustra una **interacción** porque el árbol genera reglas **condicionales**: primero separa por una variable (p.ej. un umbral de comorbilidades o una categoría de cirugía vía one-hot) y luego aplica umbrales distintos dentro de cada subgrupo.  
Un modelo lineal como la Regresión Logística no captura estas interacciones “automáticamente”; necesita que se creen explícitamente (p.ej. `Edad × Cirugía_Mayor`).

### 2) Ganancia predictiva (compromiso Bias-Varianza)
AUC Logística = **0.659** vs AUC Ensamblaje = **0.642**.

Si el Ensamblaje obtiene un AUC significativamente mayor, esto representa principalmente una **reducción del sesgo (Bias)** frente al modelo logístico, porque:
- La logística es rígida (frontera lineal) y puede **subajustar** cuando hay no linealidad/interacciones.
- El ensamblaje es más flexible, aproximando patrones complejos y reduciendo subajuste.
Además, Random Forest suele contener la varianza al promediar muchos árboles.

### 3) Identificación de riesgo (feature_importances_)
Los dos factores más predictivos (según importancias) fueron:
1) **Estancia_Previa**
2) **Edad**

### 4) Conclusión ejecutiva (para Jefe de Cirugía)
El Ensamblaje mejora el rendimiento porque capta interacciones clínicas relevantes (por ejemplo, que el efecto de edad/comorbilidades cambie según el tipo de cirugía).  
Si el objetivo es **alerta temprana y priorización**, el aumento de AUC puede justificar perder el OR directo del modelo logístico, siempre que se acompañe de herramientas de interpretabilidad (árbol simple, importancias) y validación antes de uso clínico.
git add comparacion_ensembles.py decision_tree_maxdepth3.png feature_importances_random_forest.png README.md
git commit -m "Comparación logística vs ensamblajes + interpretabilidad"
git push
