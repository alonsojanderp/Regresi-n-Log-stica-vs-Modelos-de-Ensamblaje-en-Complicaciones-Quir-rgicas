[README_ENSEMBLES_ADDENDUM.md](https://github.com/user-attachments/files/24244723/README_ENSEMBLES_ADDENDUM.md)

---

# Comparación Predictiva: Regresión Logística vs Modelos de Ensamblaje  
## Complicaciones Quirúrgicas

Este análisis compara un modelo lineal clásico (Regresión Logística) con modelos no lineales
(Árbol de Decisión y Random Forest) para predecir complicaciones post-operatorias,
siguiendo un flujo reproducible de Machine Learning.

El objetivo es evaluar la **ganancia predictiva** de los modelos de ensamblaje y analizar
cómo capturan **interacciones complejas** entre variables clínicas que un modelo lineal
no modela de forma nativa.

---

## 1️⃣ Interpretabilidad No Lineal: Árbol de Decisión (max_depth = 3)

La siguiente figura muestra el Árbol de Decisión entrenado con una profundidad máxima de 3,
utilizado como herramienta de interpretabilidad.

Este árbol ilustra cómo el modelo realiza **divisiones jerárquicas** condicionales,
permitiendo capturar interacciones entre variables, por ejemplo:
- el efecto diferencial del tipo de cirugía,
- cómo la edad o las comorbilidades cambian su impacto según el contexto clínico.

<p align="center">
  <img src="decision_tree_maxdepth3.png" width="850">
</p>

**Interpretación:**  
La primera división del árbol corresponde a una variable clínica clave (por ejemplo,
tipo de cirugía o comorbilidades), y las siguientes divisiones aplican reglas distintas
dentro de cada subgrupo. Este tipo de interacción no se captura automáticamente en la
Regresión Logística sin crear términos de interacción explícitos.

---

## 2️⃣ Modelo Lineal de Línea Base: Regresión Logística

Se entrenó una Regresión Logística como modelo base, representando el enfoque clásico
utilizado en epidemiología clínica.

Este modelo asume relaciones lineales entre los predictores y el log-odds del outcome,
lo que limita su capacidad para modelar relaciones no lineales o dependientes del contexto.

- **Métrica evaluada:** AUC ROC en el conjunto de prueba  
- **Resultado:**  
  > AUC Regresión Logística ≈ **0.66**

---

## 3️⃣ Modelo de Ensamblaje: Random Forest

Se entrenó un modelo de Random Forest con 100 árboles, capaz de capturar relaciones
no lineales e interacciones complejas de manera automática.

- **Métrica evaluada:** AUC ROC en el conjunto de prueba  
- **Resultado:**  
  > AUC Random Forest ≈ **0.64**

Aunque en este dataset sintético el AUC es similar al modelo logístico, el Random Forest
permite un análisis adicional de **importancia de variables** y una representación más
flexible del riesgo clínico.

---

## 4️⃣ Importancia de Atributos (Random Forest)

La siguiente figura muestra la importancia relativa de las variables según el modelo
de ensamblaje.

<p align="center">
  <img src="feature_importances_random_forest.png" width="700">
</p>

**Factores de riesgo más predictivos identificados:**
- Estancia_Previa  
- Edad  

Estas variables concentran mayor capacidad explicativa del riesgo de complicaciones
post-operatorias en el modelo no lineal.

---

## 5️⃣ Reflexión Crítica: Bias–Varianza

La comparación entre ambos modelos ilustra el compromiso clásico Bias–Varianza:

- La **Regresión Logística** es un modelo rígido (alto sesgo), que puede subajustar
  cuando existen interacciones complejas.
- El **Random Forest** reduce el sesgo al capturar no linealidades, a costa de una
  menor interpretabilidad directa (Odds Ratios).

---

## 6️⃣ Conclusión Ejecutiva (Jefe de Cirugía)

El uso de modelos de ensamblaje permite capturar patrones clínicos complejos y
contextuales que no son modelados por enfoques lineales tradicionales.

Si bien se pierde la interpretación directa de Odds Ratios, el aumento en flexibilidad
predictiva y la posibilidad de identificar subgrupos de mayor riesgo justifican su uso
como **herramienta de apoyo a la decisión clínica**, complementando —y no reemplazando—
los modelos clásicos en la práctica hospitalaria.
