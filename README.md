# Telco Customer Churn — Decision Trees and Ensembles

Proyecto educativo de clasificación binaria para comparar árboles de decisión, Random Forest y Gradient Boosting. El objetivo es identificar clientes que abandonan un servicio y comprender el equilibrio entre Precision, Recall y F1.

## Resultado final

Se seleccionó Gradient Boosting mediante validación cruzada y se fijó un umbral de probabilidad de **0.30** usando predicciones out-of-fold (OOF). Después se entrenó el pipeline con todo Train y se evaluó una vez sobre Test, sin reajustar el modelo ni el umbral a partir de sus resultados.

| Métrica | Test |
|---|---:|
| Accuracy | 0.757984 |
| Precision de abandono | 0.530841 |
| Recall de abandono | 0.759358 |
| F1 de abandono | 0.624862 |
| ROC-AUC | 0.846316 |
| Average Precision | 0.666127 |
| Log Loss | 0.415076 |

## Datos y definición del problema

Fuente: [CSV del repositorio de IBM](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).

- Etiqueta: `Churn`, con `Yes → 1` (abandona) y `No → 0` (permanece).
- Se excluyó `customerID` de las entradas predictivas.
- 19 características de entrada.
- División estratificada 80/20, con `random_state=42`.
- Train: 5,634 clientes. Test: 1,409 clientes.
- Distribución en Train: 73.46 % permanece y 26.54 % abandona.

La métrica principal de selección fue F1 de abandono. Precision, Recall y Accuracy se revisaron como métricas complementarias. El experimento utiliza una partición aleatoria estratificada; no valida el desempeño en un periodo futuro ni establece un horizonte operativo de predicción.

## Preprocesamiento y prevención de data leakage

El análisis detallado se realizó únicamente sobre Train. Se encontraron ocho registros con `TotalCharges` en blanco; todos tenían `tenure=0`. Se conservaron como valores faltantes, sin asumir que equivalían a cero.

El pipeline incluye:

1. Conversión de `TotalCharges` a número mediante `pd.to_numeric(errors="coerce")`.
2. Imputación numérica con la mediana aprendida dentro de cada fold.
3. Imputación categórica con la categoría más frecuente dentro de cada fold.
4. One-Hot Encoding con `handle_unknown="ignore"`.
5. Entrenamiento del clasificador.

No se aplicó estandarización para estos modelos basados en árboles. Las medianas y categorías se aprendieron exclusivamente con la parte de entrenamiento de cada fold. En el ajuste final se aprendieron con todo Train.

## Protocolo experimental

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Mismos folds para los candidatos.
- Baseline con `DummyClassifier(strategy="most_frequent")`.
- Comparaciones pequeñas y secuenciales de hiperparámetros.
- Probabilidades OOF para analizar errores y comparar umbrales.
- Test aislado hasta fijar modelo y umbral.

Las medias de cross-validation y los resultados OOF forman parte de la selección. Al reutilizar los folds para comparar configuraciones y elegir el umbral, no constituyen una evaluación independiente ni una validación cruzada anidada.

## Baseline

El baseline siempre predijo la clase mayoritaria:

| Accuracy CV | Precision abandono | Recall abandono | F1 abandono |
|---:|---:|---:|---:|
| 0.734647 | 0 | 0 | 0 |

Su Accuracy relativamente alta no implica utilidad para detectar abandono. Al no emitir predicciones positivas, Precision queda indefinida y se reportó como cero.

## Árbol de decisión

Primero se compararon profundidades, manteniendo `min_samples_leaf=1`:

| Profundidad | F1 Train | F1 validación |
|---|---:|---:|
| 1 | 0.000000 | 0.000000 |
| 3 | 0.485583 | 0.477956 |
| 5 | 0.597151 | 0.564900 |
| 8 | 0.697120 | 0.565042 |
| Sin límite | 0.996814 | 0.496802 |

El árbol sin límite casi ajustó perfectamente Train, pero empeoró en validación: señal de overfitting. Se prefirió profundidad 5 frente a 8 por su menor complejidad y F1 de validación prácticamente equivalente.

Después se compararon mínimos de 1, 5, 20 y 50 ejemplos por hoja. Se conservó **`max_depth=5`, `min_samples_leaf=50`**: F1 de validación 0.566266 y desviación entre folds 0.019644. La diferencia entre los candidatos fue pequeña y no demuestra superioridad estadística.

## Random Forest

Configuración: `n_estimators=200`, `max_depth=None`, `max_features="sqrt"`, `bootstrap=True`, `random_state=42`.

| Mínimo por hoja | F1 Train | F1 validación | Precision validación | Recall validación |
|---:|---:|---:|---:|---:|
| 5 | 0.707299 | 0.573000 | 0.674652 | 0.498328 |
| 20 | 0.609140 | 0.561571 | 0.678677 | 0.479599 |
| 50 | 0.560420 | 0.531516 | 0.688586 | 0.433445 |

Se conservó **`min_samples_leaf=5`**. Las hojas mayores redujeron la diferencia entre Train y validación, pero también redujeron el F1 de validación. Una brecha menor no es suficiente para elegir un modelo.

## Gradient Boosting

Se fijaron `learning_rate=0.1`, `max_depth=2`, `min_samples_leaf=5` y `random_state=42`.

| Árboles | F1 Train | F1 validación | Desviación F1 validación |
|---:|---:|---:|---:|
| 50 | 0.590343 | 0.573940 | 0.026308 |
| 100 | 0.614890 | 0.588274 | 0.023919 |
| 200 | 0.635048 | 0.589459 | 0.017876 |

Se eligieron **100 árboles por economía**, aceptando una diferencia de F1 cercana a 0.0012 frente a 200. No se observó una caída de validación con 200; no se descartó esa configuración por evidencia de overfitting.

Comparación de los candidatos conservados, usando sus decisiones de clase por defecto antes del ajuste del umbral:

| Modelo | F1 medio de validación |
|---|---:|
| Árbol de decisión | 0.566266 |
| Random Forest | 0.573000 |
| Gradient Boosting | 0.588274 |

Se continuó con Gradient Boosting. Es una comparación educativa con búsqueda limitada y secuencial, no una búsqueda exhaustiva ni una demostración de superioridad general del algoritmo. No se ajustaron umbrales para los otros dos modelos.

## Selección del umbral

Se obtuvieron probabilidades OOF de Gradient Boosting mediante `cross_val_predict(method="predict_proba")` y se compararon cuatro umbrales:

| Umbral | Precision | Recall | F1 | Clientes alertados |
|---:|---:|---:|---:|---:|
| 0.30 | 0.548187 | 0.768562 | 0.639933 | 2,096 |
| 0.40 | 0.609131 | 0.651505 | 0.629606 | 1,599 |
| 0.50 | 0.667799 | 0.525753 | 0.588323 | 1,177 |
| 0.60 | 0.716285 | 0.376589 | 0.493643 | 786 |

Se fijó **0.30**, el mayor F1 OOF entre los umbrales probados. Bajar el umbral aumentó la detección de abandonos y la cantidad de falsas alarmas. No se afirma que sea el umbral económicamente óptimo.

## Evaluación final independiente

El pipeline seleccionado se ajustó con todo Train. Se aplicó el umbral 0.30 a las probabilidades de Test.

| Realidad / Predicción | Permanece | Abandona |
|---|---:|---:|
| Permanece | 784 | 251 |
| Abandona | 90 | 284 |

- Se detectaron 284 de 374 abandonos: Recall 75.94 %.
- Se emitieron 535 alertas, de las cuales 284 fueron correctas: Precision 53.08 %.
- Se dejaron escapar 90 abandonos y se generaron 251 falsas alarmas.
- F1 de abandono: 0.624862, frente a 0.639933 OOF durante la selección.

El resultado de Test fue cercano al de selección en esta partición. El modelo y el umbral se conservaron después de observarlo.

## Análisis de errores

Se inspeccionaron cinco falsos negativos y cinco falsos positivos de Test para documentar limitaciones:

- Hubo falsos negativos cerca del umbral, con probabilidades aproximadas de 0.290 y 0.292.
- Hubo un falso positivo cerca del umbral, con probabilidad aproximada de 0.302.
- También hubo errores alejados del umbral: un abandono con probabilidad 0.053 y un cliente que permaneció con probabilidad 0.751.

Estos ejemplos no establecen patrones generales ni explican causalmente las predicciones. Tampoco bastan para evaluar calibración. No se usaron para reajustar el experimento.

## Limitaciones y relación con negocio

- Detectar riesgo de abandono no demuestra que una oferta evite ese abandono.
- La rentabilidad requiere costos de contacto e incentivos, beneficio de conservar clientes y efecto incremental de la intervención.
- Una prueba A/B podría estimar la reducción de abandono atribuible a una oferta, comparando grupos asignados al azar durante el mismo periodo.
- No se evaluaron calibración, deriva temporal, desempeño por subgrupos ni eficacia de intervenciones.
- La imputación por mediana de `TotalCharges` puede ser poco representativa para clientes con `tenure=0`.
- El experimento asume disponibilidad de las características en el momento de predecir; un despliegue requiere verificar su temporalidad y el horizonte de abandono.
- F1 guía la selección educativa, pero no representa directamente utilidad económica.
- Cualquier mejora basada en lo aprendido de Test necesitará una nueva evaluación independiente.

## Reproducción

Se utilizaron Python, pandas y scikit-learn. Descargar el CSV de IBM y colocarlo como `data/Telco-Customer-Churn.csv`. Ejecutar las celdas del notebook en orden, desde la carga hasta la evaluación final.

Los pasos de exploración y selección se conservan para evidenciar el aprendizaje. No deben sustituirse los resultados observados por cifras esperadas. Para reproducibilidad exacta, registrar las versiones del entorno utilizado y mantener el mismo archivo de datos, partición y semillas.

## Aprendizajes

- Cómo un árbol aprende características y cortes mediante reducción de impureza.
- Diferencias entre bias alto y variance alta.
- Regularización mediante profundidad, tamaño de hojas y poda.
- Diversidad y combinación de predicciones en Random Forest.
- Correcciones secuenciales, learning rate y cantidad de árboles en Gradient Boosting.
- Preprocesamiento dentro de los folds y prevención de data leakage.
- Diferencia entre selección con CV/OOF y evaluación final en Test.
- Efecto del umbral sobre Precision, Recall y cantidad de alertas.
- Diferencia entre desempeño predictivo y valor de una intervención de negocio.

Built as part of my journey toward AI/NLP/LLM Engineering. — SM
