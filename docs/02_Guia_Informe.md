# Guía del informe – IEEE doble columna, máximo 6 páginas

Todo lo necesario para escribir el artículo: estructura, presupuesto de páginas, qué escribir en
cada sección (con los números reales), qué figuras y tablas usar, y referencias.

---

## 1. Formato

- Plantilla: **IEEE Conference Template** (clase `IEEEtran`) en Overleaf
  (buscar "IEEE Conference Template" en la galería de plantillas de Overleaf).
- Doble columna, 10 pt, máximo **6 páginas incluyendo referencias y figuras**.
- Figuras: subir los PNG de `figures/`; ancho `\columnwidth` (una columna) o
  `figure*` con `\textwidth` (dos columnas, usar con moderación).
- Tablas: la Tabla III (comparación) ya está generada en LaTeX en
  `results/06_comparison_table.tex` (opcional, ver sección 6 de esta guía).
- Ecuaciones: numeradas con `\begin{equation}`; solo las esenciales.

## 2. Presupuesto de páginas

| Sección | Páginas |
|---|---|
| Título, autores, resumen, palabras clave | 0.4 |
| I. Introducción | 0.5 |
| II. Conjunto de datos y preprocesamiento | 0.9 |
| III. Metodología (3 métodos + diseño) | 1.4 |
| IV. Resultados | 1.6 |
| V. Discusión / comparación | 0.7 |
| VI. Conclusiones | 0.3 |
| Referencias | 0.2 |
| **Total** | **6.0** |

## 3. Figuras y tablas a incluir (máx. ~7 figuras, 3 tablas)

| # | Archivo | Sección | Para qué |
|---|---|---|---|
| Fig. 1 | `02_boxplots_before_after.png` *o* `02_correlation_clean.png` | II | Justifica la limpieza / muestra relaciones |
| Fig. 2 | `01_categorical_vs_cardio.png` | II | Gradientes de colesterol y glucosa, sorpresa de hábitos |
| Fig. 3 | `03_feature_importance.png` | IV-A | MDI vs permutación |
| Fig. 4 | `04_coefficients.png` | IV-B | Dirección de los efectos |
| Fig. 5 | `05_cluster_profiles.png` + `05_cardio_rate_by_cluster.png` | IV-C | Los tres perfiles y su riesgo |
| Fig. 6 | `06_roc_comparison.png` | V | Los tres métodos en una gráfica |
| (opc.) | `05_pca_clusters.png` o `06_confusion_matrices.png` | IV-C / V | Solo si hay espacio |

| # | Contenido | Fuente | Sección |
|---|---|---|---|
| Tabla I | Reglas de limpieza y filas eliminadas | `data/cleaning_summary.csv` | II |
| Tabla II | Razones de odds (6 principales) | `results/04_lr_coefficients.csv` | IV-B |
| Tabla III | Comparación final | `results/06_comparison.csv` / `.tex` | V |

Cada figura necesita un pie que se entienda solo, y debe citarse en el texto
("como se muestra en la Fig. 3, ...").

---

## 4. Sección por sección

### Título (sugerencia)

*"Comparación de Random Forest, Regresión Logística y K-Means para el descubrimiento de
conocimiento en datos de enfermedad cardiovascular"*

### Resumen (≈150–200 palabras) – borrador

> La enfermedad cardiovascular es la principal causa de muerte en el mundo. Este trabajo
> aplica tres técnicas de aprendizaje automático a un conjunto público de 70,000 exámenes
> médicos para identificar los factores asociados a la enfermedad. Tras eliminar el 2.05% de
> registros imposibles, se usaron 68,565 pacientes con 12 variables. Dos clasificadores
> supervisados, Random Forest y Regresión Logística, y un método no supervisado, K-Means, se
> entrenaron sobre la misma división estratificada 80/20. Random Forest obtuvo el mejor
> desempeño (exactitud 73.2%, ROC-AUC 0.800), seguido de cerca por la Regresión Logística
> (72.5%, 0.789); la diferencia es pequeña pero estadísticamente significativa (McNemar,
> p = 0.002). K-Means, sin usar etiquetas, encontró tres perfiles de pacientes – sano,
> metabólico e hipertenso – con tasas de enfermedad de 32.5%, 60.8% y 78.6%. Los tres métodos
> coinciden en que la presión sistólica es el factor de riesgo dominante (razón de odds 1.74
> por cada 10 mmHg), seguida de la edad y el colesterol, mientras que los hábitos
> autodeclarados aportan poca información. Los resultados muestran un compromiso entre la
> pequeña ganancia de exactitud de los ensambles y la interpretabilidad de los modelos
> lineales y de agrupamiento.

**Palabras clave:** aprendizaje automático, enfermedad cardiovascular, random forest, regresión logística, k-means, descubrimiento de conocimiento.

### I. Introducción

1. **Contexto:** las enfermedades cardiovasculares son la principal causa de muerte en el
   mundo (citar OMS). Identificar factores de riesgo temprano ayuda a la prevención.
2. **Problema:** ¿qué variables de un examen médico rutinario se asocian con la enfermedad, y
   qué tan bien la predicen?
3. **Enfoque:** tres técnicas de familias distintas – un ensamble (Random Forest), un modelo
   lineal probabilístico (Regresión Logística) y un método de agrupamiento (K-Means).
4. **Aporte:** comparar el desempeño *y* el conocimiento que da cada técnica; la coincidencia
   entre métodos como evidencia.
5. **Estructura** del artículo (una oración).

### II. Conjunto de datos y preprocesamiento

**A. Conjunto de datos.** Kaggle "Cardiovascular Disease dataset" (S. Ulianova): 70,000
registros, 11 variables + objetivo. Describir los tres grupos de variables:

- objetivas: edad (en días), sexo, estatura, peso;
- de examen: presión sistólica/diastólica, colesterol (1–3), glucosa (1–3);
- subjetivas: fuma, alcohol, actividad física.

Objetivo `cardio`: 50.03% / 49.97% → balanceado.

**B. Análisis exploratorio.** Sin valores faltantes, 24 duplicados. Valores imposibles:
presiones negativas, `ap_hi` hasta 16,020, `ap_lo > ap_hi` en 1,234 filas, estaturas de 55 cm.
Tasa de enfermedad por colesterol: 44.0% → 60.2% → 76.5%; glucosa 48.1% → 59.3% → 62.2%;
fumadores y bebedores con tasas algo *menores* (47.5%, 48.4%) – mencionar como limitación de
la autodeclaración.

**C. Limpieza.** Tabla I con las 7 reglas (24 + 228 + 997 + 103 + 50 + 6 + 27 = 1,435 filas,
2.05%) → 68,565 filas. Justificar eliminar en vez de corregir. Transformaciones: edad en años,
sexo 0/1, IMC.

**Frase clave:** *"Tras la limpieza, la correlación de la presión sistólica con el objetivo
pasó de 0.054 a 0.428, convirtiéndose en el predictor más fuerte; el balance de clases se
mantuvo en 50.5/49.5."*

### III. Metodología

**A. Diseño experimental.** División estratificada 80/20 (54,852 / 13,713), semilla fija,
misma división para todos los métodos. Estandarización ajustada solo con el entrenamiento
(pipeline). Métricas: exactitud, precisión, sensibilidad, F1, ROC-AUC. Comparación
estadística: IC bootstrap 95% (1000 remuestreos) y prueba de McNemar.

**Selección de hiperparámetros (indispensable explicarlo).** Escribir un párrafo con:

- Los hiperparámetros se eligieron con búsqueda en malla (`GridSearchCV`) y validación cruzada
  estratificada de 5 particiones **dentro del conjunto de entrenamiento**, optimizando ROC-AUC.
  Las mismas 5 particiones se usaron para todas las combinaciones.
- El conjunto de prueba **no participó** en la selección; se usó una sola vez al final.
- Mallas: RF 2 × 3 × 3 = 18 combinaciones (90 entrenamientos); RL 7 valores de $C$ en escala
  logarítmica de $10^{-4}$ a $10^{2}$ (35 entrenamientos). Justificación de los candidatos:
  cubrir desde modelos muy restringidos hasta casi sin restricción; escala logarítmica para $C$
  porque su efecto es multiplicativo.
- La mejor combinación se reentrenó con todo el entrenamiento.
- En K-Means, $k$ se eligió con codo y silueta, porque no hay etiquetas para la CV.

Frase sugerida: *"Hyperparameters were selected by grid search with stratified 5-fold
cross-validation on the training set, maximizing ROC-AUC; the test set was used only once,
for the final evaluation."* (traducir si el informe va en español).

En Resultados, mencionar que el AUC de CV y el de prueba casi coinciden (RF 0.8006 vs 0.7995;
RL 0.7918 vs 0.7888), lo que confirma que la evaluación es honesta.

**B. Random Forest.** Ensamble de árboles CART con muestras bootstrap y subconjuntos aleatorios
de variables; impureza de Gini (Ec. 1); probabilidad = promedio de los árboles. Malla: árboles
{100, 200}, profundidad {8, 12, None}, hoja mínima {1, 10, 50}. Importancia: MDI y permutación.

$$G = 1 - \sum_c p_c^2 \tag{1}$$

**C. Regresión Logística.** Modelo sigmoide (Ec. 2), máxima verosimilitud con regularización
L2, $C \in \{10^{-4},\dots,10^{2}\}$. Coeficientes convertidos a razones de odds por unidad
clínica (Ec. 3). Multicolinealidad revisada con VIF.

$$P(y=1\mid\mathbf{x}) = \frac{1}{1+e^{-(\beta_0+\boldsymbol{\beta}^\top\mathbf{x})}} \tag{2}$$

$$OR_j(\Delta) = e^{\beta_j\Delta} \tag{3}$$

**D. K-Means.** Minimiza la WCSS (Ec. 4) con el algoritmo de Lloyd, k-means++, 10 reinicios.
Seis variables clínicas estandarizadas (age, ap_hi, ap_lo, bmi, cholesterol, gluc) – justificar
la exclusión de weight/height (VIF ≈ 90) y de las binarias. $k \in [2, 8]$ por codo y silueta.
Evaluación contra `cardio`: tasa de enfermedad por grupo, ARI, NMI y tasa del grupo como
puntaje de riesgo. PCA para visualizar.

$$J = \sum_{j=1}^{k}\sum_{\mathbf{x}_i\in C_j}\lVert\mathbf{x}_i-\boldsymbol{\mu}_j\rVert^2 \tag{4}$$

### IV. Resultados

**A. Random Forest.** Mejor: 100 árboles, profundidad 12, hoja mínima 50 (AUC CV 0.8006).
Las 5 mejores configuraciones a menos de 0.0001 → el desempeño lo limitan los datos.
Prueba: exactitud 0.7319, precisión 0.7505, sensibilidad 0.6862, F1 0.7169, AUC 0.7995.
Exactitud en entrenamiento 0.7445 → sin sobreajuste. Fig. 3: `ap_hi` domina (MDI 0.478,
permutación 0.138); `ap_lo` e IMC altos en MDI pero ≈ 0 en permutación → redundantes;
colesterol segundo en permutación.

**B. Regresión Logística.** Mejor $C = 0.1$; AUC plano para $C \ge 0.01$. Prueba: exactitud
0.7252, precisión 0.7485, sensibilidad 0.6697, F1 0.7069, AUC 0.7888. Tabla II – razones de odds:

| Factor | Cambio | OR |
|---|---|---|
| Presión sistólica | +10 mmHg | 1.74 |
| Edad | +10 años | 1.68 |
| Colesterol | +1 nivel | 1.65 |
| Peso | +10 kg | 1.14 |
| Presión diastólica | +10 mmHg | 1.12 |
| Actividad física | sí | 0.78 |

VIF: weight 97.6, bmi 91.8, height 26.3 → los coeficientes de tamaño corporal no se
interpretan por separado. Glucosa OR 0.88 → confusión con el colesterol.

**C. K-Means.** Silueta k=2: 0.284, k=3: 0.285, k≥4: ≤ 0.223 → k = 3. Tres perfiles
(Fig. 5): sano (59.5%, presión 118/77, 32.5% de enfermedad), metabólico (10.3%, glucosa 2.74,
colesterol 2.33, 60.8%), hipertenso (30.2%, presión 144/90, IMC 30.2, 78.6%). Hábitos
idénticos entre grupos. ARI 0.147, NMI 0.116. Como puntaje de riesgo: exactitud 0.7018,
AUC 0.7119. PCA 57.5% de varianza: PC1 riesgo global, PC2 metabólico vs hipertenso.

### V. Discusión

1. **Desempeño** – Tabla III + Fig. 6. IC bootstrap 95%: RF exactitud [0.7243, 0.7389],
   AUC [0.7920, 0.8066]; RL exactitud [0.7178, 0.7322], AUC [0.7815, 0.7959]; K-Means
   exactitud [0.6939, 0.7086], AUC [0.7042, 0.7187]. Diferencia RF − RL: exactitud
   [0.0026, 0.0111], AUC [0.0081, 0.0133]. McNemar RF vs RL: p = 0.0021 (475 vs 384
   desacuerdos). **La ventaja de RF es real pero pequeña** (0.7 puntos): las relaciones son
   mayormente lineales y las no linealidades aportan poco.
2. **Valor de las etiquetas** – K-Means llega a 70.2% de exactitud sin etiquetas y con la
   mitad de las variables; la brecha de AUC (0.71 vs 0.80) viene de ordenar pacientes
   *dentro* de cada perfil. Las diferencias con K-Means también son significativas
   (p < 10⁻¹⁵).
3. **Coincidencia del conocimiento** – los tres métodos coinciden: presión sistólica > edad >
   colesterol; diastólica redundante; hábitos poco informativos. La coincidencia
   independiente aumenta la confianza.
4. **Interpretabilidad vs exactitud** – RF: mejor exactitud, importancia sin dirección;
   RL: razones de odds, clínicamente legibles, casi igual de exacta; K-Means: fenotipos útiles
   para estratificar pacientes.
5. **Perspectiva clínica** – sensibilidad 61–69%: cerca de un tercio de los enfermos no se
   detecta con el umbral 0.5; bajar el umbral cambia falsas alarmas por detección.
6. **Limitaciones** – variables gruesas (colesterol/glucosa de 3 niveles), hábitos
   autodeclarados, una sola fuente, asociaciones y no causalidad, las filas eliminadas eran
   más a menudo enfermos (1,041 vs 367), silueta ≈ 0.28 (grupos suaves).

### VI. Conclusiones

- La presión sistólica es el factor más fuerte (OR 1.74 por 10 mmHg), seguida de la edad
  (1.68 por década) y el colesterol (1.65 por nivel).
- Random Forest es el más exacto (73.2%, AUC 0.80), pero la Regresión Logística es casi igual
  de buena y totalmente interpretable.
- K-Means descubrió tres perfiles de riesgo clínicamente coherentes sin etiquetas; el perfil
  hipertenso tiene el mayor riesgo.
- Trabajo futuro: ajuste del umbral para mejorar la sensibilidad, gradient boosting, términos
  de interacción, modelos de mezcla gaussiana, validación externa.

### Referencias (estilo IEEE)

```
[1] World Health Organization, "Cardiovascular diseases (CVDs)," Fact sheet, 2021.
[2] S. Ulianova, "Cardiovascular Disease dataset," Kaggle, 2019. [Online]. Available:
    https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
[3] L. Breiman, "Random forests," Mach. Learn., vol. 45, no. 1, pp. 5-32, 2001.
[4] D. W. Hosmer, S. Lemeshow, and R. X. Sturdivant, Applied Logistic Regression, 3rd ed.
    Hoboken, NJ, USA: Wiley, 2013.
[5] S. Lloyd, "Least squares quantization in PCM," IEEE Trans. Inf. Theory, vol. 28, no. 2,
    pp. 129-137, 1982.
[6] D. Arthur and S. Vassilvitskii, "k-means++: The advantages of careful seeding," in
    Proc. 18th ACM-SIAM SODA, 2007, pp. 1027-1035.
[7] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of
    cluster analysis," J. Comput. Appl. Math., vol. 20, pp. 53-65, 1987.
[8] L. Hubert and P. Arabie, "Comparing partitions," J. Classif., vol. 2, pp. 193-218, 1985.
[9] Q. McNemar, "Note on the sampling error of the difference between correlated proportions
    or percentages," Psychometrika, vol. 12, no. 2, pp. 153-157, 1947.
[10] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Mach. Learn. Res.,
     vol. 12, pp. 2825-2830, 2011.
[11] T. Hastie, R. Tibshirani, and J. Friedman, The Elements of Statistical Learning,
     2nd ed. New York, NY, USA: Springer, 2009.
```

Verificar cada referencia (páginas, año) antes de entregar.

---

## 5. Lista de verificación

- [ ] ≤ 6 páginas, IEEE doble columna, autores y afiliación.
- [ ] Se indica explícitamente que el conjunto tiene ≥ 50,000 registros (70,000 crudos, 68,565 limpios).
- [ ] Las tres técnicas descritas con al menos una ecuación cada una.
- [ ] Se indica que todos los métodos usan la misma división y métricas.
- [ ] Cada figura y tabla citada en el texto y con pie.
- [ ] Tabla de comparación + ROC comparativa presentes.
- [ ] El conocimiento obtenido queda claro (no solo métricas).
- [ ] Limitaciones y "asociación ≠ causalidad" mencionadas.
- [ ] Mencionar el uso de IA como apoyo, si el curso lo pide.
- [ ] Cada integrante puede explicar cada sección.

---

## 6. Archivos de `results/` y cómo usarlos

Los scripts guardan ahí sus resultados para que el paso 6 los compare y para que el informe
use números exactos sin copiarlos de la consola.

| Archivo | Contenido | Uso |
|---|---|---|
| `03_rf_metrics.json` | Métricas y mejores hiperparámetros de RF | Lo lee el paso 6; números de IV-A |
| `03_rf_predictions.csv` | Por paciente de prueba: clase real, predicha, probabilidad | Lo lee el paso 6 (ROC, bootstrap, McNemar) |
| `03_rf_feature_importance.csv` | MDI y permutación por variable | Texto de IV-A |
| `04_lr_metrics.json` | Métricas y mejor C de RL | Lo lee el paso 6; IV-B |
| `04_lr_predictions.csv` | Igual que el de RF | Lo lee el paso 6 |
| `04_lr_coefficients.csv` | β estandarizado, OR por 1 desviación, OR por unidad clínica | Tabla II |
| `04_lr_vif.csv` | VIF por variable | Una frase en IV-B |
| `05_km_metrics.json` | k, silueta, ARI, NMI, métricas como puntaje de riesgo | Lo lee el paso 6; IV-C |
| `05_km_predictions.csv` | Igual que los anteriores + grupo de cada paciente | Lo lee el paso 6 |
| `05_km_profiles.csv` | Medias de cada variable por grupo | Describir los perfiles en IV-C |
| `05_km_k_selection.csv` | Inercia y silueta para k = 2…8 | Justificar k = 3 |
| `06_comparison.csv` | Tabla final de los 3 modelos | Tabla III |
| `06_comparison_table.tex` | La misma Tabla III ya escrita en LaTeX | **Opcional:** pegar en Overleaf |
| `06_bootstrap_ci.csv` | IC 95% de exactitud y AUC | Discusión (V) |
| `06_mcnemar.csv` | Pruebas de McNemar por pares | Discusión (V) |
| `data/cleaning_summary.csv` | Filas eliminadas por regla | Tabla I |

**Sobre el `.tex`:** el informe en formato IEEE normalmente se escribe en LaTeX (Overleaf).
Ese archivo es solo una tabla lista para copiar dentro del documento, con el mejor valor de
cada fila en negrita. Si el informe se escribe en Word, se ignora y se usa
`06_comparison.csv` para armar la tabla a mano.
