# Guía de la presentación – video de máximo 6 minutos, aparecen todos los integrantes

El plan supone **4 integrantes** (A, B, C, D). Con 3, unir los bloques 3 y 4; con 2, A toma
los bloques 1–3 y B los bloques 4–6.

---

## 1. Reglas

- Total ≤ **6:00** – apuntar a **5:30** para tener margen.
- **Todos los integrantes aparecen en cámara** (cara visible, al menos mientras hablan).
- ~130 palabras por minuto hablando claro → ≈ 700 palabras en total.
- Una idea por diapositiva, números grandes, pocas palabras. Figuras de `figures/`.

## 2. Cronograma y diapositivas

| Tiempo | Diapositiva | Habla | Contenido |
|---|---|---|---|
| 0:00–0:30 | 1. Título + problema | A | Equipo, ECV principal causa de muerte, pregunta |
| 0:30–1:15 | 2. Conjunto de datos | A | 70 mil registros, 12 variables, objetivo balanceado |
| 1:15–1:50 | 3. Limpieza | A | 2.05% eliminado, correlación de ap_hi 0.054 → 0.428 |
| 1:50–2:50 | 4. Random Forest | B | Cómo funciona + figura de importancia |
| 2:50–3:50 | 5. Regresión Logística | C | Sigmoide + razones de odds |
| 3:50–4:50 | 6. K-Means | D | Tres perfiles + tasa de enfermedad |
| 4:50–5:30 | 7. Comparación | B / C | ROC + tabla, exactitud vs interpretabilidad |
| 5:30–5:50 | 8. Conclusiones | D (o todos) | Tres hallazgos, cierre |

## 3. Guion (borrador, ≈ 700 palabras)

**Diapositiva 1 – A (30 s)**
"Hola, somos [nombres]. La enfermedad cardiovascular es la principal causa de muerte en el
mundo. En este proyecto nos preguntamos: ¿qué factores de un examen médico rutinario se
asocian con la enfermedad, y qué tan bien puede predecirla el aprendizaje automático?
Comparamos tres técnicas: Random Forest, Regresión Logística y K-Means."

**Diapositiva 2 – A (45 s)** – figura `01_categorical_vs_cardio.png`
"Usamos un conjunto de Kaggle con 70,000 exámenes médicos. Cada paciente tiene edad, sexo,
estatura, peso, presión arterial, niveles de colesterol y glucosa, y si fuma, toma alcohol o
hace actividad física, según lo que declaró. El objetivo indica si tiene enfermedad
cardiovascular, y las clases están balanceadas: 50/50. Ya en la exploración vimos que la
enfermedad aumenta con el colesterol, del 44% al 76%."

**Diapositiva 3 – A (35 s)** – figura `02_boxplots_before_after.png`
"Los datos tenían valores imposibles: presiones negativas o valores como 16,000. Eliminamos
las filas fuera de rangos médicos, solo el 2% de los datos. El efecto fue grande: la
correlación de la presión sistólica con la enfermedad pasó de 0.05 a 0.43 y se volvió el
predictor más fuerte. Nos quedamos con 68,565 pacientes."

**Diapositiva 4 – B (60 s)** – figura `03_feature_importance.png`
"Nuestro primer modelo es Random Forest. Entrena muchos árboles de decisión, cada uno con una
muestra aleatoria de pacientes y un subconjunto aleatorio de variables, y promedia sus votos.
Esto reduce el sobreajuste de un solo árbol. Probamos 18 combinaciones de hiperparámetros, como
la profundidad de los árboles, con validación cruzada de 5 particiones dentro del
entrenamiento; el conjunto de prueba solo se usó al final. Llegó a 73.2% de exactitud y un AUC
de 0.80, casi sin sobreajuste. La importancia
de variables muestra la presión sistólica como factor dominante, luego el colesterol y la
edad. La presión diastólica y el IMC parecen importantes al principio, pero la importancia por
permutación muestra que son redundantes con la sistólica y el peso."

**Diapositiva 5 – C (60 s)** – figura `04_coefficients.png` + tabla de razones de odds
"Nuestro segundo modelo es la Regresión Logística. Combina las variables de forma lineal y
convierte el resultado en una probabilidad con la función sigmoide. Su exactitud fue 72.5%,
solo 0.7 puntos menos que Random Forest, pero su gran ventaja es la interpretación: cada
coeficiente se convierte en una razón de odds. Cada 10 mmHg de presión sistólica multiplican
los odds de enfermedad por 1.74, cada década de edad por 1.68 y cada nivel de colesterol por
1.65. La actividad física reduce los odds un 22%."

**Diapositiva 6 – D (60 s)** – figuras `05_cluster_profiles.png` + `05_cardio_rate_by_cluster.png`
"La tercera técnica, K-Means, es no supervisada: nunca ve quién está enfermo. Agrupa pacientes
parecidos minimizando la distancia al centro de cada grupo. Con el coeficiente de silueta
elegimos tres grupos, y tienen sentido médico: un perfil sano con 32% de enfermedad, un perfil
metabólico con glucosa y colesterol altos con 61%, y un perfil hipertenso con 79%. O sea, el
mayor riesgo viene de la presión arterial, no de la glucosa."

**Diapositiva 7 – B o C (40 s)** – figura `06_roc_comparison.png` + tabla de comparación
"Comparando los tres: Random Forest es el más exacto, y la prueba de McNemar confirma que su
ventaja sobre la Regresión Logística es real, aunque pequeña. La Regresión Logística es casi
igual de buena y mucho más fácil de explicar, y K-Means llega a 70% de exactitud sin usar
etiquetas. Lo más importante: tres métodos muy distintos llegan a la misma conclusión."

**Diapositiva 8 – D o todos (20 s)**
"Nuestras conclusiones: la presión sistólica es el principal factor de riesgo, seguida de la
edad y el colesterol; los hábitos autodeclarados aportan poca información; y hay un compromiso
entre exactitud e interpretabilidad. ¡Gracias!"

## 4. Consejos de grabación

- Grabar cada parte por separado (pantalla + cámara, por ejemplo OBS, Zoom o Teams) y unir, o
  grabar una llamada grupal compartiendo las diapositivas.
- Ensayar con cronómetro; recortar palabras, no hablar más rápido.
- Revisar el audio: cuarto silencioso, micrófono de audífonos.
- Poner los nombres en la primera diapositiva y como subtítulo cuando habla cada integrante.
- Exportar en MP4 1080p y ver el video completo una vez antes de entregar.

## 5. Preguntas que cada integrante debe poder responder

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué este conjunto de datos? | ≥ 50 mil registros (70 mil), estructura limpia, objetivo balanceado, relevancia médica |
| ¿Por qué eliminar y no corregir atípicos? | Corregir exige adivinar; solo afectaba al 2% |
| ¿Por qué división estratificada y misma semilla? | Mismo balance en entrenamiento y prueba; comparación justa |
| ¿Qué es un hiperparámetro? | Ajuste que fijamos antes de entrenar (C, max_depth, k); controla la complejidad. Los parámetros (β, cortes, centroides) los aprende el modelo |
| ¿Qué es la validación cruzada? | 5 rotaciones entrenar/validar dentro del entrenamiento para elegir hiperparámetros; mismas particiones para todas las combinaciones |
| ¿Cuántas pruebas se hicieron? | RF: 18 combinaciones × 5 = 90 entrenamientos; RL: 7 valores de C × 5 = 35 |
| ¿Cómo eligieron los valores candidatos? | De muy restringido a casi sin restricción, con saltos grandes; C en escala logarítmica porque su efecto es multiplicativo |
| ¿Por qué no elegir con el conjunto de prueba? | Dejaría de representar pacientes nuevos y el resultado sería optimista; se usó una sola vez al final |
| ¿El AUC de CV y el de prueba son lo mismo? | No: el de CV (sobre 1/5 del entrenamiento) elige; el de prueba (20% guardado) reporta. Casi coinciden (0.8006 vs 0.7995) |
| ¿Por qué RF no necesita escalado? | Los árboles comparan una variable con un umbral; las unidades no importan |
| ¿Qué es la impureza de Gini? | $1-\sum p_c^2$; 0 = nodo puro, 0.5 = 50/50 |
| ¿Por qué muchos árboles superan a uno? | Promediar árboles decorrelacionados reduce la varianza |
| ¿MDI vs permutación? | MDI = qué tanto se usó; permutación = qué se pierde sin ella |
| ¿Qué es la sigmoide? | $1/(1+e^{-z})$, convierte un puntaje en probabilidad |
| ¿Qué es una razón de odds? | Cambio multiplicativo de los odds por unidad; >1 riesgo, <1 protector |
| ¿Qué hace C? | Inverso de la fuerza de regularización; C pequeño → coeficientes más pequeños |
| ¿Qué es el VIF? | $1/(1-R^2)$; cuánto explican las otras variables a una variable |
| ¿Por qué la glucosa sale negativa en RL? | Confusión con el colesterol; es el efecto "con las demás fijas" |
| ¿Fumar protege? | No – sesgo de autodeclaración, grupo pequeño, causalidad inversa |
| ¿Cómo funciona K-Means? | Asignar al centroide más cercano, mover el centroide a la media, repetir |
| ¿Por qué escalar para K-Means? | Usa distancias; si no, la presión domina por sus unidades |
| ¿Por qué excluir binarias de K-Means? | Binarias raras escaladas crean grupos artificiales |
| ¿Qué es la silueta? | $(b-a)/\max(a,b)$; cohesión vs separación |
| ¿Por qué el ARI es bajo? | 3 grupos vs 2 clases; los grupos son perfiles de riesgo, no diagnósticos |
| ¿Por qué el AUC de K-Means es menor? | Solo 3 puntajes posibles → no ordena dentro de un grupo |
| ¿Qué muestra el PCA? | PC1 riesgo global, PC2 metabólico vs hipertenso (57.5% de varianza) |
| ¿La diferencia RF vs RL es real? | Sí: McNemar p = 0.002 e IC de la diferencia sin 0; pero es pequeña (0.7 puntos) |
| ¿Mejor modelo? | RF por exactitud, RL por interpretación |
| ¿Principal limitación? | Variables gruesas/autodeclaradas; asociaciones, no causalidad |
