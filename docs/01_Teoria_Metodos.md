# Teoría de los métodos – Proyecto Enfermedad Cardiovascular

Este documento explica en profundidad cada método, ecuación y concepto usado en el proyecto.
El objetivo es que cada integrante pueda explicar *por qué* se hizo cada paso y *cómo*
funciona cada algoritmo, no solo qué resultados dio.

Contenido

1. Conceptos de análisis de datos (EDA y limpieza)
2. Diseño experimental (train/test, validación cruzada, fuga de datos, escalado)
3. Métricas de evaluación
4. Método 1 – Random Forest
5. Método 2 – Regresión Logística
6. Método 3 – K-Means (y PCA)
7. Comparación estadística de modelos
8. Comparación de los tres métodos
9. Glosario

---

## 1. Conceptos de análisis de datos

### 1.1 Correlación de Pearson

Para dos variables $X$ y $Y$ con $N$ observaciones:

$$r_{XY} = \frac{\sum_{i=1}^{N}(x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum_{i=1}^{N}(x_i-\bar{x})^2}\;\sqrt{\sum_{i=1}^{N}(y_i-\bar{y})^2}} \in [-1, 1]$$

El numerador es la **covarianza** (sin normalizar): es positiva cuando ambas variables tienden
a estar por encima (o por debajo) de su media al mismo tiempo. El denominador divide por las
desviaciones estándar para que el resultado no dependa de las unidades.

- $r = +1$: relación lineal creciente perfecta; $r = -1$: decreciente perfecta; $r = 0$: sin relación *lineal*.
- **Limitaciones:** (1) solo mide relaciones lineales – una relación en forma de U puede dar
  $r \approx 0$; (2) es muy sensible a valores atípicos, porque las desviaciones se elevan al cuadrado.

**Correlación biserial puntual.** Cuando una variable es binaria (el objetivo `cardio` ∈ {0, 1}),
la fórmula de Pearson equivale a:

$$r_{pb} = \frac{\bar{x}_1 - \bar{x}_0}{s_x}\sqrt{p(1-p)}$$

donde $\bar{x}_1, \bar{x}_0$ son las medias de $X$ en enfermos y sanos, $s_x$ la desviación
estándar de $X$ y $p$ la proporción de enfermos. Es decir, la correlación con el objetivo mide
**qué tan diferente es la media de la variable entre las dos clases**.

**Evidencia en el proyecto:** la presión sistólica (`ap_hi`) tenía $r = 0.054$ en los datos
crudos y $r = 0.428$ tras eliminar el 2.05% de filas imposibles. Valores como
`ap_hi = 16020` inflaban $s_x$ unas 10 veces (desviación 154 → 16.7), lo que reducía $r$.

### 1.2 Valores atípicos y reglas de limpieza

Un **valor atípico (outlier)** es un valor lejano al resto. Hay dos tipos:

- **Reales pero extremos** (un paciente con presión 200/120) – se conservan.
- **Errores** (presión −150, estatura de 55 cm en un adulto, `ap_lo > ap_hi`) – se eliminan o corrigen.

Se usaron **reglas por rangos médicos** (límites plausibles), no reglas estadísticas como
"3 desviaciones estándar", porque una regla estadística calculada sobre datos contaminados
también queda contaminada (la desviación de `ap_hi` era 154).

Se decidió **eliminar** en vez de **corregir** (por ejemplo 1100 → 110) porque corregir exige
adivinar, y una corrección equivocada introduce errores silenciosos. Con solo el 2.05% de filas
afectadas, eliminar cuesta poca información.

Reglas aplicadas en orden: duplicados; $60 \le ap\_hi \le 250$; $40 \le ap\_lo \le 200$;
$ap\_lo < ap\_hi$ (la diastólica es menor que la sistólica por definición);
$120 \le height \le 220$; $30 \le weight \le 200$; $13 \le IMC \le 60$.

### 1.3 Índice de Masa Corporal (IMC / BMI)

$$IMC = \frac{\text{peso (kg)}}{\text{estatura (m)}^2}$$

Categorías de la OMS: < 18.5 bajo peso, 18.5–24.9 normal, 25–29.9 sobrepeso, ≥ 30 obesidad.
Combina dos variables débiles en un factor de riesgo clínico conocido.

---

## 2. Diseño experimental

### 2.1 División entrenamiento / prueba

Los datos se dividen una sola vez: **80% entrenamiento (54,852 filas)** y **20% prueba (13,713 filas)**.

- El modelo se construye solo con el conjunto de entrenamiento.
- El conjunto de prueba simula "pacientes nuevos" y se usa **una sola vez**, al final, para reportar el desempeño.
- División **estratificada** (`stratify=y`): ambos conjuntos mantienen la misma proporción de clases (49.47% y 49.48% enfermos).
- **Semilla fija** (`random_state=42`): los resultados son reproducibles y los tres métodos usan
  exactamente las mismas filas, requisito para una comparación justa.

### 2.2 Validación cruzada de k particiones (CV)

Para elegir hiperparámetros sin tocar el conjunto de prueba, el entrenamiento se divide en
$k=5$ particiones (folds). Para cada configuración candidata:

1. Se entrena con 4 particiones y se valida con la restante.
2. Se repite 5 veces, rotando la partición de validación.
3. Puntaje = media de los 5 puntajes de validación (su desviación indica estabilidad).

$$\text{Puntaje CV} = \frac{1}{k}\sum_{f=1}^{k} \text{puntaje}\big(\text{modelo entrenado en } D \setminus D_f,\; D_f\big)$$

La **búsqueda en malla** (`GridSearchCV`) evalúa todas las combinaciones de una malla de
hiperparámetros con CV y se queda con la mejor, que luego se reentrena con todo el
entrenamiento. Se usó **ROC-AUC** como métrica de selección (ver §3.6).

#### Parámetros vs hiperparámetros

| | Parámetro | Hiperparámetro |
|---|---|---|
| Quién lo decide | El algoritmo, aprendiéndolo de los datos | Nosotros, antes de entrenar |
| Ejemplos | β de la RL, cortes de cada árbol, centroides | `C`, `max_depth`, `min_samples_leaf`, `n_estimators`, `k` |
| Cómo se obtiene | Entrenando (`fit`) | Probando valores con CV |

Los hiperparámetros controlan **la complejidad del modelo** (equilibrio sobreajuste–subajuste).
No se pueden elegir con el error de entrenamiento, porque este siempre premia el modelo más
complejo (memorizar da 100%). Tampoco con el conjunto de prueba, porque entonces la prueba
dejaría de representar "pacientes nuevos" y el resultado final sería optimista.

#### Cómo funciona en el proyecto

- Las **5 particiones son idénticas para todas las combinaciones** (`StratifiedKFold` con
  `random_state=42`), así una combinación gana por sus hiperparámetros y no por la suerte de los
  pacientes que le tocaron. Cada partición mantiene ≈ 49.5% de enfermos (estratificada).
- **Random Forest:** 2 × 3 × 3 = 18 combinaciones × 5 rondas = **90 entrenamientos** (56 s).
  **Regresión Logística:** 7 valores de C × 5 rondas = **35 entrenamientos**.
- Se ajustaron solo los hiperparámetros que más controlan la complejidad; los demás quedaron
  por defecto (`max_features="sqrt"`, criterio Gini, penalización L2).
- **K-Means** no tiene etiquetas, así que su `k` se eligió con codo y silueta (§6.6), no con CV.

#### Cómo se eligieron los valores candidatos

No hay una fórmula; se siguen criterios prácticos:

- **Cubrir de simple a complejo:** un valor muy restrictivo, uno intermedio y uno casi sin
  restricción. `max_depth`: 8, 12, `None`; `min_samples_leaf`: 1 (por defecto), 10, 50.
- **Saltos grandes:** primero se busca la zona del óptimo, no el decimal exacto.
- **`n_estimators` solo 100 y 200:** más árboles casi nunca empeoran, solo estabilizan y tardan
  más; pasados unos cientos la mejora es mínima.
- **Regresión Logística en escala logarítmica:** $C \in \{10^{-4}, 10^{-3}, \dots, 10^{2}\}$.
  $C$ actúa de forma multiplicativa, así que pasar de 0.001 a 0.01 cambia tanto como pasar de
  10 a 100; una escala lineal (1, 2, 3…) desperdiciaría pruebas.
- **Costo:** cada combinación extra son 5 entrenamientos más.

**¿Era suficiente la malla?** El ganador de RF quedó en un extremo (`min_samples_leaf = 50`),
lo que podría sugerir buscar más allá; pero las 5 mejores combinaciones empataron (diferencias
de 0.0001 con desviación 0.002), así que ampliar la malla ganaría una cantidad despreciable.
En RL, el AUC fue plano para todo $C \ge 0.01$.

#### AUC de validación vs AUC de prueba

```
68,565 pacientes
├── 80% entrenamiento (54,852)
│     └── CV: en cada ronda entrena con 4/5 (~43,900) y mide el AUC en el 1/5 restante (~10,970)
│           → AUC de CV: sirve para ELEGIR hiperparámetros
└── 20% prueba (13,713): no participa en la CV
      → AUC de prueba: se calcula UNA vez al final para REPORTAR el desempeño
```

- El AUC no mide "la calidad del entrenamiento": mide qué tan bien **ordena** el modelo a
  pacientes que **no vio**. Tampoco cuenta aciertos (eso es la exactitud); usa las probabilidades.
- **Proyecto:** RF AUC de CV 0.8006 vs prueba 0.7995; RL 0.7918 vs 0.7888. Que casi coincidan
  confirma que la CV estimó bien el desempeño con pacientes nuevos.

### 2.3 Fuga de datos (data leakage)

**Fuga de datos** = información de validación o prueba que entra al proceso de entrenamiento y
produce resultados demasiado optimistas. Ejemplo: ajustar `StandardScaler` con todo el conjunto
antes de dividir; la media y desviación de la prueba influirían en el entrenamiento.
Cómo se evitó en este proyecto:

- Regresión Logística: el escalador va dentro de un `Pipeline`, así en cada partición de CV se ajusta solo con las particiones de entrenamiento.
- K-Means: el escalador se ajusta solo con `X_train` y luego se aplica a `X_test`.
- Se eliminaron duplicados para que un mismo paciente no quede en entrenamiento y prueba.

### 2.4 Estandarización (puntaje z)

$$z = \frac{x - \mu}{\sigma}$$

Después, cada variable tiene media 0 y desviación estándar 1.

- **Necesaria** en métodos basados en distancias (K-Means) y en sumas ponderadas con penalización (Regresión Logística).
- **No necesaria** en árboles (Random Forest): un corte "$x \le t$" equivale a "$z \le (t-\mu)/\sigma$".

### 2.5 Sobreajuste y subajuste (sesgo–varianza)

- **Sobreajuste (overfitting):** el modelo memoriza el ruido del entrenamiento → puntaje alto en entrenamiento y bajo en prueba (varianza alta).
- **Subajuste (underfitting):** el modelo es demasiado simple → ambos puntajes bajos (sesgo alto).
- Diagnóstico usado: comparar **exactitud en entrenamiento vs prueba**. RF 0.7445 vs 0.7319; RL 0.7279 vs 0.7252 → brechas pequeñas → buena generalización.

El error esperado en prueba se descompone así:

$$E[(y - \hat{f}(x))^2] = \text{Sesgo}^2 + \text{Varianza} + \sigma^2_{\text{ruido}}$$

El ruido irreducible $\sigma^2$ explica por qué ningún modelo supera ~73–74% aquí: las
variables (colesterol de 3 niveles, hábitos autodeclarados) no explican toda la enfermedad.

---

## 3. Métricas de evaluación

### 3.1 Matriz de confusión

|                 | Predicho 0 | Predicho 1 |
|-----------------|------------|------------|
| **Real 0**      | VN (TN)    | FP         |
| **Real 1**      | FN         | VP (TP)    |

Ejemplo de Random Forest: VN = 5380, FP = 1548, FN = 2129, VP = 4656.

### 3.2 Exactitud (accuracy)

$$\text{Exactitud} = \frac{VP + VN}{VP+VN+FP+FN}$$

RF: (4656 + 5380) / 13713 = 0.7319. Es confiable aquí porque las clases están balanceadas
(≈ 50/50); con datos desbalanceados, un modelo que siempre predice la clase mayoritaria se
vería bien.

### 3.3 Precisión

$$\text{Precisión} = \frac{VP}{VP+FP}$$

"Cuando el modelo dice *enfermo*, ¿qué tan seguido acierta?" RF: 4656 / 6204 = 0.7505.

### 3.4 Sensibilidad (recall, tasa de verdaderos positivos)

$$\text{Sensibilidad} = TVP = \frac{VP}{VP+FN}$$

"De todos los enfermos, ¿cuántos detecta el modelo?" RF: 4656 / 6785 = 0.6862.
En medicina es crítica: un falso negativo es un enfermo enviado a casa.

Relacionadas: **especificidad** $= VN/(VN+FP)$ (RF: 5380/6928 = 0.7766) y
**tasa de falsos positivos** $TFP = 1 - \text{especificidad}$.

### 3.5 Puntaje F1

$$F1 = 2\cdot\frac{\text{Precisión}\cdot\text{Sensibilidad}}{\text{Precisión}+\text{Sensibilidad}}$$

La **media armónica** castiga el desequilibrio: si una de las dos es baja, F1 es bajo.
RF: 2·0.7505·0.6862 / (0.7505 + 0.6862) = 0.7169.

### 3.6 Curva ROC y AUC

Un clasificador probabilístico entrega $\hat{p} = P(y=1\mid x)$. La etiqueta depende de un
umbral $t$: se predice 1 si $\hat{p} \ge t$ (por defecto $t = 0.5$).
La **curva ROC** grafica $TVP(t)$ contra $TFP(t)$ para todos los umbrales $t \in [0,1]$.

- La diagonal = azar (AUC = 0.5). La esquina superior izquierda = perfecto (AUC = 1).
- El **AUC** (área bajo la curva) tiene un significado probabilístico:

$$AUC = P\big(\hat{p}(x^+) > \hat{p}(x^-)\big)$$

la probabilidad de que un enfermo elegido al azar reciba un puntaje mayor que un sano elegido
al azar (equivale al estadístico U de Mann–Whitney).

El AUC **no depende del umbral**: evalúa el ordenamiento, no una sola decisión.
RF 0.7995, RL 0.7888, K-Means 0.7119 (K-Means solo produce 3 puntajes distintos → su ROC
tiene solo 3 puntos, así que su AUC está limitado por construcción).

**Compromiso del umbral:** bajar $t$ (por ejemplo a 0.4) aumenta la sensibilidad (menos
enfermos sin detectar) a costa de la precisión (más falsas alarmas). Es una decisión clínica,
no del modelo.

---

## 4. Método 1 – Random Forest

### 4.1 Árboles de decisión (CART)

Un árbol de decisión divide recursivamente el espacio de variables con preguntas binarias
"$x_j \le t$". Cada hoja predice la clase mayoritaria (o la proporción de clases como probabilidad).

**Impureza de un nodo** con proporciones de clase $p_0, p_1$:

- **Impureza de Gini** (la usada): $G = 1 - \sum_c p_c^2 = 1 - p_0^2 - p_1^2$
  - nodo 50/50 → $G = 0.5$ (impureza máxima); nodo puro → $G = 0$.
  - Interpretación: probabilidad de clasificar mal una muestra al azar si se etiqueta al azar
    según la distribución de clases del nodo.
- **Entropía** (alternativa): $H = -\sum_c p_c \log_2 p_c$ (50/50 → 1 bit, puro → 0).

**Elección del corte.** Para un nodo $t$ con $N_t$ muestras, un corte en izquierda $L$ y
derecha $R$ reduce la impureza en:

$$\Delta G = G(t) - \frac{N_L}{N_t}G(L) - \frac{N_R}{N_t}G(R)$$

El algoritmo prueba cada variable $j$ y cada umbral $t$ (puntos medios entre valores ordenados)
y elige el corte con **mayor $\Delta G$**. Es un algoritmo **voraz (greedy)**: el mejor corte
ahora, sin mirar hacia adelante.

**Ejemplo** (ilustrativo): nodo con 1000 pacientes, 500 enfermos, $G = 0.5$. El corte
`ap_hi ≤ 129.5` da izquierda = 600 pacientes (180 enfermos, $p_1 = 0.3$, $G = 0.42$) y
derecha = 400 (320 enfermos, $p_1 = 0.8$, $G = 0.32$).
$\Delta G = 0.5 - 0.6\cdot0.42 - 0.4\cdot0.32 = 0.12$.

**Criterios de parada:** profundidad máxima (`max_depth`), mínimo de muestras por hoja
(`min_samples_leaf`), nodo ya puro, etc.

**Problema:** un solo árbol profundo tiene **sesgo bajo pero varianza muy alta**: pequeños
cambios en los datos producen un árbol muy distinto, y sobreajusta.

### 4.2 Bagging (Bootstrap Aggregating) – Breiman 1996

Se entrenan $B$ árboles, cada uno con una **muestra bootstrap**: $N$ filas extraídas *con
reemplazo* de las $N$ filas de entrenamiento.

Probabilidad de que una fila **no** salga en una muestra bootstrap:

$$\left(1 - \frac{1}{N}\right)^N \xrightarrow{N\to\infty} e^{-1} \approx 0.368$$

Así, cada árbol ve ≈ 63.2% de filas distintas; el otro ≈ 36.8% son sus filas **fuera de la
bolsa (OOB)**, que sirven como validación gratuita.

### 4.3 Selección aleatoria de variables – Breiman 2001

En **cada corte** solo se considera un subconjunto aleatorio de $m$ variables
(`max_features = "sqrt"` → $m = \lfloor\sqrt{12}\rfloor = 3$).
Sin esto, todos los árboles cortarían primero por `ap_hi` y serían parecidos.

### 4.4 Por qué funciona promediar – fórmula de la varianza

Si $B$ árboles tienen cada uno varianza $\sigma^2$ y correlación entre pares $\rho$, la
varianza de su promedio es:

$$\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b\right) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

- El segundo término desaparece al crecer $B$ (más árboles = más estable).
- El primero solo baja si baja $\rho$ → ese es el propósito del bootstrap **y** de las
  variables aleatorias: **decorrelacionar** los árboles.
- El sesgo queda aproximadamente igual al de un árbol; la varianza baja → mejor generalización.

### 4.5 Predicción

$$\hat{p}(x) = \frac{1}{B}\sum_{b=1}^{B}\hat{p}_b(x), \qquad \hat{y} = \mathbb{1}[\hat{p}(x) \ge 0.5]$$

(scikit-learn promedia las probabilidades de los árboles, "voto suave").

### 4.6 Hiperparámetros

| Hiperparámetro | Significado | Malla | Mejor |
|---|---|---|---|
| `n_estimators` | número de árboles $B$ | 100, 200 | 100 |
| `max_depth` | profundidad máxima | 8, 12, None | 12 |
| `min_samples_leaf` | mínimo de muestras en una hoja | 1, 10, 50 | 50 |
| `max_features` | variables por corte | por defecto `sqrt` | 3 |

Resultado: las 5 mejores configuraciones quedaron a menos de 0.0001 de AUC (desviación 0.002)
→ el desempeño está limitado por los datos, no por el ajuste. El modelo elegido está
**regularizado** (profundidad 12, ≥ 50 pacientes por hoja).

### 4.7 Importancia de variables

**Disminución media de impureza (MDI):**

$$\text{MDI}(j) = \frac{1}{B}\sum_{b=1}^{B}\;\sum_{t \in b,\; v(t)=j} \frac{N_t}{N}\,\Delta G_t$$

suma de las reducciones de impureza de todos los cortes que usan la variable $j$, ponderada por
la fracción de muestras que llegan al nodo; normalizada para sumar 1.
**Sesgo:** favorece variables continuas con muchos umbrales posibles (edad, IMC) frente a
binarias o de 3 niveles; se calcula con datos de entrenamiento.

**Importancia por permutación:**

$$I_j = s - \frac{1}{K}\sum_{k=1}^{K} s_{k,j}$$

$s$ = exactitud en prueba; $s_{k,j}$ = exactitud tras barajar al azar la columna $j$
(repetición $k$). Barajar rompe la relación entre $j$ y el objetivo. **Mide la información que
solo $j$ aporta**: si una variable correlacionada lleva la misma información, $I_j \approx 0$.

**Resultados del proyecto:**

| Variable | MDI | Permutación |
|---|---|---|
| ap_hi | 0.478 | 0.138 |
| ap_lo | 0.194 | 0.003 |
| age | 0.132 | 0.019 |
| cholesterol | 0.087 | 0.030 |
| bmi | 0.048 | 0.000 |

`ap_lo` y `bmi` parecen importantes en MDI pero no en permutación → son redundantes con
`ap_hi` y `weight`. `cholesterol` (3 niveles) sube en permutación → sesgo de MDI contra
variables con pocos valores.

### 4.8 Ventajas y desventajas

| Ventajas | Desventajas |
|---|---|
| Alta exactitud, captura no linealidades e interacciones | Caja negra (cientos de árboles) |
| No requiere escalado, robusto al ruido y atípicos | La importancia da magnitud, no dirección |
| Importancia y estimación OOB incorporadas | Más pesado en memoria y tiempo que RL |

---

## 5. Método 2 – Regresión Logística

### 5.1 Modelo

Combinación lineal de las variables:

$$z = \beta_0 + \sum_{j=1}^{p}\beta_j x_j = \beta_0 + \boldsymbol{\beta}^\top\mathbf{x}$$

convertida en probabilidad con la **función sigmoide (logística)**:

$$P(y=1\mid\mathbf{x}) = \sigma(z) = \frac{1}{1+e^{-z}}$$

Propiedades: $\sigma(0) = 0.5$; $\sigma(z)\to 1$ cuando $z\to\infty$; $\sigma(z)\to 0$ cuando
$z\to-\infty$; $\sigma(-z) = 1-\sigma(z)$; y $\sigma'(z) = \sigma(z)(1-\sigma(z))$.

**Frontera de decisión:** $\sigma(z) \ge 0.5 \iff z \ge 0$, es decir el hiperplano
$\beta_0 + \boldsymbol{\beta}^\top\mathbf{x} = 0$ → **clasificador lineal**.

### 5.2 Odds, log-odds y razones de odds (odds ratio)

$$\text{odds} = \frac{P}{1-P}, \qquad \text{logit}(P) = \ln\frac{P}{1-P} = \beta_0 + \boldsymbol{\beta}^\top\mathbf{x}$$

El modelo es **lineal en los log-odds**. Si $x_j$ aumenta en $\Delta$ (con las demás fijas):

$$\frac{\text{odds}(x_j+\Delta)}{\text{odds}(x_j)} = e^{\beta_j \Delta} = OR_j(\Delta)$$

- $OR > 1$: factor de riesgo; $OR < 1$: protector; $OR = 1$: sin efecto.
- El efecto es **multiplicativo sobre los odds**, no aditivo sobre la probabilidad.

**Coeficientes estandarizados vs en unidades originales.** El modelo se ajustó con datos
estandarizados, así que $\beta_j^{std}$ es el efecto de +1 desviación estándar. Para pasar a
unidades originales:

$$\beta_j^{unidad} = \frac{\beta_j^{std}}{\sigma_j}, \qquad OR_j(\Delta) = \exp\!\left(\frac{\beta_j^{std}}{\sigma_j}\Delta\right)$$

**Resultados del proyecto:**

| Factor | $\Delta$ | OR | Significado |
|---|---|---|---|
| ap_hi | +10 mmHg | 1.74 | +74% de odds |
| age | +10 años | 1.68 | +68% de odds |
| cholesterol | +1 nivel | 1.65 | +65% de odds (nivel 1→3: 1.65² ≈ 2.7) |
| ap_lo | +10 mmHg | 1.12 | pequeño una vez controlada ap_hi |
| active | sí vs no | 0.78 | −22% de odds |

### 5.3 Entrenamiento: máxima verosimilitud

Cada etiqueta es un ensayo de Bernoulli con probabilidad $p_i = \sigma(z_i)$. La verosimilitud
de los datos:

$$\mathcal{L}(\boldsymbol{\beta}) = \prod_{i=1}^{N} p_i^{\,y_i}(1-p_i)^{1-y_i}$$

Maximizar $\mathcal{L}$ equivale a minimizar el negativo de la log-verosimilitud media, la
**pérdida logarítmica / entropía cruzada binaria**:

$$J(\boldsymbol{\beta}) = -\frac{1}{N}\sum_{i=1}^{N}\Big[y_i\ln p_i + (1-y_i)\ln(1-p_i)\Big]$$

Ejemplo: si un paciente está enfermo ($y=1$) y el modelo dice $p=0.9$, la pérdida es
$-\ln 0.9 = 0.105$; si dice $p=0.1$, la pérdida es $-\ln 0.1 = 2.30$.

**Gradiente** (usando $\sigma' = \sigma(1-\sigma)$):

$$\nabla_{\boldsymbol{\beta}} J = \frac{1}{N}\mathbf{X}^\top(\mathbf{p}-\mathbf{y})$$

intuitivamente: el error $(p_i - y_i)$ de cada paciente, ponderado por sus variables.

**Hessiana:**

$$\mathbf{H} = \frac{1}{N}\mathbf{X}^\top\mathbf{W}\mathbf{X}, \qquad \mathbf{W} = \text{diag}\big(p_i(1-p_i)\big)$$

$\mathbf{H}$ es semidefinida positiva → $J$ es **convexa** → un único mínimo global; el
resultado no depende de la inicialización (a diferencia de K-Means).
No hay solución cerrada; scikit-learn usa **L-BFGS**, un método cuasi-Newton que aproxima
$\mathbf{H}$ a partir de gradientes sucesivos.

### 5.4 Regularización

Penalización L2 (Ridge), tal como la implementa scikit-learn:

$$\min_{\boldsymbol{\beta}}\; \frac{1}{2}\lVert\boldsymbol{\beta}\rVert_2^2 + C\sum_{i=1}^{N}\ell_i(\boldsymbol{\beta})$$

donde $\ell_i$ es la pérdida logarítmica del paciente $i$ (el intercepto no se penaliza).
$C$ es el **inverso** de la fuerza de regularización:

- $C$ pequeño → penalización fuerte → coeficientes hacia 0 → modelo más simple (riesgo de subajuste);
- $C$ grande → penalización débil → cercano a máxima verosimilitud pura.

Alternativa L1 (Lasso): $\lVert\boldsymbol{\beta}\rVert_1 = \sum|\beta_j|$ – puede volver
coeficientes exactamente 0 (selección de variables).

**Resultado del proyecto:** AUC de CV plano (0.7918) para $C \ge 0.01$; solo $C = 0.0001$
empeoró (0.7858). Con $N = 54{,}852 \gg p = 12$, los propios datos evitan el sobreajuste.

### 5.5 Supuestos

1. **Linealidad en los log-odds** – cada variable tiene un efecto constante por unidad.
   El `cholesterol` ordinal tratado como numérico supone pasos iguales 1→2 y 2→3
   (tasas del EDA 44% → 60% → 76.5%: pasos parecidos, razonable).
2. **Sin interacciones** salvo que se agreguen explícitamente (por ejemplo `age × ap_hi`).
3. **Observaciones independientes** – una fila por paciente.
4. **Baja multicolinealidad** – si no, los coeficientes se vuelven inestables (ver §5.6).

### 5.6 Multicolinealidad y VIF

Para la variable $j$, se ajusta una regresión de $x_j$ sobre todas las demás y se obtiene $R_j^2$:

$$VIF_j = \frac{1}{1-R_j^2}$$

$VIF_j$ es el factor en que se infla la varianza de $\hat{\beta}_j$ respecto a variables no
correlacionadas. Regla práctica: > 5 notable, > 10 grave.

**Proyecto:** weight 97.6, bmi 91.8, height 26.3 (el IMC es función del peso y la estatura);
todas las demás ≤ 2.3. Consecuencia: los coeficientes individuales de weight (+), bmi (−) y
height **no se pueden interpretar por separado**; el modelo reparte arbitrariamente un solo
efecto de "tamaño corporal" entre tres columnas. La predicción no se ve afectada.

### 5.7 Confusión (confounding) y supresión

Un coeficiente mide el efecto de $x_j$ **manteniendo fijas todas las demás variables**, lo que
puede diferir de su correlación cruda (marginal).

- `gluc`: relación cruda positiva (tasa de enfermedad 48% → 59% → 62%) pero coeficiente
  negativo (OR 0.88). La glucosa está correlacionada con el colesterol; una vez fijado el
  colesterol, la glucosa no agrega riesgo. Es un **efecto de confusión / supresión**.
- `smoke`, `alco` con OR < 1: no se interpretan como protectores; lo más probable es sesgo de
  autodeclaración, grupos pequeños (9% y 5%) y causalidad inversa (pacientes que dejaron el
  hábito tras el diagnóstico).
- **Las razones de odds son asociaciones, no efectos causales.**

### 5.8 Ventajas y desventajas

| Ventajas | Desventajas |
|---|---|
| Interpretable: dirección y tamaño (OR) de cada efecto | Solo fronteras lineales |
| Probabilidades calibradas, entrenamiento convexo, muy rápido | Requiere escalado, sensible a multicolinealidad |
| Muy establecida en medicina | Las interacciones se agregan a mano |

---

## 6. Método 3 – K-Means

### 6.1 Aprendizaje no supervisado

No se usa ninguna etiqueta para construir el modelo. El objetivo es descubrir estructura:
grupos de pacientes parecidos entre sí. `cardio` se usa **solo después** para evaluar los grupos.

### 6.2 Función objetivo

Particionar los $N$ puntos en $k$ grupos $C_1,\dots,C_k$ con centroides
$\boldsymbol{\mu}_1,\dots,\boldsymbol{\mu}_k$ minimizando la **suma de cuadrados intra-grupo
(WCSS, inercia)**:

$$J = \sum_{j=1}^{k}\sum_{\mathbf{x}_i\in C_j}\lVert\mathbf{x}_i-\boldsymbol{\mu}_j\rVert^2,
\qquad \lVert\mathbf{a}-\mathbf{b}\rVert^2 = \sum_{d}(a_d-b_d)^2$$

Encontrar el mínimo global es **NP-difícil**, así que se usa una heurística.

### 6.3 Algoritmo de Lloyd

1. **Inicializar** $k$ centroides.
2. **Asignación:** $c_i = \arg\min_j \lVert\mathbf{x}_i-\boldsymbol{\mu}_j\rVert^2$
3. **Actualización:** $\boldsymbol{\mu}_j = \frac{1}{|C_j|}\sum_{\mathbf{x}_i\in C_j}\mathbf{x}_i$
4. Repetir 2–3 hasta que las asignaciones no cambien (o se alcance el máximo de iteraciones).

**Por qué la actualización usa la media:** para un grupo fijo, el punto $\mathbf{m}$ que
minimiza $\sum_i\lVert\mathbf{x}_i-\mathbf{m}\rVert^2$ cumple
$\nabla_\mathbf{m} = -2\sum_i(\mathbf{x}_i-\mathbf{m}) = 0 \Rightarrow \mathbf{m} = \bar{\mathbf{x}}$.

**Convergencia:** ningún paso aumenta $J$ (la asignación elige el centroide más cercano y la
actualización elige el centro óptimo), y hay un número finito de particiones → el algoritmo
siempre converge, pero posiblemente a un **mínimo local**.

**Complejidad:** $O(N\cdot k\cdot d\cdot \text{iteraciones})$ – lineal en $N$, rápido con 55 mil filas.

### 6.4 Inicialización k-means++ y `n_init`

k-means++ (Arthur y Vassilvitskii, 2007): el primer centroide al azar; cada siguiente se elige
con probabilidad proporcional a $D(\mathbf{x})^2$, la distancia al cuadrado al centroide ya
elegido más cercano → puntos de partida separados; costo esperado dentro de $O(\log k)$ del óptimo.
`n_init=10`: se ejecuta 10 veces y se conserva la de menor $J$ → reduce el riesgo de un mal mínimo local.

### 6.5 Decisiones de diseño en este proyecto

- **Estandarización** – si no, `ap_hi` (σ ≈ 17) domina a `cholesterol` (σ ≈ 0.7).
- **Variables:** `age, ap_hi, ap_lo, bmi, cholesterol, gluc`.
  - `weight` y `height` excluidas – redundantes con el IMC (VIF ≈ 90); en una distancia, las
    variables redundantes cuentan varias veces.
  - binarias excluidas – tras escalar, una binaria poco frecuente toma valores extremos
    (por ejemplo `alco = 1` → $(1-0.05)/0.22 \approx +4.3$) y crea grupos artificiales; la
    distancia euclidiana está pensada para variables continuas.
  - todas las variables se usan igualmente para **describir** los grupos después.
- Se ajusta con el entrenamiento; los pacientes de prueba se asignan al centroide más cercano.

### 6.6 Elección de k

**Método del codo:** graficar $J$ contra $k$; $J$ siempre baja; se elige donde la mejora se frena.
Proyecto: −44 mil (2→3), −26 mil (3→4), luego pasos menores.

**Coeficiente de silueta** (Rousseeuw, 1987): para el punto $i$,

$$a(i) = \text{distancia media a los puntos de su propio grupo}$$
$$b(i) = \min_{C \ne C(i)} \text{distancia media a los puntos del grupo } C$$
$$s(i) = \frac{b(i)-a(i)}{\max\{a(i),b(i)\}} \in [-1,1]$$

$s \approx 1$ bien agrupado, $s \approx 0$ en una frontera, $s < 0$ probablemente mal asignado.
Silueta media sobre los puntos; costo $O(N^2)$ → se calculó con una muestra de 10,000 filas.
Escala aproximada: > 0.5 estructura fuerte, 0.25–0.5 débil/moderada, < 0.25 poca estructura.
**Proyecto:** k=2 → 0.284, **k=3 → 0.285**, k≥4 → 0.20–0.22 → k = 3. Un valor ≈ 0.28 indica
que los pacientes forman un continuo con grupos de fronteras suaves (típico de datos clínicos).

### 6.7 Validación externa contra `cardio`

**Tabla de contingencia** $n_{ij}$ = pacientes en el grupo $i$ y la clase $j$; sumas por fila
$a_i$, por columna $b_j$.

**Índice de Rand Ajustado** (Hubert y Arabie, 1985) – concordancia sobre todos los pares de
pacientes, corregida por azar:

$$ARI = \frac{\sum_{ij}\binom{n_{ij}}{2} - \left[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\right]\Big/\binom{N}{2}}
{\frac{1}{2}\left[\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}\right] - \left[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\right]\Big/\binom{N}{2}}$$

1 = particiones idénticas; ≈ 0 = concordancia al azar (puede ser negativo).

**Información Mutua Normalizada:**

$$NMI(U,V) = \frac{2\,I(U;V)}{H(U)+H(V)}, \quad I(U;V) = \sum_{ij}\frac{n_{ij}}{N}\log\frac{N\,n_{ij}}{a_i b_j}, \quad H(U) = -\sum_i\frac{a_i}{N}\log\frac{a_i}{N}$$

fracción de la incertidumbre sobre una partición que se elimina al conocer la otra (0–1).

**Proyecto:** ARI 0.147, NMI 0.116 – bajos porque (1) 3 grupos contra 2 clases no pueden
coincidir exactamente y (2) muchos enfermos (2,643 en prueba) tienen un perfil "sano".
Los grupos capturan **perfiles de riesgo, no diagnósticos**.

**Grupos como puntaje de riesgo:** cada paciente de prueba recibe como probabilidad la tasa de
enfermedad de su grupo (calculada en entrenamiento); se predice enfermo si > 0.5 →
exactitud 0.702, AUC 0.712.

### 6.8 Resultados de los grupos

| | C0 Sano | C1 Metabólico | C2 Hipertenso |
|---|---|---|---|
| Tamaño | 59.5% | 10.3% | 30.2% |
| Edad | 51.9 | 55.4 | 55.4 |
| Presión | 118/77 | 130/83 | 144/90 |
| Colesterol / Glucosa | 1.12 / 1.04 | 2.33 / 2.74 | 1.52 / 1.08 |
| IMC | 25.8 | 29.0 | 30.2 |
| Enfermedad (prueba) | 32.5% | 60.8% | 78.6% |

Los hábitos (fuma 8–9%, alcohol 5–6%, activo 80–81%) y el sexo son iguales en todos los grupos.

### 6.9 PCA (para visualización)

Dada la matriz estandarizada $\mathbf{Z}$ ($N\times d$), la matriz de covarianza

$$\boldsymbol{\Sigma} = \frac{1}{N-1}\mathbf{Z}^\top\mathbf{Z}$$

se descompone en vectores propios $\mathbf{v}_1,\dots,\mathbf{v}_d$ (direcciones principales)
con valores propios $\lambda_1 \ge \dots \ge \lambda_d$ (varianza en cada dirección).
Proyección en los dos primeros: $\mathbf{P} = \mathbf{Z}[\mathbf{v}_1\;\mathbf{v}_2]$.
Varianza explicada por la componente $m$: $\lambda_m / \sum_l \lambda_l$.

**Proyecto:** PC1 35.9% + PC2 21.6% = 57.5%.
PC1 – todas las cargas positivas, la presión pesa más → "riesgo clínico global".
PC2 – colesterol/glucosa positivas, presión negativa → "metabólico vs hipertenso" (separa C1 de C2).
PCA solo se usa para graficar; K-Means usó las 6 dimensiones.

### 6.10 Supuestos y limitaciones

| Supuesto | Consecuencia |
|---|---|
| Grupos esféricos y de tamaño parecido | No encuentra formas alargadas o anidadas |
| La distancia euclidiana tiene sentido | Requiere escalado y variables continuas |
| $k$ dado de antemano | Se eligió con codo + silueta |
| Sensible a atípicos (usa la media) | La limpieza del paso 2 fue esencial |
| Asignación dura | No da probabilidad de pertenencia (un GMM sí) |

---

## 7. Comparación estadística de modelos

### 7.1 Intervalos de confianza bootstrap

Se remuestrean con reemplazo las 13,713 predicciones de prueba $R = 1000$ veces, se recalcula
la métrica cada vez y se toman los percentiles 2.5 y 97.5 → intervalo de confianza del 95%.
Se usa **el mismo remuestreo para los tres modelos**, así también se obtiene un intervalo para
la **diferencia** entre dos modelos: si no contiene 0, la diferencia es significativa.

**Proyecto:**

| Modelo | Exactitud (IC 95%) | AUC (IC 95%) |
|---|---|---|
| Random Forest | 0.7319 [0.7243, 0.7389] | 0.7995 [0.7920, 0.8066] |
| Regresión Logística | 0.7252 [0.7178, 0.7322] | 0.7888 [0.7815, 0.7959] |
| K-Means | 0.7018 [0.6939, 0.7086] | 0.7119 [0.7042, 0.7187] |

Diferencia RF − RL: exactitud [0.0026, 0.0111], AUC [0.0081, 0.0133] → ninguno contiene 0.

### 7.2 Prueba de McNemar

Compara dos clasificadores sobre los **mismos** pacientes de prueba. Solo importan los desacuerdos:

- $b$ = pacientes que el modelo A clasifica bien y B mal;
- $c$ = pacientes que A clasifica mal y B bien.

Bajo $H_0$ (mismas tasas de error) $b \sim \text{Binomial}(b+c, 0.5)$. Valor p exacto de la
prueba binomial (o la aproximación $\chi^2 = \frac{(|b-c|-1)^2}{b+c}$).
$p < 0.05$ → la diferencia de exactitud es estadísticamente significativa.

**Proyecto:**

| Par | A bien, B mal | A mal, B bien | p |
|---|---|---|---|
| RF vs RL | 475 | 384 | 0.0021 |
| RF vs K-Means | 1004 | 592 | 4.4 × 10⁻²⁵ |
| RL vs K-Means | 960 | 639 | 9.8 × 10⁻¹⁶ |

Todas las diferencias son significativas. Ojo: **significativa no es lo mismo que grande**.
RF supera a RL por solo 0.7 puntos; con 13,713 pacientes, incluso diferencias pequeñas se
detectan con seguridad.

---

## 8. Comparación de los tres métodos

| Aspecto | Random Forest | Regresión Logística | K-Means |
|---|---|---|---|
| Familia | Ensamble de árboles (supervisado) | Lineal probabilístico (supervisado) | Agrupamiento particional (no supervisado) |
| Usa etiquetas | Sí | Sí | No (solo para evaluar) |
| Variables | 12 | 12 | 6 |
| Frontera de decisión | No lineal, por tramos alineados a los ejes | Hiperplano lineal | Celdas de Voronoi alrededor de centroides |
| Entrenamiento | Cortes voraces + bagging | Optimización convexa (L-BFGS) | Iteraciones de Lloyd (mínimo local) |
| Requiere escalado | No | Sí | Sí |
| Exactitud | 0.7319 | 0.7252 | 0.7018 |
| ROC-AUC | 0.7995 | 0.7888 | 0.7119 |
| Sensibilidad | 0.6862 | 0.6697 | 0.6105 |
| Conocimiento que aporta | Qué variables importan (magnitud) | Dirección y tamaño (OR) | Perfiles de pacientes |
| Interpretabilidad | Baja–media | Alta | Alta (perfiles) |

**Conclusión común:** la presión sistólica es el factor principal, seguida de la edad y el
colesterol; la diastólica es en gran parte redundante con la sistólica; los hábitos
autodeclarados aportan poca información confiable.

---

## 9. Glosario

- **Hiperparámetro:** ajuste elegido antes de entrenar (C, max_depth, k); un *parámetro* se aprende (β, centroides).
- **Ensamble:** combinación de varios modelos.
- **Bootstrap:** muestreo con reemplazo.
- **Función convexa:** todo mínimo local es el mínimo global.
- **Centroide:** punto medio de un grupo.
- **Inercia / WCSS:** suma de distancias al cuadrado a los centroides.
- **Razón de odds (OR):** cambio multiplicativo de los odds por unidad de una variable.
- **Fuga de datos:** información de prueba usada durante el entrenamiento.
- **Estratificación:** mantener la proporción de clases en cada división.
- **Valor p:** probabilidad de observar una diferencia igual o mayor si en realidad no hubiera diferencia.

## Referencias

- L. Breiman, "Random Forests," *Machine Learning*, vol. 45, pp. 5–32, 2001.
- L. Breiman, "Bagging predictors," *Machine Learning*, vol. 24, pp. 123–140, 1996.
- D. W. Hosmer, S. Lemeshow, R. X. Sturdivant, *Applied Logistic Regression*, 3.ª ed., Wiley, 2013.
- S. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Inf. Theory*, vol. 28, no. 2, pp. 129–137, 1982.
- D. Arthur, S. Vassilvitskii, "k-means++: The advantages of careful seeding," *Proc. SODA*, 2007.
- P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, 1987.
- L. Hubert, P. Arabie, "Comparing partitions," *J. Classification*, vol. 2, pp. 193–218, 1985.
- Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, pp. 153–157, 1947.
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2.ª ed., Springer, 2009.
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
- S. Ulianova, "Cardiovascular Disease dataset," Kaggle, 2019.
