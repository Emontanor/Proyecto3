# Hoja de resumen para la presentación

## 1. Limpieza de los datos

70,000 filas → **68,565** (1,435 eliminadas, 2.05%). Las reglas se aplicaron en este orden:

| # | Regla | Filas eliminadas | Por qué |
|---|---|---|---|
| 0 | Quitar la columna `id` | – | Identificador sin información |
| 1 | Quitar duplicados | 24 | Contarían doble y podrían quedar en train y test |
| 2 | 60 ≤ ap_hi ≤ 250 | 228 | Fuera de ese rango es error de registro (−150, 16,020) |
| 3 | 40 ≤ ap_lo ≤ 200 | 997 | Igual (valores como 1000, 1100) |
| 4 | ap_lo < ap_hi | 103 | La diastólica es menor que la sistólica por definición |
| 5 | 120 ≤ height ≤ 220 cm | 50 | Estaturas imposibles en adultos (55 cm) |
| 6 | 30 ≤ weight ≤ 200 kg | 6 | Pesos imposibles (10 kg) |
| 7 | 13 ≤ IMC ≤ 60 | 27 | Combinaciones peso/estatura imposibles |

Transformaciones: edad de días a años; sexo 1/2 → 0 = mujer, 1 = hombre; nuevo IMC = peso / estatura(m)².

- **Por qué eliminar y no corregir:** corregir exige adivinar, y solo afectaba al 2%.
- **Efecto:** la correlación de ap_hi con la enfermedad pasó de 0.054 a **0.428**.
- **Balance de clases:** 50.5 / 49.5.

## 2. Métricas de evaluación

VP = enfermo detectado · VN = sano reconocido · FP = falsa alarma · FN = enfermo no detectado.

| Métrica | Fórmula | Significado | RF | RL | KM |
|---|---|---|---|---|---|
| Exactitud | (VP+VN) / total | Cuántas veces acierta en total | 0.732 | 0.725 | 0.702 |
| Precisión | VP / (VP+FP) | Si dice enfermo, ¿le creo? | 0.751 | 0.749 | 0.741 |
| Sensibilidad (recall) | VP / (VP+FN) | ¿A cuántos enfermos encuentra? | 0.686 | 0.670 | 0.611 |
| Especificidad | VN / (VN+FP) | ¿A cuántos sanos reconoce? | 0.777 | – | – |
| F1 | 2·P·S / (P+S) | Equilibrio precisión–sensibilidad (media armónica) | 0.717 | 0.707 | 0.670 |
| AUC | Área bajo la ROC = P(p̂ enfermo > p̂ sano) | Ordena bien enfermos sobre sanos, en cualquier umbral (0.5 azar, 1 perfecto) | 0.800 | 0.789 | 0.712 |

- **Curva ROC:** sensibilidad (eje Y) contra tasa de falsos positivos = 1 − especificidad (eje X), para todos los umbrales.

**Métricas de K-Means:**

| Métrica | Fórmula | Significado | Valor |
|---|---|---|---|
| Inercia (WCSS) | Σ ‖x − μ‖² | Qué tan compactos son los grupos | – |
| Silueta | s = (b − a) / max(a, b) | a = distancia media a su grupo, b = al grupo vecino más cercano | 0.285 |
| ARI | Concordancia de pares corregida por azar | Cuánto coinciden los grupos con las clases | 0.147 |
| NMI | 2·I(U;V) / (H(U)+H(V)) | Información compartida entre grupos y clases (0–1) | 0.116 |

**Comparación estadística:**

- **Bootstrap:** 1000 remuestreos; IC 95% = percentiles 2.5 y 97.5.
  - Diferencia RF − RL: exactitud [0.0026, 0.0111], AUC [0.0081, 0.0133]. Ninguno incluye 0.
- **McNemar:** b = A bien y B mal, c = A mal y B bien; bajo H₀, b ~ Binomial(b+c, 0.5).
  - RF vs RL: 475 vs 384, **p = 0.0021**.

## 3. Ecuaciones por método

### Random Forest

| Concepto | Ecuación |
|---|---|
| Impureza de Gini | G = 1 − Σ p_c² = 1 − p₀² − p₁²  (0 = puro, 0.5 = 50/50) |
| Reducción de impureza de un corte | ΔG = G(padre) − (N_L/N)·G(L) − (N_R/N)·G(R) → se elige el corte con mayor ΔG |
| Fila fuera del bootstrap | (1 − 1/N)^N → e⁻¹ ≈ 0.368 (cada árbol ve ≈ 63.2%) |
| Varianza del promedio de B árboles | ρσ² + (1−ρ)σ²/B |
| Predicción | p̂ = (1/B) Σ p̂_b ; enfermo si p̂ ≥ 0.5 |
| Importancia por permutación | I_j = exactitud original − exactitud con la columna j barajada |

### Regresión Logística

| Concepto | Ecuación |
|---|---|
| Suma con pesos | z = β₀ + β₁x₁ + … + β₁₂x₁₂ |
| Sigmoide | P(enfermo) = σ(z) = 1 / (1 + e^(−z)) |
| Odds / log-odds | odds = P/(1−P) ; ln(odds) = z |
| Razón de odds | OR = e^(β·Δ) ; en unidades originales β = β_std / σ |
| Pérdida (log-loss) | J = −(1/N) Σ [y ln p + (1−y) ln(1−p)] |
| Regularización L2 | ½‖β‖² + C·Σ pérdida_i  (C = inverso de la fuerza del castigo) |
| Gradiente | ∇J = (1/N) Xᵀ(p − y) |
| Hessiana | H = (1/N) XᵀWX, W = diag(p(1−p)) → convexa |
| VIF | VIF_j = 1 / (1 − R_j²) |

### K-Means

| Concepto | Ecuación |
|---|---|
| Objetivo | J = Σ_j Σ_{x∈C_j} ‖x − μ_j‖² |
| Asignación | c_i = argmin_j ‖x_i − μ_j‖² |
| Actualización | μ_j = media de los puntos del grupo j |
| Estandarización (también para RL) | z = (x − μ) / σ |

## 4. Hiperparámetros

Todos se eligieron con validación cruzada estratificada de 5 particiones, maximizando el AUC, con random_state = 42. Gana el mayor promedio de los 5 resultados de cada combinación.

| Modelo | Hiperparámetro | Candidatos | Ganador |
|---|---|---|---|
| RF | n_estimators | 100, 200 | **100** |
| RF | max_depth | 8, 12, None | **12** |
| RF | min_samples_leaf | 1, 10, 50 | **50** |
| RF | max_features | fijo | sqrt (3 de 12) |
| RF | criterio | fijo | Gini |
| RL | C | 0.0001, 0.001, 0.01, 0.1, 1, 10, 100 | **0.1** |
| RL | penalización / solver / max_iter | fijos | L2 / L-BFGS / 1000 |
| KM | k | 2 a 8 (codo + silueta, sin CV) | **3** |
| KM | inicialización / n_init | fijos | k-means++ / 10 |

**Entrenamientos y AUC:**

- **RF:** 18 combinaciones × 5 = 90 entrenamientos.
  - AUC de CV 0.8006, AUC de prueba 0.7995.
  - Las 5 mejores combinaciones empataron (±0.0001).
- **RL:** 7 valores × 5 = 35 entrenamientos.
  - AUC de CV 0.7918, AUC de prueba 0.7888.
  - El AUC fue plano para todo C ≥ 0.01.
- **KM:** silueta k=2 0.284, **k=3 0.285**, k≥4 ≤ 0.223.

## 5. L-BFGS (optimizador de la Regresión Logística)

- **Descenso de gradiente:** β ← β − η·∇J. Usa solo la pendiente y le cuesta elegir el tamaño del paso η (zigzaguea).
- **Newton:** β ← β − H⁻¹∇J. Usa la curvatura y converge en pocos pasos, pero calcular e invertir H es caro.
- **BFGS (cuasi-Newton):** aproxima H⁻¹ con los cambios entre iteraciones:
  - s = β_nuevo − β_anterior (cuánto se movieron los pesos);
  - y = ∇J_nuevo − ∇J_anterior (cuánto cambió el gradiente);
  - la aproximación cumple la condición de la secante B·s = y.
- **L-BFGS ("memoria limitada"):** guarda solo los últimos m ≈ 10 pares (s, y), no la matriz completa.
- **Búsqueda de línea:** en cada iteración elige un tamaño de paso que haga bajar J lo suficiente.
- **Parada:** cuando el gradiente es casi 0 o se llega a max_iter = 1000.
- **Convexidad:** la log-loss es convexa, así que siempre llega al único mínimo global.
