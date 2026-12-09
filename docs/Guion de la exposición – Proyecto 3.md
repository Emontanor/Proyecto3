# Guion de la exposición – Proyecto 3

Dec 8, 2026 · @sofi

## Resumen

El video dura máximo 6:00; el guion apunta a 5:30 (unas 700 palabras) para dejar margen. Cada integrante sale en cámara mientras habla.

- **Integrante A** — diapositivas 1 a 3 (portada, datos, limpieza): 1:50
- **Integrante B** — diapositiva 4 (Random Forest) y mitad de la 7 (comparación): 1:20
- **Integrante C** — diapositiva 5 (Regresión Logística) y mitad de la 7: 1:20
- **Integrante D** — diapositivas 6 y 8 (K-Means y conclusiones): 1:20

Lo que va entre corchetes, como **\[pasa diapositiva\]**, es una indicación y no se dice en voz alta. Reemplacen \[A\], \[B\], \[C\] y \[D\] por sus nombres.

## Guion por diapositiva

### 1. Portada — A (0:00–0:30)

“Hola, somos \[A\], \[B\], \[C\] y \[D\]. La enfermedad cardiovascular es la principal causa de muerte en el mundo. Por eso nos preguntamos dos cosas: ¿qué factores de un examen médico de rutina se asocian con la enfermedad?, y ¿qué tan bien la puede predecir el aprendizaje automático? Para responder comparamos tres técnicas: Random Forest, Regresión Logística y K-Means.”

**\[pasa diapositiva\]**

### 2. Conjunto de datos — A (0:30–1:15)

“Trabajamos con un conjunto de Kaggle de 70 mil exámenes médicos. De cada paciente tenemos edad, sexo, estatura, peso, presión arterial, colesterol y glucosa, y además si fuma, si toma alcohol y si hace actividad física, según lo que él mismo declaró. La variable objetivo dice si tiene enfermedad cardiovascular, y las clases están balanceadas: mitad y mitad. Desde la exploración ya se veía un patrón: **\[señala la figura\]** la enfermedad sube con el colesterol, del 44% al 76%.”

**\[pasa diapositiva\]**

### 3. Limpieza — A (1:15–1:50)

“Los datos tenían valores imposibles, como presiones negativas o de 16 mil. Eliminamos las filas fuera de los rangos médicos, que eran solo el 2% de los datos. Pero el efecto fue enorme: la correlación de la presión sistólica con la enfermedad pasó de 0.05 a 0.43 y se volvió el predictor más fuerte. Nos quedamos con 68,565 pacientes. Ahora \[B\] les cuenta el primer modelo.”

**\[pasa diapositiva\]**

### 4. Random Forest — B (1:50–2:50)

“Nuestro primer modelo es Random Forest. Entrena muchos árboles de decisión; cada uno ve una muestra aleatoria de pacientes y un subconjunto aleatorio de variables, y al final se promedian sus votos. Así se reduce el sobreajuste que tendría un solo árbol. Probamos 18 combinaciones de hiperparámetros, como la profundidad de los árboles, con validación cruzada de 5 particiones dentro del entrenamiento; el conjunto de prueba solo lo usamos al final. El resultado: 73.2% de exactitud y un AUC de 0.80, casi sin sobreajuste. **\[señala la figura\]** En la importancia de variables domina la presión sistólica, y le siguen el colesterol y la edad. La diastólica y el IMC parecen importantes al principio, pero la importancia por permutación muestra que son redundantes con la sistólica y el peso. Le paso a \[C\].”

**\[pasa diapositiva\]**

### 5. Regresión Logística — C (2:50–3:50)

“El segundo modelo es la Regresión Logística. Combina las variables de forma lineal y convierte ese resultado en una probabilidad con la función sigmoide. Su exactitud fue 72.5%, solo 0.7 puntos menos que Random Forest, pero su gran ventaja es que se puede interpretar: cada coeficiente se convierte en una razón de odds. **\[señala la tabla\]** Cada 10 mmHg de presión sistólica multiplican los odds de enfermedad por 1.74; cada década de edad, por 1.68, y cada nivel de colesterol, por 1.65. En cambio, la actividad física los reduce un 22%. \[D\] sigue con la tercera técnica.”

**\[pasa diapositiva\]**

### 6. K-Means — D (3:50–4:50)

“La tercera técnica, K-Means, es no supervisada: nunca ve quién está enfermo. Agrupa a los pacientes parecidos minimizando la distancia al centro de cada grupo. Con el coeficiente de silueta elegimos tres grupos, y los tres tienen sentido médico. **\[señala las tarjetas\]** Hay un perfil sano, con 32% de enfermedad; un perfil metabólico, con glucosa y colesterol altos, con 61%; y un perfil hipertenso, con 79%. O sea, el mayor riesgo viene de la presión arterial, no de la glucosa.”

**\[pasa diapositiva\]**

### 7. Comparación — B y C (4:50–5:30)

**B:** “Si comparamos los tres, Random Forest es el más exacto, y la prueba de McNemar confirma que su ventaja sobre la Regresión Logística es real, aunque pequeña.”

**C:** “Pero la Regresión Logística es casi igual de buena y mucho más fácil de explicar, y K-Means llega a 70% de exactitud sin usar etiquetas. Lo más importante es que tres métodos muy distintos llegan a la misma conclusión.”

**\[pasa diapositiva\]**

### 8. Conclusiones — D o todos (5:30–5:50)

“En resumen: la presión sistólica es el principal factor de riesgo, seguida de la edad y el colesterol; los hábitos autodeclarados aportan poca información, y hay un compromiso entre exactitud e interpretabilidad. ¡Gracias!”

## Grabación y preguntas

Ensayen con cronómetro: si se pasan, recorten frases en vez de hablar más rápido.

- Graben cada parte por separado (pantalla + cámara en OBS, Zoom o Teams) y unan, o hagan una llamada grupal compartiendo las diapositivas.
- Cuarto silencioso y micrófono de audífonos.
- Pongan el nombre como subtítulo cuando habla cada uno.
- Exporten en MP4 1080p y vean el video completo una vez antes de entregar.

Preguntas que cualquiera del grupo debe poder responder:

- **¿Por qué eliminar y no corregir los atípicos?** Corregir exige adivinar, y solo afectaban al 2%.
- **¿Qué es un hiperparámetro?** Un ajuste que se fija antes de entrenar (C, max\_depth, k); los parámetros (β, cortes, centroides) los aprende el modelo.
- **¿Por qué no elegir con el conjunto de prueba?** El resultado saldría optimista; la prueba se usó una sola vez, al final.
- **¿Por qué muchos árboles superan a uno?** Promediar árboles poco correlacionados reduce la varianza.
- **¿MDI o permutación?** MDI mide qué tanto se usó una variable; la permutación mide qué se pierde sin ella.
- **¿Qué es una razón de odds?** El cambio multiplicativo de los odds por unidad: mayor que 1 es riesgo, menor que 1 es protector.
- **¿Por qué la glucosa sale negativa en la Regresión Logística?** Por confusión con el colesterol: es su efecto con las demás variables fijas.
- **¿Fumar protege?** No: es sesgo de autodeclaración, el grupo es pequeño y puede haber causalidad inversa.
- **¿Por qué escalar para K-Means?** Usa distancias; sin escalar, la presión domina por sus unidades.
- **¿Por qué el ARI de K-Means es bajo?** Son 3 grupos contra 2 clases: perfiles de riesgo, no diagnósticos.
- **¿La diferencia entre RF y RL es real?** Sí (McNemar p = 0.002), pero pequeña: 0.7 puntos.
- **¿Cuál es la principal limitación?** Variables gruesas y autodeclaradas; son asociaciones, no causalidad.
