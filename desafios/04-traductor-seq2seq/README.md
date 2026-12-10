# Desafío 4 — Traductor seq2seq (encoder-decoder)

- **Se presentó:** clase 6 (jueves 26/11/2026). Lo presentó y lo corrige Fernando Silva.
- **Nota 10 hasta:** jueves 10/12 (clase 8), a última hora de Argentina, que es también la última fecha para entregar todo. Ver la [tabla de notas máximas](../README.md#nota-máxima-según-la-fecha-de-entrega).
- **Entrega:** por el [formulario](https://forms.gle/wsWkQJWAFeh6g6qv5), con el link a este repo o a un Colab. Individual o en grupos de 2 a 3 personas, según la plantilla (los desafíos anteriores eran individuales o en pareja). ✎ El formulario tiene un campo para el segundo integrante; si son tres, conviene preguntar cómo cargar al tercero.
- **Base:** el [notebook del traductor](../../clases/06-seq2seq/material/notebook-traductor.ipynb) de la clase 6 (en el repo de la materia, `Clase 6/Código/Ejercicio,_Traductor.ipynb`). La plantilla del desafío ([`Desafíos/Desafio_4.ipynb`](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/procesamiento_lenguaje_natural/blob/nov_2026/Desaf%C3%ADos/Desafio_4.ipynb), subida el 27/11) no trae código: solo la consigna y una celda vacía, preparada para Colab con GPU T4.
- **Resolución:** [`desafio-4.ipynb`](desafio-4.ipynb), con los cinco puntos de la consigna y los tres opcionales, cada experimento con su análisis, y las trampas de abajo corregidas o justificadas. Los entrenamientos largos van aparte, en scripts:
  - [`traductor.py`](traductor.py): el código del traductor de la clase, corregido (datos, tokenización, lotes, modelo, entrenamiento, traducción greedy y BLEU). Lo usan el notebook y los dos scripts, así todos entrenan y evalúan igual.
  - [`corridas.py`](corridas.py): entrena las 16 configuraciones de Keras y guarda las métricas, las historias y las traducciones en [`resultados.json`](resultados.json); su salida está en [`corridas.txt`](corridas.txt) (el BLEU de los bloques de entrenamiento es de antes de fijar el relleno con que se traduce; los valores finales están en los dos bloques de reevaluación, al final). Tardó unas 8 horas en la CPU de una MacBook Pro M3 Pro (11 núcleos, 18 GB), sin GPU.
  - [`pytorch_traductor.py`](pytorch_traductor.py): el opcional de PyTorch. Entrena en la GPU de la Mac (MPS) en 13 minutos y guarda [`resultados_pytorch.json`](resultados_pytorch.json); su salida está en [`pytorch_traductor.txt`](pytorch_traductor.txt).
  - El notebook lee esos resultados, y los pesos de algunos modelos y las traducciones de la validación, que quedan fuera del repo, en `~/.cache/pln-ceia/desafio-4/`. Con esos archivos, corre de punta a punta en unos 6 minutos en la misma Mac. Sin ellos, por ejemplo en Colab, entrena los 4 modelos que usa (varias horas en CPU), y las tablas que usan las traducciones guardadas quedan vacías: valen las salidas guardadas en el notebook.
  - Para reproducirlo: `python -I -u corridas.py`, `python -I -u pytorch_traductor.py` y después el notebook, con Python 3.12, TensorFlow 2.21, Keras 3.15, PyTorch 2.15, sacrebleu 2.6, pandas 3.1, matplotlib 3.11, seaborn 0.13 y gdown 6.5 (baja GloVe si no está).
- **Teoría:** [resumen de la clase 6](../../clases/06-seq2seq/resumen.md): el encoder-decoder (§2 y §9), teacher forcing y BLEU (§10), el traductor (§16 a §19) y la presentación del desafío (§20). Para el opcional de la generación, las estrategias de decodificación de la [clase 4](../../clases/04-modelo-lenguaje/resumen.md) (§15 a §18); para la matriz de embeddings, la [clase 5](../../clases/05-redes-convolucionales/resumen.md) (§16). Para discutir las limitaciones, la [clase 7](../../clases/07-transformers/resumen.md): el cuello de botella y la atención cruzada (§0 a §2), y la tabla de [Para los desafíos](../../clases/07-transformers/resumen.md#-para-los-desafíos).
- **Estado:** resuelto, falta entregar.

## Consigna

La de la plantilla:
1. **Replicar el traductor** de la clase y **extender su entrenamiento** con un conjunto de datos más amplio y secuencias más largas.
2. **Modificar hiperparámetros**, por ejemplo las unidades de las capas LSTM, y analizar su impacto en el desempeño del traductor.
3. **Analizar el impacto de la cantidad de neuronas** en las capas recurrentes, comparando el desempeño de distintas configuraciones.
4. **Mostrar al menos cinco traducciones** generadas por el modelo entrenado.
5. **Interpretar los resultados en detalle**, considerando las métricas de evaluación, la calidad de las traducciones y las limitaciones del enfoque.

Opcional:
- **Embeddings preentrenados para los dos idiomas**, evaluando su efecto en el rendimiento.
- **Otras estrategias de generación**, como muestreo aleatorio (*sampling*) o búsqueda por haz (*beam search*).
- **Una versión en PyTorch** del mismo modelo, entrenada y comparada con la original.

En clase se presentó con la [slide 25](../../clases/06-seq2seq/img/slide-25-desafio-4.jpg), que es un resumen. ✎ La plantilla agrega varias cosas:
- modificar otros hiperparámetros, además de las neuronas;
- *al menos* cinco traducciones;
- las métricas y las limitaciones en la interpretación;
- *beam search* entre las estrategias de generación;
- comparar los opcionales con el modelo original;
- grupos de hasta tres personas.

## Aclaraciones de la clase (02:43:16 a 02:44:31)

- Hay que usar el código del traductor que se mostró en clase, **extenderlo y analizarlo**: más entrenamiento, cambiar el número de neuronas, etcétera. "Es eso, solo es un análisis."
- La slide es un breve resumen: lo que hay que hacer va a estar **formalmente en el GitHub** de la materia.
- Lo opcional (replicar el modelo en PyTorch, usar otro embedding, etc.) da **puntos extra** si se hace bien, pero lo ideal es completar primero los puntos obligatorios.
- Lo corrige Fernando Silva, igual que el desafío 3. Las dudas, mejor por correo (está en la slide 1 de la clase 6) o al final de la clase que viene.
- Antes, al mostrar las traducciones, Fernando había dicho que el código "funciona, pero tiene sus detalles": está simplificado por las limitaciones de Colab, y para mejorarlo hay que agrandar el dataset y hacer pequeñas configuraciones (02:42:21).

## Lo que ya hace el notebook del traductor

- Baja el dataset inglés-español de TensorFlow (`spa-eng.zip`, pares de Tatoeba como los de Anki), mezcla las líneas con semilla 40 y se queda con `MAX_NUM_SENTENCES = 10000`.
- Arma tres secuencias por par: la oración en inglés (entrada del encoder), la traducción con `<eos>` al final (target) y la traducción con `<sos>` al principio (entrada del decoder, para el teacher forcing).
- Tokeniza con `Tokenizer(num_words=8000)`: 4.977 palabras en inglés y 7.757 en español, con largos máximos de 26 y 32. Rellena con `pre` en el encoder y con `post` en el decoder.
- Arma un `tf.data.Dataset` con targets enteros y peso 0 en el padding: 85 % de train (8.500 oraciones) y 15 % de validación (1.500), en batches de 64.
- **Encoder:** `Embedding` con GloVe de 50 dimensiones, congelado (las 211 palabras que no están en GloVe quedan en cero) → `Dropout(0.3)` → `LSTM(256, return_state=True)`.
- **Decoder:** `Embedding(7758, 256)` entrenable → `Dropout(0.3)` → `LSTM(256, return_sequences=True, return_state=True)`, que arranca con los estados del encoder → `Dense(7758, softmax)`.
- Compila con `sparse_categorical_crossentropy`, Adam (5 × 10⁻⁴) y `weighted_metrics=['accuracy']`, y entrena hasta 100 épocas con `ReduceLROnPlateau(patience=4)` y `EarlyStopping(patience=6, restore_best_weights=True)`. En la corrida del repo cortó en la época 38 y se quedó con los pesos de la 32: 0,44 de accuracy en train y 0,335 en validación (en la última época, 0,51 y 0,34).
- Arma modelos de inferencia con las capas entrenadas y traduce con greedy hasta el `<eos>`. Imprime 5 frases de validación elegidas al azar y 4 frases nuevas.

## ✎ Ojo con el notebook

- **`<sos>` puede quedar afuera del vocabulario.** El tokenizador de salida se entrena con `["<sos>", "<eos>"] + output_sentences`, y las oraciones del target tienen `<eos>` pero no `<sos>`: lo cuenta una sola vez y le toca el índice 3431 (el `<eos>` es el 1). Con más datos, si llegan a ~8.000 las palabras que aparecen al menos dos veces, el índice de `<sos>` supera `num_words`. Entonces `texts_to_sequences` lo borra de las entradas del decoder sin avisar, y en `translate_sentence` queda fuera del rango de la capa `Embedding` (en CPU da error; en GPU devuelve ceros). Se arregla entrenando el tokenizador también con `output_sentences_inputs`, que tienen `<sos>` en cada oración.
- **Las palabras que quedan fuera de las 8.000 desaparecen.** Sin `oov_token`, `texts_to_sequences` las saltea: la oración queda más corta y el target ya no coincide con la traducción original. Con más datos va a pasar seguido. `Tokenizer(num_words=..., oov_token='<unk>')` las reemplaza por un token de palabra desconocida.
- **La loss está diluida por el padding.** El peso 0 saca el padding de la suma, pero Keras divide por todas las posiciones (32 por oración): por eso la loss arranca en 1,46 y no cerca de ln 7.758 ≈ 9. No sirve para calcular la perplejidad con `exp(loss)`; hay que dividir por la cantidad de palabras reales. Al alargar las secuencias aumenta el padding y la loss baja aunque el modelo no mejore, así que conviene comparar con el accuracy, que sí ignora el padding, o con BLEU.
- **El accuracy se mide con teacher forcing:** cada paso recibe la palabra correcta anterior. Al traducir de punta a punta los errores se arrastran y la calidad es menor. Para el análisis conviene medir también BLEU sobre validación con greedy (por ejemplo, con `corpus_bleu` de NLTK o con `sacrebleu`).
- **`n_units` cambia dos cosas.** Además del tamaño de las LSTM, fija la dimensión del embedding del decoder (`output_dim=n_units`). Para aislar el efecto de las neuronas conviene separarlas.
- **Los 5 ejemplos de validación son al azar** (`np.random.randint`) y cambian en cada corrida. Para comparar configuraciones conviene fijar los índices.
- **Las referencias tienen ruido:** la traducción de "My brother became a cook" en el dataset es "Mi hermano se ha vuelto un gallito".
- **El costo está en el decoder:** el modelo tiene ≈ 5,07 millones de parámetros, y casi el 80 % está en el `Embedding` y la `Dense` del decoder (7.758 × 256 cada uno). Agrandar el vocabulario de salida agranda los dos.

Encontrados al resolverlo:
- **La validación también está en el train, con otra traducción.** Tatoeba tiene muchas oraciones en inglés con varias traducciones (*Can you help me?* aparece 3 veces). Con todo el dataset como train, el 23,7 % de la validación tendría su inglés en el train. Hay que sacar del train los pares cuyo inglés está en validación.
- **El relleno fijo hace que casi todo el cómputo sea padding.** Con todo el dataset se rellena hasta 47 palabras en el encoder y 50 en el decoder: solo el 14 % de las posiciones del decoder son palabras reales, y en CPU cada época tarda unos 320 s. Agrupando los lotes por largo, el 95 % son palabras reales y cada época tarda 63 s.
- **Pero con lotes agrupados por largo, el relleno le pasa información al modelo.** El encoder no tiene máscara, y cada oración en inglés recibe tantos ceros como palabras le faltan para igualar a la más larga del lote. Si los lotes se agrupan por el largo del target, la cantidad de ceros dice cuánto más larga que el inglés es la traducción, y el modelo lo aprende. Al traducir, el relleno funciona como una perilla del largo: con el mismo modelo, el BLEU va de 14,5 (rellenando hasta 47, como la clase) a 22,8 (4 ceros adelante). Traduzco todo con 3 ceros, la mediana del train (22,1 con ese modelo), sin ajustarlo con la validación; la solución de fondo es `mask_zero=True` en el `Embedding` del encoder.
- **Con 8.500 pares, `<unk>` nunca es target.** El español del train tiene 7.102 palabras, todas dentro de las 8.000, así que el modelo aprende a no predecir `<unk>`. En la validación, el 6,5 % de las palabras son `<unk>` y cuestan 17 nats cada una: sin ellas, la perplejidad es 43 y no 102.
- **La val_loss de Keras no es la entropía por palabra**, ni siquiera con `mean_with_sample_weight`: promedia los lotes pesándolos por oraciones, no por palabras (en `n25k`, 2,80 contra 2,93). Para las tablas hay que calcularla aparte.
- **El early stopping de la clase no tiene `min_delta`.** Con todos los datos, la perplejidad de validación de Keras llega a 6,05 en la época 26 y sigue 17 épocas más para bajar a 5,95.

## ✎ Ideas para el análisis

- **Punto 1 (más datos y secuencias más largas):** subir `MAX_NUM_SENTENCES` (20.000, 50.000…) y mirar cómo cambian el vocabulario, los largos máximos, el tiempo por época y las métricas. Con secuencias más largas pesa más el cuello de botella: comparar el BLEU de oraciones cortas y largas.
- **Punto 2 (hiperparámetros):** además de las unidades, el dropout (0,3), la tasa de aprendizaje (5 × 10⁻⁴), el tamaño del vocabulario (`num_words`), el largo máximo de las oraciones y la dimensión del embedding del decoder. Cambiar uno por vez y justificar cada cambio.
- **Punto 3 (neuronas):** probar `n_units` de 64, 128, 256 y 512 con todo lo demás fijo, y armar una tabla con parámetros, mejor época, val_loss, accuracy de validación, BLEU y tiempo. Con pocos datos, más unidades sobreajustan antes (§14 y §15 del resumen de la clase 6).
- **Punto 4 (al menos 5 traducciones):** las mismas frases para todas las configuraciones, algunas de validación y otras nuevas, cortas y largas.
- **Punto 5 (interpretación):**
  - Las métricas: el accuracy de validación (con teacher forcing), el BLEU con greedy y, con la loss corregida, la perplejidad.
  - Las curvas de train y validación.
  - Los tipos de error: palabras frecuentes que se repiten, confusiones como padre y madre, oraciones que se desvían después del primer error.
  - Las limitaciones del enfoque: el cuello de botella, el vocabulario cerrado, greedy, el exposure bias, las referencias con ruido y el tamaño del dataset. La tabla de [Para los desafíos](../../clases/07-transformers/resumen.md#-para-los-desafíos) de la clase 7 relaciona cada limitación con lo visto.
- **Opcionales:**
  - Embeddings preentrenados en los dos idiomas. El encoder ya usa GloVe; para el decoder, por ejemplo, los de FastText en español (`cc.es.300`).
  - Muestreo con temperatura en vez de greedy, como en el desafío 3.
  - *Beam search*. La plantilla del desafío 3 trae `beam_search`, pero en el traductor cada candidato tiene que llevar sus propios estados h y c.
  - El mismo modelo en PyTorch, con `nn.Embedding`, `nn.LSTM` y `nn.Linear`, comparado con el de Keras.

## Resultados

Datos: el dataset de la clase (`spa-eng.zip`, 118.964 pares de Tatoeba), con una validación fija de 5.000 pares: los 1.500 de validación de la clase y los 3.500 últimos. Del train salen los pares cuyo inglés está en la validación, y quedan hasta 112.214. Todas las configuraciones usan el modelo de la clase (GloVe de 50 congelado en el encoder, embedding del decoder de 256, una LSTM de cada lado, dropout, Adam y los callbacks de la clase) con las correcciones, y cambian una cosa por vez. BLEU y chrF de `sacrebleu`, sobre las traducciones greedy de las 5.000 oraciones de validación, con 3 ceros de relleno adelante. La perplejidad es la exacta por palabra, con teacher forcing.

| Configuración | Pares de train | Unidades | Parámetros | Mejor época | Perplejidad val | BLEU val | chrF val | Tiempo ³ |
|---|---|---|---|---|---|---|---|---|
| Réplica de la clase | 8.500 | 256 | 5,07 M | 33 | 98 ¹ | 3,1 | 18,9 | 11 min |
| `n8500` (réplica corregida) | 8.500 | 256 | 4,72 M | 36 | 102 | 3,0 | 18,5 | 4 min |
| `n25k` | 25.000 | 256 | 5,32 M | 41 | 18,7 | 9,1 | 26,4 | 12 min |
| `n50k` | 50.000 | 256 | 5,34 M | 40 | 11,1 | 13,7 | 32,1 | 23 min |
| `completo` | 112.214 | 256 | 5,34 M | 43 | 6,75 | 19,5 | 39,3 | 54 min |
| `corto` (solo hasta 10 palabras) | 102.216 | 256 | 5,34 M | 26 | 8,10 | 17,3 | 37,7 | 29 min |
| `lr1e-3` | 112.214 | 256 | 5,34 M | 18 | 7,04 | 18,6 | 38,4 | 26 min |
| `dropout0.1` | 112.214 | 256 | 5,34 M | 22 | 6,73 | 19,6 | 39,2 | 31 min |
| `vocab16k` | 112.214 | 256 | 9,71 M | 26 | 8,50 ² | 18,5 | 38,8 | 51 min |
| `u64` | 112.214 | 64 | 3,08 M | 97 | 11,7 | 10,8 | 28,3 | 44 min |
| `u128` | 112.214 | 128 | 3,77 M | 48 | 8,45 | 14,7 | 33,5 | 34 min |
| `u512` | 112.214 | 512 | 9,28 M | 22 | 6,04 | 22,1 | 42,0 | 50 min |
| `n8500_u64` | 8.500 | 64 | 2,63 M | 59 | 137 | 1,7 | 15,8 | 2,5 min |
| `n8500_u512` | 8.500 | 512 | 8,42 M | 26 | 94,9 | 4,2 | 20,3 | 5 min |
| `ft_dec` (fastText en el decoder) | 112.214 | 256 | 5,74 M | 41 | 6,55 | 19,4 | 39,9 | 49 min |
| **`ft_ambos`** (fastText en los dos) | 112.214 | 256 | 8,00 M | 39 | **5,69** | **23,3** | **43,3** | 48 min |
| `completo` en PyTorch | 112.214 | 256 | 5,35 M | 32 | 6,89 | 18,9 | 38,6 | 13 min |

¹ Sobre su propia validación y sin contar `<unk>`, así que no se compara con las demás. ² Sobre un vocabulario de 16.000 palabras, tampoco se compara. ³ De entrenamiento, en la CPU de la M3 Pro; PyTorch, en su GPU (MPS).

- **Punto 1 (más datos y oraciones más largas):** de 8.500 a 112.214 pares, el BLEU pasa de 3,0 a 19,5, y la perplejidad, de 102 a 6,8. Cada vez que se duplican los datos, el BLEU sube de 4 a 5 puntos, y la curva no se aplana. El largo máximo pasa de 26 a 47 palabras, pero las oraciones largas siguen muy atrás: con todo el train, 25,7 de BLEU en las de 1 a 4 palabras y 7,1 en las de 13 o más. Sin las oraciones de más de 10 palabras (`corto`), el modelo pierde 2,2 puntos, sobre todo en las de 9 a 12 palabras (−4,4): no generaliza a largos que no vio. En las cortas pierde menos, del orden del ruido de reentrenar.
- **Punto 2 (hiperparámetros):** ninguno mejora la configuración de la clase. Con un learning rate de 1 × 10⁻³ converge en la mitad del tiempo, pero a un punto peor (−0,9 de BLEU). El dropout de 0,1 empata (+0,2, dentro del ruido) en poco más de la mitad del tiempo. El vocabulario de 16.000 palabras baja los `<unk>` a casi la mitad, pero pierde 1,0 punto y cada época tarda un 46 % más. Con una sola corrida por configuración, las diferencias de un punto son del orden del ruido de reentrenar (Keras y PyTorch difieren en 0,6).
- **Punto 3 (neuronas):** con todos los datos, el BLEU pasa de 10,8 con 64 unidades a 14,7 con 128, 19,5 con 256 y 22,1 con 512. 512 unidades es la mejor configuración de los puntos 1 a 3: +2,6 sobre 256 (intervalo del 95 %, de +1,9 a +3,3), en algo menos de tiempo (50 contra 54 minutos), porque converge en la mitad de las épocas. De 256 a 512, las oraciones de 1 a 4 palabras no cambian y las de 5 o más ganan de 2 a 3 puntos, por el cuello de botella. Con 8.500 pares, en cambio, ninguna cantidad de unidades pasa de 4,2 de BLEU.
- **Punto 4 (traducciones):** 12 frases fijas para todas las configuraciones, 7 de validación y 5 nuevas. Las cortas y frecuentes salen bien desde 50.000 pares (*creo que va a llover mañana*, *adoro aprender lenguas*). Las largas empiezan bien y se desvían, y las palabras raras salen como `<unk>`.
- **Punto 5 (interpretación):** la accuracy y la perplejidad, que se miden con teacher forcing, ordenan las configuraciones casi igual que el BLEU: solo se desordenan las que el BLEU tampoco separa. Para comparar uso BLEU greedy, que mide la traducción de punta a punta, con intervalos de bootstrap. El modelo de 512 unidades deja idénticas a la referencia el 9 % de las traducciones, usa `<unk>` como comodín (en el 32 % de las traducciones) y traduce *madre* como *padre* en el 21 % de los casos. BLEU subestima la calidad: con todas las traducciones del dataset como referencias, sube de 20,7 a 29,9 en las oraciones que tienen varias. Una tabla relaciona cada limitación con lo que se ve en el notebook y con lo que la resolvería: el cuello de botella, el vocabulario cerrado, el exposure bias, greedy, la referencia única, el relleno sin máscara y los datos.
- **Opcionales:**
  - **Generación:** con el modelo de 512 unidades, beam search con 5 haces y normalización por largo (α = 1) suma 2,7 puntos de BLEU sin reentrenar (24,8 contra 22,1, intervalo de +2,2 a +3,2), en todos los tramos de largo, y tarda 7 veces más. Sin normalizar, prefiere traducciones cortas y gana menos (+2,0). El muestreo empeora con la temperatura: −1,0 con T = 0,3 y −7,8 con T = 1.
  - **Embeddings preentrenados:** fastText de 300 dimensiones (`cc.es.300`) en el decoder no cambia el BLEU (19,4 contra 19,5), con 2 millones de parámetros entrenables menos. En los dos idiomas (`cc.en.300` en lugar del GloVe de Twitter de 50) da la mejor configuración del desafío: 23,3 de BLEU, +3,8 sobre `completo` (intervalo de +3,0 a +4,5). La mejora viene del encoder y es pareja en todos los largos (entre un 17 y un 20 % del BLEU de cada tramo), mientras que la de las unidades crece con el largo: probablemente se complementen (fastText con 512 unidades no lo entrené).
  - **PyTorch:** el mismo modelo que `completo`, con los mismos lotes, la inicialización de Keras y los callbacks escritos a mano. Da 18,9 de BLEU contra 19,5 (intervalo de −1,2 a +0,02, en el borde del ruido) y perplejidad de 6,89 contra 6,75, en 13 minutos en la GPU de la Mac contra 54 en la CPU con Keras. La mayor parte de la ganancia es de PyTorch y no de la GPU: en la misma CPU, cada paso tarda poco más de la mitad que con Keras (20 contra 36 ms).

**Para entregar:** el link a este notebook en GitHub (el repo es público), después de commitear y pushear la carpeta: el notebook, los tres `.py`, `resultados.json`, `resultados_pytorch.json` y las dos salidas `.txt`. El notebook los necesita al lado; en Colab los baja del repo.
