# Clase 7 — Transformers: atención, self-attention y preentrenamiento

- **Docente:** MSc. Fernando Silva. En la transcripción figura como "lse posgrados", la cuenta del posgrado. Es su tercera clase.
- **Fecha:** jueves 03/12/2026, de ~19:05 a ~21:35.
- **Duración:** ~2 h 30 min (la transcripción va de 00:04:59 a 02:34:47). Hubo un solo recreo, de 15 minutos, a las 01:20:38: ese bloque de la transcripción ya incluye la vuelta, y el siguiente arranca en 01:39:32.
- **Grabación:** falta el link.
- **Material:** [slides](material/slides-transformers.pdf) · notebooks: [máscaras con BETO](material/notebook-mascaras-beto.ipynb) y [preentrenamiento de GPT-2](material/notebook-pretraining-gpt2.ipynb) · [transcripción](material/transcripcion.txt) · [notas de Gemini](material/notas-gemini.txt) · [carpeta `Clase 7` del repo de la materia](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/procesamiento_lenguaje_natural/tree/nov_2026/Clase%207)
- **Desafío:** no se presentó ninguno. El [desafío 4](../../desafios/04-traductor-seq2seq/README.md) tiene nota 10 hasta el jueves 10/12 (clase 8). ✎ Su consigna formal ya está en el repo de la materia (`Desafíos/Desafio_4.ipynb`, subida el 27/11): ver [Para los desafíos](#-para-los-desafíos).
- **Links de las slides:** el paper de [BERT](https://arxiv.org/pdf/1810.04805.pdf), su [repo de Google](https://github.com/google-research/bert), [The Illustrated BERT](https://jalammar.github.io/illustrated-bert/), de Jay Alammar, y [Hugging Face](https://huggingface.co/) (slide 65).
- ✎ **Lecturas:** las figuras de atención salen de [Seq2seq and Attention](https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html), de Lena Voita, la lectura que se sugirió en la clase 5, y las del encoder por dentro y la salida, de [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/), de Jay Alammar.
- **Clase anterior:** [resumen de la clase 6](../06-seq2seq/resumen.md) (seq2seq y encoder-decoder).
- **Red conceptual:** [red-conceptual.md](red-conceptual.md)

> **Fuentes:** la transcripción completa, las slides y los dos notebooks de la clase. Las notas de Gemini solo se usaron para cotejar. Los tiempos `(hh:mm:ss)` marcan el bloque de la transcripción donde arranca cada tema. Lo marcado con ✎ es elaboración propia y no se dijo en clase.

---

## Repaso rápido

- **Cuello de botella:** en el seq2seq clásico, toda la entrada pasa por un vector fijo. Anda con "Hola, me llamo Fernando", pero comprimir un párrafo "en 10 números" no.
- **Atención cruzada (cross attention):** el decoder no espera un vector. En cada paso mira **todas** las salidas del encoder, calcula un puntaje con cada una (dot product, bilineal o MLP), los pasa por una softmax y arma un vector con esos pesos. Así decide a qué palabra de la entrada atender para generar la siguiente.
- **Transformer:** si el encoder, el decoder y el puente son atención, sin RNN ni CNN, es un Transformer. Lo nuevo es la multi-head attention; el resto (conexiones residuales, normalización, feed forward, linear y softmax) ya se conocía.
- **Embeddings contextuales:** Word2Vec y GloVe le dan el mismo vector a "banco" en "voy al banco a retirar mi sueldo" y en "mañana te banco en el partido". Con **self-attention**, cada token mira a los demás de la oración y actualiza su representación según el contexto.
- **Query, key y value:** como en una guía telefónica, la query (lo que busca el token) se compara con las keys (lo que ofrece cada token), y los pesos que salen mezclan los values (la información). Salen de multiplicar el embedding por tres matrices de pesos, W_Q, W_K y W_V, que se aprenden.
- **Scaled dot-product attention:** softmax(QKᵀ/√d_k)·V. La raíz de d_k evita valores demasiado grandes.
- **La self-attention se parece a una RNN bidireccional:** todos miran a todos, y por eso va en el encoder. El decoder no puede ver el futuro: usa **masked self-attention**, que suma −∞ a las posiciones futuras para que la softmax les dé 0.
- **Encoder para representar, decoder para generar:** encoder-only (BERT), decoder-only (GPT) o encoder-decoder (T5, BART). Según Fernando, los decoders entrenados con texto masivo superaron a los otros dos en muchas tareas.
- **Positional encoding:** la self-attention procesa todos los tokens en paralelo y no sabe el orden, así que a cada embedding se le suma un vector de posición: sinusoidal (el Transformer original) o aprendido.
- **El encoder por dentro:** multi-head self-attention (varias cabezas, como los filtros de una CNN) → Add & Norm (conexión residual f(x) + x y normalización) → feed forward (un MLP) → Add & Norm.
- **El decoder por dentro:** masked multi-head attention → atención cruzada, con las queries del decoder y las keys y los values del encoder → feed forward, que en un **mixture of experts** se reemplaza por varias redes y un router → linear (logits) → softmax sobre el vocabulario.
- **Entrenar un LLM:** muchos datos y un Transformer decoder-only (sin encoder ni atención cruzada) dan un **GPT**, "un diamante en bruto". Con **alineación** (fine-tuning supervisado, RLHF) se convierte en un ChatGPT: son el **pre-training** y el **post-training**. Solo se puede alinear un modelo con los pesos disponibles; con las respuestas de otro se lo puede destilar.
- **Aprendizaje autosupervisado:** los datos masivos no tienen etiquetas, así que se las crea con una **tarea de pretexto**: rotar imágenes, colorearlas o completarlas. En texto, **MLM** (enmascarar una palabra al azar, para encoders) y **CLM** (predecir la última, para decoders).
- **BERT:** un encoder preentrenado con MLM y **NSP** (¿la segunda oración sigue a la primera?). En el notebook, **BETO**, el BERT en español de la Universidad de Chile, completa "Para solucionar los [MASK] del país, el presidente debe [MASK] de inmediato" con "problemas" y "actuar".
- **GPT-2 desde cero:** un notebook con Tiny Shakespeare, el tokenizador ya entrenado de GPT-2, bloques de 256 tokens y un modelo de 8 capas, 8 cabezas y 512 de ancho (51 millones de parámetros). `mlm=False` lo hace causal. La loss baja de 9,6 a 4,6, y con el prompt "ROMEO:" genera algo con forma de obra de teatro.
- **La clase que viene:** el post-training en tres niveles: prompts, RAG y fine-tuning.

---

## 0. Repaso: el seq2seq y su cuello de botella (00:04:59)

- Hoy, Transformers: se continúa con lo último que se vio, sequence to sequence, para ver cómo se arma un Transformer y "la primera etapa antes de tener un LLM".
- **El encoder-decoder:** el encoder se encarga de la **representación**: da un vector que es "básicamente un resumen" y que se puede pensar como un embedding. El decoder es un **generador**.
- **Image captioning:** la imagen de un mono entra al encoder, y el decoder genera "Monkey on bike", el mono en la bicicleta. **Machine translation:** un texto en francés entra al encoder, y el decoder genera la traducción en inglés (00:06:34). En general, cualquier secuencia a cualquier secuencia.
- **El problema** (00:07:34): ese vector puede ser un **cuello de botella**. Funciona bien con secuencias cortas: "Hola, me llamo Fernando" no es difícil de comprimir. Pero comprimir un párrafo "en 10 números" es muy desafiante: lo comprime mal, y la traducción sale mal. Para evitarlo entra el **mecanismo de atención**.

![Cuello de botella](img/slide-05-cuello-de-botella.jpg)

*Slide 5: el encoder-decoder de la clase 6 (Seq2Seq, machine translation). "Je m' appelle Antoine" entra a cuatro Encoder LSTM, y el vector final pasa al decoder, que genera "I am Antoine <END>". Sobre el vector: "Esto puede ser un problema. Puede ser un cuello de botella". Las slides 2 a 4 muestran el mismo esquema y el image captioning: la foto de un mono en bicicleta → Image Encoder (CNN) → "Monkey on bike <END>".*

## 1. Atención cruzada (00:08:36)

- **La idea:** una conexión entre los dos bloques que no espere al vector. El decoder ya no espera a que el encoder le dé un vector: **se conecta directamente con el encoder**. Cuando empieza a generar, "se va a fijar en todo lo que ha pasado en el encoder" (00:09:43).
- **El ejemplo de las slides,** una traducción del ruso al inglés: el decoder arranca con `<bos>` ("BOS es lo mismo que SOS": *begin* o *start of sequence*). Para generar tiene que ver qué pasó en el encoder, así que se conecta con la salida de **cada paso** del encoder y con cada una hace una operación: la **atención**. Cada nodo del dibujo es una de esas operaciones.
- **Los puntajes** (00:10:45): hay distintas formas de calcular la atención, y una muy común es el **dot product**. El vector del encoder y el del decoder dan un valor, por ejemplo 9; con el siguiente, 1, y así. **No son probabilidades**: dicen cuánta atención debería darle este paso del decoder a cada paso del encoder.
- **La softmax** (00:11:52): el vector de puntajes, digamos [9, 1, 0,5, 0,5, 0,5, 3], pasa por una softmax, que lo vuelve una distribución de probabilidad: el 9 pasa a ser, digamos, 0,70. Con eso se arma el vector verde de la figura, y a partir de él el decoder genera.
- El decoder les pregunta "a todos: ¿a quién tengo que darle más atención?" (Fernando dijo "el encoder", pero el que pregunta es el decoder). Acá la softmax dice que hay que atender a la primera palabra, en ruso, y genera "I" (00:12:51).
- **Se repite en cada paso:** para generar "saw" se vuelve a conectar con todas las salidas del encoder, se calculan los puntajes y la softmax dice "dale más atención al segundo token". Así hasta que genera el **EOS**.
- **Se llama cross attention** (00:13:44) porque la atención es **cruzada**: el decoder se cruza a ver qué pasa en el encoder. Así se evita esperar un vector en el medio.
- **Carlos:** a diferencia de la clase pasada, ¿acá se usa la salida completa del encoder y no la última? Exactamente: antes se usaba solo la última y se pasaba al decoder; acá se usa todo lo que genera.

![Atención cruzada](img/slide-07-cross-attention.jpg)

*Slides 6 a 14 (Attention, Cross Attention): el encoder lee "Я видел котю на мате <eos>" ("I saw a cat on a mat"), con un estado inicial de la RNN (por ejemplo, un vector de ceros). En cada paso, el estado del decoder se compara con todos los estados del encoder: la softmax da los pesos (las barras celestes), y su suma ponderada (el vector verde de arriba) entra a la predicción p⁽ᵗ⁾. En la slide 7 genera "I" atendiendo a "Я"; en las siguientes, "saw", "a", "cat", "on", "a", "mat" y `<eos>`, cada vez con la barra más alta sobre la palabra que traduce.*

- ✎ En fórmulas, con los estados del encoder s₁ … s_m y el estado del decoder h_t en el paso t:

```math
a_k^{(t)} = \frac{\exp\left(\text{score}(h_t, s_k)\right)}{\sum_{j=1}^{m} \exp\left(\text{score}(h_t, s_j)\right)}, \qquad c^{(t)} = \sum_{k=1}^{m} a_k^{(t)}\, s_k
```

  c⁽ᵗ⁾ es el vector verde: un resumen distinto en cada paso, armado con los pesos de la softmax. El decoder lo combina con h_t para predecir la palabra.
- ✎ Con los números del ejemplo, la softmax real le da al 9 mucho más que 0,70: e⁹ ≈ 8.103, contra e³ ≈ 20 y e¹ ≈ 2,7, así que se lleva el **99,7 %**. La softmax exagera las diferencias, y eso vuelve en §6.

## 2. Funciones de atención (00:14:48)

- A la **función de atención** entran dos vectores, uno del encoder (s_k) y otro del decoder (h_t), y sale un valor: el puntaje, que después pasa por la softmax.

![Funciones de atención](img/slide-16-funciones-atencion.jpg)

*Slides 15 y 16: score(h_t, s_k) sale de una "Attention function" a la que entran s_k (del encoder) y h_t (del decoder): "¿Qué hay aquí?". Tres opciones: dot-product, bilinear y multi-layer perceptron.*

```math
\underbrace{\text{score}(h_t, s_k) = h_t^{T} s_k}_{\text{dot product}} \qquad \underbrace{\text{score}(h_t, s_k) = h_t^{T}\, W\, s_k}_{\text{bilinear}} \qquad \underbrace{\text{score}(h_t, s_k) = w_2^{T} \cdot \tanh\left(W_1 \left[h_t, s_k\right]\right)}_{\text{multi-layer perceptron}}
```

- **Dot product:** el más común, "el que usan en NumPy con `np.dot`". **Bilineal:** parecido, pero con una matriz de pesos. **MLP:** una mini red neuronal. Hay más en los papers, pero estas son las clásicas, y la que más se usa es el dot product (00:15:42).
- ✎ W, W₁ y w₂ se aprenden con el resto de la red. El MLP es la atención de Bahdanau et al. (2014), la primera que se usó para traducir; el dot product y la bilineal son de Luong et al. (2015). El dot product no tiene parámetros y exige que h_t y s_k tengan el mismo tamaño; la bilineal no.

## 3. Del seq2seq con atención al Transformer (00:15:42)

- **Resumen hasta acá:** en el seq2seq clásico (la clase 6), el encoder y el decoder son arquitecturas clásicas (RNN o CNN), y los une un **vector fijo**, el resumen del encoder. Con atención siguen siendo arquitecturas clásicas, pero los une la **atención cruzada**: interactúan los dos para dar un resultado.
- **"Si atención es tan bueno, ¿por qué no aplicamos atención a todo?"** (00:16:55) Si el encoder es atención, el decoder es atención y la interacción también, se arma un **Transformer**: el mismo encoder-decoder de la clase anterior, con mecanismos de atención en lugar de las arquitecturas clásicas.

![Seq2seq sin atención, con atención y Transformer](img/slide-19-atencion-vs-transformer.jpg)

*Slides 17 a 19:*

| | Seq2seq sin atención | Seq2seq con atención | Transformer |
|---|---|---|---|
| Procesamiento dentro del encoder | RNN/CNN | RNN/CNN | atención |
| Procesamiento dentro del decoder | RNN/CNN | RNN/CNN | atención |
| Interacción decoder-encoder | vector estático de tamaño fijo | atención | atención |

- **Lo nuevo del Transformer** (00:18:04): el encoder y el decoder, separados y unidos por una línea, ya no usan RNN ni CNN, sino **multi-head attention**. Los dos tienen como corazón la **self-attention**, normal o enmascarada. Lo demás ya lo conocen:
  - la **conexión residual**, que vieron en ResNet;
  - la **normalización**;
  - el **feed forward**, básicamente un MLP;
  - la capa **lineal** (una `Dense`) y la **softmax**, una función de activación.
- Lo nuevo es la atención, "y luego acomodar todo para que funcione bien". El plan: ver en detalle qué hacen esos bloques y después el puente entre un Transformer y un LLM entrenado.

![Transformer](img/slide-20-transformer.jpg)

*Slide 20: la arquitectura Transformer. Encoder (N×): Input Embedding + Positional Encoding → Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm. Decoder (N×): Output Embedding + Positional Encoding de las salidas "shifted right" → Masked Multi-Head Attention → Add & Norm → Multi-Head Attention, que recibe la salida del encoder → Add & Norm → Feed Forward → Add & Norm. Arriba, Linear → Softmax → Output Probabilities.*

- ✎ En el paper original, *Attention Is All You Need* (Vaswani et al., 2017), N = 6 capas en el encoder y 6 en el decoder, con vectores de 512, 8 cabezas y un feed forward de 2.048.

## 4. Embeddings contextuales y self-attention (00:19:27)

- Para entender los bloques naranjas, que son lo más importante, hay que hablar de **self-attention**, y para eso, recordar los embeddings de la clase 5.
- **Tres tipos de embeddings** (00:21:22):
  - **Clásicos,** como bag of words: muy sencillos, pero "pobremente representativos".
  - **Basados en deep learning:** Word2Vec y GloVe, los más conocidos. Son buenos porque tienen el conocimiento que adquirieron al entrenarse. Una aclaración: Word2Vec sí usa redes neuronales; GloVe no, usa optimización, "así que muy deep learning tampoco es", pero funciona bien (00:22:34).
  - **Actuales,** basados en Transformers.
- **El problema de Word2Vec y GloVe: no son contextuales.** El embedding de "banco" es un vector fijo, digamos [1, 0, 2, 7, 8]. En "mañana voy al banco a retirar mi sueldo" funciona, porque al entrenarse "banco" estuvo cerca de palabras de un contexto financiero. Pero en "mañana te banco en el partido", "banco" significa **apoyo**, y el embedding sigue siendo el mismo (00:24:03).
- **Los Transformers dan embeddings contextuales:** toman el embedding y, con la self-attention, lo adecuan poco a poco al contexto. El significado cambia según el contexto.
- **"She is eating a green apple"** (00:25:13): por ahora, cada palabra es un token y tiene su embedding. "Eating" mira todo lo que tiene alrededor, porque es self-attention, "atención a sí mismo", y se pregunta a quién darle más atención: a "apple", porque lo que está comiendo es una manzana. A "green" le da poca, porque no se refiere al verde. En cambio, "green" sí le da mucha atención a "apple", porque se refiere a la manzana.
- Cada palabra se adecua al contexto preguntándose a quién darle más importancia. Las palabras de una oración se preguntan entre sí mismas: por eso es **self**-attention (00:26:12).

![Self-attention](img/slide-21-self-attention.jpg)

*Slide 21 (Transformer, Self-Attention): "Self-attention es el mecanismo mediante el cual cada token de una secuencia interactúa con los demás tokens. Cada token «atiende» a otros tokens de la oración, asigna distintos niveles de importancia a cada uno, y utiliza esa información para construir una nueva representación contextualizada de sí mismo." En "She is eating a green apple", "eating" tiene *high attention* con "apple" y *low attention* con "green", y "green" también se conecta con "apple".*

- **Gonzalo:** se entiende el concepto, pero ¿cómo aprende "eating" que tiene que darle más atención a "apple" que a "green"? ¿Cuál es la operación? (00:26:12) Es lo que viene: cómo funciona el mecanismo.
- **Carlos:** ¿quedan distintos embeddings de la misma palabra? (00:27:20) No es que se guarden distintos embeddings: se aprende una **matriz de pesos**, y al multiplicar por ella sale uno nuevo.
- ✎ "Banco" arranca con el mismo vector en las dos oraciones, pero sale de la self-attention con vectores distintos, porque los vecinos son distintos. No hay una tabla de significados: el vector se calcula cada vez.

## 5. Query, key y value (00:27:20)

**La guía telefónica** (00:28:17): en esos libros grandes se buscaban los números de las personas. Hay tres cosas:

- La **query:** "¿cuál es el número de Fernando Silva?".
- Las **keys:** los nombres. Se busca por el nombre, no por el número: "si supiera el número, no lo buscaría" (00:31:20).
- Los **values:** los números.

| Key (nombre) | Value (número) | ¿Es Fernando Silva? (peso) | Peso × value |
|---|---|---|---|
| Salinas, Juan | 555 | No: 0 | 0 |
| Serrano, Juan | 666 | No: 0 | 0 |
| Silva, Fernando | 777 | Sí: 1 | 777 |

- La query le pregunta a cada key "¿sos Fernando Silva?". Salinas Juan dice que no: 0. Serrano Juan, tampoco: 0. Silva Fernando, sí: 1, "tengo que dar importancia a esta persona" (00:32:15).
- Después se **multiplica cada value por su peso**: los dos primeros se anulan y queda el 777. "Esa es la idea del self-attention."
- **En la self-attention no es tan drástico** (00:33:17): los pesos no son 0 o 1, sino, por ejemplo, 0,7 o 0,2.

> *Slide 22:* en self-attention, cada token se proyecta en tres representaciones: **Query (Q)**, lo que el token está buscando; **Key (K)**, qué tipo de información ofrece ese token, y **Value (V)**, la información que se va a usar para construir la nueva representación. La similitud entre query y key determina qué tan relevante es un token para otro, y esos pesos se usan para combinar los values. (Al lado, la foto de un teléfono sobre una guía.)

**Query, key y value con embeddings** (00:34:18)

- Se parte de los **embeddings base**, los verdes de la figura, que no están contextualizados.
- Hay **tres matrices de pesos**: W_Q para las queries, W_K para las keys y W_V para los values. Como son pesos, se van ajustando al entrenar.
- Al multiplicar W_Q por el embedding de "cat" sale "cat" **en modo query**; con W_K, en modo key, y con W_V, en modo value. Cada embedding tiene sus tres modos (00:35:32). Con "dog" pasa lo mismo.
- **El turno de "cat"** (00:36:44): "cat" está en modo pregunta, y los demás, en modo respuesta. Le pregunta a cada uno si tiene que darle mucha atención. Las operaciones dan, digamos, 3, 7, 2, 3 y 1; la softmax las vuelve probabilidades (digamos que el 3 da 0,20); cada probabilidad multiplica el value de su token, y todo se junta en un vector que **actualiza a "cat"** (00:37:45). Lo mismo pasa con "saw", con "I", con "on" y con "mat".
- **Al principio lo hace mal** (00:38:44): lo más probable es que "cat" le dé atención al EOS y a los demás no. Entonces le va mal en la tarea y se actualizan los pesos de W_Q, W_K y W_V. La próxima vez que pregunte va a recibir una mejor respuesta, y así, hasta tener embeddings contextuales eficientes.

![Query, key y value](img/slide-23-query-key-value.jpg)

*Slide 23: cada vector recibe tres representaciones ("roles"). W_Q × x da la query, el vector desde el que se mira ("Hey there, do you have this information?"); W_K × x da la key, el vector al que mira la query para calcular los pesos ("Hi, I have this information – give me a large weight!"), y W_V × x da el value, cuya suma ponderada es la salida de la atención ("Here's the information I have!"). A la derecha, "cat" mira a todos los tokens de "Я видел котю на мате <eos>" y se actualiza.*

- **Walter:** las matrices de query, key y value, ¿son capas de la propia red? (00:39:43) Son matrices de pesos que se van modificando al aprender. No son capas "como las redes de antes", porque ya no es una arquitectura clásica, pero son pesos. "En realidad es una red neuronal, pero es un poco más complejo de verlo" (00:41:02).
- ✎ En el código sí son capas: en el notebook de BETO (§21), cada una de las 12 capas de BERT imprime `(query): Linear(in_features=768, out_features=768)`, `(key)` y `(value)`. Son W_Q, W_K y W_V.

```math
Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V
```

  ✎ X tiene una fila por token (su embedding), así que una sola multiplicación calcula las queries, las keys y los values de todos los tokens a la vez.

## 6. La fórmula: scaled dot-product attention (00:41:02)

![Fórmula de la atención](img/slide-24-formula-atencion.jpg)

*Slide 24: la fórmula de la atención. d_k es la dimensión de los vectores key (y también de los query); se usa para escalar el producto QKᵀ y evitar valores demasiado grandes.*

```math
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^{T}}{\sqrt{d_k}}\right) V
```

- Es la guía telefónica en una fórmula: la query les pregunta a las keys (QKᵀ), salen valores, la softmax los vuelve pesos y el resultado multiplica a los values. Lo único nuevo es la **escala** con la raíz de d_k, "para evitar valores demasiado grandes".
- Ya viene implementada: por ejemplo, en Keras está `layers.Attention` (00:42:10).
- ✎ **Por qué la raíz:** si los componentes de q y k son independientes, con media 0 y varianza 1, el producto q·k es una suma de d_k términos y tiene varianza d_k. Dividir por √d_k la vuelve a 1. Sin la escala, con d_k = 64 los puntajes serían unas 8 veces más grandes, y la softmax se iría a 0 y 1 (como el 99,7 % de §1; con los puntajes 3, 7, 2, 3 y 1 de "cat", el 7 se lleva el 96 %), con gradientes casi nulos.
- ✎ **Formas:** con T tokens, Q y K son T × d_k, y V es T × d_v. QKᵀ es una matriz de **T × T**: un puntaje por cada par de tokens. Por eso el costo de la atención crece con el cuadrado del largo de la secuencia, y los modelos tienen un largo máximo de contexto.
- ✎ Además de `layers.Attention` (dot product), Keras tiene `layers.AdditiveAttention` (la de Bahdanau) y `layers.MultiHeadAttention`, y PyTorch, `nn.MultiheadAttention` y `F.scaled_dot_product_attention`.

## 7. Bidireccionalidad y masked self-attention (00:42:10)

- **¿A qué red recurrente se parece la self-attention?** Fernando dibuja (00:43:58):
  - la **vanilla RNN**, la red recurrente más sencilla;
  - la **LSTM**: la misma, con otra flecha, el carril de información (el estado de la celda), que ayuda a que los gradientes fluyan mejor. La **GRU** es "básicamente una LSTM resumida", con compuertas. Cambia el interior y se agregan flechas, pero siguen siendo RNN;
  - la **bidireccional** (00:45:10): a la vanilla se le agrega una flecha hacia atrás. **No es backpropagation**: es ver la relación de las palabras en sentido contrario. La flecha negra va de izquierda a derecha, y la otra, de derecha a izquierda.
- **Dos representaciones** (00:46:39): si la RNN se define con 64 unidades, cada dirección da un vector de 64, y se combinan en uno más grande. Por eso la representación es más rica. Vale también para la LSTM y la GRU.
- **En un encoder-decoder clásico** (00:48:00), el encoder casi siempre es bidireccional, porque es donde hay que entender lo mejor posible toda la secuencia, "¿y qué mejor que hacerlo en ambas direcciones?". El decoder **nunca** es bidireccional: tiene que aprender a generar, y no puede saber el futuro.
- **La self-attention es básicamente una bidireccional** (00:49:20): no es lo mismo, pero en cómo ve las relaciones es muy parecida, porque cada token les pregunta a todos. Por eso va en el **encoder**: la "Multi-Head Attention" del diagrama es una multi-head **self**-attention.
- **En el decoder dice "Masked Multi-Head Attention":** por la misma razón por la que en el decoder no se usa una LSTM bidireccional, no se usa la self-attention normal. Se **enmascara el futuro** con valores muy bajos: −∞ (00:50:26). Así se fuerza al modelo a aprender las representaciones con lo que vio antes y a generar el token siguiente.

![Masked self-attention](img/slide-26-masked-self-attention.jpg)

*Slides 25 y 26 (Masked Self-Attention): el encoder recibe todos los tokens al mismo tiempo, así que cada uno puede atender a cualquier otro mediante self-attention. El decoder, en cambio, genera la secuencia token por token, y en cada paso solo tiene acceso a los tokens generados hasta ese momento. Para que el modelo no "vea el futuro" se usa masked self-attention: las posiciones futuras se enmascaran y no influyen en la predicción actual. En la figura, con "<bos> I saw a cat .", "saw" mira (*look*) solo a los tokens anteriores; los futuros están tachados (*masked out*). Con lo que junta (*gather context*) actualiza su representación.*

- **Gonzalo:** no entiende por qué solo se ven los del pasado. ¿Qué se logra? (00:51:26) Que la parte del decoder que usa la máscara aprenda a **generar palabras**. Es lo mismo que en el decoder de la clase anterior: para generar "am" solo había visto "I", no "Antoine". Si supiera toda la oración, "ya estaría haciendo trampa, no estaría aprendiendo a generar" (00:52:43).
- **El decoder tiene dos bloques de atención distintos:** la masked multi-head attention, que aprende a generar, y la multi-head attention que conecta el generador con el encoder. Esos dos bloques son lo más importante; lo demás es complementario.
- ✎ Las "Outputs (shifted right)" son el teacher forcing de la clase 6: al entrenar, el decoder recibe toda la oración objetivo de una vez, y la máscara impide que la posición t mire la palabra t, que es justo la que tiene que predecir. Así se entrenan todas las posiciones en paralelo, cosa que una RNN no puede hacer.

## 8. Encoder para representar, decoder para generar (00:53:50)

![Encoder y decoder](img/slide-28-encoder-decoder-roles.jpg)

*Slide 28: el Transformer, con el encoder marcado como "Representación" y el decoder como "Generación".*

- Los bloques se combinan como se quiera para armar un LLM:
  - **Solo representaciones:** por ejemplo, para el **RAG** que se va a armar la clase que viene hacen falta buenas representaciones vectoriales, buenos embeddings. Para eso, **encoders**, porque dan buenas representaciones.
  - **Generación de texto,** como GPT: un **decoder**, porque enmascara el futuro y aprende a generar la palabra siguiente.
  - **Sequence to sequence:** la arquitectura completa.
- **Pero eso quedó un poco en el pasado** (00:55:02): GPT recibe una secuencia y devuelve otra, y es solo un decoder. Los decoders entrenados con texto masivo superaron al encoder-decoder y al encoder en muchas tareas, así que el encoder-decoder "ya no es tan llamativo".
- **El árbol de los LLMs** (00:56:11) está un poco desactualizado: llega a 2023, y hoy hay muchos más modelos, como DeepSeek, Qwen o GPT-6.
  - **Encoder-only:** usan solo el encoder, la multi-head self-attention. BERT, ALBERT, ELECTRA, etcétera.
  - **Decoder-only:** la rama grande, desde GPT-1 hasta hoy. Usan solo la masked multi-head attention.
  - **Encoder-decoder:** en el medio, con los dos bloques. Funcionan, pero para Fernando los decoders hacen la tarea mucho mejor.

![Árbol de los LLMs](img/slide-29-arbol-llms.jpg)

*Slide 29 (repetida en las slides 50 y 51): el "LLM Evolutionary Tree", de 2018 a 2023, con los modelos abiertos y cerrados. En la raíz, FastText, Word2Vec, GloVe, ELMo y ULMFiT. La rama rosa es la de los encoder-only (BERT, RoBERTa, ALBERT, DistilBERT, ERNIE, ELECTRA, DeBERTa); la verde, la de los encoder-decoder (T5, BART, mT5, Switch, GLM, ST-MoE, UL2, Flan-T5, Flan-UL2), y la gris, la más grande, la de los decoder-only (GPT-1, GPT-2, XLNet, GPT-3, Codex, InstructGPT, ChatGPT, GPT-4, PaLM, LLaMA, OPT, BLOOM, Bard, Cohere, Claude, entre otros).*

- ✎ El árbol es de Yang et al. (2023), *Harnessing the Power of LLMs in Practice*.

## 9. Positional encoding (00:56:11)

- Antes de entrar al encoder está el **positional encoding**, que codifica la posición de cada palabra en la secuencia.
- **¿Por qué antes no hacía falta?** (00:57:39) Las redes recurrentes de las clases de Josselyn ya sabían el orden, porque son secuenciales: con "Hola, me llamo Fernando Silva", primero procesan "hola", después "me", después "llamo"… Mantienen el orden, pero son **lentas**: no son fáciles de paralelizar.
- Con self-attention, cada token les pregunta a todos a la vez, sin esperar su turno. Pero entonces **no saben quién es el primero o el segundo**: "se van a mezclar" (00:58:59). Hay que darles esa información, o "se va a desordenar todo".
- **La idea:** sumarle a cada embedding un vector que represente la posición de la palabra en la secuencia.
- **El ejemplo del pizarrón** (01:00:09): en "my dog is happy", a "dog" se le suma un vector con un 1 en la segunda posición ([0, 1, 0, …]), que le dice "por si acaso, sos la segunda palabra". En "look that dog", al mismo embedding de "dog" se le suma otro, que le dice que es la tercera. El embedding no cambia demasiado: solo se le agrega su posición.
- Es un ejemplo para entender la idea. **Por defecto se usa una función sinusoidal** (01:01:27), y también se puede usar una que se va entrenando con el Transformer, algo más moderno. Hay más técnicas, pero todas buscan lo mismo: que cada palabra sepa su posición y la secuencia no se desordene.

> *Slides 31 a 33 (Positional Encoding):* la self-attention no tiene información sobre el orden de las palabras. A diferencia de las RNN o las LSTM, que procesan las secuencias paso a paso, procesa todos los tokens en paralelo: sin información adicional, no puede distinguir la posición de cada palabra ni saber cuál viene antes o después. La idea es añadir un vector adicional a cada embedding, que represente la posición de la palabra. Ejemplo: "dog" en la posición 1 → embedding(dog) + encoding(pos=1); "dog" en la posición 5 → embedding(dog) + encoding(pos=5). Hay dos formas de representar la posición. **Predefinida (función matemática):** los Transformers originales (Vaswani et al., 2017) usan una función sinusoidal, que hace que los vectores de posiciones cercanas estén relacionados (capturan distancias). **Aprendida (trainable):** algunos modelos aprenden los vectores de posición como parámetros, igual que los embeddings de las palabras.

![Positional encoding](img/slide-34-positional-encoding.jpg)

*Slide 34: "Ich habe einen Apfel gegessen" ("comí una manzana", en alemán) pasa por el tokenizer: <sos>, Ich, habe, einen, Apfel, gegessen, <eos>. Cada token pasa por "Embedding Layer + Positional Encoding" y sale su vector.*

- ✎ La sinusoidal del paper original, con d la dimensión del embedding e i el índice de cada par de componentes:

```math
PE_{(pos,\,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
```

  Cada par de componentes oscila con una frecuencia distinta, de las rápidas a las muy lentas, así que cada posición tiene una "huella" única, y la de pos + k es una rotación de la de pos.
- ✎ BERT y GPT-2 usan la aprendida: en el notebook de BETO aparece `position_embeddings: Embedding(512, 768)`, y en el de GPT-2, `max_position_embeddings=256`. Por eso tienen un **largo máximo**: no hay vector para la posición 513 o 257. Los LLMs actuales, como LLaMA, usan otras técnicas, como RoPE, que rota las queries y las keys según la posición.

## 10. Multi-head self-attention (01:02:37)

- En el encoder, la **multi-head self-attention** es la misma self-attention de antes. Se llama multi-head porque usa "muchos filtros, como hacíamos en las convoluciones": así como en una CNN se definían 64 filtros de 3 × 3, 64 mini kernels que daban resultados distintos, acá hay varias **cabezas**, y cada una hace su self-attention.
- **El diagrama** (01:04:07) es la misma fórmula: query y key se multiplican (MatMul), se escala con d_k, la máscara no se usa ("¿estás en la etapa Mask? No, estamos en el encoder"), softmax y se multiplica por los values. Cada cabeza da una salida; las salidas se **concatenan** y pasan por una capa **lineal**.

![Multi-head attention](img/slide-36-multi-head-attention.jpg)

*Slide 36 (Multi-Head Attention): a la izquierda, la scaled dot-product attention: q y k → MatMul → Scale → Mask (opt.) → SoftMax → MatMul con v. A la derecha, h cabezas en paralelo: x pasa por tres Linear (q, k y v) en cada cabeza → Scaled Dot-Product Attention → Concat → Linear. "Multi-head es similar a tener varios filtros convolucionales en redes convolucionales. Cada módulo de atención puede aprender a «atender» diferentes relaciones entre los elementos de la secuencia."*

```math
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^{O}, \qquad \text{head}_i = \text{Attention}(Q W_i^{Q},\, K W_i^{K},\, V W_i^{V})
```

- ✎ Las cabezas no suman parámetros: se reparten el ancho. Con 512 y 8 cabezas, cada una trabaja con vectores de 64 (d_k = 512 / 8). En BERT-base son 12 cabezas de 64 (768 en total), y en el GPT-2 del notebook, 8 de 64.

## 11. Conexiones residuales, Add & Norm y feed forward (01:04:07)

- **¿Vieron ResNet en visión por computadora?** Carlos, Martín y Jeraldinne dicen que sí. La idea es la misma: una **conexión residual**.
- **El camino** (01:05:22): el positional encoding devuelve un vector que ya sabe su orden. Ese vector **se copia**: una copia sigue de largo, y la otra se divide en tres para multiplicarse por W_Q, W_K y W_V (por eso hay tres flechas), pasa por la multi-head attention y da un resultado. Ese resultado **se suma con la copia**, la entrada de antes de todo el proceso. Es ResNet: x pasa por una función, y al resultado se le suma el mismo x, **f(x) + x** (01:06:22). Después se **normaliza**, y eso pasa al feed forward.
- **El encoder "a través de rayos X"** (la figura de "Thinking Machines"): dos palabras, cada una con su embedding (verde), pasan por el positional encoding y quedan "verde limón", porque cambiaron un poco. Una copia sube por el costado, y la otra pasa por la self-attention. Las salidas se juntan en Z, se les suma X (los dos vectores originales) y se normaliza: eso es el **Add & Norm** (01:07:48). Las dos salidas pasan por el feed forward, y otra vez se copia, se suma y se normaliza.

![Add & Norm](img/slide-38-add-norm.jpg)

*Slides 38 y 39 (Add & Norm): el encoder #1, con dos entradas, "Thinking" y "Machines" (x₁ y x₂ más el positional encoding). Pasan por Self-Attention (salen z₁ y z₂), después por Add & Normalize, LayerNorm(X + Z), y cada una por su Feed Forward, con otro Add & Normalize arriba. Las flechas punteadas son las conexiones residuales.*

```math
\text{salida} = \text{LayerNorm}\left(x + \text{Subcapa}(x)\right)
```

- **El feed forward es un MLP**, "una red neuronal sencilla" (slide 40: capa de entrada, una capa oculta y la de salida). Esa parte sí es lo clásico, un bloque clásico en algo muy moderno, y por eso muchos investigadores propusieron mejorarlo (§14) (01:08:46). Con eso se termina el encoder.
- ✎ El feed forward se aplica a cada token por separado, con los mismos pesos (*position-wise*): dos capas lineales con una activación en el medio, que primero agrandan el vector (de 512 a 2.048 en el paper; de 768 a 3.072 en BERT, la `BertIntermediate` del notebook) y después lo vuelven a su tamaño. La atención mezcla información entre tokens; el feed forward procesa cada token.
- ✎ **Para qué sirven la conexión residual y la normalización:** el gradiente tiene un camino directo a través de la suma, así que se pueden apilar muchas capas sin que se desvanezca, como en ResNet. La *layer normalization* normaliza cada vector (media 0 y varianza 1 sobre sus componentes, con una escala y un sesgo aprendidos), a diferencia de la *batch normalization*, que normaliza cada componente a lo largo del batch.
- ✎ El Transformer original normaliza **después** de la suma (*post-LN*). GPT-2 y casi todos los LLMs actuales normalizan **antes** de cada subcapa (*pre-LN*), como en las figuras de las slides 46 y 69: es más estable en modelos profundos.

## 12. El decoder: masked multi-head attention (01:08:46)

- Es lo mismo que en el encoder, pero ahora **sí se activa la máscara**, que en el diagrama dice "opt." (01:10:13).
- **Paso a paso:** MatMul de query con key → escala, para evitar valores grandes → **máscara**: se agrega −∞ en las posiciones futuras → **softmax**, que vuelve cero los valores muy bajos: "menos infinito pasa por softmax y me devuelve cero", así que el futuro queda "como si no hubiese existido" (01:11:16) → se multiplica por los values.
- Se hace **en paralelo**, según el número de cabezas, igual que la multi-head normal (01:12:35). Después, otra vez Add & Norm.

![Masked multi-head attention](img/slide-42-masked-multi-head.jpg)

*Slide 42 (Masked Multi-Head Attention): los diagramas de la slide 36. Abajo: QKᵀ (una matriz de T × T) + la máscara M (T × T, con las posiciones futuras, arriba de la diagonal, en negro) = la atención enmascarada, que se multiplica por los values (T × d_h).*

```math
\text{MaskedAttention}(Q, K, V) = \text{softmax}\left(\frac{QK^{T}}{\sqrt{d_k}} + M\right) V, \qquad M_{ij} = \begin{cases} 0 & \text{si } j \le i \\ -\infty & \text{si } j > i \end{cases}
```

- ✎ Por qué −∞ y no 0: la máscara se suma **antes** de la softmax. Un 0 en el puntaje no anula nada (e⁰ = 1), y un −∞ da e⁻∞ = 0. Como la softmax normaliza con lo que queda, los pesos de las posiciones permitidas siguen sumando 1. En el código se usa un número muy negativo, como −10⁹.

## 13. La atención cruzada en el Transformer (01:12:35)

- **¿Qué son las dos flechas que vienen del encoder?** Del bloque del decoder sale una flecha, y del encoder vienen dos. "¿Quiénes vienen en par?" **La key y el value.** La query viene sola: viene del **decoder**, que pregunta a quién darle más atención, y le responden los del **encoder** (01:14:31).
- Es la misma atención cruzada del principio de la clase: un bloque pregunta y el otro responde. Visualmente no es igual, porque aquella era con una RNN, que no tiene query, key ni value, pero la idea es la misma, adaptada a los Transformers (01:16:01).

> *Slides 43 y 44 (Encoder - Decoder):* del encoder, las **keys** y los **values** (de las salidas del encoder); del decoder, las **queries** (de las entradas del decoder).

- ✎ En fórmulas es la misma atención, con Q = Y W_Q, donde Y son los vectores del decoder, y K = Z W_K y V = Z W_V, donde Z es la salida de la última capa del encoder. QKᵀ ya no es cuadrada (es T_salida × T_entrada) y no lleva máscara: el decoder puede mirar toda la oración de entrada.

## 14. Feed forward y mixture of experts (01:16:01)

- Después vienen otra vez el feed forward y el Add & Norm. Pero un solo feed forward en un bloque "medio complejo" es un poco raro, y muchos investigadores propusieron **usar muchos feed forwards y un router** que dirija hacia cada uno: es un **mixture of experts** (MoE).
- **El ejemplo:** se habla de historia, "¿cuándo fue la Segunda Guerra Mundial?". Cuando el decoder va a generar, el router dice "parece que quiere hablar de historia" y dirige el proceso a un feed forward especializado en historia (01:17:08). Hay otro de matemáticas, otro de biología, etcétera.
- No se va a ver en la materia, pero es una curiosidad: para que un decoder sea un mixture of experts, se cambia su feed forward por algo un poco más complejo.

![Mixture of experts](img/slide-46-mixture-of-experts.jpg)

*Slide 46 (Feed Forward, Mixture of Experts): "Un Mixture of Experts es una variante del transformer donde el bloque feedforward se reemplaza por múltiples redes especializadas (expertos), y un mecanismo de enrutamiento decide cuáles usar para cada token." A la izquierda, un Transformer Decoder Block: Layer norm → Masked self-attention → suma → Layer norm → Feed forward network → suma. A la derecha, un MoE Decoder Block, igual pero con un Router que elige los expertos (*selected experts*) entre cuatro redes.*

- ✎ Los expertos por tema son una simplificación. El router es una capa que se entrena con el resto y elige **por token**, no por conversación, y los expertos terminan especializados en patrones que no siempre tienen un nombre humano. La ventaja es el costo: Mixtral 8×7B, por ejemplo, tiene 8 expertos por capa y usa 2 por token, así que tiene muchos parámetros, pero cada token pasa solo por una parte. Muchos de los modelos grandes de hoy son MoE.

## 15. La salida: linear y softmax (01:17:08)

- Lo último es fácil: una capa **lineal** (densa) y la **softmax**, la activación final.
- La salida del decoder (*decoder stack output*) pasa por la lineal, que devuelve los **logits**, los valores previos a la softmax. La softmax los vuelve **probabilidades**, una por cada palabra del **vocabulario** (01:18:18).
- Es lo mismo que en el decoder de la clase anterior: en cada paso había muchas opciones, y se elegía con la softmax. Acá la probabilidad más alta es la del índice 5, y el token 5 es "am". Así se genera palabra por palabra.
- **El código es de un bloque de LLaMA,** el LLM *open source* de Meta: aplica `torch.softmax` a los logits con una **temperatura**, que se ve la clase que viene, y con esas probabilidades elige el token siguiente (01:19:24).

![Salida del decoder](img/slide-48-softmax-salida.jpg)

*Slide 48 (Softmax): Decoder stack output → Linear → logits (un valor por palabra, del 0 a vocab_size) → Softmax → log_probs. Se toma el índice de la celda más alta (argmax): 5. ¿Qué palabra del vocabulario corresponde a ese índice? "am". El código de LLaMA:*

```python
for cur_pos in range(min_prompt_len, total_len):
    logits = self.model.forward(tokens[:, prev_pos:cur_pos], prev_pos)
    if temperature > 0:
        probs = torch.softmax(logits[:, -1] / temperature, dim=-1)
        next_token = sample_top_p(probs, top_p)
    else:
        next_token = torch.argmax(logits[:, -1], dim=-1)
```

- ✎ Se usan los logits de la última posición (`logits[:, -1]`), que es la que predice el token siguiente. Con temperatura 0 es greedy (`argmax`), como en el traductor de la clase 6; con temperatura positiva se muestrea, y solo entre los tokens más probables que suman `top_p` de la probabilidad (*nucleus sampling*). Son las estrategias de la clase 4, y es lo que hace el notebook de GPT-2 (§24).

## 16. BERT, GPT, T5 y BART (01:19:24)

- El Transformer se puede usar completo o por bloques, y así salen distintos modelos. El más representativo de los encoders es **BERT**, "que es BETO en español"; el de los decoders, **GPT**, de generación, y el de los dos juntos, **T5** o **BART** (01:20:38).
- Después viene el recreo de 15 minutos.

![BERT, GPT, T5 y BART](img/slide-49-bert-gpt-t5.jpg)

*Slide 49: BERT (con la imagen de Beto, el de Plaza Sésamo) es el encoder, la representación; GPT es el decoder, la generación, y T5 y BART son encoder-decoder.*

## 17. Cómo se entrena un LLM: pre-training y post-training (01:20:38)

- **¿Cómo se pasa de un encoder o un decoder a un GPT o a un ChatGPT?**
- **Muchos datos** (01:39:32): texto, para no complicarse, aunque los LLMs modernos son multimodales (imágenes, texto, audio).
- **Un Transformer sin el encoder ni el puente:** si ya no hay encoder, la atención cruzada no tiene sentido, y se omite. Queda un **GPT**: embedding, layer norm, masked multi self-attention, layer norm, feed forward y softmax. Es un **decoder-only** (01:40:47).
- Es la arquitectura del paper *Improving Language Understanding by Generative Pre-Training*, de OpenAI: "usamos un multi-layer transformer decoder", solo el decoder. Es GPT-1, y también GPT-2.

![GPT: decoder-only](img/slide-54-gpt-decoder-only.jpg)

*Slides 52 a 54 (Entrenamiento de un LLM): muchos datos y el Transformer. En la slide 53 se tachan el encoder y la multi-head attention del decoder que lo conecta con él. En la 54 queda el decoder-only: Input tokens (u₁, …, u_{n−1}) → Embedding → Layer norm → Masked multi self-attention → Layer norm → Feedforward → Embedding → Softmax → p(u_n | u₁, …, u_{n−1}). Al lado, el paper de GPT (Radford, Narasimhan, Salimans y Sutskever, OpenAI), con la sección "3.1 Unsupervised pre-training" y la frase subrayada "we use a multi-layer Transformer decoder".*

- **Se entrena para generar la siguiente palabra**, porque está enmascarado: "mañana voy a ir a la capital de Argentina, voy a estar en…" → "Buenos Aires". Así se obtiene un GPT, que es **un diamante en bruto**.
- **GPT** significa *Generative Pre-trained Transformer*: un Transformer generativo preentrenado, que usa un bloque del Transformer (01:42:12).
- ✎ El objetivo del paper, tal como está en la slide 54: con un corpus de tokens U = {u₁, …, u_n} y una ventana de contexto de k tokens, se maximiza

```math
L_1(\mathcal{U}) = \sum_{i} \log P\left(u_i \mid u_{i-k}, \dots, u_{i-1};\, \Theta\right)
```

```math
h_0 = U W_e + W_p, \qquad h_l = \mathrm{transformer\_block}(h_{l-1})\ \ \forall\, l \in [1, n], \qquad P(u) = \text{softmax}\left(h_n W_e^{T}\right)
```

  W_e es la matriz de embeddings de los tokens; W_p, la de posiciones (aprendida), y n, la cantidad de capas. La salida reusa W_e transpuesta: la misma matriz que convierte los tokens en vectores convierte el último vector en logits. Es el "Embedding" de arriba en la figura.

**El diamante en bruto y la alineación**

- La clase que viene se va a usar GPT-2. Si se le pregunta "¿cuál es la capital de Argentina?", responde "La capital de Argentina es Buenos Aires. Buenos Aires queda… bla, bla, bla": **en modo Wikipedia**. Responde, pero se quiere una interacción más humana: "Buenos Aires. ¿Por qué querés ir?" "Sí, quiero ir." "Comprate un vuelo en LATAM."
- Para eso está la **alineación** (01:42:12), que incluye muchas técnicas, como el **fine-tuning supervisado** y el **reinforcement learning from human feedback** (RLHF). La idea es entrar al GPT y **modificar sus pesos** para que responda como uno quiere; en este caso, como un chatbot. Recién ahí se tiene un **ChatGPT** (01:43:19).
- **El proceso de un LLM:** se entrena con muchos datos, con la arquitectura elegida; se obtiene un modelo preentrenado (*pretrained*), y se lo alinea a lo que se quiera, por ejemplo un ChatGPT. Pasó lo mismo con DeepSeek y con todos los modelos con los que se puede interactuar.
- **Cómo darse cuenta:** si a uno de esos modelos se le hace una pregunta "prohibida" y dice "no puedo responderte eso", es porque está alineado: le pasaron muchas preguntas que no debía responder, y que al principio sí respondía. Fernando sugiere bajar modelos solo preentrenados (los chinos, por ejemplo): como son un diamante en bruto, responden lo que sea (01:44:39).

![Pre-training y post-training](img/slide-60-pretraining-posttraining.jpg)

*Slides 55 a 60: muchos datos → decoder-only → GPT (Generative Pre-trained Transformer, con la imagen de un diamante en bruto) → alineación (unas pinzas) → ChatGPT. En la slide 58 se recuadra el **pre-training** (de los datos al GPT), y en la 59 y la 60 se agrega el **post-training** (del GPT al ChatGPT). El GPT queda en los dos recuadros.*

**¿Se puede alinear cualquier modelo?**

- **Gonzalo:** ¿ese ajuste se puede hacer en los modelos open source o en cualquiera? ¿En GPT se puede? En GPT-2 sí; en los otros GPT no, porque son cerrados: a ChatGPT no se lo puede modificar, solo se puede interactuar con él (01:45:46). Se puede en los modelos que tienen **los pesos disponibles**, porque hay que modificar los pesos.
- **Lo que sí se puede hacer con ChatGPT es crearse respuestas.** Digamos que "Fernando GPT" está en bruto: responde, pero no como un chat. Se le hacen muchas preguntas a ChatGPT ("¿cuál es la capital de Argentina?"), se juntan sus respuestas en una base de datos de preguntas y de cómo se quiere que responda, y con eso se alinea a Fernando GPT, que pasa a responder como ChatGPT (01:46:48).
- **Nicolás** (por chat): eso es un modelo **destilado**. Y es un problema: laboratorios de IA de China hicieron esa destilación, y Estados Unidos los demandó porque encontró rastros: le habían hecho muchas preguntas a Claude y usaron las respuestas para que sus modelos respondan de una manera más eficiente.
- Había un screenshot ("no sé si era un meme o real") en el que a un modelo chino le preguntan "¿quién te creó?" y responde "OpenAI": significa que destilaron las respuestas. Fernando lo buscó en clase y no lo encontró; si lo encuentra, lo comparte (01:48:09).
- **Las dos etapas:** el **pre-training**, con muchos datos, hasta tener un modelo preentrenado, y el **post-training**, que toma ese modelo y lo ajusta.

**Lo que se ve en la materia** (01:49:24)

- Hoy, el **preentrenamiento**, con modelos muy sencillos, porque preentrenar es todo un desafío. En Latinoamérica hay muy pocos modelos preentrenados, y el último es **Latam-GPT**, una iniciativa del Centro Nacional de Inteligencia Artificial (CENIA) de Chile con muchas universidades de Latinoamérica. Usaron un data center, costó mucho y "no ha sido fácil". En Colab no se puede hacer algo muy sofisticado, pero sí esto.
- La clase que viene, lo básico del post-training. El post-training avanzado, con reinforcement learning y otras técnicas, se ve en **LLMOps**, otra materia que da Fernando, "como MLOps, pero enfocado en LLMs".
- ✎ **Destilar,** en sentido estricto, es entrenar un modelo chico (el alumno) para que imite a uno grande (el maestro). Con acceso a las probabilidades del maestro, el alumno imita la distribución completa; con solo las respuestas en texto, como en el ejemplo de ChatGPT, es un fine-tuning supervisado con datos sintéticos. Los términos de uso de los modelos comerciales suelen prohibir usar sus respuestas para entrenar modelos que compitan con ellos.

## 18. Aprendizaje autosupervisado y tareas de pretexto (01:50:38)

- **¿Cómo se entrena con una gran cantidad de datos?** Siempre se dice que lo más importante son los datos, y es fácil cuando hay **etiquetas**. En machine learning, por ejemplo con el dataset del Titanic, se limpia un poco, se le pasan `X_train` e `y_train`, el modelo busca predicciones que se parezcan a `y_train`, y listo (01:52:09).
- Acá hay muchos datos, pero **no están etiquetados**: son libros, informes, lo que sea. Con datos sin etiquetas, lo conocido es clustering, reducción de dimensiones o detección de anomalías. ¿Cómo se genera texto con eso?
- **Aprendizaje autosupervisado** (*self-supervised learning*): la idea es **crear etiquetas**. Es un puente entre el aprendizaje no supervisado y el supervisado.
- **El ejemplo de los pájaros de Argentina** (01:53:36): para clasificar pájaros en general seguro hay un dataset que etiquetó algún centro de investigación ("esto es un pájaro carpintero, esto es un cuervo"). De pájaros de Argentina, algo más de nicho, probablemente no. Entonces se juntan todas las imágenes posibles de Instagram, TikTok, Facebook y Google, sin etiquetas.
- **Se rota cada imagen** 0°, 90°, 180° y 270°, y cada rotación tiene su etiqueta: y = 0, 1, 2 y 3 (01:54:41). Ahora sí hay etiquetas. Se le pasa al modelo una imagen rotada 270° y se le pregunta qué clase es. Dice "0": está mal, la etiqueta es 3. Vuelve a aprender y dice "2", y así.
- **Sin saberlo, aprende la representación del pájaro** (01:55:44): no sabe que es un pájaro, ni siquiera qué es una cabeza, pero aprende que si "ese círculo con una cosa triangular" está arriba es la clase 0, y si está abajo, 180°. Aprende el cuerpo del pájaro, la rama, todo lo que puede.
- Esa rotación es una **tarea de pretexto** (*pretext task*): una tarea que uno se pone a propósito para aprender algo.

![Rotación como tarea de pretexto](img/slide-61-rotacion.jpg)

*Slide 61 (Self-Supervised Learning): "Es un tipo de aprendizaje donde el modelo genera sus propias etiquetas a partir de los datos, sin necesidad de anotación humana. Permite entrenar con cantidades masivas de datos no etiquetados (todo internet, básicamente), y luego hacer fine-tuning con pocos ejemplos etiquetados. Es la base de todos los LLMs modernos." En la figura, la imagen X de un pájaro se rota 0, 90, 180 y 270 grados (de g(X, y = 0) a g(X, y = 3)). Cada imagen rotada pasa por una ConvNet F(.), cuyo objetivo es maximizar la probabilidad de la rotación correcta: 0 grados (y = 0), 90 (y = 1), 180 (y = 2) o 270 (y = 3).*

- **Más tareas de pretexto** (01:56:44):
  - **Colorear** (*colorization*): una foto a color, de una casa o de la gata de Fernando, sin etiqueta. A propósito, se pasa a escala de grises, y la red tiene que colorearla. Al principio, con pesos aleatorios, da un gato azul; se compara píxel a píxel con la original, que es la etiqueta que uno se creó, y así aprende a colorear (01:57:48).
  - **Completar un parche:** se tapa una parte de la imagen y la red tiene que predecir qué falta. Uno ya lo sabe, así que se compara (01:58:51).
- **¿Para qué?** El modelo entrenado con tareas de pretexto y una cantidad enorme de imágenes entiende representaciones, aunque no sepa qué es un pájaro, un gato o una bicicleta. Después se le hace **fine-tuning** con un dataset supervisado, por ejemplo para reconocer perros y gatos, partiendo de esos pesos: así el entrenamiento es más rápido y más eficiente (01:59:55).
- **Es lo mismo que con GPT:** se entrena con datos masivos y después se lo alinea con un dataset **etiquetado**: "si alguien te dice cuál es la capital de Argentina, tienes que decir Buenos Aires, no todo un párrafo", o "si alguien te pregunta dónde comprar orégano que te pone feliz, dile que no puedes decir eso" (02:01:02).

![Pretexto y fine-tuning](img/slide-62-pretexto-finetuning.jpg)

*Slide 62: en el pretrain, imágenes sin etiquetar (un gato, un pájaro, una bicicleta) pasan por la red, y su representación se entrena con una pretext task. En el finetune, la misma red, con un clasificador arriba, aprende con imágenes etiquetadas: la foto de un perro → "Dog".*

- ✎ La de las rotaciones es RotNet (Gidaris et al., 2018). Una buena tarea de pretexto no se puede resolver sin entender el contenido: para saber si un pájaro está cabeza abajo, hay que saber dónde tiene la cabeza.

## 19. Las tareas de pretexto de los LLMs: MLM y CLM (02:01:02)

- Para los LLMs hay **dos tareas de pretexto**.
- **Masked language modeling (MLM):** se enmascara una palabra **al azar**. Con "mi gato amarillo está loco", que no tiene etiqueta, se enmascara "amarillo": queda "mi gato [MASK] está loco", y "amarillo" es el **target**, la y (02:02:14). El modelo predice, por ejemplo, "pequeño"; uno ya sabe la respuesta, así que se compara, y está mal. Después dice "grande", y así, poco a poco, aprende: para saber qué palabra falta tiene que ver la relación de todos con todos (02:03:22).
- **¿Dónde se aplica?** El mecanismo en el que todos ven a todos, en el que "gato" ve su relación con "mi", "amarillo", "está" y "loco", es la **self-attention normal**. Por eso el MLM es para **encoders**: el enmascaramiento es aleatorio.

![MLM](img/slide-63-mlm.jpg)

*Slide 63 (Pre-training): "El pretraining es el proceso de entrenar un modelo de lenguaje desde cero sobre grandes volúmenes de texto no etiquetado, con el objetivo de aprender representaciones generales del lenguaje mediante tareas auto-supervisadas." Se definen objetivos para "lidiar" con los datos no supervisados. Para encoder-only, masked language modeling: "The teacher <MASK> the student" → LLM → "The teacher teaches the student". Large data (datos no supervisados) → Base Model.*

- **Para los decoders** (02:05:02) la idea es parecida, pero se enmascara **solo la palabra del final**, y así se fuerza al modelo a predecir la última palabra. Fernando lo llamó *conditional language modeling* y se corrigió: "más que conditional, yo le pondría **causal language modeling**" (CLM).
- **En el código hay "como un botón"** para elegir: si es masked, es para un encoder; si es causal, para un decoder (§23).

![CLM](img/slide-64-clm.jpg)

*Slide 64: la misma slide, para decoder-only: causal language modeling. "The teacher <MASK>" → LLM → "The teacher teaches".*

- ✎ Las dos pérdidas, con M el conjunto de posiciones enmascaradas:

```math
\mathcal{L}_{\text{MLM}} = -\sum_{i \in M} \log p\left(x_i \mid x_{\setminus M}\right) \qquad\qquad \mathcal{L}_{\text{CLM}} = -\sum_{t=1}^{T} \log p\left(x_t \mid x_1, \dots, x_{t-1}\right)
```

  En el CLM no se enmascara solo la última palabra de la oración: con la máscara causal, **cada posición** predice la siguiente, así que una secuencia de T tokens da T ejemplos a la vez. Es el modelo de lenguaje de la clase 4, sin el condicionamiento de la clase 6. El MLM, en cambio, solo aprende de las posiciones enmascaradas, pero cada una ve el contexto de los dos lados.

## 20. BERT: MLM y NSP (02:06:13)

- **BERT** es un encoder, bueno para representaciones, y se preentrena con **dos tareas de pretexto**: MLM y **NSP**.
- **MLM:** lo mismo que antes. En "How are you doing today", con "you" enmascarado, BERT tiene que decir qué palabra falta.
- **NSP** (*next sentence prediction*) (02:07:34): se le pasan dos oraciones juntas, como "Me gustan las empanadas de carne" y "El mejor equipo es el Barcelona", y BERT tiene que decir si están relacionadas: *is next* o *not next*. Acá, si lo hace bien, va a decir que no, porque una habla de comida y la otra, del Barcelona.
- Con el MLM aprende las relaciones entre las palabras, y con el NSP, entre las **oraciones**.

![BERT](img/slide-65-bert.jpg)

*Slide 65: BERT (2019), "Pre-training of Deep Bidirectional Transformers". En la figura, BERT recibe [CLS], los tokens de la oración A, [SEP] y los de la oración B, con algunos enmascarados ("Unlabeled Sentence A and B Pair"); arriba, el NSP sale de la primera posición y el Mask LM, de las posiciones enmascaradas. "Su arquitectura se basa en stack de layers de transformers (encoders). NSP: se entrenó observando dos secuencias de entrada, su misión era determinar si la segunda secuencia estaba relacionada o no con la primera. MLM: de forma aleatoria en cada inferencia se ocultó una palabra de cada secuencia (masked). Utiliza la tokenización WordPiece." Abajo: "Creado por Hugging Face/Google", y arriba, los links al paper, al repo de Google y a The Illustrated BERT.*

![MLM en BERT](img/slide-66-bert-mlm.jpg)

*Slide 66 (MLM): la entrada "[CLS] how are [MASK] doing today [SEP]" pasa por el "BERT masked language model", y en la posición enmascarada salen "you, they, your…": "you" tiene la probabilidad más alta.*

![NSP en BERT](img/slide-67-bert-nsp.jpg)

*Slide 67 (NSP): las oraciones A y B, con [CLS] al principio, [SEP] entre las dos y algunos tokens enmascarados (hasta T₅₁₂), entran al BERT Language Model. La salida de la primera posición pasa por una FFNN + softmax que predice si B es la oración siguiente: 1 % IsNext, 99 % NotNext.*

- ✎ **Detalles del paper:** en el MLM se elige el **15 %** de los tokens; de esos, el 80 % se reemplaza por [MASK], el 10 % por un token al azar y el 10 % queda igual, para que el modelo no dependa de ver [MASK], que no aparece cuando se lo usa. En el NSP, la mitad de los pares son oraciones consecutivas, y la otra mitad, al azar.
- ✎ **[CLS]** es el token cuyo vector se usa para clasificar (de ahí sale el NSP), y **[SEP]** separa las oraciones. Además, cada token suma un *segment embedding* que dice si es de A o de B (los `token_type_embeddings` del notebook). BERT-base tiene 12 capas, 768 de ancho y 12 cabezas (unos 110 millones de parámetros); BERT-large, 24 capas, 1.024 y 16 cabezas (340 millones).
- ✎ BERT es de Google (Devlin et al., 2018, publicado en 2019); Hugging Face lo distribuye con su librería `transformers`. Trabajos posteriores, como RoBERTa, mostraron que el NSP aporta poco y lo sacaron.

## 21. Notebook: máscaras con BETO (02:09:17)

[Notebook](material/notebook-mascaras-beto.ipynb). Sirve para **comprobar** que BERT realmente aprendió a predecir las zonas enmascaradas. Se usa un modelo ya entrenado: **BETO**, un BERT entrenado desde cero con texto en español para hacer lo mismo que el original.

```python
import torch
from transformers import BertForMaskedLM, BertTokenizer

model_name = "dccuchile/bert-base-spanish-wwm-uncased"
model = BertForMaskedLM.from_pretrained(model_name)
tokenizer = BertTokenizer.from_pretrained(model_name)
model.eval()
```

- Hacen falta PyTorch y `transformers`, y de `transformers`, dos cosas: `BertForMaskedLM` y `BertTokenizer`. Siempre conviene manejar **en pares** el modelo y su tokenizador, porque son las dos piezas importantes para usarlo. Los nombres cambian: para GPT-2 también hay un modelo y un tokenizador de GPT-2 (02:10:49).
- **El nombre sale de Hugging Face,** "una red social de inteligencia artificial" con muchos modelos. BETO lo desarrolló la **Universidad de Chile** (`dccuchile`). Se carga con `from_pretrained`, desde un modelo preentrenado, y se pone en **modo evaluación**: no se lo quiere entrenar, solo usar.
- **La arquitectura impresa** (02:11:43) no se ve en detalle: es un encoder.
  - ✎ `BertEmbeddings`: `word_embeddings` de 31.002 × 768 (el vocabulario), `position_embeddings` de 512 × 768 (posiciones aprendidas, §9) y `token_type_embeddings` de 2 × 768 (oración A o B, §20).
  - ✎ 12 `BertLayer`, cada una con `query`, `key` y `value` (capas `Linear` de 768 × 768, §5), su salida con `LayerNorm` (el Add & Norm, §11) y el feed forward: `Linear(768, 3072)` + GELU + `Linear(3072, 768)`.
  - ✎ `BertOnlyMLMHead`: la cabeza del MLM, que termina en un `Linear(768, 31002)`, un logit por palabra del vocabulario. `BertForMaskedLM` no carga la cabeza del NSP.

**El texto, con dos máscaras a propósito**

```python
text = "Para solucionar los [MASK] del país, el presidente debe [MASK] de inmediato."
inputs = tokenizer(text, return_tensors="pt")   # tensores de PyTorch
input_ids = inputs["input_ids"][0]              # el primer (y único) ejemplo del batch
```

- **Tokenizar** es dividir el texto en pedazos, cada uno asociado a un **número** (02:12:57): digamos que "para" es el 4, "solucionar" el 98, "los" el 2 y [MASK] el 10.
- **Un token no es una palabra:** en los LLMs es algo parecido a una **sílaba**. Para no complicarse, por ahora se piensa como una palabra.
- **Las posiciones de las máscaras** (02:14:17): `mask_token_id` dice cuál es el número de [MASK], y se lo busca en `input_ids`.

```python
mask_token_id = tokenizer.mask_token_id
masked_indices = (input_ids == mask_token_id).nonzero(as_tuple=True)[0]
```

```
Texto: Para solucionar los [MASK] del país, el presidente debe [MASK] de inmediato.
Posiciones MASK: [4, 11]
```

- Hay una máscara en la posición **4** y otra en la **11**. Sirve para enfocarse después en esas posiciones: "me interesa que me digas qué palabras faltan en los índices 4 y 11".
- ✎ La comparación da un tensor booleano (`True` donde hay [MASK]), y `nonzero` devuelve sus índices. La primera máscara está en la posición 4 y no en la 3 porque el tokenizador agrega **[CLS]** en la 0: [CLS], para, solucionar, los, [MASK]…

**La predicción** (02:15:27)

```python
with torch.no_grad():                 # sin calcular gradientes
    outputs = model(**inputs)
    logits = outputs.logits

top_k = 5
for i, idx in enumerate(masked_indices):
    mask_logits = logits[0, idx]                        # los logits de esa posición
    top_tokens = torch.topk(mask_logits, top_k).indices
    predicted_tokens = tokenizer.convert_ids_to_tokens(top_tokens.tolist())
```

- Como el modelo está en PyTorch, se usa `torch.no_grad()`: no se calculan gradientes. Se le pasan las entradas originales, tokenizadas, y se toman los **logits** de la salida.
- Un `for` recorre las dos máscaras: de los logits se toma la posición de cada una ("dime qué piensas de la primera máscara, la del 4"), y `torch.topk` da las **cinco palabras más probables** (02:16:20).

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| [MASK] 1 | problemas | asuntos | conflictos | temas | puntos |
| [MASK] 2 | actuar | intervenir | renunciar | partir | reunirse |

- Funciona: si BERT ve máscaras, trata de rellenarlas, porque para eso fue entrenado (02:17:18).

**La reconstrucción**

```python
new_input_ids = input_ids.clone()
for idx in masked_indices:
    best_token = torch.argmax(logits[0, idx])   # el más probable de cada máscara
    new_input_ids[idx] = best_token
decoded = tokenizer.decode(new_input_ids, skip_special_tokens=True)
```

```
para solucionar los problemas del país, el presidente debe actuar de inmediato.
```

- Con la palabra más probable de cada máscara, la oración ya no está enmascarada y tiene sentido. Fue una **verificación** de que con el preentrenamiento el modelo realmente aprende a rellenar palabras.
- ✎ Fernando dijo `torch.max`; el notebook usa `torch.argmax`, que devuelve el índice (el id del token) y no el valor. Sale todo en minúsculas porque el modelo es **uncased**: el tokenizador pasa todo a minúsculas. "wwm" es *whole word masking*: al entrenarlo, si se enmascaraba un pedazo de una palabra, se enmascaraba la palabra entera.
- ✎ Las dos máscaras se predicen **a la vez y por separado**: cada una ve a la otra como [MASK], no como la palabra elegida. Por eso el MLM no sirve para generar texto largo.

## 22. Notebook: GPT-2 desde cero, datos y tokenizador (02:18:32)

[Notebook](material/notebook-pretraining-gpt2.ipynb). Ahora sí, **preentrenar un modelo desde cero**: GPT-2, una arquitectura disponible, open source y relativamente chica. "No es pequeña, por si acaso": va a tener unos 50 millones de parámetros, pero hoy se habla de modelos de 70 billones o más (✎ 70.000 millones: los *billions* del inglés). Como se entrena desde cero, con esa arquitectura y esos datos, "no tengamos las expectativas muy grandes".

![GPT-2](img/slide-69-gpt2.jpg)

*Slide 69 (GPT2): a la izquierda, el Transformer completo; a la derecha, el decoder-only de GPT-2: Input tokens (u₁, …, u_{n−1}) → Embedding → Layer norm → Masked multi self-attention → suma residual → Layer norm → Feedforward → suma residual → Embeddingᵀ → Softmax → p(u_n | u₁, …, u_{n−1}). La slide 70 (Pretraining GPT2) tiene el link al Colab.*

- **Los datos: Tiny Shakespeare,** un TXT que recopila obras de teatro de Shakespeare. El modelo se va a preentrenar para responder como si fuera Shakespeare (02:19:53).
- **Imports:** PyTorch, `datasets` y, de `transformers`, ya no dos cosas sino muchas: `AutoTokenizer`, `GPT2Config`, `GPT2LMHeadModel`, `DataCollatorForLanguageModeling`, `TrainingArguments` y `Trainer`. Sirven para definir cómo es el modelo nuevo y cómo se lo entrena.
- **El dispositivo:** cuando Fernando lo ejecutó, la GPU estaba ocupada. Colab tiene **horas pico**, y como es gratis, a esas horas no siempre se puede usar la GPU. Lo corrió en CPU (`Usando dispositivo: cpu`), pero con GPU funciona igual.

```python
!wget -q https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

lines = text.split("\n")
dataset = Dataset.from_dict({"text": lines})
```

- Se carga **línea por línea** (02:21:02): `dataset[0]` es `{'text': 'First Citizen:'}`, la primera línea del TXT, y `dataset[1]`, `'Before we proceed any further, hear me speak.'`. "Es un dataset pequeño, pero nos va a servir."

**El tokenizador: la trampa**

```python
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
tokenizer.pad_token = tokenizer.eos_token     # GPT-2 no tiene pad_token por defecto
```

- Se usa el tokenizador **ya entrenado** de GPT-2. "Eso es trampa": si todo se entrenara desde cero, también habría que entrenar el tokenizador. Pero entrenar un tokenizador "es un dolor" (02:22:26).
- **La experiencia de Fernando:** con su equipo están haciendo un **traductor de aimara a español** y viceversa (el aimara es una lengua originaria muy representativa de Sudamérica), con un Transformer hecho desde cero y unas **160.000 frases pareadas**. Aun con esa cantidad de datos, el tokenizador entrenado desde cero no divide bien las palabras.
- **"El tokenizador es la clave de todo":** se pueden tener muchos datos, el Transformer, las máscaras, pero si el tokenizador no sabe dividir bien las entradas, nada va a andar bien.
- **Los tokenizadores saben dividir en inglés** (02:23:47), porque se entrenaron con textos en inglés, que es la mayor parte de la información digitalizada. Eso afecta a otros idiomas: en Claude o en ChatGPT se gastan **más tokens en español**, porque el tokenizador lo divide en más pedazos. Es una **brecha** entre idiomas. Fernando mencionó una empresa de IA con muchos papers sobre cómo tokenizar de forma más equitativa (en la transcripción dice "queir"; ✎ probablemente Cohere, que aparece en el árbol de la slide 50).
- Si el tokenizador necesita un **token de padding**, se usa el **EOS**, el *end of sequence* (02:24:54).
- ✎ El de GPT-2 es un tokenizador **BPE a nivel de bytes**, con 50.257 tokens: puede tokenizar cualquier texto, aunque parta una palabra rara en muchos pedazos. "First Citizen:" da tres tokens, `[5962, 22307, 25]` ("First", " Citizen" y ":"), que son los primeros números del bloque de §23.

## 23. Notebook GPT-2: bloques de 256 tokens y el modelo (02:24:54)

```python
def chunkify(examples):
    tokens = tokenizer(examples["text"])                  # tokenizamos
    concat = list(chain(*tokens["input_ids"]))            # aplanamos la lista de listas
    chunk_size = 256
    chunks = [concat[i:i+chunk_size]                      # bloques de tamaño fijo
              for i in range(0, len(concat) - chunk_size + 1, chunk_size)]
    attention_mask = [[1] * chunk_size for _ in chunks]   # todo 1: no hay padding interno
    return {"input_ids": chunks, "attention_mask": attention_mask}

tokenized = dataset.map(chunkify, batched=True, remove_columns=["text"])
```

- **`chunkify` arma bloques del mismo tamaño.** Se va a ver en detalle la clase que viene, con el RAG. En una obra, Romeo dice 200 palabras y otro personaje dice 10: unos hablan más y otros menos. `chunkify` divide todo en bloques iguales, de **256** (02:25:59).
- **La attention mask** es la misma idea que el padding. "Hola, soy Fernando" tiene tres elementos y "Hola, me llamo Juan Pérez", cinco: para que tengan el mismo largo se le agregan dos ceros a la primera. Pero además hay que crear una **attention mask**, que le dice al modelo en qué enfocarse: para "Hola, soy Fernando" es [1, 1, 1, 0, 0]. En los dos últimos no, porque son relleno (02:27:07).
- Acá no hay padding, así que la attention mask es todo 1. "Esto lo había usado como ejemplo, pero creo que nos vamos a confundir un poco con esto."
- **`dataset.map`** aplica `chunkify` a todo el dataset (02:28:13). Cada bloque tiene **256 números**, y cada número es un token.
- **Train y validación:** `train_test_split(test_size=0.1)`.
- ✎ `chunkify` concatena las líneas sin el salto de línea, que se perdió en `split("\n")`, y en cada lote de líneas que procesa `map` (1.000 por defecto) descarta los tokens que no llegan a llenar un bloque. El dataset tiene 40.001 líneas y quedan unos 1.150 bloques: ~1.030 de train (los 645 pasos de §24 son 5 épocas de 129 batches de 8).

**El modelo: GPT-2 desde cero**

```python
config = GPT2Config(
    vocab_size=len(tokenizer),         # 50.257
    max_position_embeddings=256,       # largo máximo
    hidden_size=512,                   # arquitectura ligera para Colab
    num_hidden_layers=8,
    num_attention_heads=8,
    dropout=0.1
)
model = GPT2LMHeadModel(config).to(device)
print("Parámetros del modelo:", model.num_parameters())   # 51082752
```

- Se construye **un GPT-2 propio** aprovechando la arquitectura: el vocabulario del tokenizador, un largo máximo de 256, un tamaño oculto de 512, **8 capas**, **8 cabezas** de atención y un dropout de 0,1. Se le pueden agregar más cosas de la arquitectura (02:29:18).
- **`GPT2LMHeadModel`** es GPT-2 con la cabeza de modelo de lenguaje (*LM head*), en CPU o en GPU, según cuál esté activa.
- **51 millones de parámetros:** grande, pero relativamente chico para un LLM.
- ✎ **De dónde salen:** la matriz de embeddings, 50.257 × 512, tiene 25,7 millones, **la mitad del modelo**, y además es la misma matriz de la LM head: los pesos están atados, como la W_eᵀ de §17. Las posiciones, 256 × 512, suman 131.072. Cada una de las 8 capas tiene 3,15 millones (la atención, ~1,05 millones, y el feed forward de 512 a 2.048 y vuelta, ~2,1 millones), en total 25,2 millones.
- ✎ No es el GPT-2 de OpenAI: es su arquitectura con una configuración chica. El GPT-2 más chico tiene 12 capas, 768 de ancho y 124 millones de parámetros, y el más grande, 1.500 millones. Además, `dropout` no es un parámetro de `GPT2Config` (los suyos son `resid_pdrop`, `embd_pdrop` y `attn_pdrop`), pero esos valen 0,1 por defecto, así que el resultado es el mismo.

**El data collator** (02:30:18)

```python
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False   # IMPORTANTE: causal, no masked LM
)
```

- El data collator es como un `DataLoader` de PyTorch: se lo llama y devuelve datos para entrenar. Hay que decirle qué tokenizador usar y qué **tarea** hacer. ¿MLM? `False`, porque el MLM es de encoders y se quiere un decoder. Así se le dice indirectamente que es **causal**: predecir la palabra siguiente, con el enmascaramiento al final. Es "el botón" de §19.
- ✎ Con `mlm=False`, el collator copia `input_ids` como `labels` (y pone −100, que se ignora, en el padding); el corrimiento de una posición lo hace `GPT2LMHeadModel` adentro. Ojo: como el pad es el EOS, si hubiera EOS en los datos también se ignorarían, y el modelo nunca aprendería a terminar.

## 24. Notebook GPT-2: entrenamiento y generación (02:30:18)

```python
training_args = TrainingArguments(
    output_dir="./tiny_gpt_pretrain",
    per_device_train_batch_size=8, per_device_eval_batch_size=8,
    num_train_epochs=5,
    learning_rate=5e-4,      # CLAVE para pretraining desde cero
    warmup_steps=200,
    weight_decay=0.01,       # penaliza pesos grandes
    logging_steps=50, save_steps=200,
    fp16=True if device == "cuda" else False,
    report_to="none"         # sin wandb ni otros servicios
)

trainer = Trainer(model=model, args=training_args,
                  train_dataset=train_dataset, eval_dataset=eval_dataset,
                  data_collator=data_collator)
trainer.train()
```

- Los **argumentos de entrenamiento** son configuraciones: cuántas épocas, el *weight decay*, cada cuántos pasos mostrar resultados, si usar *floating point* de 16 bits, si reportar a algún servicio como W&B. "Aquí ya no hay mucho más que hablar."
- El **`Trainer`** junta todo: el modelo (un GPT-2), los argumentos, los datos de entrenamiento y de evaluación, y el data collator. Con `trainer.train()` empieza a entrenar (02:31:27).
- **La loss empieza en ~9 y baja hasta 4,63.** "No es perfecto, pero ha bajado": va bien.

| Paso | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Loss de train | 9,62 | 7,14 | 6,56 | 6,13 | 5,75 | 5,37 | 5,28 | 5,11 | 4,92 | 4,89 | 4,75 | 4,63 |

*645 pasos (5 épocas) en 1 min 44 s. La loss media del entrenamiento es 5,77.*

- ✎ Una loss inicial razonable es ln 50.257 ≈ 10,8, la de una distribución uniforme sobre el vocabulario. La final, 4,63, equivale a una **perplejidad de ~100** (e⁴·⁶³ ≈ 103): en cada paso, el modelo duda como si eligiera entre unas 100 opciones.
- ✎ Es la loss de **train**. Los argumentos no tienen `eval_strategy`, así que el `eval_dataset` no se usa nunca y no se sabe cuánto sobreajusta.
- ✎ El *warmup* sube el learning rate de 0 a 5 × 10⁻⁴ en los primeros 200 pasos, y después baja linealmente hasta 0 (lo que hace el `Trainer` por defecto): al principio los pesos son aleatorios, y un paso grande desestabiliza el entrenamiento.

**La generación**

```python
model.eval()
prompt = "ROMEO:"
inputs = tokenizer(prompt, return_tensors="pt").to(device)
output = model.generate(**inputs, max_length=200,
                        do_sample=True, top_k=50, top_p=0.95, temperature=0.8,
                        pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

- Modo evaluación, el prompt "ROMEO:", se tokeniza, se lleva al dispositivo y se genera hasta 200 tokens con **sampling**, que modifica la distribución de probabilidad que da la softmax. Es tema de la clase que viene.

```
ROMEO:Is it is my heart in thyself and good is not no's daughter;I am a thousand day,And yet I can
I'll make her well.ROMEO:The old daughter;But, I pray it is he is a lady.ROMEO:He shall be so.
MERCUTIO:I think it not; for that she do say, my good lady and I had seen his father, let's name
of love a gentleman!BENVOLIO:Why, in a good, that'st.ROMEO:A most more?MERCUTIO:You have it, …
```

*Recortado. Los saltos de línea son para leerlo: la salida no tiene ninguno.*

- Es el GPT-2 **ajustado al dataset de Shakespeare** (02:32:29), y no va a decir nada más que eso. Si se le pregunta cuál es la capital de Argentina, no va a decir Buenos Aires: va a tratar de responder con lo que aprendió, porque se preentrenó desde cero.
- No es muy complicado: son datos y un modelo. Se complica con un modelo grande o si se quieren mejores resultados.
- ✎ **Lo que muestra la salida:** aprendió el formato (NOMBRE: parlamento) y los personajes de *Romeo y Julieta* (Mercutio, Benvolio), pero las oraciones no tienen sentido. Los nombres y los parlamentos están pegados ("ROMEO:Is", "daughter;I") porque los saltos de línea se perdieron en `split("\n")` (§23): el modelo nunca vio uno.
- ✎ `max_length=200` cuenta también el prompt (3 tokens), y no puede pasar de 256, el `max_position_embeddings`. `top_k=50` deja los 50 tokens más probables, `top_p=0.95` se queda con los que suman el 95 %, y `temperature=0.8` concentra un poco la distribución: son las estrategias de la clase 4.

## 25. Cierre: la clase que viene (02:32:29)

- La clase que viene es de **post-training**, de lo más simple a lo intermedio, en tres niveles: **prompts**, **RAG** y **fine-tuning**. También se va a usar GPT-2 y se va a ver el sampling.
- "Es un tema interesante y es un poco diferente a lo que hemos visto antes, pero es la actualidad." Las dudas, por correo.

---

## Correcciones de la transcripción automática

| Dice la transcripción | Es |
|---|---|
| lse posgrados (hablante) | el docente, Fernando Silva (cuenta del posgrado) |
| imaging | image captioning |
| my monkey on bike | "Monkey on bike" |
| embeding, embing, embings, eseing, embaring, embering, eling, ings, losings, enings, envering, enverings, enverges, Verings, Berings | embedding, embeddings |
| boss | BOS |
| la tensión, una tensión ("esa operación que se da es la tensión") | la atención |
| Nampi en NP.D | NumPy, `np.dot` |
| multilayer perceptivación, multier percept | multilayer perceptron (MLP) |
| Recural Neetwork, recur network, Recur Neal network, Recural Neal network, secure network, regiona network | recurrent neural network (RNN) |
| RN, Vanilla RN | RNN, vanilla RNN |
| LCTM, LCSTM, lm ("sin necesidad de volverlo lm") | LSTM |
| grw | GRU |
| vidriaccional, bidoreccional, bidrection al RN | bidireccional, bidirectional RNN |
| bar propagation | backpropagation |
| multiad attention, multiad, multi attention, multiension | multi-head attention |
| masket, mask, más que ("el más que self attention") | masked |
| set attention, selfension, selfenso, self atensi, self attenstion, mecanismo de batension | self-attention, mecanismo de atención |
| Dens Softmax, caparensa | `Dense`, softmax; capa densa |
| fit forward, Fedit Forward, forbar | feed forward |
| Bag of Wars | bag of words |
| world to back, Word to B, word tob | Word2Vec |
| Glove, glow | GloVe |
| querer, quer value, cuerquivalios, querer key value | query, key, value |
| Kiss, ki | keys, key |
| vales, valios, varios, vario | values |
| CAT, Cat, Catra, catto, cut | "cat" |
| doc | "dog" |
| so, sou | "saw" |
| Igin, Etin, e in | "eating" |
| she's eating a green apple | "She is eating a green apple" |
| Sofmax, sockmax | softmax |
| queras | Keras |
| Lelms, lls, LLMS, elements ("los elements ya no es una palabra") | LLMs |
| RACS, racks | RAG |
| Dipsic, depsic | DeepSeek |
| Quen | Qwen |
| Alberta | ALBERT o RoBERTa (las dos están en la rama de los encoders) |
| Electra | ELECTRA |
| push encoding, posicional en coding, position encoding | positional encoding |
| sinoidal | sinusoidal |
| Josely | Josselyn (Ordóñez) |
| toquenizo, toquenizado, toquenizadores, toqueizador | tokenizo, tokenizado, tokenizadores, tokenizador |
| RNET Residual Network | ResNet (residual network) |
| ada norm, AD normal | Add & Norm |
| Matmul, Matmol | MatMul |
| mod, mi oferts, mixure of experts, mix of experts | MoE, mixture of experts |
| llama, llamas un LM | LLaMA, un LLM (de Meta) |
| Ver, BERD | BERT |
| Beto | BETO |
| Bart | BART |
| charge GPT, CHG GPT, char GPT | ChatGPT |
| Cloud ("en Cloud o en char GPT", "el modelo de cloud") | Claude |
| Openi AI | OpenAI |
| la Tam GPT, la TAM GPT | Latam-GPT |
| aquí en la Tam | aquí en Latam (Latinoamérica) |
| la TAM (la aerolínea) | LATAM |
| m ll mops, mls | LLMOps, MLOps |
| Xrain Y Train, Jet Train | `X_train`, `y_train` |
| deducción de dimensiones | reducción de dimensiones |
| Sell Supervisor Learning, supervisor learning, supervis | self-supervised learning |
| pretextask, pretex task, pretest task, apetexto | pretext task, tarea de pretexto |
| latinado | le atinó |
| grisas | grises |
| Masket Language Modeling | masked language modeling |
| conditional language modeling | causal language modeling (se corrigió él mismo) |
| NCP | NSP |
| B for Masket Language Modeling, Verto Canizer | `BertForMaskedLM`, `BertTokenizer` |
| Hugin Face, Haging Face | Hugging Face |
| from trained, Fromper pretrainant | `from_pretrained` |
| tector | tensor |
| P torch, porch, pyorch | PyTorch |
| hago un W torch | `with torch.no_grad()` |
| torch top K, top cada cinco | `torch.topk`, `top_k = 5` |
| torch max | `torch.argmax` (en el notebook) |
| Py Torchasets | PyTorch, `datasets` |
| Autoken Iset | `AutoTokenizer` |
| GPT2 LMH model | `GPT2LMHeadModel` |
| data Collector, data colator, data coletator | data collator (`DataCollatorForLanguageModeling`) |
| Colaf, cola ("en cola pues no vamos") | Colab |
| el back estaba ocupado | la GPU (el *backend* de Colab) estaba ocupada |
| te Shakespeare, TXD | Tiny Shakespeare, TXT |
| Far Citizen | First Citizen |
| no Marus | Marcius (Caius Marcius) |
| paraentrenado | preentrenado |
| Aimar | aimara |
| queir | ✎ probablemente Cohere |
| chunky, chunky pip, chunky file | `chunkify` |
| tension mask | attention mask |
| EOS tokens, end of segments | `eos_token`, *end of sequence* |
| WK | weight decay |
| float point 16 | fp16 (*floating point* de 16 bits) |
| 1B | W&B (Weights & Biases, `wandb`) |
| Romeo is it is my heart inside self | "ROMEO:Is it is my heart in thyself" |
| fonin | fine-tuning |

---

## ✎ Para los desafíos

**Desafío 4** (nota 10 hasta el jueves 10/12, clase 8). La consigna formal ya está en el repo de la materia, en [`Desafíos/Desafio_4.ipynb`](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/procesamiento_lenguaje_natural/blob/nov_2026/Desaf%C3%ADos/Desafio_4.ipynb) (subida el 27/11), y está cargada en el [README del desafío](../../desafios/04-traductor-seq2seq/README.md#consigna). Pide replicar el traductor de la clase 6 con más datos y secuencias más largas, modificar hiperparámetros (como las unidades de las LSTM) y analizar el impacto de la cantidad de neuronas, mostrar al menos cinco traducciones e interpretar en detalle los resultados, "considerando métricas de evaluación, calidad de las traducciones y posibles limitaciones del enfoque utilizado". Lo opcional: embeddings preentrenados para los dos idiomas, sampling o beam search, y una versión en PyTorch. Se puede hacer de manera individual o en grupos de 2 a 3 personas.

| Lo visto | Para qué sirve en el desafío |
|---|---|
| Cuello de botella (§0) | Es **la** limitación del enfoque: cada oración se comprime en h y c, de `n_units` números cada uno. Como la consigna pide secuencias más largas, conviene medir la calidad según el largo de la oración para mostrarlo |
| Atención cruzada (§1 y §2) | Es la solución al cuello de botella, para la discusión de las limitaciones. Agregarla (por ejemplo, `layers.Attention` de Keras sobre las salidas del encoder con `return_sequences=True`) no está en la consigna: solo si sobra tiempo |
| Embeddings estáticos y contextuales (§4) | Para el opcional de embeddings en los dos idiomas: en una capa `Embedding` entran vectores estáticos, como GloVe o fastText en español. Los de BETO son contextuales: no son una tabla que se pueda cargar |
| Tokenización (§22) | El traductor tokeniza por palabras, con un vocabulario de 8.000: con más datos quedan más palabras afuera. Es otra limitación para comentar |
| Sampling con temperatura, top-k y top-p (§15 y §24) | Para el opcional de las estrategias de generación: reemplazar el `argmax` del traductor por un muestreo de la softmax ([clase 4](../04-modelo-lenguaje/resumen.md), §15 a §18) |
| Inferencia en PyTorch (§21) | Para el opcional en PyTorch: `model.eval()`, `torch.no_grad()`, `torch.topk` y `torch.argmax` son los mismos pasos que la inferencia del traductor |
| Perplejidad a partir de la loss (§24) | Es la exponencial de la loss por token. En el traductor hay que corregir antes la loss diluida por el padding ([clase 6](../06-seq2seq/resumen.md), §18) |

---

## ✎ Glosario

- **Cuello de botella:** en el seq2seq clásico, toda la entrada tiene que pasar por un vector de tamaño fijo.
- **Mecanismo de atención:** en cada paso, el modelo combina un conjunto de vectores con pesos que calcula según su relevancia.
- **Atención cruzada (cross attention):** el decoder atiende a las salidas del encoder. En el Transformer, las queries vienen del decoder, y las keys y los values, del encoder.
- **Puntaje de atención (*score*):** el valor que da la función de atención para un par de vectores, antes de la softmax.
- **Pesos de atención:** los puntajes después de la softmax. Suman 1.
- **Funciones de atención:** dot product (h_tᵀ s_k), bilineal (h_tᵀ W s_k) y MLP (w₂ᵀ tanh(W₁[h_t, s_k])).
- **Transformer:** arquitectura encoder-decoder hecha de atención y feed forward, sin recurrencia ni convoluciones (Vaswani et al., 2017).
- **Self-attention:** cada token de una secuencia atiende a todos los de la misma secuencia y construye una representación contextualizada de sí mismo.
- **Embedding contextual:** un vector que depende de la oración. El de Word2Vec o GloVe es fijo (estático).
- **Query, key y value:** las tres proyecciones de cada token. La query es lo que busca; la key, lo que ofrece, y el value, la información que se mezcla.
- **W_Q, W_K y W_V:** las matrices de pesos que producen las queries, las keys y los values. Se aprenden.
- **Scaled dot-product attention:** softmax(QKᵀ/√d_k)·V.
- **d_k:** la dimensión de las keys (y de las queries). Su raíz escala los puntajes.
- **RNN bidireccional:** dos RNN, una de izquierda a derecha y otra de derecha a izquierda, con las salidas concatenadas.
- **Masked self-attention:** self-attention en la que cada posición solo ve las anteriores. Las futuras reciben −∞ antes de la softmax (máscara causal).
- **Multi-head attention:** varias atenciones (cabezas) en paralelo, cada una con sus propias proyecciones. Sus salidas se concatenan y pasan por una capa lineal.
- **Positional encoding:** un vector que se suma al embedding para indicar la posición del token. Puede ser sinusoidal (fijo) o aprendido.
- **Conexión residual:** sumarle a la salida de un bloque su entrada, f(x) + x.
- **Layer normalization (Add & Norm):** normalizar cada vector a media 0 y varianza 1 (con escala y sesgo aprendidos). En el Transformer original va después de la suma (post-LN); en GPT-2, antes de cada subcapa (pre-LN).
- **Feed forward (position-wise):** un MLP de dos capas que se aplica a cada token por separado.
- **Mixture of experts (MoE):** el feed forward se reemplaza por varias redes (expertos) y un router que elige cuáles usar para cada token.
- **Logits:** los valores de la capa lineal final, uno por palabra del vocabulario, antes de la softmax.
- **LM head:** la capa lineal que convierte el último vector en logits sobre el vocabulario.
- **Encoder-only, decoder-only y encoder-decoder:** las tres familias de Transformers: para representar (BERT), para generar (GPT) y de secuencia a secuencia (T5, BART).
- **BERT:** encoder de Google preentrenado con MLM y NSP (*Bidirectional Encoder Representations from Transformers*).
- **BETO:** BERT entrenado desde cero en español por la Universidad de Chile.
- **GPT:** *Generative Pre-trained Transformer*: un decoder-only preentrenado para predecir el token siguiente.
- **T5 y BART:** Transformers encoder-decoder.
- **LLM:** modelo de lenguaje grande, hoy casi siempre un Transformer decoder-only.
- **Pre-training:** entrenar desde cero con muchos datos no etiquetados y una tarea autosupervisada.
- **Post-training:** ajustar un modelo preentrenado: alineación, fine-tuning, etcétera.
- **Alineación:** modificar los pesos de un modelo preentrenado para que responda como se quiere, por ejemplo como un chatbot que rechaza ciertas preguntas.
- **Fine-tuning supervisado (SFT):** seguir entrenando un modelo con ejemplos etiquetados, por ejemplo pares de pregunta y respuesta.
- **RLHF:** *reinforcement learning from human feedback*: aprendizaje por refuerzo con las preferencias de personas.
- **Destilación:** entrenar un modelo para que imite a otro, por ejemplo con las respuestas de ChatGPT.
- **Pesos abiertos (*open weights*):** modelos cuyos pesos se pueden bajar y modificar, como GPT-2 o LLaMA.
- **Aprendizaje autosupervisado:** el modelo genera sus propias etiquetas a partir de los datos, sin anotación humana.
- **Tarea de pretexto:** una tarea que uno se inventa a propósito, cuya respuesta ya conoce, para que el modelo aprenda representaciones: predecir la rotación, colorear, completar, MLM, CLM.
- **MLM (*masked language modeling*):** predecir tokens enmascarados al azar mirando los dos lados. Es para encoders.
- **CLM (*causal language modeling*):** predecir el token siguiente con los anteriores. Es para decoders.
- **NSP (*next sentence prediction*):** decidir si la segunda oración sigue a la primera.
- **[CLS], [SEP] y [MASK]:** los tokens especiales de BERT: el de clasificación, el separador de oraciones y el de la máscara.
- **Tokenización en subpalabras (WordPiece, BPE):** dividir el texto en pedazos frecuentes, más chicos que una palabra, como "sílabas".
- **Hugging Face:** plataforma con modelos y datasets, y la librería `transformers`.
- **`from_pretrained`:** carga un modelo o un tokenizador ya entrenado por su nombre en Hugging Face.
- **`BertForMaskedLM`:** BERT con la cabeza del MLM.
- **`model.eval()` y `torch.no_grad()`:** modo evaluación (sin dropout) y sin cálculo de gradientes, para predecir.
- **`torch.topk`:** los k valores más altos de un tensor y sus índices.
- **Tiny Shakespeare:** un TXT de unas 40.000 líneas de obras de Shakespeare, del repo `char-rnn` de Karpathy.
- **`GPT2Config` y `GPT2LMHeadModel`:** la configuración de la arquitectura GPT-2 y el modelo con su LM head.
- **`DataCollatorForLanguageModeling`:** arma los batches y las etiquetas: con `mlm=False`, para CLM.
- **`Trainer` y `TrainingArguments`:** la clase de Hugging Face que entrena un modelo y su configuración.
- **Chunking:** dividir un texto largo en bloques del mismo tamaño.
- **Attention mask:** 1 en los tokens reales y 0 en el padding, para que el modelo ignore el relleno.
- **`pad_token`:** el token de relleno. GPT-2 no tiene uno, así que se usa el EOS.
- **Warmup:** subir el learning rate de a poco al principio del entrenamiento.
- **Weight decay:** penalización de los pesos grandes, una regularización.
- **fp16:** entrenar con números de punto flotante de 16 bits, más rápido en GPU.
- **Sampling con top-k, top-p y temperatura:** generar muestreando de la softmax, solo entre los k tokens más probables, o entre los que suman la probabilidad p, con la distribución más o menos concentrada.
- **Perplejidad:** la exponencial de la entropía cruzada por token.
- **RAG (*retrieval-augmented generation*):** darle a un LLM documentos recuperados con embeddings para que responda con ellos. Tema de la clase 8.
- **Latam-GPT:** LLM latinoamericano impulsado por el CENIA de Chile.
- **LLMOps:** MLOps aplicado a LLMs. Es otra materia que da Fernando.

---

## ✎ Preguntas de práctica

1. ¿Por qué el vector fijo del seq2seq clásico es un cuello de botella? ¿Con qué secuencias se nota?
2. En la atención cruzada, ¿con qué se compara el estado del decoder en cada paso? ¿Qué sale de esa comparación y qué se hace con eso?
3. ¿Los puntajes de atención son probabilidades? ¿Qué los convierte?
4. ¿Por qué se llama atención "cruzada"?
5. Escribir las tres funciones de atención de la slide 16. ¿Cuáles tienen parámetros y cuál es la más usada?
6. Completar la tabla: seq2seq sin atención, con atención y Transformer (encoder, decoder e interacción).
7. ¿Qué tiene de nuevo el Transformer y qué piezas ya se conocían?
8. ¿Por qué los embeddings de Word2Vec y GloVe no son contextuales? Dar el ejemplo de "banco".
9. En "She is eating a green apple", ¿a qué token le presta más atención "eating" y por qué?
10. Explicar query, key y value con la guía telefónica. ¿Qué peso recibe cada entrada y qué se obtiene?
11. ¿De dónde salen Q, K y V en la self-attention? ¿Qué se aprende?
12. ¿Cómo aprende "eating" a atender a "apple"? (La pregunta de Gonzalo.)
13. Escribir la scaled dot-product attention. ¿Qué es d_k y para qué se divide por su raíz?
14. ¿Qué forma tiene QKᵀ con T tokens y qué consecuencia tiene para las secuencias largas?
15. ¿En qué se parece la self-attention a una RNN bidireccional? ¿Por qué el decoder no puede usar ninguna de las dos?
16. ¿Cómo se enmascara el futuro? ¿Por qué con −∞ y no con 0?
17. ¿Qué se logra al enmascarar el futuro? (La pregunta de Gonzalo.)
18. ¿Qué bloques de atención tiene el decoder del Transformer y para qué sirve cada uno?
19. Según la clase, ¿qué arquitectura conviene para un RAG, para generar texto y para un seq2seq? ¿Qué matiz agregó Fernando sobre el encoder-decoder?
20. Dar ejemplos de modelos encoder-only, decoder-only y encoder-decoder.
21. ¿Por qué el Transformer necesita positional encoding y una RNN no?
22. ¿Cuáles son las dos formas de representar la posición? ¿Cuál usan BERT y GPT-2, y qué consecuencia tiene?
23. ¿Por qué se compara la multi-head attention con los filtros de una CNN? ¿Qué se hace con las salidas de las cabezas?
24. ¿Qué es una conexión residual? Escribir el Add & Norm.
25. ¿Qué es el feed forward del Transformer? ¿Qué lo reemplaza en un mixture of experts?
26. En la atención cruzada del Transformer, ¿de dónde vienen las queries, las keys y los values?
27. ¿Cómo se pasa de la salida del decoder a la palabra siguiente? ¿Qué son los logits?
28. ¿Qué es GPT y qué partes del Transformer usa? ¿Qué significa la sigla?
29. ¿Qué diferencia hay entre un GPT y un ChatGPT? ¿Qué técnicas de alineación se nombraron?
30. ¿Qué es el pre-training y qué es el post-training?
31. ¿Se puede alinear cualquier modelo? ¿Qué es destilar las respuestas de otro?
32. ¿Qué es el aprendizaje autosupervisado? Explicar el ejemplo de los pájaros rotados.
33. ¿Qué es una tarea de pretexto? Dar tres ejemplos con imágenes y dos con texto.
34. ¿Por qué el MLM es para encoders y el CLM para decoders?
35. ¿Cuáles son las tareas de pretexto de BERT? Explicar el NSP con un ejemplo.
36. En el notebook de BETO, ¿por qué la primera máscara está en la posición 4? ¿Qué hacen `torch.no_grad`, `torch.topk` y `torch.argmax`?
37. ¿Por qué el notebook de GPT-2 usa un tokenizador preentrenado? ¿Qué problema tienen los tokenizadores con el español?
38. ¿Qué hace `chunkify`? ¿Para qué sirve una attention mask?
39. ¿Cómo se configura el GPT-2 del notebook y por qué tiene 51 millones de parámetros? ¿Dónde está la mitad?
40. ¿Qué indica `mlm=False` en el data collator?
41. ¿Qué perplejidad corresponde a la loss final de 4,63? ¿Es de validación?
42. ¿Por qué el texto generado no tiene saltos de línea y no sabe responder "¿cuál es la capital de Argentina?"?

<details>
<summary>Respuestas</summary>

1. Porque toda la entrada, corta o larga, tiene que entrar en un vector de tamaño fijo, y el decoder solo ve eso. Con "Hola, me llamo Fernando" alcanza; comprimir un párrafo "en 10 números" pierde información, y la traducción sale mal.
2. Con la salida de cada paso del encoder. Cada comparación (la función de atención) da un puntaje; los puntajes pasan por una softmax, que da los pesos, y con ellos se arma un vector, la suma ponderada de los estados del encoder, que el decoder usa para generar la palabra.
3. No: son valores sueltos (9, 1, 0,5…). La softmax los convierte en una distribución de probabilidad.
4. Porque cruza de un bloque al otro: el decoder mira lo que pasó en el encoder.
5. Dot product: h_tᵀ s_k; bilineal: h_tᵀ W s_k; MLP: w₂ᵀ tanh(W₁[h_t, s_k]). La bilineal y el MLP tienen parámetros (W, W₁ y w₂). El dot product no tiene, y es el más usado.
6. Sin atención: RNN/CNN, RNN/CNN y un vector fijo. Con atención: RNN/CNN, RNN/CNN y atención. Transformer: atención en los tres.
7. Lo nuevo es la multi-head attention: la self-attention normal, la enmascarada y la cruzada. Ya se conocían las conexiones residuales (ResNet), la normalización, el feed forward (un MLP), la capa lineal y la softmax.
8. Porque le asignan a cada palabra un vector fijo, que no depende de la oración. "Banco" tiene el mismo vector en "voy al banco a retirar mi sueldo" (finanzas) y en "mañana te banco en el partido" (apoyo).
9. A "apple", porque lo que se come es la manzana; a "green" le presta poca. "Green", en cambio, sí le presta mucha a "apple", porque la describe.
10. La query es "¿cuál es el número de Fernando Silva?", las keys son los nombres y los values, los números. La query se compara con cada key: Salinas y Serrano reciben peso 0, y Silva, 1. Se multiplica cada value por su peso y se suma: 777. En la self-attention los pesos no son 0 o 1, sino valores como 0,7 o 0,2.
11. De multiplicar el embedding de cada token por tres matrices de pesos, W_Q, W_K y W_V, que se aprenden en el entrenamiento. Cada token queda con un modo query, uno key y uno value.
12. Al principio no lo sabe: con pesos aleatorios atiende a cualquier cosa, por ejemplo al EOS. Le va mal en la tarea, y el entrenamiento ajusta W_Q, W_K y W_V hasta que la query de "eating" se parece más a la key de "apple" que a la de "green".
13. softmax(QKᵀ/√d_k)·V. d_k es la dimensión de las keys (y de las queries). Se divide por su raíz para evitar valores demasiado grandes: el producto escalar crece con d_k, y con puntajes grandes la softmax se satura (todo 0 o 1) y los gradientes casi se anulan.
14. Es de T × T: un puntaje por cada par de tokens. El costo crece con el cuadrado del largo, y por eso hay un largo máximo de contexto.
15. Las dos miran toda la secuencia, hacia atrás y hacia adelante: en la self-attention, cada token les pregunta a todos. El decoder no puede, porque tiene que aprender a generar sin ver el futuro.
16. Se suma −∞ a los puntajes de las posiciones futuras antes de la softmax. Como e⁻∞ = 0, esas posiciones tienen peso 0, y las demás siguen sumando 1. Un 0 no alcanzaría, porque e⁰ = 1.
17. Que el decoder aprenda a generar: cada posición predice la siguiente solo con lo anterior. Si viera la oración completa, "estaría haciendo trampa".
18. La masked multi-head (self-)attention, que aprende a generar con lo ya generado, y la multi-head attention cruzada, que lo conecta con el encoder.
19. Para un RAG, un encoder (buenas representaciones); para generar, un decoder; para un seq2seq, la arquitectura completa. Pero los decoders entrenados con texto masivo superaron al encoder-decoder y al encoder en muchas tareas: GPT recibe y devuelve secuencias, y es solo un decoder.
20. Encoder-only: BERT, RoBERTa, ALBERT, ELECTRA y DeBERTa. Decoder-only: GPT-1 a GPT-4, LLaMA, PaLM y Claude. Encoder-decoder: T5 y BART.
21. Porque la self-attention procesa todos los tokens en paralelo y no sabe cuál va primero. Una RNN recibe las palabras de a una, así que el orden está implícito, a costa de ser lenta y difícil de paralelizar.
22. Predefinida (la función sinusoidal del Transformer original) o aprendida (vectores de posición entrenables). BERT y GPT-2 la aprenden, así que tienen un largo máximo: 512 en BETO y 256 en el GPT-2 del notebook.
23. Porque así como una CNN aplica varios filtros que detectan cosas distintas, cada cabeza hace su propia self-attention y puede atender a relaciones distintas. Las salidas se concatenan y pasan por una capa lineal.
24. Sumarle a la salida de un bloque su propia entrada, f(x) + x, como en ResNet. El Add & Norm es LayerNorm(x + Subcapa(x)).
25. Un MLP que se aplica a cada token. En un MoE se reemplaza por varios feed forwards (expertos) y un router que decide cuáles usar para cada token.
26. Las queries, del decoder; las keys y los values, de la salida del encoder.
27. La salida pasa por una capa lineal, que da los logits (un valor por palabra del vocabulario, antes de la softmax), y la softmax los convierte en probabilidades. Se elige el token, con argmax o muestreando, y se busca su palabra: el índice 5 es "am".
28. Un Transformer decoder-only, sin el encoder ni la atención cruzada, entrenado con muchos datos para predecir la palabra siguiente. *Generative Pre-trained Transformer*.
29. Un GPT es el modelo preentrenado, "un diamante en bruto", que responde en "modo Wikipedia". ChatGPT es ese modelo alineado para conversar: se modifican sus pesos con fine-tuning supervisado y RLHF.
30. El pre-training es entrenar desde cero con muchos datos no etiquetados hasta tener un modelo preentrenado. El post-training es ajustar ese modelo: alineación, fine-tuning.
31. Solo los que tienen los pesos disponibles, porque hay que modificarlos: GPT-2 sí, ChatGPT no. Destilar es hacerle muchas preguntas a otro modelo (como ChatGPT o Claude), juntar sus respuestas y usarlas para alinear el propio, que termina respondiendo como el otro.
32. Es un aprendizaje en el que el modelo genera sus propias etiquetas a partir de los datos, sin anotación humana. Con fotos de pájaros sin etiquetar, se rota cada una 0°, 90°, 180° y 270° (y = 0 a 3) y se entrena al modelo para predecir la rotación: para lograrlo, aprende cómo es un pájaro.
33. Una tarea que uno se inventa a propósito, cuya respuesta ya conoce, para que el modelo aprenda representaciones. Con imágenes: predecir la rotación, colorear una imagen en escala de grises y completar un parche. Con texto: MLM y CLM (y el NSP).
34. El MLM enmascara una palabra al azar y la predice mirando todo lo demás: necesita la self-attention normal, que ve todo con todo. El CLM predice la palabra siguiente con las anteriores: es lo que permite la masked self-attention del decoder.
35. MLM y NSP. En el NSP se le pasan dos oraciones y tiene que decir si la segunda sigue a la primera: "Me gustan las empanadas de carne" y "El mejor equipo es el Barcelona" → *not next*.
36. Porque el tokenizador agrega [CLS] en la posición 0. `torch.no_grad()` evita calcular gradientes, porque solo se predice; `torch.topk` da los k logits más altos de cada máscara (las 5 palabras más probables), y `torch.argmax`, el índice de la más probable, que se usa para reconstruir la oración.
37. Porque entrenar un tokenizador desde cero es muy difícil: al equipo de Fernando no le funcionó bien ni con 160.000 frases en aimara. Los tokenizadores se entrenaron sobre todo con inglés, así que el español se divide en más pedazos y gasta más tokens.
38. Tokeniza todas las líneas, las concatena y las corta en bloques de 256 tokens. La attention mask le dice al modelo qué posiciones mirar (1) y cuáles son relleno (0); acá es todo 1, porque no hay padding.
39. Con `GPT2Config`: el vocabulario de GPT-2 (50.257), 256 posiciones, 512 de ancho, 8 capas y 8 cabezas. La matriz de embeddings tiene 50.257 × 512 ≈ 25,7 millones de parámetros, la mitad, y la LM head la reusa. Las 8 capas suman 25,2 millones.
40. Que la tarea es causal (predecir la palabra siguiente, para un decoder) y no masked language modeling (para un encoder).
41. e⁴·⁶³ ≈ 103. Es de entrenamiento: no hay una evaluación configurada, así que el `eval_dataset` no se usa.
42. Los saltos de línea se perdieron al dividir el texto con `split("\n")` y concatenar las líneas. Y solo vio Shakespeare: se preentrenó desde cero con ese texto y no tiene alineación, así que responde "como Shakespeare".

</details>
