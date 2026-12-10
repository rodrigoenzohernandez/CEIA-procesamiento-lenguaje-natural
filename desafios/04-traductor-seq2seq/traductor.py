"""Código compartido del desafío 4: el traductor inglés-español seq2seq de la clase 6, corregido.

Lo importan el notebook (desafio-4.ipynb) y el script de las corridas largas (corridas.py), así las dos partes
preparan los datos, entrenan y evalúan exactamente igual. Es el código del notebook de la clase con las
correcciones del README del desafío:
- el tokenizador de salida se entrena con <sos> y <eos> en cada oración, así los dos quedan en el vocabulario;
- las palabras fuera del vocabulario pasan a <unk> (oov_token) en vez de desaparecer;
- la loss es el promedio por palabra real (reduction='mean_with_sample_weight'), no diluida por el padding;
- los lotes agrupan oraciones de largo parecido y se rellenan solo hasta la más larga del lote; al traducir, cada
  oración lleva RELLENO ceros adelante, el relleno típico del train (ver greedy);
- la dimensión del embedding del decoder es un parámetro aparte de las unidades de las LSTM;
- además del accuracy con teacher forcing, se mide BLEU traduciendo la validación con greedy.
"""
import os
import time
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from keras.utils import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer, text_to_word_sequence  # el Tokenizer de la clase (legacy)
import sacrebleu

DATOS = Path(os.environ.get('PLN_DATOS', Path.home() / '.keras' / 'datasets'))  # fuera del repo
URL_DATASET = 'http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip'
ID_GLOVE = '1KY6avD5I1eI2dxQzMkR3WExwKwRq2g94'  # gloveembedding.pkl del notebook de la clase (Google Drive)
FILTROS_ES = '!"#$%&()*+,-./:;=¿¡?@[\\]^_`{|}~\t\n'  # los de Keras sin < ni > (por <sos> y <eos>) y con ¿ y ¡
SEMILLA = 40

# Frases fijas para comparar todas las configuraciones: 7 de validación (las 5 primeras son las que salieron
# en clase) y 5 nuevas, que no están en el dataset. (inglés, referencia del dataset o None)
FRASES = [
    ("Tom doesn't do drugs.", 'Tom no consume drogas.'),
    ('Do whatever he tells you.', 'Haz lo que te diga.'),
    ('My brother became a cook.', 'Mi hermano se ha vuelto un gallito.'),
    ("Don't you have anything better to do?", '¿No tiene nada mejor que hacer?'),
    ('People make mistakes in a situation like this.', 'En una situación así se cometen errores.'),
    ('I want to talk to Tom before I make up my mind.', 'Quiero hablar con Tom antes de tomar una decisión.'),
    ("Tom thought that Mary wanted him to kiss her, but he wasn't sure, so he didn't.",
     'Tom pensó que Mary quería que la besara, pero él no estaba seguro, así que no lo hizo.'),
    ('My mother says hi.', None),
    ('I love learning languages.', None),
    ('I think it is going to rain tomorrow.', None),
    ('We need to buy bread and milk before the store closes.', None),
    ('When I was a child, I used to play in the park with my brother every afternoon.', None),
]
TRAMOS = [(1, 4), (5, 8), (9, 12), (13, 99)]  # largo de la oración en inglés, en palabras
# Ceros 'pre' que recibe el encoder al traducir: la mediana del relleno de las oraciones de train (ver greedy).
RELLENO = 3


# ------------------------------------------------------------------------------------------------- datos
def cargar_lineas():
    """Los 118.964 pares de spa.txt mezclados con la semilla 40, como en el notebook de la clase."""
    carpeta = keras.utils.get_file('spa-eng.zip', origin=URL_DATASET, extract=True, cache_dir=DATOS.parent,
                                   cache_subdir=DATOS.name)
    lineas = (Path(carpeta) / 'spa-eng' / 'spa.txt').read_text(encoding='utf-8').split('\n')[:-1]
    np.random.RandomState(SEMILLA).shuffle(lineas)  # igual que np.random.seed(40) + np.random.shuffle
    return lineas


def pares(lineas):
    """Líneas 'inglés\\tespañol' → (lista de oraciones en inglés, lista de oraciones en español)."""
    en, es = zip(*(l.rstrip().split('\t')[:2] for l in lineas))
    return list(en), list(es)


def separar(lineas):
    """Validación fija para todas las corridas: la de la clase (las líneas 8.500 a 9.999) más las 3.500 últimas.

    El train son las demás líneas, en orden (las primeras 8.500 son las de la clase), sin los pares cuyo inglés
    también está en validación: el dataset repite oraciones con otra traducción, y con todos los datos casi un
    cuarto de la validación aparecería en el train.
    """
    val = lineas[8500:10000] + lineas[-3500:]
    en_val = {l.split('\t')[0] for l in val}
    train = [l for l in lineas[:8500] + lineas[10000:-3500] if l.split('\t')[0] not in en_val]
    return pares(train), pares(val)


def normalizar(texto):
    """Como ve el texto el tokenizador de salida: minúsculas, sin puntuación, palabras separadas por un espacio."""
    return ' '.join(text_to_word_sequence(texto, filters=FILTROS_ES))


def tokenizadores(en, es, vocab=8000):
    """Tokenizadores de entrada y de salida, entrenados solo con el train, con <unk> y con <sos>/<eos>."""
    tok_in = Tokenizer(num_words=vocab, oov_token='<unk>')
    tok_in.fit_on_texts(en)
    tok_out = Tokenizer(num_words=vocab, oov_token='<unk>', filters=FILTROS_ES)
    tok_out.fit_on_texts([f'<sos> {t} <eos>' for t in es])  # <sos> y <eos> en cada oración: índices 2 y 3
    return tok_in, tok_out


def secuencias(tok_in, tok_out, en, es):
    """Las tres secuencias de la clase: entrada del encoder, entrada del decoder (<sos> …) y target (… <eos>)."""
    return (tok_in.texts_to_sequences(en),
            tok_out.texts_to_sequences([f'<sos> {t}' for t in es]),
            tok_out.texts_to_sequences([f'{t} <eos>' for t in es]))


def pares_de_config(cfg, en_pool, es_pool):
    """Los pares de train de una configuración: los primeros n del train y, con max_palabras, solo los cortos."""
    en, es = en_pool[:cfg['n']], es_pool[:cfg['n']]
    if cfg.get('max_palabras'):
        cortas = [i for i in range(len(en)) if max(len(en[i].split()), len(es[i].split())) <= cfg['max_palabras']]
        en, es = [en[i] for i in cortas], [es[i] for i in cortas]
    return en, es


def tamano_vocab(tok):
    """Filas de la capa Embedding / salidas de la Dense: índices 1 … num_words − 1, más el 0 del padding."""
    return min(tok.num_words, len(tok.word_index) + 1)


def lotes(enc, dec_in, dec_out, batch=64, mezclar=False, semilla=SEMILLA):
    """tf.data con lotes de oraciones de largo parecido, rellenados solo hasta la más larga de cada lote.

    Igual que en la clase: padding 'pre' en el encoder, 'post' en el decoder y peso 0 en el padding. Para el
    train (mezclar=True), en cada época se mezclan las oraciones, se ordenan por largo dentro de grupos de 50
    lotes y se mezcla el orden de los lotes. La validación va ordenada por largo, sin mezclar.
    """
    matriz = tf.TensorSpec((None, None), tf.int32)
    firma = ((matriz, matriz), matriz, tf.TensorSpec((None, None), tf.float32))
    return tf.data.Dataset.from_generator(generador_lotes(enc, dec_in, dec_out, batch, mezclar, semilla),
                                          output_signature=firma).prefetch(tf.data.AUTOTUNE)


def generador_lotes(enc, dec_in, dec_out, batch=64, mezclar=False, semilla=SEMILLA):
    """La función que arma los lotes de `lotes` con NumPy (también la usa la versión en PyTorch).
    Cada llamada recorre una época: ((encoder, entrada del decoder), target, pesos)."""
    largos = np.array([len(s) for s in dec_out])
    rng = np.random.default_rng(semilla)

    def generador():
        idx = rng.permutation(len(largos)) if mezclar else np.arange(len(largos))
        grupo = batch * 50 if mezclar else len(idx)
        lista = []
        for k in range(0, len(idx), grupo):
            g = idx[k:k + grupo]
            g = g[np.argsort(largos[g], kind='stable')]
            lista += [g[j:j + batch] for j in range(0, len(g), batch)]
        if mezclar:
            rng.shuffle(lista)
        for b in lista:
            salida = pad_sequences([dec_out[i] for i in b], padding='post')
            yield ((pad_sequences([enc[i] for i in b]), pad_sequences([dec_in[i] for i in b], padding='post')),
                   salida, (salida != 0).astype('float32'))

    return generador


# ------------------------------------------------------------------------------------------------- GloVe
def cargar_glove():
    """GloVe del notebook de la clase: palabra → vector de 50 (es GloVe de Twitter, con 1,19 millones de palabras)."""
    ruta = DATOS / 'gloveembedding.pkl'
    if not ruta.exists():
        import gdown
        DATOS.mkdir(parents=True, exist_ok=True)
        gdown.download(id=ID_GLOVE, output=str(ruta), quiet=True)
    with open(ruta, 'rb') as f:  # un array estructurado de NumPy (campos 'word' y 'embedding')
        emb = pickle.load(f)
    return dict(zip(emb['word'], emb['embedding']))


URL_FASTTEXT = 'https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.{}.300.vec.gz'


def cargar_fasttext(idioma, palabras):
    """Vectores de fastText (Common Crawl, 300 dimensiones) de `palabras`, en 'en' o 'es'.

    Lee el .vec.gz (1,3 GB) en streaming, sin guardarlo, y se queda solo con las palabras pedidas. El archivo
    distingue mayúsculas y está ordenado por frecuencia: para cada palabra (en minúsculas, como las del
    tokenizador) se queda con la primera forma que aparece ('tom' toma el vector de 'Tom' si 'tom' es más rara).
    Guarda lo encontrado en DATOS/fasttext-<idioma>-<crc>.npz para no volver a leerlo.
    """
    import gzip
    import zlib
    import urllib.request
    palabras = sorted(set(palabras))
    ruta = DATOS / f'fasttext-{idioma}-{zlib.crc32(" ".join(palabras).encode()):08x}.npz'
    if ruta.exists():
        z = np.load(ruta)
        return dict(zip(z['palabras'].tolist(), z['vectores']))
    buscadas, encontradas = set(palabras), {}
    with urllib.request.urlopen(URL_FASTTEXT.format(idioma)) as r, gzip.open(r, 'rt', encoding='utf-8') as f:
        next(f)  # encabezado: cantidad de palabras y dimensión
        for linea in f:
            palabra, _, resto = linea.partition(' ')
            clave = palabra.lower()
            if clave in buscadas and clave not in encontradas:
                encontradas[clave] = np.array(resto.split(), dtype='float32')
                if len(encontradas) == len(buscadas):
                    break
    np.savez(ruta, palabras=np.array(list(encontradas)), vectores=np.stack(list(encontradas.values())))
    return encontradas


def matriz_embeddings(tok, vectores, dim):
    """Fila i = vector de la palabra de índice i; las que no tienen vector (y el padding) quedan en cero."""
    m = np.zeros((tamano_vocab(tok), dim), dtype='float32')
    for palabra, i in tok.word_index.items():
        if i < len(m) and palabra in vectores:
            m[i] = vectores[palabra]
    return m


# ------------------------------------------------------------------------------------------------- modelo
def construir_modelo(v_in, v_out, matriz_enc, unidades=256, dim_emb_dec=None, dropout=0.3, lr=5e-4,
                     largo_enc=None, largo_dec=None, loss_por_palabra=True, matriz_dec=None, entrenar_emb_dec=True):
    """El encoder-decoder de la clase. Por defecto, con las mismas capas e hiperparámetros.

    dim_emb_dec: dimensión del embedding del decoder (en la clase, igual a `unidades`).
    largo_enc / largo_dec: largos fijos de la clase; None acepta lotes de cualquier largo.
    loss_por_palabra: True promedia la entropía cruzada sobre las palabras reales; False es la de la clase,
        que divide por todas las posiciones, padding incluido.
    matriz_dec: embeddings preentrenados para el decoder (opcional); entrenar_emb_dec dice si se ajustan.
    """
    enc_in = keras.Input(shape=(largo_enc,), name='encoder_inputs')
    x = layers.Embedding(v_in, matriz_enc.shape[1], weights=[matriz_enc], trainable=False,
                         name='encoder_embedding')(enc_in)
    x = layers.Dropout(dropout, name='encoder_dropout')(x)
    _, h, c = layers.LSTM(unidades, return_state=True, name='encoder_lstm')(x)

    dec_in = keras.Input(shape=(largo_dec,), name='decoder_inputs')
    if matriz_dec is None:
        emb_dec = layers.Embedding(v_out, dim_emb_dec or unidades, name='decoder_embedding')
    else:
        emb_dec = layers.Embedding(v_out, matriz_dec.shape[1], weights=[matriz_dec], trainable=entrenar_emb_dec,
                                   name='decoder_embedding')
    y = layers.Dropout(dropout, name='decoder_dropout')(emb_dec(dec_in))
    y, _, _ = layers.LSTM(unidades, return_sequences=True, return_state=True, name='decoder_lstm')(
        y, initial_state=[h, c])
    y = layers.Dense(v_out, activation='softmax', name='decoder_dense')(y)

    model = keras.Model([enc_in, dec_in], y)
    reduccion = 'mean_with_sample_weight' if loss_por_palabra else 'sum_over_batch_size'
    model.compile(loss=keras.losses.SparseCategoricalCrossentropy(reduction=reduccion),
                  optimizer=keras.optimizers.Adam(learning_rate=lr), weighted_metrics=['accuracy'])
    return model


def parametros(model):
    """(total, entrenables) y el detalle por capa."""
    entrenables = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return model.count_params(), entrenables, {l.name: l.count_params() for l in model.layers if l.count_params()}


class Cronometro(keras.callbacks.Callback):
    """Guarda los segundos de cada época."""

    def on_train_begin(self, logs=None):
        self.segundos = []

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.segundos.append(time.perf_counter() - self.t0)


def entrenar(model, train_ds, val_ds, epocas=100, verbose=2):
    """Los callbacks de la clase: baja el learning rate a la mitad si la val_loss no mejora en 4 épocas y corta
    si no mejora en 6, quedándose con los pesos de la mejor época. Devuelve la historia con los segundos por época."""
    reloj = Cronometro()
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5, verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        reloj,
    ]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epocas, callbacks=callbacks, verbose=verbose)
    historia = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
    historia['segundos'] = reloj.segundos
    return historia


# ------------------------------------------------------------------------------------------------- evaluación
def evaluar_teacher_forcing(model, ds):
    """Entropía cruzada media por palabra real (nats), perplejidad y accuracy, con teacher forcing."""
    suma_ce = aciertos = palabras = 0.0
    for (e, di), y, w in ds:
        p = model((e, di), training=False)
        ce = keras.losses.sparse_categorical_crossentropy(y, p).numpy()
        w = w.numpy()
        suma_ce += float((ce * w).sum())
        aciertos += float(((np.argmax(p, axis=-1) == y.numpy()) * w).sum())
        palabras += float(w.sum())
    return {'ce': suma_ce / palabras, 'perplejidad': float(np.exp(suma_ce / palabras)), 'accuracy': aciertos / palabras}


def modelos_inferencia(model):
    """Encoder que devuelve (h, c) y decoder de un paso, con las capas entrenadas (como en la clase)."""
    enc_in = keras.Input(shape=(None,))
    _, h, c = model.get_layer('encoder_lstm')(model.get_layer('encoder_embedding')(enc_in))
    encoder = keras.Model(enc_in, [h, c])
    unidades = model.get_layer('decoder_lstm').units
    tok, h_in, c_in = keras.Input(shape=(1,)), keras.Input(shape=(unidades,)), keras.Input(shape=(unidades,))
    y, h2, c2 = model.get_layer('decoder_lstm')(model.get_layer('decoder_embedding')(tok), initial_state=[h_in, c_in])
    decoder = keras.Model([tok, h_in, c_in], [model.get_layer('decoder_dense')(y), h2, c2])
    return encoder, decoder


def grupos_por_largo(seqs, lote=500):
    """Índices de las oraciones agrupados por largo exacto, de a `lote`. Así todas reciben el mismo relleno y la
    traducción de una oración no depende de con cuáles se traduce (sin máscara, el relleno 'pre' cambia h y c)."""
    largos = np.array([len(s) for s in seqs])
    for largo in np.unique(largos):
        grupo = np.flatnonzero(largos == largo)
        for k in range(0, len(grupo), lote):
            yield grupo[k:k + lote]


def entrada_encoder(seqs, idx, largo_enc=None, relleno=RELLENO):
    """Las oraciones idx (todas del mismo largo) como matriz para el encoder, con `relleno` ceros adelante,
    o rellenas hasta largo_enc (la réplica, como la clase)."""
    return pad_sequences([seqs[i] for i in idx], maxlen=largo_enc or max(1, len(seqs[idx[0]]) + relleno))


def greedy(encoder, decoder, seqs, sos, eos, largo_max=60, lote=500, largo_enc=None, relleno=RELLENO):
    """Traducción greedy de muchas oraciones a la vez (lotes de oraciones del mismo largo).

    Es la misma cuenta que translate_sentence de la clase: en cada paso, la palabra más probable, hasta el <eos>.
    El relleno importa. En el train, los lotes se agrupan por el largo del target, y cada oración en inglés recibe
    tantos ceros adelante como palabras le faltan para igualar a la más larga del lote: la cantidad de ceros le
    dice al modelo cuánto más larga que el inglés es la traducción, y el modelo lo aprende. Al traducir, cada
    oración lleva `relleno` ceros adelante, la mediana del train. Con largo_enc, rellena hasta ese largo, como la
    clase (la réplica). Devuelve una lista de listas de índices, sin el <eos> ni el padding.
    """
    salida = [None] * len(seqs)
    for idx in grupos_por_largo(seqs, lote):
        h, c = encoder(entrada_encoder(seqs, idx, largo_enc, relleno), training=False)
        tok = np.full((len(idx), 1), sos)
        gen = np.zeros((len(idx), largo_max), dtype=int)
        vivas = np.ones(len(idx), dtype=bool)
        for t in range(largo_max):
            p, h, c = decoder([tf.constant(tok), h, c], training=False)  # Keras no acepta mezclar NumPy y tensores
            sig = np.argmax(p[:, 0, :], axis=-1)
            gen[:, t] = np.where(vivas, sig, 0)
            vivas &= sig != eos
            if not vivas.any():
                break
            tok = sig[:, None]
        for fila, i in zip(gen.tolist(), idx):
            fila = fila[:fila.index(eos)] if eos in fila else fila
            salida[i] = [t for t in fila if t]
    return salida


def a_texto(tok_out, seq):
    return ' '.join(tok_out.index_word[i] for i in seq)


def bleu(hipotesis, referencias):
    """BLEU de corpus (0 a 100) sobre textos ya normalizados (minúsculas y sin puntuación)."""
    return sacrebleu.corpus_bleu(hipotesis, [referencias], tokenize='none').score


def chrf(hipotesis, referencias):
    """chrF (0 a 100): F de n-gramas de caracteres. Da crédito parcial a diga/dijo, que BLEU cuenta como error."""
    return sacrebleu.corpus_chrf(hipotesis, [referencias]).score


def evaluar_traducciones(hipotesis, en, es):
    """BLEU y chrF de la validación completa y por largo de la oración en inglés; hipotesis y es como texto."""
    refs = [normalizar(t) for t in es]
    largos = np.array([len(s.split()) for s in en])
    res = {'bleu': bleu(hipotesis, refs), 'chrf': chrf(hipotesis, refs),
           'largo_hip_sobre_ref': sum(len(h.split()) for h in hipotesis) / sum(len(r.split()) for r in refs),
           'bleu_por_largo': {}, 'n_por_largo': {}}
    for a, b in TRAMOS:
        sel = np.flatnonzero((largos >= a) & (largos <= b))
        nombre = f'{a}+' if b == 99 else f'{a}-{b}'
        res['bleu_por_largo'][nombre] = bleu([hipotesis[i] for i in sel], [refs[i] for i in sel])
        res['n_por_largo'][nombre] = int(len(sel))
    return res
