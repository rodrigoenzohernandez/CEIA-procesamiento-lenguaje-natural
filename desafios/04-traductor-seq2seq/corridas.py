"""Corridas largas del desafío 4: entrena y evalúa cada configuración del traductor y guarda los resultados.

Todo el código de datos, modelo, entrenamiento y evaluación está en traductor.py, que también usa el notebook.

Uso (entorno ~/.venvs/pln-ceia: Python 3.12, TensorFlow 2.21, Keras 3.15, sacrebleu 2.6):
    python -I -u corridas.py                  # todas las configuraciones que falten, en orden
    python -I -u corridas.py u64 u512         # solo esas
    python -I -u corridas.py --reevaluar      # recalcula las traducciones con los pesos guardados, sin entrenar
    python -I -u corridas.py --smoke          # prueba de humo: 3.000 pares, 2 épocas

Después de cada configuración actualiza resultados.json, al lado del script (resultados_smoke.json con --smoke).
Si se corta, al relanzarlo saltea las que ya están en el archivo; para repetir una, borrarla de ahí. Los pesos
(.weights.h5) y las traducciones de la validación (.txt) quedan fuera del repo, en ~/.cache/pln-ceia/desafio-4/.
"""
import os
import sys
import json
import time
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
sys.path.insert(0, str(Path(__file__).resolve().parent))  # para importar traductor.py también con python -I

import numpy as np
import tensorflow as tf
import keras
from keras.utils import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

import traductor as T

SMOKE = '--smoke' in sys.argv
REEVALUAR = '--reevaluar' in sys.argv
PEDIDAS = [a for a in sys.argv[1:] if not a.startswith('--')]
SALIDA = Path(__file__).with_name('resultados_smoke.json' if SMOKE else 'resultados.json')
CACHE = Path.home() / '.cache' / 'pln-ceia' / ('desafio-4-smoke' if SMOKE else 'desafio-4')
CACHE.mkdir(parents=True, exist_ok=True)
EPOCAS = 2 if SMOKE else 100

# La configuración de la clase; cada corrida cambia una sola cosa. n=None es todo el train (112.214 pares).
BASE = dict(n=None, unidades=256, dim_emb_dec=256, dropout=0.3, lr=5e-4, vocab=8000, batch=64, max_palabras=None)
CONFIGS = {
    # Punto 1: más datos y secuencias más largas (la réplica es el notebook de la clase tal cual)
    'replica': None,
    'n8500': dict(BASE, n=8500),
    'n25k': dict(BASE, n=25000),
    'n50k': dict(BASE, n=50000),
    'completo': BASE,
    # Punto 3: unidades de las LSTM, con el embedding del decoder fijo en 256
    'u64': dict(BASE, unidades=64),
    'u128': dict(BASE, unidades=128),
    'u512': dict(BASE, unidades=512),
    # y los extremos con los datos de la clase, para ver cómo interactúan los datos y la capacidad
    'n8500_u64': dict(BASE, n=8500, unidades=64),
    'n8500_u512': dict(BASE, n=8500, unidades=512),
    # Punto 2: otros hiperparámetros, de a uno
    'lr1e-3': dict(BASE, lr=1e-3),
    'dropout0.1': dict(BASE, dropout=0.1),
    'vocab16k': dict(BASE, vocab=16000),
    # Punto 1: sin las oraciones largas en el train (hasta 10 palabras en los dos idiomas)
    'corto': dict(BASE, max_palabras=10),
    # Opcional: embeddings preentrenados de fastText (300, congelados) en el decoder, y en los dos idiomas
    'ft_dec': dict(BASE, emb_dec='fasttext'),
    'ft_ambos': dict(BASE, emb_enc='fasttext', emb_dec='fasttext'),
}

print(f'TensorFlow {tf.__version__} · Keras {keras.__version__} · '
      f'{"GPU" if tf.config.list_physical_devices("GPU") else "sin GPU: entrena en CPU"}'
      f'{" · prueba de humo" if SMOKE else ""}{" · reevaluación" if REEVALUAR else ""}', flush=True)
lineas = T.cargar_lineas()
(en_pool, es_pool), (en_val, es_val) = T.separar(lineas)
if SMOKE:
    en_val, es_val = en_val[:600], es_val[:600]
print(f'{len(lineas):,} pares: {len(en_pool):,} para train y {len(en_val):,} de validación', flush=True)
glove = None if REEVALUAR else T.cargar_glove()


def matriz_glove(tok_in):
    # Al reevaluar, los pesos del encoder (GloVe incluido) salen del archivo: alcanza con la forma.
    return np.zeros((T.tamano_vocab(tok_in), 50), 'float32') if REEVALUAR else T.matriz_embeddings(tok_in, glove, 50)


def matriz_fasttext(tok, idioma):
    """fastText para todo el vocabulario del tokenizador; las palabras sin vector quedan en cero."""
    if REEVALUAR:
        return np.zeros((T.tamano_vocab(tok), 300), 'float32')
    vectores = T.cargar_fasttext(idioma, [p for p in tok.word_index if p not in ('<unk>', '<sos>', '<eos>')])
    return T.matriz_embeddings(tok, vectores, 300)


def cobertura(matriz):
    """Fracción de las filas del vocabulario (sin el padding) que tienen vector."""
    return float((np.abs(matriz[1:]).sum(axis=1) > 0).mean())


def evaluar(nombre, model, tok_in, tok_out, val_ds, largo_max, en_tr, es_tr, largo_enc=None):
    """Métricas con teacher forcing y traducciones greedy de toda la validación, de 1.500 pares del train
    (para ver cuánto memoriza) y de las frases fijas."""
    r = {'val': T.evaluar_teacher_forcing(model, val_ds)}
    encoder, decoder = T.modelos_inferencia(model)
    sos, eos = tok_out.word_index['<sos>'], tok_out.word_index['<eos>']
    traducir = lambda en: [T.a_texto(tok_out, s) for s in T.greedy(encoder, decoder, tok_in.texts_to_sequences(en),
                                                                  sos, eos, largo_max, largo_enc=largo_enc)]
    t0 = time.perf_counter()
    hip = traducir(en_val)
    r['traduccion'] = T.evaluar_traducciones(hip, en_val, es_val)
    r['traduccion']['bleu_clase'] = T.bleu(hip[:1500], [T.normalizar(t) for t in es_val[:1500]])
    r['traduccion']['segundos'] = time.perf_counter() - t0
    r['traduccion']['bleu_train'] = T.bleu(traducir(en_tr[:1500]), [T.normalizar(t) for t in es_tr[:1500]])
    (CACHE / f'{nombre}.txt').write_text('\n'.join(hip) + '\n', encoding='utf-8')
    r['frases'] = dict(zip([f for f, _ in T.FRASES], traducir([f for f, _ in T.FRASES])))
    return r


def preparar_replica():
    """El notebook de la clase tal cual: los primeros 10.000 pares, el 15 % final para validación, los
    tokenizadores sin <unk> (y con <sos> contado una vez), relleno fijo y la loss que divide por todas las posiciones."""
    n = 3000 if SMOKE else 10000
    en, es = T.pares(lineas[:n])
    out_t, out_i = [t + ' <eos>' for t in es], ['<sos> ' + t for t in es]
    tok_in = Tokenizer(num_words=8000)
    tok_in.fit_on_texts(en)
    tok_out = Tokenizer(num_words=8000, filters=T.FILTROS_ES)
    tok_out.fit_on_texts(['<sos>', '<eos>'] + out_t)
    enc, dec_out, dec_in = (tok_in.texts_to_sequences(en), tok_out.texts_to_sequences(out_t),
                            tok_out.texts_to_sequences(out_i))
    l_in, l_out = max(map(len, enc)), max(map(len, dec_out))
    E = pad_sequences(enc, maxlen=l_in)
    DI = pad_sequences(dec_in, maxlen=l_out, padding='post', truncating='post')
    DO = pad_sequences(dec_out, maxlen=l_out, padding='post', truncating='post')
    corte = int(n * 0.85)

    def make_dataset(e, di, do, shuffle=False):  # la de la clase
        ds = tf.data.Dataset.from_tensor_slices(((e.astype(np.int32), di.astype(np.int32)), do.astype(np.int32),
                                                 (do != 0).astype(np.float32)))
        if shuffle:
            ds = ds.shuffle(len(e), seed=40, reshuffle_each_iteration=True)
        return ds.batch(64).prefetch(tf.data.AUTOTUNE)

    v_in, v_out = T.tamano_vocab(tok_in), T.tamano_vocab(tok_out)
    model = T.construir_modelo(v_in, v_out, matriz_glove(tok_in), largo_enc=l_in, largo_dec=l_out,
                               loss_por_palabra=False)
    info = {'config': 'notebook de la clase', 'pares_train': corte, 'pares_val': n - corte,
            'v_in': v_in, 'v_out': v_out, 'vocab_en': len(tok_in.word_index), 'vocab_es': len(tok_out.word_index),
            'largo_max_en': l_in, 'largo_max_es': l_out, 'indice_sos': tok_out.word_index['<sos>']}
    datos = dict(train_ds=make_dataset(E[:corte], DI[:corte], DO[:corte], shuffle=True),
                 val_ds=make_dataset(E[corte:], DI[corte:], DO[corte:]))
    return model, datos, info, dict(tok_in=tok_in, tok_out=tok_out, largo_max=l_out, en_tr=en, es_tr=es, largo_enc=l_in)


def preparar(cfg):
    en, es = T.pares_de_config(cfg, en_pool, es_pool)
    if SMOKE:
        en, es = en[:3000], es[:3000]
    tok_in, tok_out = T.tokenizadores(en, es, cfg['vocab'])
    enc, dec_in, dec_out = T.secuencias(tok_in, tok_out, en, es)
    enc_v, dec_in_v, dec_out_v = T.secuencias(tok_in, tok_out, en_val, es_val)
    v_in, v_out = T.tamano_vocab(tok_in), T.tamano_vocab(tok_out)
    largo_max = max(map(len, dec_out))
    unk = lambda seqs: sum(s.count(1) for s in seqs) / sum(map(len, seqs))  # el índice 1 es <unk>
    info = {'config': cfg, 'pares_train': len(en), 'pares_val': len(en_val), 'v_in': v_in, 'v_out': v_out,
            'vocab_en': len(tok_in.word_index) - 1, 'vocab_es': len(tok_out.word_index) - 3,  # sin <unk>, <sos>, <eos>
            'largo_max_en': max(map(len, enc)), 'largo_max_es': largo_max,
            'largo_medio_es': float(np.mean([len(s) for s in dec_out])),
            'unk_train_en': unk(enc), 'unk_train_es': unk(dec_out), 'unk_val_en': unk(enc_v), 'unk_val_es': unk(dec_out_v)}
    matriz_enc = matriz_fasttext(tok_in, 'en') if cfg.get('emb_enc') == 'fasttext' else matriz_glove(tok_in)
    matriz_dec = matriz_fasttext(tok_out, 'es') if cfg.get('emb_dec') == 'fasttext' else None
    info['cobertura_enc'] = cobertura(matriz_enc)
    if matriz_dec is not None:
        info['cobertura_dec'] = cobertura(matriz_dec)
    model = T.construir_modelo(v_in, v_out, matriz_enc, unidades=cfg['unidades'], dim_emb_dec=cfg['dim_emb_dec'],
                               dropout=cfg['dropout'], lr=cfg['lr'], matriz_dec=matriz_dec, entrenar_emb_dec=False)
    datos = dict(train_ds=T.lotes(enc, dec_in, dec_out, cfg['batch'], mezclar=True),
                 val_ds=T.lotes(enc_v, dec_in_v, dec_out_v, cfg['batch']))
    return model, datos, info, dict(tok_in=tok_in, tok_out=tok_out, largo_max=largo_max, en_tr=en, es_tr=es)


def guardar(guardado):
    tmp = SALIDA.with_suffix('.tmp')
    tmp.write_text(json.dumps(guardado, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(SALIDA)  # reemplazo atómico: si se corta mientras escribe, queda el archivo anterior entero


def resumen(nombre, r):
    tr = r['traduccion']
    print(f'→ {nombre}: mejor época {r["mejor_epoca"]} de {r["epocas"]} · {r["minutos_entrenamiento"]:.1f} min · '
          f'perplejidad {r["val"]["perplejidad"]:.2f} · accuracy {r["val"]["accuracy"]:.3f} · '
          f'BLEU {tr["bleu"]:.2f} (clase {tr["bleu_clase"]:.2f}, train {tr["bleu_train"]:.2f}) · chrF {tr["chrf"]:.1f}', flush=True)
    for frase, traduccion in r['frases'].items():
        print(f'   {frase} → {traduccion}', flush=True)


guardado = json.loads(SALIDA.read_text(encoding='utf-8')) if SALIDA.exists() else {}
for nombre, cfg in CONFIGS.items():
    if PEDIDAS and nombre not in PEDIDAS:
        continue
    if (nombre in guardado) != REEVALUAR:  # al entrenar, saltea las hechas; al reevaluar, las que faltan
        print(f'{nombre}: {"ya está" if nombre in guardado else "no está"} en {SALIDA.name}, la salteo', flush=True)
        continue
    print(f'\n=== {nombre}: {cfg or "el notebook de la clase"}', flush=True)
    keras.utils.set_random_seed(T.SEMILLA)
    t0 = time.perf_counter()
    model, datos, info, ev = preparar_replica() if cfg is None else preparar(cfg)
    pesos = CACHE / f'{nombre}.weights.h5'
    if REEVALUAR:
        model.load_weights(pesos)
        guardado[nombre].update(evaluar(nombre, model, val_ds=datos['val_ds'], **ev))
    else:
        historia = T.entrenar(model, datos['train_ds'], datos['val_ds'], EPOCAS)
        model.save_weights(pesos)
        total, entrenables, por_capa = T.parametros(model)
        val_loss = historia['val_loss']
        guardado[nombre] = {**info, 'parametros': total, 'entrenables': entrenables, 'parametros_por_capa': por_capa,
                            'mejor_epoca': int(np.argmin(val_loss)) + 1, 'epocas': len(val_loss),
                            'minutos_entrenamiento': sum(historia['segundos']) / 60,
                            **evaluar(nombre, model, val_ds=datos['val_ds'], **ev), 'historia': historia,
                            'minutos_total': (time.perf_counter() - t0) / 60}
    resumen(nombre, guardado[nombre])
    guardar(guardado)
    keras.backend.clear_session()

print('\nListo.', flush=True)
