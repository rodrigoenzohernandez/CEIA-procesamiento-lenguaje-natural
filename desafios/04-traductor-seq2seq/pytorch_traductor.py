"""Opcional del desafío 4: el mismo traductor en PyTorch, para compararlo con el de Keras.

Usa los mismos datos, tokenizadores, lotes, matriz de GloVe e hiperparámetros que la configuración `completo`
de corridas.py (todo el train, 256 unidades, embedding del decoder de 256, dropout de 0,3, Adam con 5 × 10⁻⁴,
batch de 64), la misma inicialización que Keras y los mismos callbacks, escritos a mano. Entrena en la GPU de
la Mac (MPS) si está, o en CUDA, o en CPU.

Uso (entorno ~/.venvs/pln-ceia, con torch 2.15):
    python -I -u pytorch_traductor.py            # ~15 min con MPS en una M3 Pro
    python -I -u pytorch_traductor.py --smoke    # prueba de humo: 3.000 pares, 2 épocas

Guarda resultados_pytorch.json al lado del script (con las mismas claves que resultados.json) y los pesos en
~/.cache/pln-ceia/desafio-4/pytorch.pt.
"""
import os
import sys
import json
import time
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn

import traductor as T

SMOKE = '--smoke' in sys.argv
SALIDA = Path(__file__).with_name('resultados_pytorch_smoke.json' if SMOKE else 'resultados_pytorch.json')
CACHE = Path.home() / '.cache' / 'pln-ceia' / ('desafio-4-smoke' if SMOKE else 'desafio-4')
DISPOSITIVO = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
CFG = dict(n=None, unidades=256, dim_emb_dec=256, dropout=0.3, lr=5e-4, vocab=8000, batch=64, max_palabras=None)


class Traductor(nn.Module):
    """El encoder-decoder de la clase. La softmax de la Dense va dentro de la loss (CrossEntropyLoss)."""

    def __init__(self, matriz_enc, v_out, unidades=256, dim_emb_dec=256, dropout=0.3):
        super().__init__()
        self.emb_enc = nn.Embedding.from_pretrained(torch.tensor(matriz_enc), freeze=True)  # GloVe congelado
        self.lstm_enc = nn.LSTM(matriz_enc.shape[1], unidades, batch_first=True)
        self.emb_dec = nn.Embedding(v_out, dim_emb_dec)
        self.lstm_dec = nn.LSTM(dim_emb_dec, unidades, batch_first=True)
        self.salida = nn.Linear(unidades, v_out)
        self.dropout = nn.Dropout(dropout)
        self.inicializar_como_keras()

    def inicializar_como_keras(self):
        """Los inicializadores por defecto de Keras: uniforme ±0,05 en el Embedding, Glorot en las entradas,
        ortogonal en la recurrencia, sesgos en cero salvo el de la compuerta de olvido, en 1 (unit_forget_bias).
        PyTorch y Keras ordenan las compuertas igual (entrada, olvido, celda, salida)."""
        nn.init.uniform_(self.emb_dec.weight, -0.05, 0.05)
        for lstm in (self.lstm_enc, self.lstm_dec):
            u = lstm.hidden_size
            nn.init.xavier_uniform_(lstm.weight_ih_l0)
            nn.init.orthogonal_(lstm.weight_hh_l0)
            nn.init.zeros_(lstm.bias_ih_l0)
            nn.init.zeros_(lstm.bias_hh_l0)  # PyTorch suma dos sesgos; Keras tiene uno
            with torch.no_grad():
                lstm.bias_ih_l0[u:2 * u] = 1.0
        nn.init.xavier_uniform_(self.salida.weight)
        nn.init.zeros_(self.salida.bias)

    def codificar(self, x):
        _, (h, c) = self.lstm_enc(self.dropout(self.emb_enc(x)))
        return h, c

    def decodificar(self, y, estado):
        out, estado = self.lstm_dec(self.dropout(self.emb_dec(y)), estado)
        return self.salida(out), estado

    def forward(self, x, y):
        return self.decodificar(y, self.codificar(x))[0]


def tensor(a):
    return torch.as_tensor(np.asarray(a, dtype=np.int64), device=DISPOSITIVO)


def pasar(model, generador, perdida, optimizador=None):
    """Una pasada por los lotes: entrena si hay optimizador. Devuelve la entropía cruzada y el accuracy por palabra."""
    model.train(optimizador is not None)
    suma_ce = aciertos = palabras = 0.0
    with torch.set_grad_enabled(optimizador is not None):
        for (e, di), y, _ in generador():
            y = tensor(y)
            logits = model(tensor(e), tensor(di))
            loss = perdida(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))  # promedio sobre las palabras reales
            if optimizador is not None:
                optimizador.zero_grad()
                loss.backward()
                optimizador.step()
            n = float((y != 0).sum())
            suma_ce += float(loss) * n
            aciertos += float(((logits.argmax(-1) == y) & (y != 0)).sum())
            palabras += n
    return suma_ce / palabras, aciertos / palabras


def entrenar(model, gen_train, gen_val, epocas=100):
    """Los callbacks de la clase: ReduceLROnPlateau(factor 0,5, paciencia 4, min_delta 1e-4, mínimo 1e-5) y
    EarlyStopping(paciencia 6), quedándose con los pesos de la mejor época, como en Keras."""
    optimizador = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=CFG['lr'], eps=1e-7)
    perdida = nn.CrossEntropyLoss(ignore_index=0)
    historia = {k: [] for k in ('loss', 'accuracy', 'val_loss', 'val_accuracy', 'learning_rate', 'segundos')}
    mejor, mejor_lr, espera_es, espera_lr, mejores_pesos = np.inf, np.inf, 0, 0, None
    for epoca in range(epocas):
        t0 = time.perf_counter()
        lr = optimizador.param_groups[0]['lr']
        loss, acc = pasar(model, gen_train, perdida, optimizador)
        val_loss, val_acc = pasar(model, gen_val, perdida)
        for k, v in zip(historia, (loss, acc, val_loss, val_acc, lr, time.perf_counter() - t0)):
            historia[k].append(v)
        print(f'Epoch {epoca + 1}: {historia["segundos"][-1]:.0f}s - accuracy: {acc:.4f} - loss: {loss:.4f} - '
              f'val_accuracy: {val_acc:.4f} - val_loss: {val_loss:.4f} - learning_rate: {lr:.4e}', flush=True)
        if val_loss < mejor:
            mejor, espera_es = val_loss, 0
            mejores_pesos = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            espera_es += 1
        if val_loss < mejor_lr - 1e-4:
            mejor_lr, espera_lr = val_loss, 0
        else:
            espera_lr += 1
            if espera_lr >= 4 and lr > 1e-5:
                for g in optimizador.param_groups:
                    g['lr'] = max(lr * 0.5, 1e-5)
                espera_lr = 0
                print(f'Epoch {epoca + 1}: reduciendo el learning rate a {optimizador.param_groups[0]["lr"]:.4e}', flush=True)
        if espera_es >= 6:
            print(f'Epoch {epoca + 1}: early stopping', flush=True)
            break
    model.load_state_dict(mejores_pesos)
    print(f'Restaurando los pesos de la mejor época: {int(np.argmin(historia["val_loss"])) + 1}', flush=True)
    return historia


@torch.no_grad()
def greedy(model, seqs, sos, eos, largo_max=60, lote=500):
    """Lo mismo que T.greedy: lotes de oraciones del mismo largo, con T.RELLENO ceros adelante, y en cada paso
    la palabra más probable."""
    model.eval()
    salida = [None] * len(seqs)
    for idx in T.grupos_por_largo(seqs, lote):
        estado = model.codificar(tensor(T.entrada_encoder(seqs, idx)))
        tok = torch.full((len(idx), 1), sos, device=DISPOSITIVO)
        gen = []
        for _ in range(largo_max):
            logits, estado = model.decodificar(tok, estado)
            tok = logits[:, -1].argmax(-1, keepdim=True)
            gen.append(tok)
            if bool((torch.cat(gen, 1) == eos).any(1).all()):
                break
        for fila, i in zip(torch.cat(gen, 1).tolist(), idx):
            fila = fila[:fila.index(eos)] if eos in fila else fila
            salida[i] = [t for t in fila if t]
    return salida


if __name__ == '__main__':
    torch.manual_seed(T.SEMILLA)
    print(f'PyTorch {torch.__version__} · dispositivo: {DISPOSITIVO}{" · prueba de humo" if SMOKE else ""}', flush=True)
    (en_pool, es_pool), (en_val, es_val) = T.separar(T.cargar_lineas())
    en, es = T.pares_de_config(CFG, en_pool, es_pool)
    if SMOKE:
        en, es, en_val, es_val = en[:3000], es[:3000], en_val[:600], es_val[:600]
    tok_in, tok_out = T.tokenizadores(en, es, CFG['vocab'])
    enc, dec_in, dec_out = T.secuencias(tok_in, tok_out, en, es)
    val = T.secuencias(tok_in, tok_out, en_val, es_val)
    v_out = T.tamano_vocab(tok_out)
    largo_max = max(map(len, dec_out))
    model = Traductor(T.matriz_embeddings(tok_in, T.cargar_glove(), 50), v_out, CFG['unidades'], CFG['dim_emb_dec'],
                      CFG['dropout']).to(DISPOSITIVO)
    entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f'{total:,} parámetros ({entrenables:,} entrenables) · {len(en):,} pares de train', flush=True)

    historia = entrenar(model, T.generador_lotes(enc, dec_in, dec_out, CFG['batch'], mezclar=True),
                        T.generador_lotes(*val, CFG['batch']), 2 if SMOKE else 100)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CACHE / 'pytorch.pt')

    ce, acc = pasar(model, T.generador_lotes(*val, CFG['batch']), nn.CrossEntropyLoss(ignore_index=0))
    sos, eos = tok_out.word_index['<sos>'], tok_out.word_index['<eos>']
    traducir = lambda frases: [T.a_texto(tok_out, s) for s in greedy(model, tok_in.texts_to_sequences(frases), sos, eos, largo_max)]
    t0 = time.perf_counter()
    hip = traducir(en_val)
    traduccion = T.evaluar_traducciones(hip, en_val, es_val)
    traduccion['bleu_clase'] = T.bleu(hip[:1500], [T.normalizar(t) for t in es_val[:1500]])
    traduccion['segundos'] = time.perf_counter() - t0
    traduccion['bleu_train'] = T.bleu(traducir(en[:1500]), [T.normalizar(t) for t in es[:1500]])
    (CACHE / 'pytorch.txt').write_text('\n'.join(hip) + '\n', encoding='utf-8')
    resultado = {'config': CFG, 'dispositivo': str(DISPOSITIVO), 'pares_train': len(en), 'pares_val': len(en_val),
                 'parametros': total, 'entrenables': entrenables,
                 'parametros_por_capa': {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()
                                         if sum(p.numel() for p in m.parameters())},
                 'mejor_epoca': int(np.argmin(historia['val_loss'])) + 1, 'epocas': len(historia['val_loss']),
                 'minutos_entrenamiento': sum(historia['segundos']) / 60,
                 'val': {'ce': ce, 'perplejidad': float(np.exp(ce)), 'accuracy': acc}, 'traduccion': traduccion,
                 'frases': dict(zip([f for f, _ in T.FRASES], traducir([f for f, _ in T.FRASES]))), 'historia': historia}
    SALIDA.write_text(json.dumps(resultado, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'→ pytorch: mejor época {resultado["mejor_epoca"]} de {resultado["epocas"]} · '
          f'{resultado["minutos_entrenamiento"]:.1f} min · perplejidad {np.exp(ce):.2f} · accuracy {acc:.3f} · '
          f'BLEU {traduccion["bleu"]:.2f} (clase {traduccion["bleu_clase"]:.2f}, train {traduccion["bleu_train"]:.2f}) · '
          f'chrF {traduccion["chrf"]:.1f}', flush=True)
    for frase, traduccion_frase in resultado['frases'].items():
        print(f'   {frase} → {traduccion_frase}', flush=True)
