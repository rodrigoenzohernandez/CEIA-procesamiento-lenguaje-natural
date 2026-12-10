# Red conceptual — Clase 7: Transformers

Complemento del [resumen](resumen.md). Primero hay una vista general de toda la clase y después un mapa por bloque de temas, en el orden en que se dieron. Los números de sección (§) remiten al resumen.

**Cómo leerla**
- Cada flecha forma una frase: *Atención cruzada → dentro de una misma secuencia es la → Self-attention*. Una flecha sin texto quiere decir "incluye".
- Las flechas punteadas unen conceptos de temas distintos.
- Colores: azul = tema · verde = librería, función, dataset o herramienta · amarillo = dato para memorizar · gris punteado = concepto que se desarrolla en otro mapa o en otra clase.

> Todo el contenido sale de la clase. La organización y las frases de las flechas son propias.

## Vista general

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    S2S["Seq2seq · clase 6<br>encoder → vector fijo → decoder"]
    ATT["① Atención cruzada<br>puntajes → softmax → suma ponderada"]
    SA["② Self-attention<br>query, key y value · máscara del futuro"]
    ENC["③ El encoder por dentro<br>posición · multi-head · Add & Norm · feed forward"]
    DEC["④ Decoder, salida y familias<br>atención cruzada · MoE · softmax · BERT, GPT, T5"]
    LLM["⑤ Cómo se entrena un LLM<br>pre-training · post-training · MLM y CLM"]
    NB1["⑥ Notebook de BETO<br>completar las máscaras"]
    NB2["⑦ Notebook de GPT-2<br>preentrenar desde cero"]
    C8["Post-training · clase 8<br>prompts · RAG · fine-tuning"]

    S2S -->|su cuello de botella se resuelve con la| ATT
    ATT -->|dentro de una misma secuencia es la| SA
    SA -->|sin máscara es el corazón del| ENC
    SA -->|enmascarada va en el| DEC
    ENC -->|le pasa las keys y los values al| DEC
    DEC -->|solo y con muchos datos es un GPT| LLM
    LLM -->|el MLM de BERT se prueba en el| NB1
    LLM -->|el CLM de GPT se practica en el| NB2
    NB2 -->|para que responda hace falta el| C8

    classDef tema fill:#dbeafe,stroke:#1e40af,color:#0b1b3f
    classDef puente fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class ATT,SA,ENC,DEC,LLM,NB1,NB2 tema
    class S2S,C8 puente
```

## 1. De seq2seq a la atención (§0 a §3)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    S2S["Seq2seq · clase 6<br>el encoder resume la entrada en un vector"] -->|ese vector es un| CB["Cuello de botella<br>Hola, me llamo Fernando: bien<br>un párrafo en 10 números: mal"]
    CB -->|se evita con la| CA["Atención cruzada<br>el decoder mira todas las salidas del encoder,<br>no solo la última"]
    CA -->|en cada paso compara h_t con cada s_k usando una| FUN["Función de atención"]
    FUN --> DOT["Dot product: hᵀs<br>la más usada · np.dot"]
    FUN --> BIL["Bilineal: hᵀWs"]
    FUN --> MLP["MLP: w₂ᵀ tanh(W₁[h, s])<br>una mini red neuronal"]
    FUN -->|da| SC["Puntajes: 9, 1, 0,5, 0,5, 0,5, 3<br>no son probabilidades"]
    SC -->|pasan por una| SM["Softmax<br>el 9 pasa a ser, digamos, 0,70"]
    SM -->|pesa las salidas del encoder y arma el| CTX["Vector de contexto<br>el vector verde"]
    CTX -->|con él el decoder genera la| SIG["Palabra siguiente<br>I → saw → a → cat … → EOS"]
    CA -->|si el encoder, el decoder y el puente son atención| TRF["Transformer<br>sin RNN ni CNN"]
    TRF -->|lo nuevo es la| MHA["Multi-head attention<br>normal y enmascarada"]
    TRF -->|lo que ya se conocía| CON["Conexión residual · normalización<br>feed forward · linear · softmax"]

    classDef tema fill:#dbeafe,stroke:#1e40af,color:#0b1b3f
    classDef dato fill:#fef9c3,stroke:#a16207,color:#3b2405
    classDef puente fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class CB,CA,FUN,SM,CTX,SIG,TRF,MHA,CON tema
    class DOT,BIL,MLP,SC dato
    class S2S puente
```

## 2. Self-attention: query, key y value (§4 a §7)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    EST["Embeddings · clases 2 y 5<br>bag of words · Word2Vec · GloVe"] -->|no son contextuales| BAN["voy al banco a retirar mi sueldo<br>mañana te banco en el partido<br>el mismo vector para banco"]
    BAN -->|se resuelve con la| SA["Self-attention<br>cada token atiende a los de su oración"]
    SA -->|da un| CTX["Embedding contextual<br>se adecua poco a poco al contexto"]
    APP["She is eating a green apple<br>eating → apple: alta · eating → green: baja"] -.->|es un ejemplo de| SA
    SA -->|se calcula con| QKV["Query · key · value<br>lo que busca · lo que ofrece · la información"]
    GUIA["Guía telefónica<br>¿número de Fernando Silva?<br>pesos 0, 0, 1 → 777"] -.->|es la analogía de| QKV
    W["W_Q · W_K · W_V<br>matrices de pesos que se aprenden"] -->|por el embedding dan| QKV
    QKV -->|en una fórmula| FOR["softmax(QKᵀ / √d_k) · V<br>√d_k evita valores demasiado grandes"]
    FOR -->|ya está implementada en| KER["layers.Attention · Keras"]
    SA -->|todos miran a todos, como en una| BID["RNN bidireccional<br>dos sentidos · 64 + 64 unidades"]
    BID -->|por eso va en el| ENC["Encoder · mapa 3"]
    SA -->|sin ver el futuro es la| MSK["Masked self-attention<br>−∞ en el futuro → la softmax da 0"]
    MSK -->|aprende a generar en el| DEC["Decoder · mapa 4"]

    classDef tema fill:#dbeafe,stroke:#1e40af,color:#0b1b3f
    classDef herr fill:#dcfce7,stroke:#166534,color:#052e16
    classDef dato fill:#fef9c3,stroke:#a16207,color:#3b2405
    classDef puente fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class SA,CTX,QKV,W,BID,MSK tema
    class KER herr
    class BAN,APP,GUIA,FOR dato
    class EST,ENC,DEC puente
```

## 3. El encoder por dentro (§9 a §11)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    RNN["RNN · clase 3<br>secuencial: sabe el orden, pero es lenta"] -.->|a diferencia de la| PAR["Self-attention en paralelo<br>no sabe qué token va primero"]
    PAR -->|por eso hace falta el| PE["Positional encoding<br>embedding + vector de posición"]
    PE --> DOG["my dog is happy: dog + 0, 1, 0 …<br>look that dog: dog es la tercera"]
    PE -->|puede ser| SIN["Sinusoidal · Vaswani 2017<br>o aprendida"]
    PE -->|entra a la| MHA["Multi-head self-attention<br>h cabezas → Concat → Linear"]
    MHA -.->|es como tener varios| CNN["Filtros de una CNN · clase 5<br>64 de 3 × 3"]
    MHA -->|se suma a su propia entrada| RES["Conexión residual<br>f(x) + x"]
    RESN["ResNet"] -.->|es la idea de la| RES
    RES -->|y se normaliza| AN["Add & Norm<br>LayerNorm(X + Z)"]
    AN -->|pasa al| FF["Feed forward<br>un MLP: lo clásico"]
    FF -->|se suma, se normaliza y sale hacia el| DEC["Decoder · mapa 4"]

    classDef tema fill:#dbeafe,stroke:#1e40af,color:#0b1b3f
    classDef dato fill:#fef9c3,stroke:#a16207,color:#3b2405
    classDef puente fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class PAR,PE,MHA,RES,AN,FF tema
    class DOG,SIN dato
    class RNN,CNN,RESN,DEC puente
```

## 4. El decoder, la salida y las familias (§8 y §12 a §16)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    GEN["Tokens ya generados<br>embedding + posición"] --> MMH["Masked multi-head attention<br>MatMul → Scale → Mask −∞ → Softmax → MatMul"]
    MMH -->|se suma, se normaliza y pasa a la| CRS["Atención cruzada<br>Q del decoder · K y V del encoder"]
    ENC["Encoder · mapa 3"] -->|las dos flechas: K y V| CRS
    CRS -->|se suma, se normaliza y pasa al| FF["Feed forward"]
    FF -.->|se puede reemplazar por un| MOE["Mixture of experts<br>varios feed forward + un router"]
    MOE --> HIS["¿Cuándo fue la Segunda Guerra Mundial?<br>→ el experto en historia"]
    FF -->|al final| LIN["Linear → logits<br>un valor por palabra del vocabulario"]
    LIN --> SMX["Softmax → probabilidades<br>el índice 5 es am"]
    SMX -->|así genera| LLA["LLaMA · Meta<br>torch.softmax con temperatura"]
    LLA -.->|la temperatura se ve en la| C8["Clase 8"]
    ROL["Encoder = representación<br>decoder = generación"] -->|según qué bloques se usen hay| FAM["Familias de Transformers"]
    ROL -.->|el encoder da los embeddings de un| RAG["RAG · clase 8"]
    FAM -->|solo el encoder| BERT["BERT · BETO en español<br>ALBERT · RoBERTa · ELECTRA"]
    FAM -->|solo el decoder| GPT["GPT<br>la rama más grande del árbol"]
    FAM -->|los dos| T5["T5 · BART"]
    GPT -.->|hoy supera en muchas tareas a| T5

    classDef tema fill:#dbeafe,stroke:#1e40af,color:#0b1b3f
    classDef herr fill:#dcfce7,stroke:#166534,color:#052e16
    classDef dato fill:#fef9c3,stroke:#a16207,color:#3b2405
    classDef puente fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class GEN,MMH,CRS,FF,MOE,LIN,SMX,ROL,FAM,BERT,GPT,T5 tema
    class LLA herr
    class HIS dato
    class ENC,C8,RAG puente
```

## 5. Cómo se entrena un LLM (§17 a §20)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    DAT["Muchos datos<br>texto sin etiquetas"] -->|entrenan un| DEC["Decoder-only<br>sin encoder ni atención cruzada"]
    DEC -->|pre-training: predecir la palabra siguiente| GPT["GPT · Generative Pre-trained Transformer<br>un diamante en bruto"]
    GPT --> WIK["¿Capital de Argentina?<br>responde en modo Wikipedia"]
    GPT -->|post-training| ALI["Alineación<br>fine-tuning supervisado · RLHF"]
    ALI -->|da un| CHAT["ChatGPT<br>conversa · rechaza preguntas prohibidas"]
    ALI -.->|solo con| OPEN["Pesos abiertos<br>GPT-2 sí · ChatGPT no"]
    CHAT -.->|sus respuestas sirven para una| DIS["Destilación<br>alinear un modelo propio con ellas"]
    DEC -.->|preentrenar es caro: el último de la región es| LAT["Latam-GPT · CENIA Chile"]
    ALI -.->|lo avanzado se ve en| LLMO["LLMOps"]
    DAT -->|sin etiquetas se aprovechan con el| SSL["Aprendizaje autosupervisado<br>el modelo crea sus propias etiquetas"]
    SSL -->|con una| PRT["Tarea de pretexto"]
    PRT --> ROT["Rotar 0, 90, 180 y 270 grados<br>y = 0, 1, 2, 3 · pájaros de Argentina"]
    PRT --> COL["Colorear · completar un parche"]
    SSL -->|después| FT["Fine-tuning con pocas etiquetas<br>perros y gatos"]
    FT -.->|es la misma lógica que la| ALI
    PRT -->|en texto, para encoders| MLM["MLM<br>mi gato [MASK] está loco → amarillo"]
    PRT -->|en texto, para decoders| CLM["CLM<br>predecir la última palabra"]
    CLM -.->|es la tarea del| DEC
    MLM -->|lo usa| BERT["BERT<br>MLM + NSP · WordPiece"]
    BERT --> NSP["NSP: empanadas de carne + el Barcelona<br>→ NotNext"]

    classDef tema fill:#dbeafe,stroke:#1e40af,color:#0b1b3f
    classDef dato fill:#fef9c3,stroke:#a16207,color:#3b2405
    classDef puente fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class DAT,DEC,GPT,ALI,CHAT,DIS,SSL,PRT,FT,MLM,CLM,BERT tema
    class WIK,OPEN,LAT,ROT,COL,NSP dato
    class LLMO puente
```

## 6. Notebook de BETO (§21)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    HF["Hugging Face<br>dccuchile/bert-base-spanish-wwm-uncased"] -->|se cargan en pares| PAR["BertForMaskedLM + BertTokenizer<br>from_pretrained · model.eval"]
    PAR --> MOD["BETO: un encoder<br>12 BertLayer con query, key y value"]
    TXT["Para solucionar los [MASK] del país,<br>el presidente debe [MASK] de inmediato."] -->|el tokenizador da los| IDS["input_ids<br>un número por token"]
    IDS -->|mask_token_id| POS["Posiciones 4 y 11"]
    IDS -->|con torch.no_grad entran al| MOD
    MOD -->|devuelve los| LOG["Logits"]
    POS -->|se miran esas posiciones de los| LOG
    LOG -->|torch.topk de 5 · máscara 1| R1["problemas · asuntos · conflictos<br>temas · puntos"]
    LOG -->|torch.topk de 5 · máscara 2| R2["actuar · intervenir · renunciar<br>partir · reunirse"]
    LOG -->|torch.argmax y decode| REC["para solucionar los problemas del país,<br>el presidente debe actuar de inmediato."]

    classDef tema fill:#dbeafe,stroke:#1e40af,color:#0b1b3f
    classDef herr fill:#dcfce7,stroke:#166534,color:#052e16
    classDef dato fill:#fef9c3,stroke:#a16207,color:#3b2405
    class MOD,IDS,LOG tema
    class HF,PAR herr
    class TXT,POS,R1,R2,REC dato
```

## 7. Notebook de GPT-2 y cierre (§22 a §25)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 40, "padding": 10}}}%%
flowchart TD
    TS["Tiny Shakespeare<br>un TXT · una fila por línea"] -->|se tokeniza con el| TOK["Tokenizador de GPT-2 ya entrenado<br>es trampa · pad = eos"]
    TOK -.->|entrenarlo desde cero es difícil| AIM["Traductor aimara-español<br>160.000 pares y aun así divide mal"]
    TOK -.->|están hechos para el inglés| ESP["En español se gastan más tokens"]
    TOK -->|y se corta con| CHK["chunkify<br>bloques de 256 tokens"]
    CHK -.->|sin padding la máscara es todo 1| AM["Attention mask<br>Hola, soy Fernando → 1, 1, 1, 0, 0"]
    CHK -->|train_test_split de 0,1| TR["Trainer + TrainingArguments<br>5 épocas · lr 5e-4 · weight decay"]
    CFG["GPT2Config<br>256 posiciones · 512 · 8 capas · 8 cabezas"] -->|arma un| MOD["GPT2LMHeadModel<br>51 millones de parámetros"]
    MOD --> TR
    COL["DataCollatorForLanguageModeling<br>mlm=False → causal"] --> TR
    COL -.->|es el botón que elige el| CLM["CLM · mapa 5"]
    TR -->|la loss baja| LOSS["de 9,6 a 4,63"]
    TR -->|el modelo entrenado| GEN["generate con ROMEO:<br>top_k · top_p · temperatura"]
    GEN --> OUT["Parece una obra de Shakespeare<br>no sabe la capital de Argentina"]
    OUT -.->|para que responda hace falta el| C8["Post-training · clase 8<br>prompts · RAG · fine-tuning"]

    classDef herr fill:#dcfce7,stroke:#166534,color:#052e16
    classDef dato fill:#fef9c3,stroke:#a16207,color:#3b2405
    classDef puente fill:#f3f4f6,stroke:#6b7280,color:#374151,stroke-dasharray:4 3
    class TS,TOK,CHK,TR,CFG,MOD,COL,GEN herr
    class AIM,ESP,AM,LOSS,OUT dato
    class CLM,C8 puente
```
