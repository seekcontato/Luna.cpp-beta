# Integração TTS neural — Piper faber provado na VM, backend opcional no Luna

Data: 2026-12-23 (madrugada). Frente de integração final das frentes
backend/fonemas/validação. **Nada publicado** (publicar só com aprovação do
Sergio), Luna.cpp original intacto. Tudo abaixo foi medido na VM; **RTF e RAM
no Galaxy A32 não foram medidos** — não afirmar tempo real no aparelho.

## Resumo honesto

A voz neural pt-BR **fala de verdade e é inteligível**: com o modelo
`pt_BR-faber-medium` (60,3 MiB, dataset CC0) + nosso fonemizador próprio
(sem espeak-ng), o Whisper local (base q5_1, o mesmo que lia o formante como
`[MÚSICA DE FUNDO]`, 0 palavras) transcreveu a bateria de aceitação com
**4/5 frases aprovadas e recall médio de 80%** — exatamente o critério da
frente de validação (≥4/5, nenhuma com marcador de não-fala, recall ≥80%).
O backend entrou na árvore beta atrás de flag CMake opcional
(`LUNA_TTS_ONNXRUNTIME`, padrão **OFF**): sem a flag, `luna falar` continua
formante (com volume/DC corrigidos) e `--motor neural` recusa com motivo;
com a flag e o onnxruntime instalado, `--motor neural --modelo-tts voz.onnx`
sintetiza a voz neural pelo próprio binário C++ (provado na VM).

## 1. Prova de voz neural na VM (Python + onnxruntime)

Rota: venv local com `onnxruntime 1.32.0` (pip) + ids do nosso fonemizador
(`frentes-tts/fonemas/fonemizar.py --ids --config .../pt_BR-faber-medium.onnx.json`)
alimentando o grafo (`input`, `input_lengths`, `scales=[0.5, 1.0, 0.333]`,
os scales do config real). Script reproduzível:
`frentes-tts/integracao/gerar_prova.py`; WAVs em
`frentes-tts/integracao/amostras/` (brutos sem pós em `amostras/bruto/`),
medições em `frentes-tts/integracao/resultados/*.json`.

Dois achados medidos no caminho (sem eles a voz saía embolada):

1. **Ditongo é símbolo único no Piper 1.5**: o config real do faber tem 166
   símbolos, incluindo `aɪ aʊ ɔɪ eɪ oʊ` (vowel_clusters) — 2 codepoints,
   1 id. O fonemizador rejeitava o config; corrigido com casamento mais
   longo (Python e C++ `fonemas_para_ids` já fazia).
2. **ˈ imediatamente antes da vogal tônica** (`ɡˈatʊ`, `dʒˈiɐ`, `lˈunɐ`),
   convenção do espeak-ng, não antes do ataque da sílaba (`ˈɡatʊ`). Com ˈ
   no ataque o Whisper ouvia "odato", "um media muito bonito"; com ˈ
   pré-vogal transcreveu *"Hoje está fazendo um dia muito bonito, o gato
   bebe água e o cachorro corre no quintal."* **perfeitamente**. Corrigido
   no `fonemizar.py` (regra + exceções + testes, 14/14) e no porte C++.

Saída bruta do modelo: pico 0,33–0,53 (−9,7 a −5,5 dBFS), volume fraco.
Aplicado o mesmo pós-processamento do formante (`tts_pos`: DC-block +
loudness p/ RMS ativo alvo, teto de pico 0,89, ganho medido 1,6–2,6×).

### Validação (validar_tts.py + Whisper local do Luna, base q5_1, pt)

| WAV | Frase | Whisper ouviu | Recall | Veredito |
|---|---|---|---|---|
| neural-frase1 | Olá Sergio, eu sou a Luna. | "Olá, Sejo e eu sou o Aluno." | 1/3 | REPROVADO (nome próprio) |
| neural-frase2 | Hoje está fazendo um dia muito bonito. | idêntica | 3/3 | **APROVADO** |
| bateria1 | Olá, eu sou a Luna. Bom dia, como você está? | idêntica | 3/3 | **APROVADO** |
| bateria2 | O gato bebe água e o cachorro corre no quintal. | idêntica ("correm") | 4/4 | **APROVADO** |
| bateria3 | Amanhã de manhã vou comprar pão e leite na padaria. | "A menha de manhã vou comprar pão e leite na padaria." | 4/5 | **APROVADO** |
| bateria4 | Você pode abrir a janela, por favor? | idêntica | 3/3 | **APROVADO** |
| bateria5 | O céu está azul e o sol brilha forte hoje. | "O seu estazu em Sobrilha Forte hoje." | 1/5 | REPROVADO |
| cpp-neural-frase1 | (idem frase1, via binário C++) | "Olá, Sejo e o Souoluna." | 1/3 | REPROVADO (nome próprio) |
| cpp-neural-frase2 | (idem frase2, via binário C++) | idêntica | 3/3 | **APROVADO** |

Áudio (todas): pico −1,01 dBFS, RMS −17,9 a −15,9 dBFS, RMS ativo −16,9 a
−14,7 dBFS, **clipping 0**, DC ≈ 0, centroide espectral 398–997 Hz,
energia abaixo de 3 kHz 91–99% (formante atual: centroide 3,7–6,2 kHz,
4–41% abaixo de 3 kHz). ZCR 0,07–0,14 (formante: 0,36–0,39).

Limites da prova: "Sergio" sai `sˈeɾʒiʊ` no nosso fonemizador (o espeak
poria vogal aberta + glide) e o Whisper base não reconhece o nome em
nenhuma variante testada — é limite do fonemizador + do Whisper pequeno,
a voz em si soa como fala (variantes foram ouvidas como "sério/Cédio").
Bateria5 concentra palavras difíceis (céu/azul/sol/brilha, coda w/ʎ) e
reprovou; com `length_scale` 1,12 (mais devagar) o Whisper acertou
"céu/azul/brilha" numa variante — prosódia ainda não é a do espeak
(sem ˌ secundária nem ʲ). Naturalidade/sotaque: só o ouvido do Sergio
no A32 decide; o script prova inteligibilidade e limpeza, não beleza.

Desempenho **na VM** (não é o A32): inferência 0,19–0,40 s por frase de
2,0–3,3 s de áudio, RTF 0,07–0,19; sessão ONNX criada em ~0,7 s; RSS pico
do processo Python 214 MiB (inclui Python+numpy+modelo). Processo C++
completo (`luna falar --motor neural`, carga do modelo inclusa):
0,86–0,98 s por frase.

## 2. O que entrou na árvore `trabalho-beta/`

- `include/luna/tts_pos.h` + `src/tts_pos.cpp` — DC-block (70 Hz) +
  loudness consistente (RMS ativo alvo 0,25, teto pico 0,89, máx +12 dB;
  silêncio não é amplificado). Formante chama no fim da síntese
  (patch 0001): dispersão de volume entre frases 1,82× → ~1,07×, DC ≈ 0.
  Frases curtas ficam mais baixas que antes — é a correção; se no A32
  ficar baixo, o ajuste é um número (`rms_ativo_alvo`).
- `include/luna/tts_neural.h` + `src/tts_neural.cpp` — detecção/validação
  do par `.onnx`+`.onnx.json`, leitura do config (incl. `phoneme_id_map`
  inteiro, ditongos multi-codepoint), `fonemas_para_ids()` com casamento
  mais longo, fábrica `criar_sintetizador()` com rota rotulada e recusa
  honesta, e o **backend onnxruntime opcional** (ver §3).
- `include/luna/fonemas_piper.h` + `src/fonemas_piper.cpp` — **novo nesta
  integração**: porte C++ fiel do `fonemizar.py` validado (regras,
  exceções, números, ˈ pré-vogal). Testes dourados conferem igualdade com
  o Python nas frases de prova/bateria. Sem ele, o backend C++ falaria
  com os fonemas do formante (ʁ, ã pré-composto, glide j/w) — embolado.
- CLI (patch 0002): `luna falar` ganha `--motor formante|neural|auto`,
  `--modelo-tts voz.onnx`, `--permitir-fallback`. **Padrão inalterado**:
  sem flags continua formante, agora com pós-processamento, e a saída
  imprime a rota real (`rota formante-ptbr` / `rota piper-vits-onnx` /
  `rota formante-ptbr (fallback explicito do auto)`). Pedir neural sem
  backend/modelo: sai 1 com motivo e **não cria WAV**.
- CMake (patch 0003 + flag nova): teste `luna_testes_tts_backend`
  registrado; opção `LUNA_TTS_ONNXRUNTIME` (OFF) com busca de
  headers/lib (`ONNXRUNTIME_ROOT`, `$PREFIX` do Termux, sistema) e erro
  claro se faltar.

### Testes (VM, Release, um de cada vez)

- Build padrão (sem flag): `luna_testes` **2181 checagens ok, todos
  passaram**; `luna_testes_tts` **42/42**; `luna_testes_tts_backend`
  **62/62**; `luna_testes_transcricao` **55/55**; `luna_testes_pipeline`
  **16/16**. CLI: formante sem flags gera WAV; `--motor neural` sem flag
  recusa (exit 1, sem WAV); `--motor auto --permitir-fallback` gera com
  aviso e rota de fallback.
- Build com `-DLUNA_TTS_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=<tarball
  oficial 1.32.0>` (pasta separada, removida depois da prova):
  `luna_testes_tts_backend` **59/59** (ramo com backend), e o binário
  gerou `cpp-neural-frase1/2.wav` com `rota piper-vits-onnx` — frase2
  APROVADA no validador+Whisper (recall 100%), frase1 com o mesmo limite
  do nome próprio da rota Python. Formante sem flags segue funcionando
  também nesse build.

## 3. Backend neural: decisão e limites

Viável e feito, **opcional e desligado por padrão** — não vira dependência
do Luna: quem não compilar com a flag não carrega nada novo. Com a flag, a
dependência é o onnxruntime (MIT; ~25 MB instalado no Termux segundo a
frente de avaliação) + a voz (60,3 MiB, CC0, baixada pelo usuário, não vai
no repo). Código do Piper atual e do espeak-ng são GPL — **nada deles foi
copiado**; só os pesos/config CC0 da voz e o nosso fonemizador próprio.
O plano de longo prazo (conversor ONNX → formato próprio + VITS em C++
puro, estilo Whisper) continua registrado no relatório da frente backend;
o onnxruntime opcional é a ponte medida de hoje.

Não medido / não prometido: RTF e RAM no A32 (Helio G80) — a voz medium
fp32 pode ficar lenta ou pesada no aparelho; se RTF > 1, as alavancas são
síntese por sentença, voz menor ou quantização, decididas **depois** de
medir no aparelho. Texto longo vai numa sequência só de ids (sem quebra
por sentença ainda). `--tom` não afeta a voz neural (timbre é do modelo);
`--velocidade` vira `length_scale`. Taxa de saída é a do modelo (22050).

## 4. Comandos Termux p/ o Sergio testar (um por bloco)

Só depois de publicar (decisão pendente, §5). Ajustar a pasta do clone se
for outra. Primeiro o formante corrigido (sem baixar nada):

```bash
cd ~/Luna.cpp-beta
```

```bash
git pull
```

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build -j4
```

```bash
./build/luna falar "Olá, eu sou a Luna. Bom dia, como você está?" ola.wav
```

Ouvir (precisa do app Termux:API + `pkg install termux-api`):

```bash
termux-media-player play ola.wav
```

Voz neural (instala o onnxruntime do Termux e baixa a voz CC0, 60,3 MiB):

```bash
pkg install onnxruntime
```

```bash
mkdir -p ~/Modelos
```

```bash
curl -L -o ~/Modelos/pt_BR-faber-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx
```

```bash
curl -L -o ~/Modelos/pt_BR-faber-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx.json
```

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_TTS_ONNXRUNTIME=ON
```

```bash
cmake --build build -j4
```

```bash
time ./build/luna falar --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx "Hoje está fazendo um dia muito bonito." neural.wav
```

```bash
termux-media-player play neural.wav
```

O `time` é a medição que falta: se demorar muito mais que os ~2,3 s do
áudio, o RTF no A32 está acima de 1 e a gente decide o próximo passo com
número, não com chute. (O `espeak` do Termux **não** é necessário: o
fonemizador é nosso, dentro do Luna.)

Fallback imediato sem compilar nada (voz do Android via Termux:API,
não é a voz do Luna — só p/ ouvir texto hoje):

```bash
pkg install termux-api
```

```bash
termux-tts-speak "Olá Sergio, eu sou a Luna."
```

## 5. Decisão pendente

Publicar esta rodada no Luna.cpp-beta ou segurar? O que iria: formante com
volume/DC corrigidos (padrão), CLI `--motor/--modelo-tts/--permitir-fallback`,
fonemizador Piper em C++, backend neural opcional desligado por padrão e
testes. A voz neural só liga no aparelho com `pkg install onnxruntime` +
download da voz + rebuild com a flag — e o desempenho no A32 só se conhece
depois desse teste. Original Luna.cpp intacto, nada publicado nesta rodada.
