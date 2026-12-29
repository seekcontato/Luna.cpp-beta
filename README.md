# luna-lite

> Versão 1.8.5 — prompt de sistema com identidade do modelo: cada modelo
> se apresenta pelo próprio nome, rodando no Luna (motor/projeto).
> A 1.8.4 continua documentada lá (§25): ramificações — quando a conversa enche a janela de
> contexto, o luna abre sozinho uma nova ramificação que herda um resumo
> de tudo o que veio antes + os últimos turnos inteiros, em vez de
> descartar o começo da conversa. Tudo só em memória, como desde a 1.8.2. A 1.8.3 continua documentada
> lá (§24): o `<|im_end|>` no meio do pensamento do Qwen3 não corta
> mais a resposta. A 1.8.2 continua documentada lá (§23): o cérebro
> foi removido do projeto — não há mais memória de longo prazo, sessões
> salvas nem recall automático — o modelo responde só com a pergunta e
> a conversa atual, que vive só em memória enquanto o programa roda. Os
> dados antigos em `~/.luna/brain/` não são apagados pelo código: quem
> quiser, apaga à mão. Nenhuma outra funcionalidade muda.
> A 1.8.1 continua documentada lá (§22): limpeza de código morto.
> A 1.8.0 continua documentada lá (§21): chat web novo no servidor.
> A 1.7.0 continua documentada lá (§20): embeddings e busca
> semântica no cérebro. A 1.6.2 continua documentada lá (§19):
> GPU corrigida (1 submit por forward, GEMV sem `shared`,
> Q4_K reempacotado, entrada FP16).
> A 1.4.3 continua documentada lá (§11.6): correção do validador de mmproj.
> A 1.4.2 continua documentada lá (§11): base do projetor de visão.
> A 1.4.1 continua documentada lá (§10): pasta "Modelos" do Android
> na busca padrão do scan (2026-12-05).
> A 1.4.0 continua documentada lá (§9): execução automática por seleção
> de modelo e busca de modelos (`luna scan` / `luna procurar`, `luna auto`, `run`/`chat`
> sem modelo) (2026-12-05).
> A 1.3.0 continua documentada lá (§8): todas as quantizações.
> A 1.2.0 continua documentada lá (§7): `luna families`, sub-versões
> 1.x/2.x/3.x por família, e famílias reconhecidas mas sem backend
> (ex: `lfm1`, `qwen` 1.x). Nada da proposta mudou: runtime leve, sem
> dependências externas de ML.

Runtime de inferência de LLM em C++20 — motor escalar próprio (sem
dependências externas de ML), roda direto de um arquivo `.gguf`. Pensado
pra ser fácil de compilar e usar tanto num PC normal quanto num celular
Android via Termux.

Derivado do [luna.cpp](../luna.v5), enxugado: menos arquiteturas (só as
testadas), sem TUI, com detecção de hardware em tempo de execução em vez
de flags de build fixas — então o MESMO binário funciona em qualquer
máquina, sem precisar saber de antemão se o chip suporta alguma extensão
específica.

## Arquiteturas suportadas

| Arquitetura | Família (aceita sub-versões) |
|---|---|
| Qwen2 / Qwen2.5 | `qwen2` |
| Qwen3 | `qwen3` |
| LFM2 | `lfm2` |
| LFM3 | `lfm3` ⚠️ nomes de tensor ainda não confirmados contra GGUF real — rode `dump` e confira |
| Llama (denso) | `llama` | Llama 3/3.1/3.2, SmolLM2 (BPE) e Llama 2/Mistral/TinyLlama (SentencePiece: merges por score, `▁`, byte fallback, template `[INST]`); RoPE intercalado (NORM). MoE e YaRN são recusados no load com o motivo |
| GPT-2 | `gpt2` | aceita também modelos GPT-2 pequenos/customizados (ex: MiniGPT, 6 camadas, hidden 384, ctx 128, tokenizer por caractere) — ver "GPT-2 pequeno / MiniGPT" abaixo |

Cada família aceita todas as sub-versões da mesma linha: `lfm2.1`,
`lfm2.5`, `qwen2.5`, `qwen3.1`, `lfm3.1`, `gpt2.0`... (separador
`.`, `_` ou `-` + só dígitos). O luna lê `general.architecture` do
`.gguf` local e resolve a família — não precisa do nome exato do
arquivo. Rode `./build/luna families` para ver a lista completa,
incluindo as famílias que o luna **reconhece mas não roda** (ex:
`lfm1`, `qwen` 1.x, `llama4`, `gemma`): elas aparecem no `validate`,
no `inspect` e no `models` com o motivo em português, em vez de
caírem num backend errado. Detalhes em [MELHORIAS.md](MELHORIAS.md) §7.

(O Gemma continua de fora. O Llama voltou: o bug de degradação do
projeto original era provavelmente o RoPE — no GGUF os pesos Q/K do
llama são permutados para o RoPE intercalado (NORM) do llama.cpp, e
usar o split-half (NEOX) do Qwen2 degrada a atenção sem gerar lixo
óbvio. O backend `llama` herda o forward do qwen2 com o RoPE certo,
validação estrita, template de headers do Llama 3, `[INST]` do
Llama 2/Mistral e tokenizer SentencePiece; ver
`include/luna/llama.h` e `tools/gerar_gguf_llama_teste.py`
(`--spm` gera o sintético SentencePiece).)

## Quantizações suportadas

Todos os tipos GGML/GGUF do llama.cpp atual, dequantizados no motor
escalar (sem dependência externa). Os sufixos `_S`/`_M`/`_L` de nomes
como `Q4_K_M` são variantes do mesmo tipo `Q4_K` — não são tipos novos.

| Tipo | Bits/peso | Bloco | Suportado |
|---|---|---|---|
| F32 | 32 | 1 | sim |
| F16, BF16 | 16 | 1 | sim |
| F64, I64 | 64 | 1 | sim |
| I8 / I16 / I32 | 8 / 16 / 32 | 1 | sim |
| F8_E4M3 | 8 | 1 | sim |
| Q4_0, Q4_1 | 4,5 / 5 | 32 | sim |
| Q5_0, Q5_1 | 5,5 / 6 | 32 | sim |
| Q8_0, Q8_1 | 8,5 / 9 | 32 | sim |
| Q1_0, Q2_0 | 1,125 / 2,25 | 128 / 64 | sim |
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K | 2,625 / 3,4375 / 4,5 / 5,5 / 6,5625 / 9,125 | 256 | sim |
| IQ4_NL, IQ4_XS | 4,5 / 4,25 | 32 / 256 | sim |
| TQ1_0, TQ2_0 | 1,6875 / 2,0625 | 256 | sim |
| MXFP4, NVFP4 | 4,25 / 4,5 | 32 / 64 | sim |
| IQ1_S, IQ1_M | 1,5625 / 1,75 | 256 | sim (grade ternária `iq1s_grid` de 2048 linhas, delta ±0,125) |
| IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | 2,0625–3,4375 | 256 | sim (grades do ggml em forma compactada, `src/iq_codebooks.h`) |
| Q4_0_4_4, Q4_0_4_8, Q4_0_8_8 | 4,5 | 32 | **não** — reordenação de blocos específica de GPU; o ggml removeu o suporte em arquivos GGUF |
| Q4_2, Q4_3 | — | — | **não** — tipos removidos do ggml |

Um modelo com tensor num tipo sem suporte é recusado no `validate`,
no `run` e no `chat` com o nome do tipo e o motivo em português — nunca
lido como outro tipo, nunca com tamanho de bloco errado. Detalhes e
fontes (ggml-quants.c, ggml-common.h) em [MELHORIAS.md](MELHORIAS.md) §8.

## Compilar

Precisa de CMake 3.20+, um compilador C++20 (GCC, Clang ou MSVC) e
`pthreads` (já vem em qualquer Linux/macOS/Termux; no Windows o CMake
resolve sozinho).

### PC (Linux, macOS, Windows/WSL)

```bash
git clone <seu-repo> luna-lite   # ou extrai o zip
cd luna-lite
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Binário sai em `build/luna` (ou `build/Release/luna.exe` no Windows com
Visual Studio generator).

Se quiser espremer um pouco mais de desempenho **na mesma máquina** onde
vai rodar (não dá pra levar o binário pra outro PC depois):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_NATIVE=ON
cmake --build build -j
```

### Android (Termux)

```bash
pkg install cmake clang make
cd luna-lite
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

Não precisa de nenhuma flag especial de ARM — o binário detecta sozinho,
em tempo de execução, se o chip tem a extensão dotprod (acelera matmul
quantizado) ou não. Em qualquer um dos dois casos funciona; só muda a
velocidade.

### Android (Termux) — com GPU Vulkan (1.6.2)

```bash
pkg install cmake clang make vulkan-headers vulkan-loader-android shaderc
cd luna-lite
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_VULKAN=ON
cmake --build build -j$(nproc)
./build/luna gpu        # mostra se o celular enxerga a GPU (Mali, Adreno...)
./build/luna gpu bench  # compara GPU vs CPU num matmul sintetico
```

Sem `-DLUNA_VULKAN=ON`, o build é só CPU (o padrão) e funciona em
qualquer lugar. Com Vulkan, o `libvulkan.so` é aberto em tempo de
execução (nunca linkado): sem driver Vulkan no aparelho, o luna cai
para a CPU em silêncio. `LUNA_GPU=0` desliga a GPU; `LUNA_GPU=1`
exige a GPU (avisa se não houver, mas ainda cai para a CPU — nunca
trava a geração). `LUNA_GPU_MIN_MACS=N` muda o limiar de offload
(padrão 8M MACs), `LUNA_GPU_GEMV=1` reativa o offload do decode,
`LUNA_GPU_PREFILL=0` força o prefill na CPU e `LUNA_GPU_F16_X=0`
força a entrada do shader em F32 (para comparar com a FP16).
Detalhes e limites honestos (a GPU não soma RAM; na 1.6.1 a GPU
ficou mais lenta que a CPU no Mali-G52, e a 1.6.2 corrige o caminho
da GPU: 1 submit por forward, GEMV sem `shared`, Q4_K
reempacotado): [MELHORIAS.md](MELHORIAS.md) §19.

## Usar

Coloque seus `.gguf` em `models/` — a partir daí não precisa mais digitar
caminho completo, só um pedaço do nome (carregamento inteligente: procura
em `models/` e na pasta atual, e avisa se tiver mais de um resultado em
vez de escolher errado por você).

```bash
./build/luna models
# n    arquivo                                      tamanho  arch       suportado
# 1    qwen2.5-0.5b-instruct-q4_k_m.gguf             469 MB  qwen2      sim
# 2    LFM3-1.7B-Q4_K_M.gguf                        1024 MB  lfm3       sim

### Procurar modelos (`scan`) e escolher pelo número (`auto`)

O `scan` procura **somente arquivos `.gguf`**, nas pastas de modelo
(`./models/`, `./Modelos`, pasta atual, `~/models`, `~/Modelos`,
`~/.luna/models`, `~/Download`, `~/storage/downloads`,
`~/storage/shared/Modelos`, `/sdcard/Download`,
`/storage/emulated/0/Download`, `/storage/emulated/0/Modelos` — a pasta
"Modelos" do Android — e `$LUNA_MODELS_DIR`, se definida),
até 3 níveis pra dentro, lendo só o cabeçalho do GGUF (nome, tamanho,
arquitetura, suporte). Ele **não** lê outros tipos de arquivo, **não**
varre o sistema de arquivos inteiro e **não** acessa diretórios do
Android fora dessa lista — é só pra encontrar modelos. Pasta
inexistente ou sem permissão é pulada sem travar.

```bash
./build/luna scan                 # procura em todas as pastas de modelo
./build/luna procurar             # mesmo comando, em português
./build/luna scan ~/Download      # inclui mais uma pasta
./build/luna models --all         # o `models` de sempre, mas com o scan completo
```

Sem modelo, o `run` e o `chat` mostram a lista numerada e executam
automaticamente o que você escolher — pelo número ou pelo nome parcial.
Com um modelo só, ele é escolhido direto. Sem entrada (pipe/script
vazio), mostra a lista e sai, sem ficar esperando para sempre.

```bash
./build/luna run                  # lista os modelos, escolhe o número, pergunta e gera
./build/luna chat                 # lista os modelos, escolhe o número, abre o chat
./build/luna auto                 # escolhe o modelo e pergunta o que você quer
                                  # (Enter vazio na pergunta abre o chat)
./build/luna auto -m qwen2.5      # pula a escolha, vai direto pra pergunta
```

### Android (Termux) — fluxo completo

```bash
pkg install cmake clang make
cd luna-lite
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 1. Baixe um .gguf no celular (navegador ou curl) — ele cai em Download.
# 2. Procure o modelo:
./build/luna scan
# 3. Rode sem digitar caminho nenhum:
./build/luna run
#    (digite o número do modelo e a pergunta)
#    ou, pra conversar:
./build/luna chat
```

Os modelos podem ficar em qualquer uma destas pastas (o `scan` acha
em todas): `models/` dentro da pasta do luna, `~/models`,
`~/.luna/models`, `~/Download`, `~/storage/downloads` (o Downloads do
Android, visível no Termux depois de `termux-setup-storage`), a pasta
**"Modelos" do Android** (`/storage/emulated/0/Modelos`, visível no
Termux como `~/storage/shared/Modelos`, também depois de
`termux-setup-storage`) ou numa
pasta sua, apontada por `LUNA_MODELS_DIR` (ex:
`export LUNA_MODELS_DIR=~/meus-modelos`).```

O jeito mais simples — um comando só, uma pergunta, uma resposta:

```bash
./build/luna run qwen2.5 "explica o que é recursão em uma frase"
```

## Visão (mmproj) — funciona na 1.5.1

Um modelo VL (ex: LFM2.5-VL-450M) precisa de **dois** arquivos: o
modelo de linguagem e o projetor de visão (`mmproj-*.gguf`, arch
`clip`), que guarda o encoder de visão + o projetor que mapeia a
imagem para o espaço do LLM. Sem o mmproj certo, o modelo VL roda
só texto no luna — foi o que aconteceu com o LFM2.5-VL-1.6B no
Termux ("Olá! Como posso ajudar?").

O que o luna 1.5.1 **faz**: decodifica a foto (PNG, JPEG, PPM, BMP),
roda o encoder SigLIP2 NaFlex + o projetor MLP LFM2 e injeta os
embeddings de imagem no LLM — o `describe` descreve a foto de
verdade, com a resposta gerada pelo modelo. Foto grande usa o
**tiling do LFM2.5-VL**: tiles 512x512 (2 a 10, na grade de aspecto
mais próximo) + thumbnail global, com os marcadores
`<|image_start|>`, `<|img_row_R_col_C|>`, `<|img_thumbnail|>` e
`<|image_end|>`; o limite de 256 tokens de imagem é **por vista**
(tile ou thumbnail) e o total chega a 2816 tokens (10 tiles +
thumbnail) — o `describe` recusa com mensagem clara se prompt +
imagem + resposta não couberem na janela do modelo. Os parâmetros
do tiling saem dos metadados `preproc_*` do mmproj (ou dos padrões
do LFM2.5-VL quando o mmproj é antigo). O que ele **não faz**:
JPEG progressivo (só baseline — é o que sai da câmera do celular),
nem outros projetores que não o `lfm2` — e a visão só funciona com
LLM LFM2/LFM3, que têm `forward_embd()`. Detalhes: MELHORIAS.md
§13 (JPEG) e §14 (tiling).

```bash
# Validar um mmproj (e o par com um LLM, se passar --modelo):
./build/luna mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf
./build/luna mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf \
  --modelo /storage/emulated/0/Modelos/LFM2.5-VL-1.6B-Q4_K_M.gguf

# Descrever uma foto de verdade (comece pelo par mais leve, o 450M):
# a foto pode ser JPEG direto da câmera do celular (1.5.1):
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
# Foto grande usa tiling 512 + thumbnail sozinho; --tile-size N
# força outro tamanho de tile (ex: 256) e --max limita a resposta:
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português" --tile-size 256 --max 128
```

No `scan`, um mmproj aparece como `mmproj (projetor de visao)` —
não é modelo de linguagem, então o `run`/`chat` não o escolhe.
Na 1.5.2, isso vale também para o nome parcial: `LFM2.5-VL-450M`
resolve para o LLM mesmo com o mmproj do mesmo modelo na pasta, e
o mesmo arquivo por dois caminhos (ex: `/storage/emulated/0/Modelos`
e `~/storage/shared/Modelos`, que é um link para a mesma pasta)
conta uma só vez — ver [MELHORIAS.md](MELHORIAS.md) §15.
Na 1.5.3, a norma de entrada do projetor (`mm.input_norm.weight`)
é **opcional**: o mmproj oficial do LFM2.5-VL-450M não tem esse
tensor (só `mm.1`/`mm.2`) e o encoder pula a normalização, como o
llama.cpp — ver [MELHORIAS.md](MELHORIAS.md) §16. Um mmproj sem os
lineares do projetor (`mm.1`/`mm.2`) continua inválido.
Pares do Sergio: LFM2.5-VL-450M + mmproj 450m e LFM2.5-VL-1.6B +
mmproj 1.6b são os pares certos; LFM3-VL-2B + mmproj LFM3 também
(backend lfm3 com `forward_embd()`); o mmproj do Qwen3.5 não roda
(sem backend qwen35) e o Gemma-3n também não (sem backend Gemma).
Atenção à RAM: modelo + mmproj juntos passam de 1 GB nos VL
maiores — no celular, prefira o LFM2.5-VL-450M (218 MB + mmproj
98 MB). A qualidade da descrição com o modelo real só se testa
no celular, com o mmproj real — aqui ela foi validada com modelos
sintéticos (ver §13 e §14).

## Áudio (beta, sem publicar — ver RELATORIO-AUDIO-INTEGRACAO.md)

Quatro comandos, com o estado honesto de cada um:

```bash
# Entrada: WAV PCM16 (mono/estéreo) + log-mel estilo Whisper.
# Ainda SEM modelo de áudio: só mede e despeja as features.
./build/luna audio info gravacao.wav
./build/luna audio mel gravacao.wav --out mel.bin

# Transcrição REAL: backend Whisper lê o .bin ggml legado oficial do
# whisper.cpp (ex.: ggml-base-q5_1.bin multilíngue, 56,9 MiB) e
# transcreve pt-BR com encoder+decoder greedy, janelas de 30 s.
# GGUF whisper de terceiros é recusado (layout não padronizado).
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin gravacao.wav --idioma pt
./build/luna transcrever --sintetico gravacao.wav   # só testa a interface

# Fala: TTS formante pt-BR próprio, sem modelo/download. Voz ROBÓTICA
# (família eSpeak/Klatt), WAV PCM16 mono 22050 Hz.
./build/luna falar "Olá, eu sou a Luna." ola.wav
./build/luna falar "Você tem 25 anos?" pergunta.wav --voz feminina

# Pipeline: imagem -> descrição -> resposta -> áudio WAV, cada etapa
# rotulada pela rota (terminal + manifesto.json). Áudio padrão: o TTS
# formante interno; com --stub, descrição/resposta/áudio são stubs
# rotulados (tons por palavra, não é voz) e nada é inventado.
./build/luna pipeline --imagem foto.jpg "o que tem na foto?" \
  --modelo-vl LFM2.5-VL-450M --mmproj mmproj-LFM2.5-VL-450m.gguf
./build/luna pipeline --texto-direto "bom dia" --saida bom-dia.wav
```

No `scan`, um GGUF de transcrição (whisper etc.) aparece como
`transcricao (STT ...)` e, como o mmproj, nunca é escolhido como
modelo de linguagem em `run`/`chat`/`auto`. `luna families` lista as
famílias de STT reconhecidas (whisper COM backend para o .bin ggml
legado oficial; as demais sem backend, recusa honesta). Ver
RELATORIO-WHISPER.md.

O `run` mostra, em `stderr`, **uma linha por token conforme ele é gerado**
(não um resumo médio no final, e não redesenhando a mesma linha por cima
— cada token vira uma linha nova, então nunca embaralha com o texto que
tá saindo em `stdout`):

```
  [  1] "Rec"              312ms   (media ate aqui: 3.2 tok/s)
  [  2] "urs"               89ms   (media ate aqui: 5.0 tok/s)
  [  3] "ão"                 71ms   (media ate aqui: 6.1 tok/s)
```

Quer o resultado direto num arquivo em vez de no terminal?

```bash
./build/luna run qwen2.5 "escreve um poema sobre o cerrado" --out poema.txt
```

Conversa contínua (mantém histórico até você sair ou limpar):

```bash
./build/luna chat -m qwen2.5
# comandos dentro do chat: /exit /clear /temp 0.9 /max 100 /save arquivo.txt
```

### Servidor web — chat pelo navegador, com streaming de verdade

```bash
./build/luna serve -m qwen2.5 --port 8080
```

Abre `http://localhost:8080` no navegador — do mesmo PC/celular que está
rodando, ou de **outro** aparelho na mesma rede Wi-Fi (ex: servidor
rodando no Termux do celular, acessando do navegador do notebook, ou o
contrário). Página em HTML/JS puro, sem build step, sem dependência de
internet.

A página (1.8.0) tem: seletor de modelo (troca sem reiniciar o
servidor — a conversa atual é limpa), temperatura e máximo de tokens,
botão parar (interrompe a geração), nova conversa, regenerar a última
resposta, copiar resposta e copiar bloco de código, markdown básico
(blocos de código, `código`, **negrito**, *itálico*), troca de sessão
pelo nome, indicador "digitando..." e tema claro/escuro (escuro é o
padrão). Tudo o que o usuário e o modelo escrevem é escapado antes de
virar HTML na página — uma mensagem com `<script>` não executa nada.

> ⚠️ **O servidor continua sem autenticação** (como antes): qualquer
> pessoa na mesma rede local pode abrir a página e usar o modelo. Só
> rode em rede que você confia, ou atrás de um proxy com senha. A
> página mostra esse aviso no rodapé.

O texto aparece token a token conforme é gerado (HTTP chunked transfer
encoding de verdade, não um JSON único no final) — junto com o tempo real
de cada token e a velocidade média atualizando ao vivo, no estilo do
DeepSeek/ChatGPT.

API por trás, se quiser integrar com outra coisa — a resposta é um
stream de linhas JSON (ndjson), uma por token:

```bash
curl -N -X POST http://localhost:8080/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"ola", "max_tokens":30}'
# {"type":"token","text":"Ol","n":1,"dt_ms":210,"tok_per_s":4.8}
# {"type":"token","text":"á","n":2,"dt_ms":140,"tok_per_s":5.7}
# ...
# {"type":"done","text":"Olá! Como posso ajudar?","tokens":7,"elapsed_s":1.2,"tok_per_s":5.8}

curl http://localhost:8080/api/models
# trocar de modelo sem reiniciar (limpa a conversa atual):
curl -X POST http://localhost:8080/api/model \
  -H "Content-Type: application/json" -d '{"model":"Qwen2.5-0.5B"}'
# nova conversa / trocar de sessão:
curl -X POST http://localhost:8080/api/reset
curl -X POST http://localhost:8080/api/session \
  -H "Content-Type: application/json" -d '{"name":"trabalho"}'
```

(`-N` desliga o buffer do próprio `curl` — sem ele, dá pra não ver o
efeito incremental mesmo o servidor mandando certo.)

O `POST /api/generate` também aceita `"temp"` e `"max_tokens"` no
corpo (a página manda os valores dos controles). Os endpoints antigos
(`/api/identity`, `/api/history`, `/api/save`) não
mudaram.

`save_as` (ou o botão "salvar última resposta" na página) grava a
resposta em `outputs/<nome>` — nome sanitizado, sem `/` nem `\`, então
não dá pra escrever fora dessa pasta.

Sem `-m`, o `serve` pega o primeiro `.gguf` que achar em `models/`
automaticamente.

Conferir se um `.gguf` é compatível antes de tentar rodar:

```bash
./build/luna inspect qwen2.5
```

Isso também mostra quanta RAM está livre no aparelho agora, pra você
comparar com o tamanho do modelo antes de tentar carregar.

Debug fino — lista toda chave de metadata e todo tensor do arquivo (útil
pra conferir uma arquitetura nova contra o que o backend espera):

```bash
./build/luna dump modelo.gguf
./build/luna dump modelo.gguf attention   # filtra só o que contém "attention"
```

## Validar um modelo antes de rodar

```bash
./build/luna validate models/mini-gpt-teste.gguf
# GGUF: ok (gpt2, 41.1 MB, 77 tensores, 14 metadados)
# backend: ok (mini-gpt-teste, vocab=101, ctx max=128)
# tokenizer: modo por caractere, vocab=101, texto de teste -> 82 tokens, 0 descartado(s)
# tokenizer: decode == original? SIM
# quantizacao: ok (0 tensor(es) sem suporte)
# resultado: OK
```

O `validate` carrega o GGUF, verifica a arquitetura, os tensores
essenciais, a quantização e faz um round-trip do tokenizer com um texto
em português com acentos ("ação, coração, não, você, lá"). Se algum
caractere for descartado na codificação, ele avisa — é o tipo de
problema que, antes, só aparecia como texto errado na geração.

## GPT-2 pequeno / MiniGPT

O MiniGPT (6 camadas, 6 heads, embedding 384, contexto 128, ~10,7M
parâmetros, treinado em português com Dom Casmurro) usa tokenizer **por
caractere, sem merges**. O luna detecta isso (merges vazio => modo por
caractere) e codifica cada caractere UTF-8 como um token — "ação" vira
a-ç-ã-o, sem perder os acentos. Se o GGUF trouxer merges, o luna valida
que todo token produzido por um merge existe no vocab e desfaz os
merges problemáticos em vez de descartar o texto em silêncio.

Regras que o backend GPT-2 impõe na carga (antes, esses casos geravam
lixo sem erro):
- `attn_qkv` precisa ser fundido (Q+K+V) e `ffn_up`/`ffn_down` precisam
  existir em todas as camadas — é o formato do `convert_hf_to_gguf.py`;
- `embedding_length` precisa ser múltiplo de `attention.head_count`;
- contexto entre 1 e 32768 tokens; o KV cache é recusado se pedir mais
  de 512M de floats (metadata mentirosa);
- pesos quantizados só valem se a dimensão de entrada for múltiplo do
  bloco de quantização; para o MiniGPT (hidden 384), prefira **F32 ou
  F16** no GGUF — Q4_K_M com hidden 384 não é múltiplo de 256 e o
  caminho rápido é desativado (o caminho genérico funciona, mais lento).

Com contexto 128, o luna usa prompt de sistema vazio e formato de
texto cru (sem "Usuario:/Assistente:"): o prompt de sistema completo
tem ~180 caracteres, mais que a janela inteira num tokenizer por
caractere. O modelo foi treinado em texto corrido, então texto cru
também é o formato mais fiel ao treino.

### GGUF de teste (pesos aleatórios, não treinado)

```bash
python3 tools/gerar_gguf_teste.py   # gera models/mini-gpt-teste.gguf (41 MB)
python3 tools/gerar_gguf_teste.py --tipo Q8_1 --saida /tmp/teste-q8_1.gguf
./build/luna validate /tmp/teste-q8_1.gguf
./build/luna run models/mini-gpt-teste.gguf "Era uma vez" --max 20 --temp 0.8
./build/luna verify models/mini-gpt-teste.gguf
./build/luna bench models/mini-gpt-teste.gguf
```

A geração sai sem sentido (pesos aleatórios, semente fixa) — o teste é
do caminho (carregar, tokenizar, rodar, verificar), não da qualidade.
Para exportar o MiniGPT treinado de verdade, use
`tools/exportar_minigpt_para_gguf.py` (ele valida o tokenizer antes de
escrever o GGUF e falha listando os tokens que faltam, em vez de gerar
um arquivo que trava na carga — foi esse o erro "Token 'Â' out of
vocabulary" no Colab).

## Ajustando desempenho

### Prefill em lote (Qwen3)

O prefill é o trabalho de processar o prompt antes de gerar a resposta. Na
versão anterior isso era feito **um token por vez**: cada token do prompt
causava uma leitura completa do modelo inteiro da RAM. Com 91 tokens de
prompt, o modelo (216 MB só nas camadas) era lido 91 vezes — por isso o
`[ctx] contexto pronto em 46.5s` no celular.

Agora os tokens são processados **em lote** (32 por vez, ajustável):

- o peso é lido da RAM **uma vez por lote**, e reaproveitado pelos 32 tokens;
- a cabeça de projeção (151936 × 1024 = 155 milhões de MACs por token, ~29%
  do custo do modelo) é calculada **só para o último token do lote** — antes
  era calculada 91 vezes sem ninguém usar o resultado;
- o prompt do sistema é reprocessado em lote também.

```bash
LUNA_BATCH=32  ./build/luna run modelo.gguf "..."   # padrão
LUNA_BATCH=128 ./build/luna run modelo.gguf "..."   # lote maior (prompt longo; mais RAM de buffers)
LUNA_BATCH=1   ./build/luna run modelo.gguf "..."   # modo antigo (1 token/vez)
```

### KV cache sob demanda

O KV cache era um `std::vector<float>` de `n_layers × 2048 × KV × 2`
— **448 MB** alocados e zerados no start, e outros 448 MB zerados a cada
`reset()` da janela (todo `rebuild_context`, todo `/clear`, toda troca de
sessão). Num celular com 1 GB livre isso sozinho já jogava o modelo no swap.

Agora o cache:

- é **f16** por padrão (metade do tamanho, metade do tráfego de memória);
- **cresce em blocos de 128 posições**, conforme a conversa cresce — 0 MB no
  start, ~34 MB com 300 tokens de conversa, 235 MB só se a janela encher;
- o `reset()` **não zera mais nada** (as posições são sobrescritas na
  próxima janela).

Vale para qwen3 e também qwen2/llama (atenção agrupada por cabeça de
KV, pra conversão f16 não se repetir por cabeça de query). Nos demais
backends (gpt2/lfm2/lfm3) o KV continua f32 por enquanto.

```bash
LUNA_KV_F16=0 ./build/luna run modelo.gguf "..."   # KV em f32 (igual ao original)
```

### Conferindo se o lote bate com o caminho antigo

```bash
./build/luna verify modelo.gguf --text "sua pergunta aqui"
# max |dlogit| : 0   (media 0)
# top-1 igual  : SIM
# resultado    : OK
```

O `verify` roda os mesmos tokens pelos dois caminhos (um a um e em lote) e
compara os logits. Também serve de benchmark: mostra o tempo dos dois.

### `bench` mostra os dois caminhos

```bash
./build/luna bench modelo.gguf
# threads=4  prefill(1x1) 2.9 tok/s  prefill(lote) 7.4 tok/s  decode 3.1 tok/s
#   prefill: 14.4s (1x1) -> 5.6s (lote)  = 2.6x mais rapido
```

### Thread pool e outras opções

Celulares são big.LITTLE (ex: Helio G80 = 2 núcleos rápidos + 6 lentos) e o
trabalho é dividido igualmente entre as threads, então usar *todos* os
núcleos pode ficar **mais lento** que usar só alguns. Em ARM o padrão é 4
threads. Meça no seu aparelho:

```bash
for t in 2 3 4 6 8; do LUNA_THREADS=$t ./build/luna bench qwen3; done
# threads=4  prefill 2.9 tok/s  decode 3.1 tok/s  (Qwen_Qwen3 0.6B)
```

e deixe o melhor fixo (`export LUNA_THREADS=4` no `~/.bashrc`).

**Qwen3 e o `<think>`:** por padrão o pensamento fica desligado (o prompt
abre com um bloco `<think>` vazio, como o template oficial faz com
`enable_thinking=false`) — senão ele gasta centenas de tokens "pensando" em
inglês antes de responder. `--think` (ou `/think on` no chat) liga; o
raciocínio é mostrado mas não vai pro histórico. Desde a 1.8.3, se o
modelo soltar um `<|im_end|>` no meio do pensamento, o luna ignora e
continua gerando até o `</think>` fechar (ver MELHORIAS.md §24).

**Prompt do sistema:** o prompt inicial é reprocessado a cada início de
conversa, então cada token dele é latência. Luna é o motor/projeto, não
o nome do modelo: cada modelo se apresenta pelo próprio nome dos
metadados (Qwen é Qwen, LFM é LFM), rodando no Luna, com os papéis
explícitos (modelo pequeno já descreveu a pessoa como se fosse o
assistente). Exemplo com o Qwen2.5 0.5B carregado:

> Você é Qwen2.5 0.5B Instruct, assistente de IA rodando no Luna (motor/projeto, não seu nome). Quem fala é pessoa humana, nunca IA/assistente. Nome dito agora vence o guardado. Português, breve e direto.

Sem nome utilizável nos metadados, o padrão cai no genérico honesto
("um assistente de IA rodando no Luna"), sem inventar nome. As variantes:

```bash
LUNA_SYS_PROMPT=full ./build/luna chat -m modelo   # padrão + detalhes do modelo (arquitetura, tamanho, quantização)
LUNA_SYS_PROMPT="Você é um assistente útil." ./build/luna chat -m modelo   # prompt próprio
```

Com contexto curto (MiniGPT, 128 tokens) o prompt continua vazio, como antes.


```bash
LUNA_THREADS=4 ./build/luna run modelo.gguf "..."
```

Sem essa variável, usa `min(núcleos_da_CPU, 4)` em ARM e `min(..., 8)` em PC. Num Android que esquenta
fácil, vale testar com menos threads que o total de núcleos — geração
constante com throttle térmico costuma ser mais lenta no fim das contas
do que um número de threads mais conservador.

**Nota sobre compilar fora do Termux:** o kernel `dotprod` (o caminho rápido
do Q4_K) usa `__attribute__((target("dotprod")))`, que o **Clang** aceita
mas o **GCC** rejeita ("target specific option mismatch"). No Termux (Clang)
funciona; se for compilar no PC com GCC, use
`-march=armv8.2-a+dotprod` ou compile sem o caminho dotprod.

## Sobre "rodar tipo difusão"

Modelos de difusão (Mercury, LLaDA, Dream) não são uma configuração de
velocidade — são um jeito **diferente de treinar o modelo desde o
início**, que gera o texto inteiro em paralelo e vai refinando, em vez de
token por token. Não dá pra pegar um checkpoint autoregressivo (Qwen2,
LFM2, LFM3, GPT-2 — todos os que esse projeto suporta) e fazer ele rodar
"como difusão" depois de pronto; são famílias de modelo incompatíveis
desde o treino. Os modelos de difusão abertos que existem hoje também são
maiores (7B+) que o que cabe confortavelmente no seu hardware. Por isso
esse projeto não tem um "modo difusão" — seria cosmético, não real.

O que de fato ajuda velocidade, dentro do que já existe aqui: reuso de
KV cache entre turnos (não reprocessa a conversa inteira a cada mensagem),
aceleração via dotprod quando o chip suporta (detectado em runtime, ver
seção do `sdot.cpp`), e ajustar `LUNA_THREADS`. Quantização mais agressiva
(Q4_0 em vez de Q4_K_M, por exemplo) também tende a rodar mais rápido —
com alguma perda de qualidade — se quiser testar.

## GPU — aceleração por Vulkan (1.6.2)

O matmul é o gargalo da inferência. Com o build Vulkan, os GEMMs
grandes (F32 e Q4_K, lote >= 2, a partir de 8M de MACs) rodam num
compute shader Vulkan — agora com **um único submit por forward
pass** (Q/K/V e gate/up juntos), um GEMV dedicado sem `shared` e
sem `barrier()` para o decode, pesos Q4_K reempacotados no
carregamento e entrada em FP16 com acumulação FP32; o resto
continua na CPU. O decode (lote 1) fica na CPU por padrão — no
Mali-G52 ele perdeu feio para a CPU na 1.6.0 (1,78 contra 8,04
tok/s) — e `LUNA_GPU_GEMV=1` reativa o offload dele para
experimentar. Sem GPU no aparelho — ou sem o build Vulkan — tudo cai
para a CPU em silêncio, exatamente como antes.

```bash
./build/luna gpu        # dispositivo, driver, disponibilidade, cache, diagnostico
./build/luna gpu bench  # GPU vs CPU num matmul sintetico (F32 e Q4_K) + soltas vs grupo
LUNA_GPU=0 ./build/luna bench qwen2.5   # so CPU, para comparar
```

Dois limites para não criar expectativa errada: a GPU do celular
usa a **mesma RAM** que a CPU (memória unificada), então modelo
grande demais continua não cabendo; e a 1.6.2 ainda não foi medida
numa GPU de verdade — o shader novo foi validado quanto à correção
numa GPU por software (SwiftShader: F32 diff 4,3e-05, Q4_K diff
relativo 2e-04; e com x em F32 o Q4_K dá 1,07e-04), e o diagnóstico
prova 3x menos submits (30 soltos vs 10 em grupo), mas o ganho no
Mali-G52 só se confirma no celular. Meça no seu aparelho —
`luna gpu bench` e `luna bench` com e sem `LUNA_GPU=0`. Se nem o
prefill em lote na GPU superar a CPU, o padrão vira CPU e a GPU
fica só para experimento. Detalhes: [MELHORIAS.md](MELHORIAS.md) §19.

## Contexto e histórico (só em memória)

Dois problemas diferentes, duas soluções diferentes:

**1. O modelo precisa saber quem ele é.** Ao carregar um `.gguf`, o luna lê
do próprio arquivo o nome, a arquitetura, o número de parâmetros (soma dos
tensores), a quantização dominante e o contexto de treino, e coloca isso no
system prompt. Perguntar "quem é você?" passa a ser respondido com dados
reais, não com o que o modelo acha que é. `luna about qwen2.5` ou `/quem`
no chat mostram a mesma ficha.

**2. Contexto de 1 milhão de tokens não existe de verdade num celular.**
O KV cache cresce com cada token (Qwen2.5-0.5B: ~24 KB por token, ou seja
~24 GB para 1 M) e cada token novo custa mais que o anterior. O luna-lite
não finge uma janela gigante: usa a janela que o modelo e a RAM aguentam
(`--ctx N`, padrão 2048, limitada pelo KV cache de cada modelo) e, quando
ela enche, abre uma nova **ramificação** que herda um resumo de tudo o que
veio antes + os últimos turnos inteiros — em vez de descartar o começo da
conversa, como fazia até a 1.8.3.

**Ramificações (1.8.4).** Quando a conversa está prestes a bater no teto
da janela, o luna resume o que vai ficar para trás com o próprio modelo
(em pt-BR, só o essencial: fatos, decisões e o fio da conversa) e abre a
ramificação 2, depois a 3, a 4... Para você é uma conversa só: o terminal
mostra uma marca discreta na troca (`[ramificação 2 — resumo + últimos
turnos herdados]`) e o chat web mostra a mesma marca entre as mensagens.
`/ramificacoes` lista as ramificações (quantos turnos cada uma tem, se
herdou resumo) e `/ramificar` força a troca na hora. Os últimos turnos
herdados são os que cabem em 40% do espaço livre da janela; o resto vive
no resumo. Tudo só em memória: fechar o programa (ou reiniciar o
servidor) apaga as ramificações junto com a conversa. Em janela muito
curta (ex: MiniGPT, 128 tokens) o resumo nem cabe — a ramificação abre
só com os últimos turnos e avisa. Detalhes em [MELHORIAS.md](MELHORIAS.md) §25.

**O histórico vive só em memória.** Desde a 1.8.2 o projeto não tem mais
cérebro (memória de longo prazo), sessões salvas nem recall automático:
nada é gravado em disco, nada de conversas antigas entra sozinho na
resposta, e fechar o programa (ou reiniciar o servidor) apaga a conversa.
`/clear` no chat — ou "nova conversa" na página web — apaga a conversa
atual na hora. Quem usava o cérebro: os dados antigos continuam em
`~/.luna/brain/` no telefone, mas o luna não lê mais esse lugar; apague
à mão (`rm -rf ~/.luna/brain`) se não quiser guardar nada. Detalhes em
[MELHORIAS.md](MELHORIAS.md) §23.

**Custo honesto:** compactar exige reprocessar a janela, e este motor não
faz prefill em lote — no celular pode levar dezenas de segundos de vez em
quando. `--ctx N` controla o tamanho da janela (padrão 2048, limitada pelo
KV cache de cada modelo).

## Embeddings e busca semântica (1.7.0)

O modelo roda sem gerar texto e devolve o vetor do texto (hidden final
normalizado, dimensão = hidden do modelo). Pooling `last` (padrão, o
certo para modelos causais) ou `mean`:

```bash
./build/luna embed -m qwen2.5-0.5b "o gato dorme no sofa"   # dim 896, norma 1
./build/luna embed -m qwen2.5-0.5b --save gato.emb "gato"    # salva o vetor (.emb)
./build/luna similaridade -m qwen2.5-0.5b "gato" "cachorro"  # cosseno 0,887
./build/luna similaridade -m qwen2.5-0.5b "gato" "carro"     # cosseno 0,796
```

Os embeddings são avulsos: `embed` calcula o vetor de um texto e
`similaridade` compara dois textos na hora. Nada é guardado — desde a
1.8.2 não existe mais o cérebro que guardava o embedding junto com
cada lembrança (`brain add/buscar/stats/reindexar` saíram do projeto;
ver [MELHORIAS.md](MELHORIAS.md) §23).

**Limite honesto:** o Qwen2.5-0.5B é um modelo generativo, não um
modelo de embedding dedicado — os cossenos correm altos até para textos
sem relação (~0,7) e a ordem é o que vale (relacionado > não
relacionado). Scores reais e detalhes em
[MELHORIAS.md](MELHORIAS.md) §20.

`/clear` apaga a conversa atual. O servidor web mostra a identidade e
o histórico da conversa atual na própria página (`/api/identity`,
`/api/history`).

## Carregamento inteligente

Antes de carregar, `luna` lê a RAM disponível do sistema (`/proc/meminfo`
em Linux/Android, `sysctl` em macOS, `GlobalMemoryStatusEx` em Windows) e
avisa se o modelo + uma margem de segurança não cabem confortavelmente —
sem travar automaticamente (quantização e mmap fazem o tamanho em disco
não ser 1:1 com RAM residente), só pra você não ficar no escuro quando a
geração ficar lenta de repente (sinal clássico de swap).

Resolução de nome também é "inteligente" no sentido de não forçar você a
saber o caminho exato: `run`/`chat`/`serve` aceitam um pedaço do nome do
arquivo, procuram em `models/` e na pasta atual, e — importante — se
baterem com mais de um arquivo, mostram as opções em vez de escolher uma
ao acaso.

## Por que nenhuma flag de `-march` é forçada

A versão anterior deste projeto compilava qualquer build ARM64 assumindo
que o chip tinha a extensão `dotprod` do ARMv8.2 — o que não é garantido
(alguns SoCs de entrada não têm). Isso causava `SIGILL` (crash sem
mensagem nenhuma) em hardware sem essa extensão.

Aqui, o código que usa `dotprod` (`src/sdot.cpp`) é compilado com um
atributo de `target` por função, não pela flag global de build — então
compila em qualquer build ARM64 sem exigir nada do `-march`, e decide em
**tempo de execução**, lendo a capability real do chip
(`getauxval(AT_HWCAP)`), se usa essa aceleração ou cai no caminho
genérico (mais lento, sempre correto). Resultado prático: você compila
uma vez, roda em qualquer aparelho.

## Testes

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
cmake --build build -j
./build/luna_testes   # row_bytes, dequantização com cauda, fp16,
                      # todas as quantizações (tamanho, bloco e vetor
                      # de dequantização por tipo), tokenizer por
                      # caractere e BPE, sampler e GGUF corrompido,
                      # embeddings (cosseno, .emb, modelo real opcional)
```

## Estrutura

```
include/luna/      headers (um por arquitetura + infra compartilhada)
src/
  gguf.cpp          parser do formato .gguf (mmap, sem dependências)
  quant.cpp         dequantização de todos os tipos GGML (F32/F16/BF16,
                      Q4_0..Q8_1, Q2_K..Q8_K, Q1_0/Q2_0, IQ4_NL/IQ4_XS,
                      TQ1_0/TQ2_0, MXFP4/NVFP4, F8_E4M3, I8..I64, F64;
                      IQ com grade e variantes de GPU reconhecidos, sem
                      suporte, com motivo em pt-BR)
  sdot.cpp          matmul quantizado acelerado (dotprod com fallback)
  gpu.cpp           GPU Vulkan compute (deteccao, shader GEMM/GEMV F32 e Q4_K,
                      cache de pesos, fallback automatico para CPU; sem
                      LUNA_VULKAN vira stub — ver MELHORIAS.md §17)
  simd.cpp          rmsnorm/softmax/dot — NEON em ARM, escalar em x86
  tokenizer.cpp     BPE
  sampler.cpp       top-k/top-p/temperatura/repeat-penalty
  pool.cpp          thread pool simples
  sysinfo.cpp       RAM disponível (Linux/Android/macOS/Windows)
  mmproj.cpp        validador de projetor de visão (.gguf arch "clip"):
                      metadados clip.*, tipo do projetor, tensores da
                      torre ViT + projetor, compatibilidade modelo+mmproj,
                      cabeçalho de imagem (PNG/JPEG/BMP/PPM) — o encoder
                      de visão NÃO roda (ver MELHORIAS.md §11)
  models.cpp        descoberta de .gguf + resolução de nome parcial,
                      scan de modelos (só .gguf, pastas de modelo, até
                      3 níveis) + seleção por número/nome parcial
  engine.cpp        motor de chat compartilhado: identidade, contexto, histórico em memória (CLI + web)
  embed.cpp         embeddings (hidden final normalizado, cosseno, .emb)
  httpserver.cpp     servidor HTTP embutido (sockets puros) + página de chat
  factory.cpp       registro de arquiteturas, roteamento por família
  main.cpp          CLI: run, chat, auto, scan/procurar, serve, about, models, inspect, dump, tokenize, validate, mmproj, describe, gpu, embed, similaridade
  backends/<nome>/  um backend por arquitetura (forward pass escalar)
shaders/
  gemv.comp         compute shader Vulkan do matmul (F32 e Q4_K)
cmake/
  spv_to_header.cmake  embute o SPIR-V do shader no binario (build com Vulkan)
tools/
  gerar_gguf_teste.py              GGUF GPT-2 mínimo do MiniGPT (pesos aleatórios, sem torch)
  exportar_minigpt_para_gguf.py   exporta o .pt treinado para GGUF, com validação do tokenizer
tests/
  teste_unidade.cpp   testes unitários (ver "Testes" acima)
```

## Versionamento por família

Cada backend serve uma família de arch, não só um nome exato — `lfm2`
cobre `lfm2`, `lfm2.1`, `lfm2.2`...; `qwen2` cobre `qwen2`, `qwen2.5`...
Ver `arch_family()` e a tabela de famílias em
`include/luna/backend.h` — ela é a única fonte de verdade sobre qual
arch roda com qual backend. Isso só é seguro enquanto a sub-versão
mantém o mesmo layout de tensores; um point release que mude a
arquitetura de verdade precisa de família nova.

O contrário também é regra: uma família só é mapeada para um backend
quando o layout é comprovadamente o mesmo. `lfm1` não cai no backend
`lfm2` (geração anterior, arquitetura diferente) e `qwen` (1.x) não cai
no `qwen2` (MHA+bias+LogN em vez de GQA+YaRN) — as duas são
reconhecidas, mas sem backend, e o `validate`/`run` dizem isso em
português em vez de gerar lixo. Ver [MELHORIAS.md](MELHORIAS.md) §7.

## Adicionar uma arquitetura nova

1. `include/luna/<nome>.h` + `src/backends/<nome>/<nome>_backend.cpp`
   (implementa `IArchBackend` — ver qualquer backend existente como
   referência, `qwen2` é o mais simples)
2. Registra em `src/factory.cpp`
3. `cmake --build build` — o `CMakeLists.txt` já faz glob automático de
   `src/backends/*/*.cpp`, não precisa editar nada nele

## Correções aplicadas sobre a versão com prefill em lote

- `forward_batch` do Qwen3 agora divide lotes maiores que `MAX_BATCH` (32). Antes,
  `LUNA_BATCH` entre 33 e 64 (ou `luna verify --text` com texto longo) escrevia fora dos
  buffers (estouro de heap, achado com AddressSanitizer). O teto de `LUNA_BATCH` é 32.
- `fp32_to_fp16` trunca → arredonda (IEEE, par mais próximo). A versão antiga errava ~50% dos
  valores, sempre para baixo (viés de -0,035%); agora 0 divergências contra o numpy em 700 mil
  valores. Importa porque o KV cache em f16 usa essa função em todo token.
- O prompt de sistema padrão voltou a incluir arquitetura, tamanho e quantização do modelo.
- `general.size_label` (ex: "0.6B"), quando existe no GGUF, aparece na ficha e no prompt; a
  soma dos tensores pode contar embeddings duplicados e mostrar mais que o tamanho real.

## Mudanças desta revisão

- **Famílias de arquitetura:** `arch_family()` agora aceita qualquer versão da família
  (`qwen2`, `qwen2.5`, `qwen2_5`, `lfm2.5`, ...; digitos colados como `qwen35` NAO casam: e o Qwen3.5, outra arquitetura). Variantes com letras
  (`qwen2moe`, `qwen2vl`) continuam fora de propósito: são arquiteturas diferentes.
  Para uma família nova, basta incluí-la em `kFamilies` em `include/luna/backend.h`.
- **Velocidade:** novo `src/fastmm.cpp` com kernels int8 para Q4_K, Q5_0, Q6_K e Q8_0
  (antes só Q4_K/Q5_0/Q8_0 e só em ARM com dotprod). No x86 há despacho
  AVX-512/AVX2 em tempo de execução. O fallback SIMD fora do NEON agora vetoriza.
  Thread pool sem cópia de `std::function` e com trabalho em blocos.
  Qwen2: RoPE com tabelas, atenção sem alocação (e paralela em contexto longo),
  prefill em lote (até 32 tokens por vez, `LUNA_BATCH=1` volta ao modo antigo) calculando o LM head
  só no último token, `reset()` não zera mais o KV cache.
- **Robustez:** parser GGUF não derruba mais o programa com arquivo corrompido;
  `--temp 0` agora é guloso de verdade; `/temp` e `/max` sem argumento não leem fora da string.
- **Qwen2, prefill em lote:** o prompt é processado em blocos de até 32 tokens, lendo cada
  linha de peso uma vez por bloco (antes, o modelo inteiro era relido a cada token).
  `LUNA_BATCH=1` volta ao modo token a token. Resultado idêntico ao modo antigo nos testes.
- **Chat legível:** a linha de depuração por token (tempo e média) agora só aparece com
  `LUNA_TRACE=1`; o resumo final (`[inf] N tokens em ...`) fica em linha própria.
- **Lembranças:** `LUNA_RECALL=0` desliga a injeção de lembranças do cérebro na mensagem
  (`LUNA_RECALL=1` limita a uma). Padrão: 3.
