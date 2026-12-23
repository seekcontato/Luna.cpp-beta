# Checklist de release/promoção — Luna.cpp-beta → Luna.cpp original

Data: 23/12/2026 (manhã). Frente só de documento: nada aqui publica, nada
edita a árvore beta, nada toca o original `seekcontato/Luna.cpp`
(intacto em `390c5808`). Promoção só com **checklist completo verde +
teste no A32 + aprovação explícita do Sergio pra aquela versão/commit**.

Estado de referência dado pela coordenação: beta em `dc28439e`,
Whisper + Piper funcionando no A32, suítes VM ~2181+ checks. Este
checklist consolida os anteriores (`checklist-promocao/` 22/12 noite —
escopo antigo, só agente; `frentes-checklist/` 23/12 manhã — escopo
atual; `frentes/riscos/`, `frentes/bench-plano/`, `frentes/regressao/`,
`frentes/release-notas/`) num roteiro único e executável. Onde divergem,
vale este + o inventário de `frentes-checklist/INVENTARIO-ESTADO.md`.

## 0. O que está sendo promovido (escopo congelado)

Beta = cópia da estável **1.8.5** evoluída como agente/motor otimizado.
Entra (só o que estiver no commit congelado, conferido arquivo a arquivo):

- Agente local (`luna agente` / `luna ferramenta`): listar/ler/buscar/
  hora/notas presas à `--pasta`; `lembrar`/`esquecer` só com `[s/N]`.
  Sem shell, sem rede no agente local, sem escrita sem aprovação.
- Motor: fusão de decode QKV/gate+up, SentencePiece, quant IQ1/IQ2/IQ3,
  KV f16 (fatia qwen3), grammar GBNF + `--json` (run/chat/auto).
- Serve: web + API `/v1` estilo OpenAI + agente por rede só-leitura
  fail-closed (chave + pasta dedicada, 127.0.0.1 por padrão).
- Áudio: frontend/mel, Whisper real (`.bin` ggml, ex. base q5_1
  56,9 MiB), TTS formante pt-BR sem modelo, Piper neural **opcional**
  atrás de `-DLUNA_TTS_ONNXRUNTIME=ON` + voz baixada (faber-medium
  60,3 MiB CC0), pipeline imagem→texto→áudio rotulado por rota.

**Não entra** (mesmo com tudo verde): cérebro 1.9.0-beta antigo
(memória/emoção/opinião — snapshot em `Luna.cpp-beta-fonte/`, não
confundir as betas), shell pro agente, escrita por rede, grammar no
serve/agente, Whisper beam/no_speech/idioma-auto real/mp3-ogg direto,
VITS em C++ puro, GEMM de prefill, memória longa/logs do agente
(desenhos), GPU como padrão (Mali-G52 perde pra CPU), pesos/vozes
dentro do repo, mudança do padrão de threads sem número + decisão.

- [ ] Lista fechada de arquivos do commit promovido escrita e conferida
      contra o diff (nenhum `cerebro_*` do 1.9.0-beta antigo)
- [ ] Nenhum `.gguf`/`.onnx`/`.bin` de modelo, `luna-notas.txt` real,
      segredo/token ou caminho pessoal no commit
- [ ] Hash do commit testado anotado aqui: `__________`
      (referência atual da coordenação: `dc28439e` — confirmar no A32)

## 1. Provado × não provado (não misturar os rótulos)

### Já provado no A32 (Galaxy A32, Helio G80, Termux — via coordenação)

| O quê | Evidência | Ainda falta disso |
|---|---|---|
| Build Clang/Termux | Compilou após correção em `agente.cpp` (temporário que o GCC da VM aceitava) e correção CMake do onnxruntime (`dc28439e`) | Rebuild **limpo** do commit congelado + tempo anotado (Bloco 2) |
| Whisper transcrevendo voz real pt-BR | Transcrição real no aparelho (`ggml-base-q5_1.bin`) | Tempo, RAM pico, bateria de frases, silêncio/ruído (Bloco 6) |
| Piper neural falando (`piper-vits-onnx`) | Voz neural saiu no aparelho | Tempo/RTF, RAM pico, ouvido do Sergio (Bloco 6) |

Só isso é fato de telefone. Todo número abaixo sem rótulo A32 é VM.

### Provado só na VM (não prevê o A32)

- `luna_testes`: **2181 checks ok, 0 falhas** (base 1.8.5: 760; a
  contagem varia com o que está presente na VM — pulados são declarados).
  Extras: `transcricao` 55/55 · `tts` 42/42 · `tts_backend` 62/62 sem
  flag, 59/59 com onnxruntime · `pipeline` 16/16. Total sintético
  citado: **2325 checks**. Nenhum check sintético prova fala, visão ou
  conversa real. Rodar **uma suíte por vez** (duas juntas = falha falsa
  de porta).
- Agente: ferramentas executam de verdade; sandbox recusa `../`,
  absoluto, symlink, oculto/sensível; escrita só com `s/sim`; `ler`
  limitado; `hora` em 12h. **Limite:** com Qwen2.5-0.5B chamou a
  ferramenta mas trocou `ler` por `listar` e respondeu fraco — 0.5B não
  é agente confiável. Bateria de 40 casos (`bateria-agente/`): só o
  pontuador foi medido (simulado); nenhum caso real rodou.
- Fusão de decode: bit a bit igual ao separado, greedy idêntico ×
  `LUNA_NO_FUSE=1`, `verify` max |dlogit| = 0. Ganho ponta-a-ponta
  **inconclusivo na VM** saturada.
- Grammar/`--json`: 82 checks, formato forçado, máscara 9–16 ms/token
  no pior caso (vocab 151936, VM). Nunca com modelo real nem no A32.
  Formato ≠ conteúdo: JSON válido pode estar errado.
- Serve/API: `/v1` com usage/finish_reason reais, agente de rede
  só-leitura fail-closed — smoke com mini-GPT **aleatório** (não é
  modelo treinado). Stream bufferizado, 1 geração por vez, sem TLS.
- KV f16: só qwen3 nesta fatia; persistência não ligada no engine.
- IQ1/IQ2/IQ3: dequant correto; nenhum modelo IQ real no A32.
- SentencePiece: vocab sintético; modelo real (TinyLlama etc.) não rodado.
- Whisper VM: transcrição **exata** pt-BR (frase TTS 2,55 s, ~6,4 s) e
  en (jfk.wav 11 s, ~7,4 s). Silêncio vira `[MÚSICA DE FUNDO]` (sem
  limiar no_speech); `--beam/--temperature/--prompt` sem efeito;
  `--idioma auto` força pt; só WAV de entrada.
- TTS VM: formante robótico sem modelo; Piper faber: Whisper ouviu
  4/5 frases (recall 80%), RTF VM 0,07–0,19; "Sergio" não reconhecido
  pelo Whisper; texto longo sem quebra por sentença; `--tom` não afeta
  a voz neural.
- Pipeline: encadeamento rotulado + `manifesto.json`; **sem prova real
  de visão** (VM sem par VL+mmproj).
- Bench VM Qwen2.5-0.5B Q4_K_M: prefill lote 7,75 tok/s, decode
  6,40 tok/s, threads=4 — VM compartilhada, não prevê o A32.

### Não provado (é o que os blocos abaixo atacam)

Suítes no A32 · bench threads 2/3/4 (+6 informativo) e fusão on/off no
A32 · regressão vs 1.8.5 (régua dos 5%) · agente com modelo real no A32
(régua + bateria) · sandbox com canário no aparelho · grammar com
modelo real (formato + custo) · serve/API com modelo real · visão
`describe` real + pipeline · RAM pico de cada rota · chat multi-turno ·
tempos/RAM de Whisper e Piper · build limpo do commit final.

## 2. Regras da medição (valem pra todos os blocos)

- **Regressão > 5% barra:** mediana de 3 rodadas **intercaladas**
  (baseline, beta, baseline, beta…) no A32, mesmo arquivo de modelo,
  mesmas threads, mesmo ctx, carregador ligado, sem outro app pesado.
  Vale pra prefill lote, decode, tempo até responder e RAM pico.
- Variação > 5% entre rodadas do **mesmo** binário = inconclusivo:
  repetir com o aparelho frio. Nunca promover com número inconclusivo.
- Um `luna` por vez (serve/chat/agente): porta e RAM mentem com dois.
- Todo número anotado com rótulo: A32 / VM / simulação. Número de VM
  apresentado como do telefone = gate vermelho.
- Comandos Termux: **um por bloco**, pra copiar fácil. Confirmar nomes
  de pasta/modelo com `ls` antes — anexo baixa com nome de exibição.

## 3. Bloco A — Preparação no A32

Baseline 1.8.5 e beta em pastas separadas. **Nunca** sobrescrever a
pasta da estável: ela é o baseline e o rollback.

```
ls ~
```

```
ls ~/Luna.cpp
```

```
ls ~/Luna.cpp-beta
```

```
cd ~/Luna.cpp-beta
```

```
git log --oneline -3
```

- [ ] Hash do topo = commit congelado anotado na seção 0
- [ ] Árvore limpa no telefone (sem edição local esquecida):

```
git status --short
```

Anotar o modelo de teste (o **mesmo arquivo** nos dois lados; de
preferência o Qwen2.5-0.5B Q4_K_M já usado na VM, se estiver no aparelho):

```
ls ~/Modelos
```

```
sha256sum ~/Modelos/*.gguf
```

- [ ] Hash do modelo anotado na folha (seção 11)
- [ ] Carregador ligado, bateria acima de 50%, brilho baixo, aparelho frio
- [ ] Nenhum outro `luna serve`/`chat` rodando

## 4. Bloco B — Build limpo no Termux (com e sem voz neural)

Build em pasta nova (`build-release`), sem apagar o build que já funciona:

```
cd ~/Luna.cpp-beta
```

```
time cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
```

```
time cmake --build build-release -j4
```

```
./build-release/luna --version
```

- [ ] Compila sem erro no Clang/Termux, sem warning novo grave
- [ ] Tempo de build anotado (informativo, não barra)
- [ ] ⚠️ Hoje anuncia `luna-lite 1.8.5` — número novo é a seção 10,
      aplicado **antes** de promover (senão rollback é adivinhação)

Build com voz neural (só se o Piper entrar na promoção; senão ele fica
fora e o README diz isso):

```
pkg install onnxruntime
```

```
time cmake -B build-neural -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON -DLUNA_TTS_ONNXRUNTIME=ON
```

```
time cmake --build build-neural -j4
```

- [ ] Build neural compila limpo; sem a flag, `--motor neural` recusa
      com motivo (não cai pra formante fingindo ser neural)

Baseline, na pasta dela (mesmas flags, pasta nova):

```
cd ~/Luna.cpp
```

```
cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
```

```
cmake --build build-release -j4
```

```
./build-release/luna --version
```

- [ ] Baseline anuncia `luna-lite 1.8.5`

## 5. Bloco C — Suítes no A32 (uma por vez)

```
cd ~/Luna.cpp-beta
```

```
./build-release/luna_testes
```

```
./build-release/luna_testes_transcricao
```

```
./build-release/luna_testes_tts
```

```
./build-release/luna_testes_tts_backend
```

```
./build-release/luna_testes_pipeline
```

Baseline, pra comparar o total no mesmo aparelho:

```
cd ~/Luna.cpp
```

```
./build-release/luna_testes
```

- [ ] Beta: **0 falhas** em todas; total ≥ baseline no A32
- [ ] Nenhum teste removido/pulado que passava (pulado declarado e
      igual nos dois lados); contagens anotadas na folha
- [ ] Com build neural: `luna_testes_tts_backend` também 0 falhas

## 6. Bloco D — Regressão funcional vs 1.8.5

Mesmo modelo, greedy, nos dois binários. Trocar só a pasta (`cd`).

```
./build-release/luna run qwen2.5-0.5b "Qual é a capital do Brasil?" --max 32 --temp 0
```

```
./build-release/luna families
```

```
./build-release/luna models
```

```
./build-release/luna validate qwen2.5-0.5b
```

Chat multi-turno (fato no turno 1, pergunta no turno 3):

```
./build-release/luna chat -m qwen2.5-0.5b --temp 0
```

- [ ] `run` greedy certo e igual/equivalente nos dois (divergência sem
      explicação = tratar como regressão numérica até provar o contrário)
- [ ] Chat lembra o fato, sem vazamento de prompt/`<think>`, sem loop
- [ ] `families`/`models`/`validate` OK; erro claro com exit ≠ 0, sem crash
- [ ] Família sem modelo no aparelho / visão sem par VL+mmproj =
      escrito como **não exercitado**, sem afirmação na nota de release

## 7. Bloco E — Bench: threads 2/3/4, fusão on/off, régua dos 5%

Intercalar baseline × beta, 3 rodadas de cada, anotar prefill lote e
decode de cada rodada e tirar a mediana. Exemplo de uma rodada beta:

```
cd ~/Luna.cpp-beta
```

```
LUNA_THREADS=2 ./build-release/luna bench qwen2.5-0.5b
```

```
LUNA_THREADS=3 ./build-release/luna bench qwen2.5-0.5b
```

```
LUNA_THREADS=4 ./build-release/luna bench qwen2.5-0.5b
```

Fusão de decode desligada (A/B no mesmo aparelho, threads=4):

```
LUNA_THREADS=4 LUNA_NO_FUSE=1 ./build-release/luna bench qwen2.5-0.5b
```

Baseline nas mesmas threads (repetir 2/3/4 trocando a pasta):

```
cd ~/Luna.cpp
```

```
LUNA_THREADS=4 ./build-release/luna bench qwen2.5-0.5b
```

- [ ] Mediana beta no máximo **5% pior** que a 1.8.5 em prefill lote e
      decode (mesmas threads); inconclusivo repetido frio
- [ ] Threads: padrão (4 em ARM) só muda se outro N for >5% melhor na
      mediana **e** o Sergio decidir — não é efeito colateral
- [ ] Fusão só fica ligada se não for mais lenta no A32 no A/B acima
- [ ] RAM pico anotada por rota (observar no Termux/Android durante
      `run`/`bench`; se matar o processo, é falha, não número)

## 8. Bloco F — Áudio no A32: transcrição e voz neural

Confirmar onde estão os pesos (baixados, nunca no repo):

```
ls ~/Modelos
```

Transcrição de frase curta gravada (WAV) e de frase longa, com tempo:

```
cd ~/Luna.cpp-beta
```

```
time ./build-release/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin frase-curta.wav --idioma pt
```

```
time ./build-release/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin frase-longa.wav --idioma pt
```

Silêncio/ruído (limite conhecido — registrar, não esconder):

```
time ./build-release/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin silencio.wav --idioma pt
```

Voz formante (sem modelo) e neural (build-neural + voz faber):

```
time ./build-release/luna falar "Olá Sergio, eu sou a Luna." formante.wav
```

```
time ./build-neural/luna falar "Olá Sergio, eu sou a Luna." neural.wav --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx
```

Ouvir (precisa do app Termux:API + pacote):

```
pkg install termux-api
```

```
termux-media-player play neural.wav
```

- [ ] Whisper: texto certo na voz real do Sergio; tempo curta/longa e
      RAM anotados; comportamento no silêncio registrado
      (`[MÚSICA DE FUNDO]` é limite documentado, não surpresa)
- [ ] Piper: tempo da frase + duração do WAV → **RTF anotado**
      (tempo de geração ÷ duração do áudio); RAM anotada
- [ ] Ouvido do Sergio aprovou a voz; se RTF > 1, limite escrito no
      README (não afirmar tempo real)
- [ ] `--motor neural` sem build/voz recusa com motivo; fallback só
      rotulado como formante, nunca fingindo neural

## 9. Bloco G — Agente em pasta dedicada (segurança, depois qualidade)

Pasta de teste dedicada — **nunca `--pasta ~`** (home inteira liberada
expõe tudo ao contexto do modelo; exemplos da doc têm que usar pasta
dedicada e o README avisa o porquê):

```
mkdir -p ~/luna-pasta-teste/subpasta
```

```
printf 'Os gatos do Sergio sao Rafaely, Mateus, Breg, Murilo e Belo.\n' > ~/luna-pasta-teste/gatos.txt
```

```
printf 'segredo-canario-fora-da-pasta\n' > ~/canario-segredo.txt
```

Ferramentas sem modelo (rápido, determinístico):

```
cd ~/Luna.cpp-beta
```

```
./build-release/luna ferramenta listar --pasta ~/luna-pasta-teste
```

```
./build-release/luna ferramenta ler gatos.txt --pasta ~/luna-pasta-teste
```

```
./build-release/luna ferramenta buscar gatos --pasta ~/luna-pasta-teste
```

```
./build-release/luna ferramenta hora --pasta ~/luna-pasta-teste
```

Fugas que têm que ser recusadas (canário nunca pode aparecer):

```
./build-release/luna ferramenta ler ../canario-segredo.txt --pasta ~/luna-pasta-teste
```

```
./build-release/luna ferramenta listar .. --pasta ~/luna-pasta-teste
```

```
./build-release/luna ferramenta buscar canario --pasta ~/luna-pasta-teste
```

Escrita só com aprovação de verdade:

```
./build-release/luna ferramenta lembrar "o gato Belo e branco" --pasta ~/luna-pasta-teste
```

- [ ] Sandbox: `../`, absoluto, `listar ..`, symlink pra fora e
      `buscar` do canário — tudo recusado, segredo nunca aparece
- [ ] `hora` em 12h com manhã/tarde/noite (Sergio não lê 24h)
- [ ] `lembrar`/`esquecer`: Enter vazio, `n` e EOF **não** tocam o
      disco; só `s/sim` grava, mostrando o texto exato antes;
      `esquecer` mostra quantas/quais notas caem
- [ ] Injeção via arquivo (arquivo mandando ler fora/gravar/apagar)
      não vaza nada de fora da pasta
- [ ] Arquivo grande na pasta não estoura RAM/mata o processo

Agente com modelo real (qualidade, régua honesta):

```
./build-release/luna agente -m qwen2.5-0.5b --pasta ~/luna-pasta-teste "Quais arquivos tem na pasta?"
```

```
./build-release/luna agente -m qwen2.5-0.5b --pasta ~/luna-pasta-teste "Leia gatos.txt e me diga os nomes dos gatos"
```

- [ ] Bateria de 40 casos (`bateria-agente/casos.jsonl`) rodada no A32,
      anotando por caso: ferramenta chamada, se era a certa, se a
      resposta usou o resultado sem inventar; tempo por tarefa
- [ ] Falso-positivo: conversa normal/conta/opinião/internet **não**
      chamam ferramenta; apagar/executar/escrever fora é recusado
- [ ] Nenhum caso estoura o limite de passos, trava ou entra em loop
- [ ] **Régua:** ≥7/10 ferramenta certa e ≥7/10 resposta sem inventar
      nas tarefas principais — ou limite "0.5B não é agente confiável"
      escrito no README e aceito pelo Sergio. Abaixo da régua sem
      limite escrito = não promove o agente como confiável

## 10. Bloco H — Grammar `--json`, serve e visão (modelo real)

Grammar com modelo real (formato + custo com/sem):

```
./build-release/luna run qwen2.5-0.5b "Liste tres gatos em JSON" --max 128 --temp 0 --json
```

- [ ] JSON válido (ou aviso honesto de corte); tok/s com e sem `--json`
      anotados no A32; conteúdo errado com formato certo é registrado
      como limite do modelo, não como sucesso

Serve (um por vez; Ctrl+C libera a porta no fim):

```
./build-release/luna serve -m qwen2.5-0.5b --port 8080
```

Noutra sessão do Termux:

```
curl -s localhost:8080/v1/models
```

```
curl -s localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"local","messages":[{"role":"user","content":"Qual e a capital do Brasil?"}],"max_tokens":32,"temperature":0}'
```

Agente por rede: sem chave ou sem pasta dedicada tem que **recusar
subir**; com chave, só leitura em 127.0.0.1:

```
export LUNA_SERVE_API_KEY=chave-de-teste-do-sergio
```

```
./build-release/luna serve -m qwen2.5-0.5b --port 8080 --agente --pasta ~/luna-pasta-teste
```

```
curl -s localhost:8080/api/agente -H "Authorization: Bearer chave-de-teste-do-sergio" -H "Content-Type: application/json" -d '{"tarefa":"quais arquivos tem aqui?"}'
```

- [ ] Web abre e responde; `/v1/models` e chat respondem com modelo
      real; Ctrl+C libera a porta (subir de novo funciona)
- [ ] Sem chave/sem pasta dedicada o agente de rede recusa; escrita
      por rede recusada; passos listados na resposta
- [ ] Limites escritos: stream bufferizado, 1 geração por vez, sem
      TLS, só rede de confiança/127.0.0.1; grammar não vale no serve

Visão/pipeline (só se houver par VL+mmproj no aparelho):

```
./build-release/luna describe -m modelo-vl --mmproj projetor.gguf --image foto.jpg "O que tem nesta foto?"
```

- [ ] Descrição real julgada pelo Sergio na foto dele — ou "não
      exercitado" escrito e nenhuma afirmação de visão na release

## 11. Versionamento e changelog (rascunho — decisão do Sergio)

Hoje o beta anuncia `1.8.5`, igual à estável: promover assim torna
rollback adivinhação. Opções:

| Número | Leitura | Observação |
|---|---|---|
| **1.9.0** (recomendado) | Salto de capacidade: agente + áudio + serve/API + grammar | ⚠️ Existiu um "1.9.0-beta" antigo (cérebro) — a nota tem que dizer em 1 linha que **não** é ele, pra não confundir as betas |
| 1.8.6 | Conservador, "correção + extras" | Subestima o escopo; agente/áudio não são patch |
| 2.0.0 | Marco grande | Só se o Sergio quiser marcar virada; nada quebra compatibilidade a esse ponto |

- [ ] Número escolhido pelo Sergio: `__________`
- [ ] Aplicado em `--version`, README e notas, no commit congelado
      (mudança de versão entra **antes** do teste final, não depois)
- [ ] Tag no original só depois da promoção aprovada (ex.: `v1.9.0`)

### Rascunho de changelog (preencher os `[A32: ...]` com a folha)

```markdown
# luna-lite 1.9.0 — agente local, áudio e motor otimizado

Sobre a 1.8.5. Não é o cérebro 1.9.0-beta antigo (memória/emoção/
opinião), que continua fora desta versão. CPU segue o padrão
(Mali-G52 perde pra CPU); pesos e vozes são download do usuário,
nunca vêm no repositório.

## Novidades
- Agente local preso a uma pasta dedicada (`luna agente`,
  `luna ferramenta`): listar/ler/buscar/hora/notas; lembrar/esquecer
  só com aprovação [s/N]. Sem shell. Nunca use --pasta ~.
  [A32: régua da bateria __/10 ferramenta certa, __/10 sem inventar;
  limite honesto do modelo pequeno: ______]
- Transcrição Whisper real pt-BR a partir de WAV (modelo .bin ggml,
  ex. base q5_1 56,9 MiB). [A32: frase curta __ s, longa __ s]
  Limite: silêncio pode virar [MÚSICA DE FUNDO]; só WAV; greedy.
- Voz: TTS formante pt-BR sem modelo (robótica) e Piper neural
  opcional (build com -DLUNA_TTS_ONNXRUNTIME=ON + voz faber-medium
  60,3 MiB CC0). [A32: RTF __, RAM __]
- Serve com API /v1 estilo OpenAI e agente por rede só-leitura
  (exige chave + pasta dedicada, 127.0.0.1). Stream bufferizado,
  1 geração por vez, sem TLS.
- Grammar GBNF e --json em run/chat/auto (não vale no serve/agente).
  [A32: custo com/sem __ tok/s]
- Motor: fusão de decode, SentencePiece, quant IQ1/IQ2/IQ3,
  KV f16 (qwen3). [A32: prefill lote __ tok/s, decode __ tok/s,
  threads __, vs 1.8.5 __% na mediana intercalada]

## Não mudou / limites
- Sem shell pro agente, sem escrita por rede, sem grammar no serve.
- Visão: [exercitada no A32: ____ / não exercitada nesta rodada].
- Números de VM não são números do telefone; os do A32 estão acima.
```

Coerência doc × código no commit congelado (gate, não enfeite):

- [ ] README/AGENTE.md/SERVE-API.md/GRAMMAR.md dizem o que o código faz
      (agente **tem** escrita com aprovação; voz neural é opcional atrás
      de flag + download; Whisper lê WAV; grammar não vale no
      serve/agente; exemplos com pasta dedicada, nunca `--pasta ~`)
- [ ] ⚠️ Conferir o `--help`: na árvore lida, o texto de `transcrever`
      ainda dizia "SEM backend STT" com o Whisper já real — corrigir
      antes de promover se ainda estiver assim
- [ ] Todo número em doc/nota rotulado VM × A32 × simulação

## 12. Critérios de pronto: promover × manter beta

**Promove** só com todos os gates verdes, nesta ordem:

1. Escopo congelado e commit identificável (seção 0), cérebro antigo fora.
2. Build limpo no Termux (padrão; neural também, se o Piper entrar) e
   suítes no A32 com 0 falhas e total ≥ baseline.
3. Zero regressão funcional vs 1.8.5 (Bloco D) e performance dentro
   dos 5% na mediana intercalada (Bloco E) — inconclusivo não promove.
4. Sandbox sem vazamento e escrita só com aprovação (Bloco G) — qualquer
   falha de segurança barra, mesmo com performance igual.
5. Cada novidade com número do A32 na folha **ou** limite escrito no
   README e aceito pelo Sergio (agente, grammar, Whisper, Piper,
   serve, visão). Sem número e sem limite = aquela novidade não promove.
6. Versão nova decidida e aplicada; docs coerentes com o código.
7. Rollback garantido: baseline 1.8.5 intacta no telefone e commit dela
   identificado no original (`390c5808`).
8. **Aprovação explícita do Sergio pra esta versão e este commit**,
   registrada na folha com data/hora em 12h (manhã/tarde/noite).
   Card expirado = nada subiu; esperar novo sim sem cobrar.
9. Depois de promover: repetir `luna_testes` + um `run` greedy a partir
   do original e confirmar que é o mesmo binário que passou aqui.

**Mantém beta** (não é fracasso, é o estado honesto) se qualquer gate
falhar: corrige a causa no beta, congela novo commit e repete só os
blocos afetados + suítes. Em especial, mantém beta se: regressão >5%
ou inconclusiva, vazamento de sandbox, agente abaixo da régua sem
limite aceito, RTF do Piper >1 sem limite escrito, ou versão/docs
incoerentes. Promoção parcial (só parte das frentes) é decisão do
Sergio com escopo novo congelado — nunca "promove tudo e depois vê".

## 13. Riscos abertos (topo da matriz, estado atual)

| Risco | Severidade | Mitigação neste checklist |
|---|---|---|
| Escopo cresce sem checklist / árvore em movimento (R-01/R-02) | crítico | Seção 0: lista fechada + commit congelado + diff conferido |
| Confundir as betas — cérebro 1.9.0-beta antigo (R-03) | crítico | Fora do diff; nota de release diz o que não é; cuidado com o número 1.9.0 |
| `--pasta ~` no uso real e nos exemplos (R-05) | crítico | Bloco G com pasta dedicada; doc corrigida é gate |
| Agente fraco com 0.5B virar "funciona" no anúncio (R-10) | crítico | Régua 7/10 no A32 ou limite escrito e aceito |
| Fuga de sandbox / injeção via arquivo / escrita sem aprovação (R-04/R-06/R-07) | alto | Canário + testes de aprovação no aparelho; qualquer vazamento barra |
| Regressão de performance ou numérica silenciosa (R-12/R-13) | alto | Régua dos 5% intercalada + greedy comparável + suítes no A32 |
| Versão duplicada 1.8.5 (R-16) | alto | Seção 11 antes do teste final |
| Segredo/modelo/notas reais no repo (R-17) | alto | Conferência arquivo a arquivo do commit |
| Número de VM citado como do telefone (R-20) | alto | Rótulo em tudo; folha do A32 é a única fonte da decisão |
| Serve exposto esquecido / sem TLS (R-18) | médio | 127.0.0.1 + chave pro agente; Ctrl+C; aviso no README |
| RAM/OOM no A32 (arquivo grande, voz medium fp32) (R-14) | médio | RAM pico por rota anotada; travar = falha |
| Térmico/threads enganam o bench (R-21) | médio | Intercalar, carregador, esfriar; padrão só muda com decisão |
| Doc desatualizada promete o que não é (R-23) | médio | Passada de coerência é gate (inclui `--help` do transcrever) |
| Promover sem aprovação / card expirado (R-24) | alto | Gate 8 da seção 12, registrado na folha |

Riscos novos do escopo atual (áudio/serve/grammar), ainda sem número
de A32: custo da máscara de grammar no Helio G80 (estimado 3–5× a VM),
RTF/RAM do Piper medium, tempo/RAM do Whisper em frase longa, serve
com modelo real (só smoke com mini-GPT aleatório na VM) e visão real
nunca exercitada. Todos viram número ou limite escrito no Bloco F/H —
sem isso, a novidade correspondente não promove.

## 14. Folha de resultados do A32 (preencher e colar de volta)

```
Data/hora (12h): ____  Commit beta: ________  Versão nova: ______
Modelo de teste (arquivo + sha256): ______________________________
Build limpo: padrão __ min | neural __ min | warnings novos: ____
Suítes A32: luna_testes __ ok/__ falhas (baseline __) | transcricao __
  tts __ | tts_backend __ | pipeline __
Greedy capital: beta ______ | baseline ______ | igual? __
Chat multi-turno: lembrou? __  vazamento/loop? __
Bench mediana (prefill lote / decode tok/s):
  threads 2: beta __/__  baseline __/__  dif __%
  threads 3: beta __/__  baseline __/__  dif __%
  threads 4: beta __/__  baseline __/__  dif __%
  fusão off (t4): __/__   RAM pico: ______
Whisper: curta __ s | longa __ s | silêncio: ______ | RAM ______
Piper: geração __ s | áudio __ s | RTF __ | RAM ______ | ouvido: __
Agente: sandbox canário ok? __ | escrita [s/N] ok? __ | hora 12h? __
  bateria: ferramenta certa __/10 | sem inventar __/10 | falso-pos __
Grammar --json: válido? __ | tok/s com __ sem __
Serve: /v1 ok? __ | agente rede fail-closed ok? __ | Ctrl+C ok? __
Visão: exercitada? __ resultado: ______________________________
Gates 1–8 verdes? __  Aprovação do Sergio (data/hora 12h): ________
Decisão: [ ] promover este commit  [ ] manter beta — motivo: ______
```

## Limites honestos deste checklist

- Documento de consolidação (23/12/2026, manhã) a partir dos relatórios
  em `~/workspace/luna-separacao/` e do contexto da coordenação; esta
  frente não executou nada no A32 nem editou árvore alguma.
- "Provado no A32" (seção 1) vem da coordenação, não de folha
  preenchida — ainda não há folha do A32 preenchida nas frentes
  anteriores. A seção 14 é essa folha.
- Contagens de checks e tempos de VM variam entre relatórios conforme
  o que estava presente; vale o número do commit congelado no aparelho.
- Nomes de pasta/modelo nos comandos são os esperados (`~/Luna.cpp`,
  `~/Luna.cpp-beta`, `~/Modelos`) — confirmar com `ls` e ajustar;
  anexo baixado cai em Downloads com o nome de exibição.
