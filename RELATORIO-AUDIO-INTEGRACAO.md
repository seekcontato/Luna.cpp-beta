# Integração de áudio — Luna.cpp-beta (frentes A+B+C+D na trabalho-beta)

Data: 2026-12-23 (madrugada). Árvore: `~/workspace/luna-separacao/trabalho-beta/`.
Original `seekcontato/Luna.cpp` **intocado**; **nada publicado** (promoção é
decisão do Sergio, com checklist). Backup pré-integração (sem `build/`):
`/tmp/trabalho-beta-antes-audio.tgz` (efêmero, só desta sessão/VM).

**Honesto, na frente:** transcrição real ainda **não existe** — interface,
frontend e recusa honesta estão integrados, backend STT não. TTS é
**formante, voz robótica**. Todos os tempos abaixo são **da VM, não do A32**;
nada foi testado no celular/Termux nem com microfone real.

## O que entrou (4 comandos no mesmo binário `luna`)

| Comando | Frente | Estado real |
|---|---|---|
| `luna audio info\|mel <wav>` | A entrada | WAV PCM16 mono/estéreo + resample linear + log-mel (molde Whisper). Sem modelo de áudio: mede/despeja features (`LUNAMEL1`). Detalhe: `RELATORIO-AUDIO.md`. |
| `luna transcrever -m <stt\|nome-parcial> <wav>` | B transcrição | Interface plugável `ITranscriptionBackend`, frontend WAV (PCM 8/16/24/32, float, multicanal→mono 16 kHz) + log-mel, sonda GGUF, recusa honesta (whisper etc. reconhecidos **sem backend**, saída 3). `--sintetico` só prova a interface, saída marcada. |
| `luna falar "texto" [saida.wav]` | C TTS | Formante/grapheme pt-BR próprio, sem modelo/download, WAV PCM16 mono 22050 Hz. Voz robótica. `--voz/--tom/--velocidade/--taxa/--fonemas`. |
| `luna pipeline --imagem <foto> "pergunta"` | D pipeline | imagem → descrição → resposta → áudio, cada etapa **rotulada pela rota** (terminal + `manifesto.json`). Subprocessos `describe`/`run` do **próprio binário** (argv[0]; `--luna` troca), sem shell. |

Decisões da integração (além de copiar as frentes):

1. **CLIs em arquivos próprios** (`src/transcrever_cli.cpp`,
   `src/falar_cli.cpp`, `src/pipeline_cli.cpp`, funções
   `cmd_transcrever/cmd_falar/cmd_pipeline` declaradas nos headers) — o
   `src/main.cpp` só ganhou includes, 3 linhas de usage (contagem de `%s`
   23→26 conferida no `--help`), dispatch e os itens 2–3 abaixo. O CMake
   já fazia glob de `src/*.cpp`: nenhuma fonte nova precisou ser listada.
2. **Scan não oferece STT como LLM** (item 6 do `INTEGRACAO.md` da frente B):
   `is_stt_model()` + `ResolveKind::Stt` em `include/luna/models.h`/
   `src/models.cpp`. GGUF whisper aparece no `scan` como
   `transcricao (STT ...)`, nunca é escolhido em run/chat/auto/describe -m
   (mesmo tratamento do mmproj), e `transcrever -m <nome-parcial>` resolve
   só STT nas pastas de modelo. A resolução de mmproj foi apertada pra só
   `arch == "clip"` (antes era "não-rodável", o que vazaria STT pra ela).
3. **`luna families`** lista as famílias de STT reconhecidas, todas
   "sem backend", + os comandos de áudio sem modelo.
4. **Pipeline fala de verdade (robótico) por padrão**: a etapa de áudio usa
   o TTS formante interno (rota `tts-formante-interno`) quando não há
   `--tts-bin`. Com `--stub` (descrição/resposta stub) o áudio continua
   stub de tons, a menos que `--tts-formante` peça a voz; `--stub-tons`
   força tons; falha de TTS só cai pro stub com `--tts-fallback-stub`
   explícito, rotulado `stub-tons-fallback`. (Na frente D separada o
   padrão era stub-tons, porque o TTS ainda não estava integrado.)
5. **Testes das frentes como executáveis próprios** atrás de
   `LUNA_BUILD_TESTS` (`luna_testes_transcricao`, `luna_testes_tts`,
   `luna_testes_pipeline`) em vez de colar no `teste_unidade.cpp` —
   harness/macros diferentes, zero conflito. O encadeamento do pipeline
   virou `tests/testar_pipeline.py` chamando `luna pipeline`.
   Novo: `tests/teste_pipeline.cpp` (núcleo: cabeçalho, WAV, extração da
   descrição, subprocesso sem shell) e +9 checks de scan STT no
   `teste_unidade.cpp`.

Arquivos novos: `include/luna/{audio,transcricao,tts,pipeline}.h`,
`src/{audio,transcricao,transcrever_cli,tts,falar_cli,pipeline,pipeline_cli}.cpp`,
`tests/{teste_transcricao,teste_tts,teste_pipeline}.cpp`,
`tests/testar_pipeline.py`, `tools/gerar_wav_teste.py`, `RELATORIO-AUDIO.md`.
Alterados: `src/main.cpp`, `src/models.cpp`, `include/luna/models.h`,
`CMakeLists.txt` (só alvos de teste), `tests/teste_unidade.cpp`, `README.md`
(seção Áudio).

## Medido (VM, Release, `-DLUNA_BUILD_TESTS=ON`)

- Build limpo (`cmake --build build -j4`, ~51 s incremental). Arquivos
  novos sem warnings com `-Wall -Wextra` (o único warning em `main.cpp`,
  `-Wmisleading-indentation` em `cmd_ferramenta`, já existia antes).
- Suítes, **uma de cada vez**, todas verdes:
  - `luna_testes`: **2181 checks, 0 falhas** (base declarada 2127; frente A
    mediu 2171 na cópia dela; aqui entraram também os 9 checks de scan STT
    — 1 check de diferença é contagem de `CHECA` dentro de lambda/base).
  - `luna_testes_transcricao`: **51/51**. `luna_testes_tts`: **42/42**.
  - `luna_testes_pipeline`: **16/16** (novo).
  - `python3 tests/testar_pipeline.py build/luna`: **35/35** (eram 30 na
    frente; +5 da rota formante: padrão, `--stub-tons`, `--stub` +
    `--tts-formante`, WAV formante válido).
  - Total: **2325 checks** sintéticos. Nenhum prova transcrição de fala,
    qualidade de voz ou descrição real de foto.
- Smoke com o binário integrado:
  - `--help` íntegro (26 linhas de comando, sem lixo de pilha).
  - `audio info` tom 440 Hz estéreo 44,1 kHz: pico 0,5000, RMS 0,3535,
    resample pra 16000; `audio mel` tom 1 kHz: 100×80, max log10 1,759,
    11,8 ms ler+resample+mel (1 s, VM).
  - `falar "Olá, eu sou a Luna. Você tem 25 anos?"`: WAV 3,77 s gerado em
    ~13 ms de processo; esse WAV volta pela frente A (`audio info`: pico
    0,85; `audio mel`: 378×80 em 36,3 ms) — TTS e entrada se entendem.
  - `transcrever --sintetico ola.wav`: segmentos marcados `[sintetico: ...]`,
    saída 0. GGUF whisper sintético (cabeçalho base, sem pesos reais):
    recusa com motivo, **saída 3**, tanto por caminho quanto por nome
    parcial (`-m whisper-base` com `LUNA_MODELS_DIR`); `--inspecionar`
    mostra a sonda. `scan` marca `transcricao (STT ...)` e
    `run whisper-base` **não resolve** como LLM (saída 1).
  - `pipeline --texto-direto ...`: rota `tts-formante-interno`, WAV 4,17 s,
    processo inteiro ~14 ms. `pipeline --imagem foto.ppm --stub`: rotas
    `stub-cabecalho`/`stub-template`/`stub-tons` no manifesto, admitindo
    que não viu a foto.

## Limites / o que NÃO está provado

1. **Sem backend STT**: falta o encoder/decoder Whisper-like + tokenizer
   BPE + conversor GGUF canônico (caminho em fatias no `DESENHO.md` da
   frente B; candidato leve pro A32: whisper-base multilíngue q5_1,
   nunca `.en`). Até lá, `transcrever` com modelo real recusa — de propósito.
2. **TTS robótico** e regras grafema→fonema sem dicionário erram exceções
   (táxi, texto, nomes estrangeiros). Voz natural (Piper/Kokoro) é decisão
   do Sergio, com modelo/RAM medidos no A32; o ponto plugável
   `ISintetizadorFala` já existe.
3. **Resample sem anti-alias** nas duas frentes de entrada; formatos além
   de WAV (mp3/ogg/m4a) recusados. Antes de um modelo real: sinc janelado
   e remediar.
4. **Pipeline sem prova real de visão**: nesta VM não há par VL+mmproj;
   a rota `luna-describe` foi provada pelo contrato de saída e pela falha
   honesta. Descrição de verdade só no A32, com os pesos do Sergio.
   Contrato frágil conhecido: a descrição é extraída depois da linha
   `visao: ...` do stdout do `describe` (conserto futuro: `describe --out`).
5. **Nada testado no A32/Termux**, nem com gravação real de microfone, nem
   ouvindo o TTS. Tempos são da VM.
6. Duplicação consciente: frente A (`audio.h`) e frente B (`transcricao.h`)
   têm WAV/log-mel próprios com especificações um pouco diferentes
   (A: PCM16 + log10 sem clamp; B: mais formatos + normalização Whisper).
   Unificar só quando o backend STT definir qual frontend ele consome —
   unificar agora seria chutar a especificação do modelo.

## Como rodar os testes (um de cada vez)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
cmake --build build -j4
./build/luna_testes
./build/luna_testes_transcricao
./build/luna_testes_tts
./build/luna_testes_pipeline
python3 tests/testar_pipeline.py build/luna
```
