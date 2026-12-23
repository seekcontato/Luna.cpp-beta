# Backend Whisper real — Luna.cpp-beta

Transcrição de verdade com o modelo que o Sergio baixou:
`ggml-base-q5_1.bin` (Whisper base multilíngue, formato ggml legado
oficial do whisper.cpp, 56,9 MiB). Nada publicado; original intacto.
Publicar no Luna.cpp-beta é aprovação do Sergio.

## O que foi construído

- `include/luna/whisper.h` + `src/whisper.cpp`: backend completo.
  - Parser do `.bin` legado: header/hparams, filtros mel do próprio
    arquivo (80×201), vocabulário BPE (50257 peças em bytes crus;
    especiais implícitos: EOT 50257, SOT 50258, idioma pt 50267,
    transcribe 50359, no_timestamps 50363, timestamps 50364+),
    245 tensores (97 q5_1, 146 f32, 2 f16 nas convs).
  - Frontend: STFT exata do Whisper (n_fft 400, hop 160, Hann
    periódica, padding reflexivo, DFT-400, filtros do arquivo,
    log10 com piso dinâmico e escala (x+4)/4).
  - Encoder: conv1d k3 + GELU, conv1d stride 2 + GELU, posicional,
    6 blocos pre-norm (8 cabeças), ln_post.
  - Decoder greedy: embedding amarrada, KV cache do self-attention,
    cross-attention com K/V pré-computados, timestamps opcionais,
    bloqueio de 8-grama repetido, janelas de 30 s.
  - Pesos q5_1 desquantizados linha a linha no matmul (sem expandir
    o modelo pra f32); matmul com `dot_f32_simd` e pool global.
- Registro destravado: tabela STT marca whisper COM backend, sonda
  lê hparams do `.bin`, `create_stt_backend` cria o backend, CLI e
  `families` atualizados. GGUF whisper de terceiros continua
  recusado na carga com o motivo (layout não padronizado).

## Medido nesta VM (não é o A32)

| Teste | Resultado |
|---|---|
| `--inspecionar` no .bin | encoder/decoder 6 camadas dim 512, backend disponível, saída 0 |
| pt-BR, frase TTS neural 2,55 s ("Hoje está fazendo um dia muito bonito.") | **transcrição exata**, `[0.00s -> 2.48s]`, ~6,4 s |
| en, jfk.wav 11 s (amostra pública do whisper.cpp) | **transcrição exata** da frase conhecida, `[0.00s -> 10.64s]`, ~7,4 s |
| silêncio 2 s | `[MÚSICA DE FUNDO]` (alucinação típica do Whisper sem limiar de no_speech — registrado, não escondido) |
| voz formante do próprio `luna falar` | `[Música]` — voz robótica não é reconhecida como fala pelo modelo |
| suítes | unidade 2180 checks ok; transcrição 55/55; TTS 42/42; pipeline 16/16 |

Achado de decodificação: cortar o encoder rente ao áudio fez o
decoder entrar em loop de repetição; mínimo de 750 frames de
encoder (15 s de contexto com silêncio) resolveu nos dois testes
reais. `LUNA_WHISPER_FULL=1` força a janela cheia de 30 s (mais
lento); `LUNA_WHISPER_MIN_FRAMES=N` ajusta o mínimo pra A/B.

## Limites honestos

- Tempos são desta VM compartilhada, **não do Galaxy A32**. No
  telefone tende a ser mais lento; medir lá antes de promover.
- Greedy só: `--beam`/`--temperature`/`--prompt` ainda não têm
  efeito no decoder (beam>1 é aceito nas opções mas roda greedy —
  corrigir ou recusar é próximo passo).
- Sem limiar de no_speech: silêncio/ruído pode virar `[MÚSICA...]`.
- Detecção automática de idioma (`--idioma auto`) ainda força pt.
- Áudio de entrada: WAV (PCM/float). mp3/ogg precisam converter.
- Modelo base é pequeno: pt-BR funciona, mas erra mais que
  small/medium em áudio difícil.

## Usar no Termux (A32), um comando por bloco

Baixar o modelo (se ainda não baixou):

```bash
mkdir -p ~/Modelos
```

```bash
curl -L --fail -o ~/Modelos/ggml-base-q5_1.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin
```

```bash
sha256sum ~/Modelos/ggml-base-q5_1.bin
```

O hash tem que ser
`422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898`.

Compilar o Luna beta (na pasta do repositório beta clonado):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build -j$(nproc)
```

Conferir o modelo:

```bash
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin --inspecionar
```

Transcrever um WAV (grave um áudio e converta pra WAV se precisar):

```bash
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin ~/storage/downloads/audio.wav --idioma pt
```

Sem tempos, só o texto:

```bash
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin ~/storage/downloads/audio.wav --idioma pt --sem-tempos
```

Em JSON:

```bash
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin ~/storage/downloads/audio.wav --idioma pt --json
```
