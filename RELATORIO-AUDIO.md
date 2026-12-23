# Frente A — entrada de áudio WAV + log-mel (Luna.cpp-beta)

Cópia de trabalho: `~/workspace/luna-separacao/frentes-audio/entrada/`
(base: `trabalho-beta/` = estável 1.8.5 + agente/IQ/llama/grammar/serve).
Original `seekcontato/Luna.cpp` intocado; nada publicado. Patch pronto em
`frente-a-audio.patch` (nesta pasta), aplicável sobre o `trabalho-beta`.

**Honesto:** isto é só a frente de sinal. Não há modelo de áudio, encoder
nem transcrição nesta frente — `luna audio mel` mede e despeja features
pra um modelo futuro consumir.

## O que entrou

| Arquivo | O quê |
|---|---|
| `include/luna/audio.h` (novo, 104 linhas) | API: `decode_wav_pcm16`, `load_wav_pcm16`, `resample_linear`, `audio_stats`, `compute_log_mel`, `mel_center_freqs` |
| `src/audio.cpp` (novo, 386 linhas) | Implementação sem dependência externa (o CMake já pega `src/*.cpp` por glob — CMakeLists não mudou) |
| `src/main.cpp` | CLI `luna audio info\|mel` + linha no `--help` (contagem de `%s` do usage 22→23 conferida) |
| `tests/teste_unidade.cpp` | `teste_audio()` sintético (WAV montado em memória, sem arquivo/modelo/rede) |
| `tools/gerar_wav_teste.py` (novo) | Gera WAVs sintéticos pra testar sem microfone |

## Especificação

- **WAV aceito:** RIFF/WAVE little-endian, PCM 16 bits (formato 1 ou
  WAVE_FORMAT_EXTENSIBLE com SubFormat PCM), mono ou estéreo (média dos
  canais), 8000–192000 Hz, chunks extras em qualquer posição com padding
  ímpar, `data` antes do `fmt ` também vale. Normalização `int16/32768`
  (-32768 → -1.0 exato). Recusa com mensagem clara: float/24/32 bits,
  ADPCM, >2 canais, RIFX, truncado, zero amostras. Limites: arquivo
  ≤ 256 MiB, ≤ 64M quadros.
- **Resample:** linear simples pra taxa alvo (padrão 16000 Hz),
  `round(n·alvo/origem)` amostras, ponta presa. **Sem filtro
  anti-alias** — reduzir 48k→16k dobra energia acima de 8 kHz pra dentro
  da banda. Antes de ligar um modelo de verdade: trocar por sinc
  janelado e medir de novo.
- **Log-mel (molde Whisper/librosa):** Hann periódica `n_fft=400`
  (25 ms), `hop=160` (10 ms), padding central por reflexão, espectro de
  potência `|X|²` sem escala, filtros triangulares Slaney com
  normalização de área (`norm='slaney'`, o mesmo dos mel_filters do
  Whisper), saída `log10(max(energia, 1e-10))`. **Sem** o clamp de faixa
  dinâmica nem o `(x+4)/4` do Whisper — decisão do modelo consumidor.
  Quadros = `ceil(n/hop)`: 1 s → 100, 30 s → 3000, igual ao Whisper.
  DFT direta O(n_fft²/2) com tabela pré-computada (400 não é potência
  de 2).
- **CLI:**
  - `luna audio info arquivo.wav [--alvo 16000]` — formato, quadros,
    duração, pico/RMS/DC do mono, o que o resample faz.
  - `luna audio mel arquivo.wav [--alvo 16000] [--mels 80] [--fft 400]
    [--hop 160] [--linhas N] [--out arq.bin]` — resumo (dims, min/max/
    média, tempo), N primeiros quadros impressos (padrão 1) e binário
    opcional **LUNAMEL1**: magic 8B + u32le quadros,mels,taxa,fft,hop +
    f32le `[quadro][mel]` row-major.

## Medido (VM, Release)

- Build limpo; `src/audio.cpp` sem warnings com `-Wall -Wextra`.
- Suíte completa, uma execução: **2171 checks `ok:`, 0 falhas**
  (`todos os testes passaram`, 0,73 s). Base declarada 2127 → **+44
  checks** novos de áudio (45 `CHECA` no código, 1 dentro de lambda
  conta nas chamadas). Cobrem: normalização e pontas, downmix estéreo,
  chunk ímpar, extensible, 9 recusas, resample sobe/desce/identidade,
  stats, silêncio = piso -10 exato, pico do tom no mel esperado
  (1000 Hz ±2 bins; 4000 > 1000 > 200 Hz), sinal curto, determinismo,
  configs inválidas.
- Conferência cruzada independente (numpy `rfft` + filtros Slaney
  reimplementados em Python) sobre o binário LUNAMEL1 do tom de
  1000 Hz: **diferença máxima 6,5e-04** em 100×80 valores (é o erro de
  float da DFT direta); argmax do quadro central = mel 26, centro
  ≈ 1006 Hz.
- CLI sintética: tom 440 Hz estéreo 44,1 kHz → info pico 0,5000 /
  RMS 0,3535, resample pra 16000 amostras; mel 100×80, max log10 1,753.
  Silêncio: min=max=média=-10,000. Arquivo inexistente e subcomando
  errado saem com código 1 e mensagem clara.
- Velocidade: 30 s de áudio (3000×80) em **267–284 ms** ler+resample+mel
  nesta VM (~105× tempo real); 1 s em ~15 ms. No A32 ainda não medido.

## Limites / próximos passos

1. Sem modelo de áudio: falta encoder (ex.: Whisper-like) consumindo o
   log-mel — frente separada.
2. Resample sem anti-alias (acima); formatos além de PCM16 (float,
   24 bits, MP3/Opus) recusados de propósito nesta frente.
3. DFT direta basta no tamanho padrão; se `n_fft` crescer muito,
   trocar por FFT de tamanhos compostos e remediar.
4. Não testado no A32/Termux nem com gravação real de microfone —
   só WAV sintético gerado por script e em memória nos testes.
