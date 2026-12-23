# Comandos pro A32 — decidir a captura e cronometrar o real

Um comando por bloco, pra copiar fácil. Rodar no Termux e mandar a
saída de volta. Nada aqui publica nem apaga nada.

## 1. O Termux:API grava? (push-to-talk por arquivo)

```bash
termux-microphone-record -f ~/teste-voz.m4a -l 5
```

Fala alguma coisa por 5 segundos. Depois confere o arquivo:

```bash
ls -lh ~/teste-voz.m4a
```

## 2. Tem ffmpeg pra virar WAV 16 kHz?

```bash
which ffmpeg
```

Se não tiver e quiser instalar:

```bash
pkg install ffmpeg
```

## 3. Cronometrar o Whisper de verdade no aparelho

Na pasta do Luna beta clonado, com um WAV de frase curta sua:

```bash
time ./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin ~/frase-curta.wav --idioma pt --sem-tempos
```

## 4. Cronometrar o Piper (processo frio, por frase)

```bash
time ./build/luna falar "Hoje está fazendo um dia muito bonito." ~/saida-piper.wav --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx
```

Ajusta o caminho da voz se estiver em outra pasta.

## 5. PulseAudio expõe microfone? (a pergunta do stream)

```bash
pkg install pulseaudio
```

```bash
pulseaudio --start
```

```bash
pactl list sources short
```

Se aparecer uma fonte que não seja só `monitor`, manda a saída — é
ela que decide se dá pra ter VAD ao vivo e barge-in por voz.

## 6. Reprodução: o que tem instalado?

```bash
which mpv ffplay paplay termux-media-player
```

## 7. Núcleos do aparelho (pra threads do Whisper)

```bash
nproc
```
