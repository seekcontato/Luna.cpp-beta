#!/usr/bin/env python3
"""Gera WAVs sinteticos PCM16 pra testar `luna audio info|mel` sem microfone.

Uso: python3 tools/gerar_wav_teste.py [pasta]   (padrao: pasta atual)
Cria: tom-1000hz-16k-mono.wav, tom-440hz-44100-estereo.wav, silencio-16k.wav
"""
import math
import struct
import sys
import wave
from pathlib import Path


def grava(caminho, taxa, canais, quadros):
    with wave.open(str(caminho), "wb") as w:
        w.setnchannels(canais)
        w.setsampwidth(2)
        w.setframerate(taxa)
        w.writeframes(b"".join(struct.pack("<" + "h" * canais, *q) for q in quadros))
    print(caminho)


def tom(freq, taxa, segundos, amplitude=0.5):
    return [amplitude * math.sin(2 * math.pi * freq * i / taxa)
            for i in range(int(taxa * segundos))]


def pcm(x):
    return max(-32768, min(32767, round(x * 32767)))


pasta = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
pasta.mkdir(parents=True, exist_ok=True)
grava(pasta / "tom-1000hz-16k-mono.wav", 16000, 1,
      [(pcm(x),) for x in tom(1000, 16000, 1.0)])
grava(pasta / "tom-440hz-44100-estereo.wav", 44100, 2,
      [(pcm(x), pcm(x)) for x in tom(440, 44100, 1.0)])
grava(pasta / "silencio-16k.wav", 16000, 1, [(0,)] * 16000)
