#!/usr/bin/env python3
"""Integracao da ligacao de voz: sobe o serve de verdade (modelo de
teste + Whisper base se passado) e exercita sessao/chunks/SSE/cancelar.

Uso:
  python3 tests/testar_ligacao.py --bin build/luna \
      --modelo ../../trabalho-beta/models/mini-gpt-teste.gguf \
      --whisper ../../modelos-audio/ggml-base-q5_1.bin

O audio e tom sintetico (nao e voz): prova o encanamento e mede o
Whisper, nao prova transcricao de fala. O turno texto_direto prova
LLM->frases->TTS->audio sem microfone. Rota TTS sem onnxruntime no
build e o formante rotulado, como manda a regra da casa.
"""
import argparse
import base64
import http.client
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time

CHECKS = 0
FALHAS = 0


def checa(cond, msg):
    global CHECKS, FALHAS
    CHECKS += 1
    print(("ok  " if cond else "FALHOU ") + msg)
    if not cond:
        FALHAS += 1


class Cliente:
    def __init__(self, port, chave):
        self.port = port
        self.chave = chave

    def req(self, metodo, caminho, corpo=None, tipo="application/json",
            chave=True, origem=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {}
        if tipo:
            headers["Content-Type"] = tipo
        if chave and self.chave:
            headers["Authorization"] = "Bearer " + self.chave
        if origem:
            headers["Origin"] = origem
        if isinstance(corpo, (dict, list)):
            corpo = json.dumps(corpo).encode()
        conn.request(metodo, caminho, body=corpo, headers=headers)
        resp = conn.getresponse()
        dados = resp.read()
        conn.close()
        try:
            return resp.status, json.loads(dados)
        except Exception:
            return resp.status, dados


class Eventos(threading.Thread):
    """Le o SSE num fio proprio e guarda os eventos por tipo."""

    def __init__(self, port, sessao, chave):
        super().__init__(daemon=True)
        self.port, self.sessao, self.chave = port, sessao, chave
        self.lista = []
        self.lock = threading.Lock()

    def run(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        conn.request("GET", f"/api/voz/sessao/eventos?sessao={self.sessao}",
                     headers={"Authorization": "Bearer " + self.chave})
        resp = conn.getresponse()
        while True:
            linha = resp.readline()
            if not linha:
                break
            linha = linha.decode("utf-8", "replace").strip()
            if linha.startswith("data: "):
                with self.lock:
                    self.lista.append(json.loads(linha[6:]))

    def esperar(self, tipo, timeout=30, desde=0):
        fim = time.time() + timeout
        while time.time() < fim:
            with self.lock:
                for ev in self.lista[desde:]:
                    if ev.get("tipo") == tipo:
                        return ev
            time.sleep(0.05)
        return None

    def contar(self, tipo):
        with self.lock:
            return sum(1 for e in self.lista if e.get("tipo") == tipo)


def pcm_tom(segundos, freq=220, amp=0.5, taxa=16000):
    n = int(segundos * taxa)
    return b"".join(
        struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / taxa)))
        for i in range(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/luna")
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--whisper", default="")
    ap.add_argument("--port", type=int, default=18123)
    args = ap.parse_args()

    chave = "chave-de-teste-ligacao"
    env = dict(os.environ, LUNA_SERVE_API_KEY=chave)
    cmd = [args.bin, "serve", "-m", args.modelo, "--port", str(args.port),
           "--host", "127.0.0.1"]
    if args.whisper:
        cmd += ["--whisper", args.whisper]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    cli = Cliente(args.port, chave)
    try:
        for _ in range(100):
            try:
                st, _ = cli.req("GET", "/api/identity", tipo=None)
                if st == 200:
                    break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            checa(False, "serve subiu")
            return 1

        st, _ = cli.req("POST", "/api/voz/sessao", {}, chave=False)
        checa(st == 401, f"sem chave nao cria sessao ({st})")
        st, corpo = cli.req("POST", "/api/voz/sessao", {})
        checa(st == 201 and corpo.get("sessao"), f"cria sessao ({st})")
        sessao = corpo["sessao"]
        ev = Eventos(args.port, sessao, chave)
        ev.start()
        checa(ev.esperar("pronta", 10) is not None, "SSE abre com pronta")

        # chunks PCM: tom 1 s + silencio 1 s, em pedacos de 0,25 s
        audio = pcm_tom(1.0) + pcm_tom(1.0, amp=0.0)
        ack = None
        for i in range(0, len(audio), 8000):
            st, ack = cli.req("POST", f"/api/voz/sessao/audio?sessao={sessao}",
                              audio[i:i + 8000], tipo="audio/L16; rate=16000")
            assert st == 200, (st, ack)
        checa(ack["segundos"] == 2.0, f"ack soma os chunks ({ack})")
        checa(ack["endpoint_sugerido"] is True,
              "VAD sugere endpoint apos silencio")
        st, _ = cli.req("POST", f"/api/voz/sessao/audio?sessao={sessao}",
                        b"\x00\x00", tipo="audio/L16; rate=8000")
        checa(st == 415, f"PCM 8 kHz recusado com motivo ({st})")

        if args.whisper:
            # mais fala p/ disparar o parcial (>=2 s + audio novo)
            for i in range(4):
                cli.req("POST", f"/api/voz/sessao/audio?sessao={sessao}",
                        pcm_tom(0.5), tipo="audio/L16; rate=16000")
            parcial = ev.esperar("parcial", 60)
            checa(parcial is not None,
                  f"Whisper parcial chega por SSE ({parcial})")
            if parcial:
                print(f"     parcial: janela {parcial['audio_s']}s "
                      f"em {parcial['ms']:.0f} ms, texto={parcial['texto']!r}")

        # barge-in durante a escuta: limpa e aceita turno novo
        st, corpo = cli.req("POST", f"/api/voz/sessao/cancelar?sessao={sessao}", {})
        checa(st == 200 and ev.esperar("cancelado", 10) is not None,
              "cancelar responde e avisa no SSE")

        # turno de audio de verdade (tom: final pode vir vazio/sem_fala)
        cli.req("POST", f"/api/voz/sessao/audio?sessao={sessao}",
                pcm_tom(1.5), tipo="audio/L16; rate=16000")
        marca = len(ev.lista)
        st, _ = cli.req("POST", f"/api/voz/sessao/finalizar?sessao={sessao}",
                        {"max_tokens": 24})
        checa(st == 202, f"finalizar aceita e roda async ({st})")
        done = ev.esperar("done", 90, desde=marca)
        checa(done is not None, f"turno de audio termina com done ({done})")
        if done:
            print(f"     turno audio: whisper {done.get('whisper_ms')} ms, "
                  f"total {done.get('total_ms')} ms, "
                  f"sem_fala={done.get('sem_fala')}")

        # turno digitado: LLM streaming -> frases -> audio por frase
        marca = len(ev.lista)
        st, _ = cli.req("POST", f"/api/voz/sessao/finalizar?sessao={sessao}",
                        {"texto": "oi", "max_tokens": 32})
        checa(st == 202, "finalizar texto_direto aceita")
        done = ev.esperar("done", 90, desde=marca)
        checa(done is not None, f"turno digitado termina ({done})")
        audios = [e for e in ev.lista[marca:] if e.get("tipo") == "audio"]
        checa(len(audios) >= 1, f"chegou audio por frase ({len(audios)})")
        if audios:
            wav = base64.b64decode(audios[0]["wav_b64"])
            checa(wav[:4] == b"RIFF" and len(wav) > 1000,
                  f"audio e WAV de verdade ({len(wav)} bytes, "
                  f"rota={audios[0]['rota']})")
            print(f"     1o audio em {done.get('primeiro_audio_ms')} ms, "
                  f"frases={done.get('frases')}, llm {done.get('llm_ms')} ms")

        # barge-in no meio da resposta + turno seguinte funciona
        marca = len(ev.lista)
        cli.req("POST", f"/api/voz/sessao/finalizar?sessao={sessao}",
                {"texto": "conte uma historia longa", "max_tokens": 512})
        time.sleep(0.05)
        cli.req("POST", f"/api/voz/sessao/cancelar?sessao={sessao}", {})
        checa(ev.esperar("cancelado", 10, desde=marca) is not None,
              "barge-in no meio da resposta avisa")
        marca = len(ev.lista)
        cli.req("POST", f"/api/voz/sessao/finalizar?sessao={sessao}",
                {"texto": "oi de novo", "max_tokens": 16})
        checa(ev.esperar("done", 90, desde=marca) is not None,
              "turno apos barge-in funciona")

        # rotas antigas de voz continuam de pe (regressao do refactor)
        st, corpo = cli.req("POST", "/api/voz/falar", {"texto": "oi"})
        checa(st == 200 and isinstance(corpo, bytes) and
              corpo[:4] == b"RIFF", f"/api/voz/falar segue ok ({st})")

        # teto de sessoes + encerrar libera
        st2, c2 = cli.req("POST", "/api/voz/sessao", {})
        st3, _ = cli.req("POST", "/api/voz/sessao", {})
        checa(st2 == 201 and st3 == 429,
              f"teto de sessoes ({st2}/{st3})")
        cli.req("POST", f"/api/voz/sessao/encerrar?sessao={c2['sessao']}", {})
        st, _ = cli.req("POST", f"/api/voz/sessao/encerrar?sessao={sessao}", {})
        checa(st == 200 and ev.esperar("encerrada", 10) is not None,
              "encerrar avisa no SSE")
        st, _ = cli.req("POST", f"/api/voz/sessao/audio?sessao={sessao}",
                        b"\x00\x00", tipo="audio/L16; rate=16000")
        checa(st == 404, f"sessao encerrada some ({st})")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    print(f"{CHECKS} checks, {FALHAS} falhas")
    return 1 if FALHAS else 0


if __name__ == "__main__":
    sys.exit(main())
