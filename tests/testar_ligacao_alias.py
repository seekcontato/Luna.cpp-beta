#!/usr/bin/env python3
"""Integracao das rotas alias da ligacao (cliente do navegador):
/api/ligacao/transcrever-parcial, /api/ligacao/cancelar, cancelamento
real do /api/generate e SIGPIPE (abort nao mata o serve — P0).

Uso:
  python3 tests/testar_ligacao_alias.py --bin build/luna \
      --modelo models/mini-gpt-teste.gguf \
      --whisper ../modelos-audio/ggml-base-q5_1.bin

Modelo de teste + tom sintetico: prova encanamento/cancelamento, nao
qualidade de conversa nem transcricao de voz humana.
"""
import argparse
import http.client
import json
import math
import os
import socket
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


def wav_tom(segundos=1.0, freq=220, taxa=16000):
    n = int(segundos * taxa)
    pcm = b"".join(
        struct.pack("<h", int(0.5 * 32767 *
                              math.sin(2 * math.pi * freq * i / taxa)))
        for i in range(n))
    cab = (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " +
           struct.pack("<IHHIIHH", 16, 1, 1, taxa, taxa * 2, 2, 16) +
           b"data" + struct.pack("<I", len(pcm)))
    return cab + pcm


class Cli:
    def __init__(self, port, chave):
        self.port, self.chave = port, chave

    def req(self, metodo, caminho, corpo=None, tipo="application/json",
            chave=True, extra=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        headers = {}
        if tipo:
            headers["Content-Type"] = tipo
        if chave:
            headers["Authorization"] = "Bearer " + self.chave
        if extra:
            headers.update(extra)
        if isinstance(corpo, dict):
            corpo = json.dumps(corpo).encode()
        conn.request(metodo, caminho, body=corpo, headers=headers)
        resp = conn.getresponse()
        dados = resp.read()
        conn.close()
        try:
            return resp.status, json.loads(dados)
        except Exception:
            return resp.status, dados


def gerar_em_fio(cli, sessao, turno, max_tokens, resultado):
    """POST /api/generate com headers da ligacao; guarda linhas NDJSON."""
    conn = http.client.HTTPConnection("127.0.0.1", cli.port, timeout=120)
    corpo = json.dumps({"prompt": "conte uma historia bem longa",
                        "temp": 0.5, "max_tokens": max_tokens}).encode()
    conn.request("POST", "/api/generate", body=corpo, headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + cli.chave,
        "X-Luna-Sessao": sessao, "X-Luna-Turno": str(turno)})
    resp = conn.getresponse()
    resultado["status"] = resp.status
    linhas = []
    while True:
        linha = resp.readline()
        if not linha:
            break
        linha = linha.strip()
        if linha:
            linhas.append(json.loads(linha))
            if linhas[-1].get("type") == "token" and \
                    "primeiro_token" not in resultado:
                resultado["primeiro_token"] = time.time()
    conn.close()
    resultado["linhas"] = linhas
    resultado["fim"] = time.time()


def esperar_token(resultado, timeout=30):
    fim = time.time() + timeout
    while time.time() < fim:
        if "primeiro_token" in resultado:
            return True
        time.sleep(0.02)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/luna")
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--whisper", default="")
    ap.add_argument("--port", type=int, default=18124)
    args = ap.parse_args()

    chave = "chave-de-teste-ligacao-alias"
    env = dict(os.environ, LUNA_SERVE_API_KEY=chave)
    cmd = [args.bin, "serve", "-m", args.modelo, "--port", str(args.port),
           "--host", "127.0.0.1"]
    if args.whisper:
        cmd += ["--whisper", args.whisper]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    cli = Cli(args.port, chave)
    try:
        subiu = False
        for _ in range(100):
            try:
                st, _ = cli.req("GET", "/api/identity", tipo=None)
                if st == 200:
                    subiu = True
                    break
            except OSError:
                pass
            time.sleep(0.2)
        checa(subiu, "serve subiu")
        if not subiu:
            return 1

        # Pagina tem o cliente de ligacao embutido, config curta.
        st, pagina = cli.req("GET", "/", tipo=None, chave=False)
        texto_pagina = pagina.decode("utf-8", "replace") \
            if isinstance(pagina, bytes) else ""
        checa(st == 200 and "LunaLigacao" in texto_pagina and
              "ligacaoBtn" in texto_pagina,
              "pagina com cliente de ligacao (botao Ligar)")
        checa("max_tokens: 48" in texto_pagina,
              "config ligacao curta na pagina (max_tokens 48)")

        # Cancelar sem geracao: idempotente; sem chave: 401.
        st, d = cli.req("POST", "/api/ligacao/cancelar",
                        {"sessao": "lig-x", "turno": 1, "motivo": "barge-in"})
        checa(st == 200 and d.get("ok") is True and
              d.get("cancelado") is False,
              "cancelar sem geracao -> ok, cancelado=false")
        st, _ = cli.req("POST", "/api/ligacao/cancelar",
                        {"sessao": "lig-x", "turno": 1}, chave=False)
        checa(st == 401, "cancelar sem chave -> 401")

        # Parcial: alias do transcrever, marcada parcial.
        if args.whisper:
            st, d = cli.req("POST", "/api/ligacao/transcrever-parcial",
                            wav_tom(1.0), tipo="audio/wav",
                            extra={"X-Luna-Sessao": "lig-x",
                                   "X-Luna-Turno": "1",
                                   "X-Luna-Parcial": "1"})
            checa(st == 200 and d.get("parcial") is True and
                  "texto" in d,
                  "transcrever-parcial -> 200 parcial=true")
            st, _ = cli.req("POST", "/api/ligacao/transcrever-parcial",
                            wav_tom(0.5), tipo="audio/wav", chave=False)
            checa(st == 401, "parcial sem chave -> 401")
        else:
            print("pulado: parcial (sem --whisper)")

        # Cancelamento real: generate longo (teto ligacao 96) cortado
        # no meio pelo /api/ligacao/cancelar; turno velho nao mata.
        res = {}
        fio = threading.Thread(
            target=gerar_em_fio, args=(cli, "lig-x", 5, 96, res),
            daemon=True)
        fio.start()
        checa(esperar_token(res), "generate da ligacao comecou a fluir")
        st, d = cli.req("POST", "/api/ligacao/cancelar",
                        {"sessao": "lig-x", "turno": 4, "motivo": "barge-in"})
        checa(st == 200 and d.get("cancelado") is False,
              "cancel atrasado de turno velho nao mata o turno atual")
        t_cancel = time.time()
        st, d = cli.req("POST", "/api/ligacao/cancelar",
                        {"sessao": "lig-x", "turno": 5, "motivo": "barge-in"})
        checa(st == 200 and d.get("cancelado") is True,
              "cancelar turno atual -> cancelado=true")
        fio.join(timeout=30)
        linhas = res.get("linhas", [])
        done = [l for l in linhas if l.get("type") == "done"]
        tokens = [l for l in linhas if l.get("type") == "token"]
        checa(bool(done) and done[-1].get("cancelado") is True,
              "stream termina com done cancelado=true")
        checa(0 < len(tokens) < 96,
              f"geracao parou no meio ({len(tokens)} tokens < 96)")
        checa(res.get("fim", 0) - t_cancel < 10,
              "mutex liberado logo apos cancelar (sem gerar ate o fim)")

        # Turno seguinte gera normal depois do cancelamento.
        res2 = {}
        gerar_em_fio(cli, "lig-x", 6, 8, res2)
        done2 = [l for l in res2.get("linhas", [])
                 if l.get("type") == "done"]
        checa(bool(done2) and done2[-1].get("cancelado") is False,
              "turno seguinte apos barge-in gera normal")

        # SIGPIPE (P0): abortar o generate fechando o socket com RST
        # nao pode matar o serve. 3x, como na reproducao original.
        for vez in range(3):
            s = socket.create_connection(("127.0.0.1", args.port),
                                         timeout=30)
            corpo = json.dumps(
                {"prompt": "conte uma historia bem longa",
                 "temp": 0.5, "max_tokens": 2000}).encode()
            s.sendall(b"POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      b"Content-Type: application/json\r\n"
                      b"Authorization: Bearer " + chave.encode() + b"\r\n"
                      b"Content-Length: " + str(len(corpo)).encode() +
                      b"\r\n\r\n" + corpo)
            s.recv(4096)  # le o comeco do stream
            # RST imediato: o proximo send do servidor cai em socket morto.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                         struct.pack("ii", 1, 0))
            s.close()
            time.sleep(0.5)
            vivo = proc.poll() is None
            st = 0
            if vivo:
                try:
                    st, _ = cli.req("GET", "/api/identity", tipo=None)
                except OSError:
                    st = 0
            checa(vivo and st == 200,
                  f"abort com RST #{vez + 1}: serve vivo e respondendo")
            if not vivo:
                break

        print(f"\n{CHECKS} checks, {FALHAS} falhas")
        return 1 if FALHAS else 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
