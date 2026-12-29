#!/usr/bin/env python3
"""Integracao visao/jogo: sobe o serve (modelo mini, SEM visao) e
confere recusas honestas, protocolo de acoes opt-in e demonstracoes.
Uso: python3 tests/testar_visao_sinal.py build/luna
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

PORTA = 18099
BASE = f"http://127.0.0.1:{PORTA}"
falhas = 0


def checa(cond, msg):
    global falhas
    print(("ok  " if cond else "FALHOU ") + msg)
    if not cond:
        falhas += 1


def pedir(caminho, dados=None, tipo="application/json", fonte=None):
    req = urllib.request.Request(
        BASE + caminho, data=dados,
        method="POST" if dados is not None else "GET")
    req.add_header("Content-Type", tipo)
    if fonte:
        req.add_header("X-Luna-Fonte", fonte)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def cru(bruto, fechar_escrita=False):
    """Manda bytes crus e devolve a resposta crua (testes de
    truncamento/chunked/413 que o urllib nao deixa montar)."""
    with socket.create_connection(("127.0.0.1", PORTA), timeout=15) as sk:
        sk.sendall(bruto)
        if fechar_escrita:
            sk.shutdown(socket.SHUT_WR)
        partes = []
        while True:
            try:
                d = sk.recv(65536)
            except socket.timeout:
                break
            if not d:
                break
            partes.append(d)
            if b"\r\n\r\n" in b"".join(partes) and fechar_escrita:
                pass
        return b"".join(partes).decode("utf-8", "replace")


def ppm():
    return b"P6\n16 16\n255\n" + bytes([255, 0, 0]) * 256


def subir(binario, extra):
    demos = tempfile.mktemp(suffix=".jsonl")
    env = dict(os.environ, HOME=tempfile.mkdtemp())
    env.pop("LUNA_SERVE_API_KEY", None)  # sem chave: so loopback
    p = subprocess.Popen(
        [binario, "serve", "-m", "models/mini-gpt-teste.gguf",
         "--port", str(PORTA), "--host", "127.0.0.1"] + extra,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    for _ in range(60):
        try:
            pedir("/api/visao/status")
            return p, demos
        except Exception:
            time.sleep(0.25)
    p.kill()
    raise SystemExit("serve nao subiu")


def main():
    binario = sys.argv[1] if len(sys.argv) > 1 else "build/luna"

    # --- sem --acoes-jogo, modelo sem visao ---
    p, _ = subir(binario, [])
    try:
        st, corpo = pedir("/api/visao/status")
        d = json.loads(corpo)
        checa(st == 200 and d["visao_pronta"] is False and d["motivo"],
              "status: sem visao, com motivo")
        st, corpo = pedir("/api/visao/sinal", ppm(), tipo="image/x-portable-pixmap", fonte="tela")
        checa(st == 503 and "sem-visao" in corpo,
              "sinal recusado 503 sem modelo VL (nao finge que viu)")
        st, corpo = pedir("/api/jogo/acao",
                          json.dumps({"tipo": "toque", "x": .5, "y": .5}).encode())
        checa(st == 403 and "--acoes-jogo" in corpo,
              "acao de jogo desligada por padrao (403 opt-in)")
        st, corpo = pedir("/api/jogo/demonstracao", json.dumps({
            "fonte": "tela", "comando": "pular", "acao_tipo": "toque",
            "resultado": "pulou"}).encode())
        checa(st == 403 and "--acoes-jogo" in corpo,
              "demonstracao atras do mesmo opt-in das acoes (403)")
        st, corpo = pedir("/api/jogo/demonstracoes")
        checa(st == 403, "ler demonstracoes tambem exige opt-in")
        st, corpo = pedir("/")
        checa("visaoFonte" in corpo and "getDisplayMedia" in corpo
              and "selfie" in corpo and "traseira" in corpo,
              "pagina tem seletor selfie/traseira/tela")
        checa('id="visaoQualidade"' in corpo and 'value="512"' in corpo
              and 'value="768" selected' in corpo
              and 'value="1024"' in corpo and "1770" in corpo
              and "234" in corpo and "visaoLimiteMaiorLado" in corpo,
              "pagina tem seletor de qualidade 512/768/1024 + aviso tiling")
        checa('id="maxInput" type="number" min="1" max="4096" step="1" '
              'value="320"' in corpo,
              "max tokens do chat padrao 320 na pagina")
        checa("capturarFrameVisao" in corpo
              and "lado / video.videoHeight" in corpo
              and "VISAO_TETO_BYTES" in corpo,
              "pagina limita os dois lados (retrato) e o tamanho do JPEG")
        # Corpo truncado: Content-Length promete mais do que chega e
        # a conexao fecha -> 400 nomeando o truncamento (antes: o
        # corpo curto era processado e virava "JPEG corrompido MCU").
        resp = cru(b"POST /api/visao/sinal HTTP/1.1\r\nHost: x\r\n"
                   b"Content-Type: image/jpeg\r\nX-Luna-Fonte: trunc1\r\n"
                   b"Content-Length: 100000\r\n\r\n" + b"\xff\xd8\xff" * 100,
                   fechar_escrita=True)
        checa(" 400 " in resp and "corpo truncado" in resp
              and "de 100000 bytes" in resp,
              "upload cortado = 400 corpo truncado com contagem")
        # Acima do teto de corpo: 413 com motivo (antes fechava calado).
        resp = cru(b"POST /api/visao/sinal HTTP/1.1\r\nHost: x\r\n"
                   b"Content-Type: image/jpeg\r\n"
                   b"Content-Length: 5242880\r\n\r\n",
                   fechar_escrita=True)
        checa(" 413 " in resp and "grande demais" in resp,
              "corpo acima do teto = 413 com motivo")
        # Chunked (plugin sem Content-Length): a moldura nao pode ir
        # parar dentro do frame; PPM integro chega ao handler (503
        # sem visao, igual ao binario comum).
        dados = ppm()
        meio = len(dados) // 2
        resp = cru(b"POST /api/visao/sinal HTTP/1.1\r\nHost: x\r\n"
                   b"Content-Type: image/x-portable-pixmap\r\n"
                   b"X-Luna-Fonte: chunked1\r\n"
                   b"Transfer-Encoding: chunked\r\n\r\n"
                   + ("%x\r\n" % meio).encode() + dados[:meio] + b"\r\n"
                   + ("%x\r\n" % (len(dados) - meio)).encode()
                   + dados[meio:] + b"\r\n0\r\n\r\n",
                   fechar_escrita=True)
        checa(" 503 " in resp and "sem-visao" in resp,
              "frame chunked decodifica e chega ao handler")
        # Expect: 100-continue (curl com corpo grande).
        dados = ppm()
        with socket.create_connection(("127.0.0.1", PORTA), timeout=15) as sk:
            sk.sendall(b"POST /api/visao/sinal HTTP/1.1\r\nHost: x\r\n"
                       b"Content-Type: image/x-portable-pixmap\r\n"
                       b"X-Luna-Fonte: expect1\r\n"
                       b"Expect: 100-continue\r\n"
                       b"Content-Length: " + str(len(dados)).encode()
                       + b"\r\n\r\n")
            resp100 = sk.recv(4096).decode("utf-8", "replace")
            sk.sendall(dados)
            resp = sk.recv(65536).decode("utf-8", "replace")
        checa("100 Continue" in resp100 and " 503 " in resp,
              "Expect 100-continue respondido e corpo processado")
    finally:
        p.terminate(); p.wait(timeout=10)

    # --- com --acoes-jogo: propoe, aprova, nunca executa ---
    p, _ = subir(binario, ["--acoes-jogo"])
    try:
        st, corpo = pedir("/api/jogo/acao", json.dumps(
            {"tipo": "toque", "x": .5, "y": .8, "motivo": "pular"}).encode())
        d = json.loads(corpo)
        checa(st == 202 and d["acao"]["estado"] == "aguardando_aprovacao"
              and d["acao"]["executada"] is False,
              "acao proposta aguarda aprovacao, nao executada")
        aid = d["acao"]["id"]
        st, corpo = pedir("/api/jogo/aprovar",
                          json.dumps({"id": aid, "aprovar": True}).encode())
        d = json.loads(corpo)
        checa(st == 200 and d["estado"] == "aprovada_registrada"
              and d["executada"] is False,
              "aprovada = registrada, executada continua false")
        st, corpo = pedir("/api/jogo/acao", json.dumps(
            {"tipo": "toque", "x": 2, "y": .5}).encode())
        checa(st == 400, "coordenada fora da tela recusa")
        st, corpo = pedir("/api/jogo/demonstracao", json.dumps({
            "fonte": "tela", "comando": "pular", "acao_tipo": "toque",
            "resultado": "pulou"}).encode())
        checa(st == 200 and "nao e treino do GGUF" in corpo,
              "com opt-in, demonstracao registra com rotulo honesto")
        st, corpo = pedir("/api/jogo/demonstracoes")
        d = json.loads(corpo)
        checa(d["padroes"].get("toque:pular") == 1,
              "padroes recuperam a demonstracao")
        st, corpo = pedir("/api/jogo/demonstracao", json.dumps({
            "comando": "x", "acao_tipo": "apagar_tudo"}).encode())
        checa(st == 400, "acao_tipo fora da lista recusa")
        # generate continua funcionando sem sinal visual
        st, corpo = pedir("/api/generate", json.dumps(
            {"prompt": "oi", "max_tokens": 4}).encode())
        checa(st == 200 and '"type":"done"' in corpo.replace(" ", ""),
              "generate intacto sem sinal")
    finally:
        p.terminate(); p.wait(timeout=10)

    print(f"visao_sinal integracao: {'FALHAS ' + str(falhas) if falhas else 'tudo ok'}")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
