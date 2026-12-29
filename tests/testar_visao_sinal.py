#!/usr/bin/env python3
"""Integracao visao/jogo: sobe o serve (modelo mini, SEM visao) e
confere recusas honestas, protocolo de acoes opt-in e demonstracoes.
Uso: python3 tests/testar_visao_sinal.py build/luna
"""
import json
import os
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
