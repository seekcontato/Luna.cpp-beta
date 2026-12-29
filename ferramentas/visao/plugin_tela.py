#!/usr/bin/env python3
"""Plugin de exemplo: manda prints da tela pro Luna (sinal visual).

Uso (Termux ou PC, com o serve rodando em 127.0.0.1):
    python3 plugin_tela.py                 # print a cada 3s
    python3 plugin_tela.py --arquivo foto.jpg   # manda um arquivo e sai
    python3 plugin_tela.py --fonte tela --intervalo 2

Captura: tenta, nesta ordem, termux-screenshot (Termux:API, pode
pedir permissao), screencap (Android via adb/root), scrot, import
(ImageMagick) e grim (Wayland). Se nenhum existir, avisa e sai —
neste aparelho a captura de tela pode nao ser permitida; ai o
caminho e a camera traseira na pagina ou mandar arquivo.

Acoes de jogo: com --acoes, o plugin consulta /api/jogo/acoes e
APENAS REGISTRA (log) as aprovadas pelo usuario. Ele NUNCA executa
toque/tecla nesta rodada — executada=false e o contrato.

Demonstracoes: --demo "comando" --resultado "o que aconteceu"
registra na memoria local do serve (aprendizado por demonstracao,
nao e treino do modelo).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

BASE = os.environ.get("LUNA_SERVE", "http://127.0.0.1:8090")
CHAVE = os.environ.get("LUNA_SERVE_API_KEY", "")


def pedir(caminho, dados=None, tipo="application/json", fonte=None):
    req = urllib.request.Request(BASE + caminho, data=dados, method="POST" if dados is not None else "GET")
    req.add_header("Content-Type", tipo)
    if CHAVE:
        req.add_header("Authorization", "Bearer " + CHAVE)
    if fonte:
        req.add_header("X-Luna-Fonte", fonte)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def capturar(destino):
    tentativas = [
        ["termux-screenshot", destino],
        ["screencap", "-p", destino],
        ["scrot", "-o", destino],
        ["import", "-window", "root", destino],
        ["grim", destino],
    ]
    for cmd in tentativas:
        if not shutil.which(cmd[0]):
            continue
        try:
            subprocess.run(cmd, check=True, timeout=15,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.getsize(destino) > 0:
                return cmd[0]
        except Exception:
            continue
    return None


def mandar_frame(caminho, fonte):
    with open(caminho, "rb") as f:
        dados = f.read()
    tipo = "image/png" if dados[:4] == b"\x89PNG" else "image/jpeg"
    return pedir("/api/visao/sinal", dados, tipo=tipo, fonte=fonte)


def registrar_acoes_aprovadas(vistas):
    try:
        d = pedir("/api/jogo/acoes")
    except Exception as e:
        print("acoes: nao consegui consultar:", e)
        return
    for a in d.get("acoes", []):
        if a["estado"] == "aprovada_registrada" and a["id"] not in vistas:
            vistas.add(a["id"])
            # Contrato desta rodada: so registra, NUNCA toca na tela.
            print("ACAO REGISTRADA (nao executada):", json.dumps(a, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Plugin de tela do Luna (sinal visual)")
    ap.add_argument("--fonte", default="tela", help="selfie|traseira|tela|nome-do-plugin")
    ap.add_argument("--intervalo", type=float, default=3.0)
    ap.add_argument("--arquivo", help="manda esta imagem uma vez e sai")
    ap.add_argument("--acoes", action="store_true",
                    help="consulta acoes de jogo aprovadas e so registra no log")
    ap.add_argument("--demo", help="registra demonstracao com este comando "
                    "(serve precisa de --acoes-jogo)")
    ap.add_argument("--resultado", default="")
    args = ap.parse_args()

    if args.demo:
        d = pedir("/api/jogo/demonstracao", json.dumps({
            "fonte": args.fonte, "comando": args.demo,
            "acao_tipo": "texto", "resultado": args.resultado,
        }).encode())
        print(json.dumps(d, ensure_ascii=False))
        return

    if args.arquivo:
        print(json.dumps(mandar_frame(args.arquivo, args.fonte), ensure_ascii=False))
        return

    vistas = set()
    print(f"plugin de tela: fonte={args.fonte} -> {BASE} (Ctrl+C para)")
    while True:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t:
            destino = t.name
        try:
            como = capturar(destino)
            if not como:
                print("nenhuma captura de tela disponivel neste aparelho "
                      "(termux-screenshot/screencap/scrot/import/grim). "
                      "Use a camera na pagina ou --arquivo.")
                return 1
            d = mandar_frame(destino, args.fonte)
            print(f"frame via {como}: {d.get('largura')}x{d.get('altura')} "
                  f"rota={d.get('rota')}")
        except urllib.error.HTTPError as e:
            print("serve recusou:", e.read().decode("utf-8", "replace"))
            return 1
        finally:
            try:
                os.unlink(destino)
            except OSError:
                pass
        if args.acoes:
            registrar_acoes_aprovadas(vistas)
        time.sleep(max(1.0, args.intervalo))


if __name__ == "__main__":
    sys.exit(main())
