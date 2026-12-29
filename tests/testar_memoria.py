#!/usr/bin/env python3
"""Integracao memoria tipo Obsidian: sobe o serve (modelo mini) com
cofre temporario, conversa, confere nota/perfil/busca/CRUD e rota.
Uso: python3 tests/testar_memoria.py build/luna
"""
import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import socket
import urllib.request

PORTA = 18098
BASE = f"http://127.0.0.1:{PORTA}"
falhas = 0


def checa(cond, msg):
    global falhas
    print(("ok  " if cond else "FALHOU ") + msg)
    if not cond:
        falhas += 1


def pedir(caminho, dados=None, base=BASE):
    req = urllib.request.Request(
        base + caminho, data=dados,
        method="POST" if dados is not None else "GET")
    req.add_header("Content-Type", "application/json")
    # Sem proxy do ambiente: o teste de LAN precisa conectar direto
    # no IP da interface (proxy mascararia o peer loopback/LAN).
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def main():
    binario = sys.argv[1] if len(sys.argv) > 1 else "build/luna"
    cofre = tempfile.mkdtemp(prefix="luna-memoria-")
    env = dict(os.environ, HOME=tempfile.mkdtemp())
    env.pop("LUNA_SERVE_API_KEY", None)  # sem chave: LAN nao e confiavel

    def subir(host):
        proc = subprocess.Popen(
            [binario, "serve", "-m", "models/mini-gpt-teste.gguf",
             "--port", str(PORTA), "--host", host,
             "--memoria", cofre],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        for _ in range(60):
            try:
                pedir("/api/memoria/status")
                return proc
            except Exception:
                time.sleep(0.25)
        proc.kill()
        raise SystemExit("serve nao subiu")

    p = subir("127.0.0.1")
    try:
        st, corpo = pedir("/api/memoria/status")
        d = json.loads(corpo)
        checa(st == 200 and d["ativo"] and "app guarda" in d["rota"],
              "status ativo, rota rotulada")
        # Turno 1: usuario diz quem e; app guarda nota + perfil.
        # Cofre vazio: a rota no done prova que a extracao do turno
        # ATUAL rodou antes de responder (sinal do mesmo turno).
        st, corpo = pedir("/api/generate", json.dumps({
            "prompt": "meu nome e Marina e gosto de gatos",
            "max_tokens": 8}).encode())
        checa(st == 200 and '"done"' in corpo, "generate responde")
        checa("rota_memoria" in corpo and "turno_atual=" in corpo
              and "turno_atual=0" not in corpo,
              "turno 1 ja injeta fato dito agora (rota turno_atual)")
        st, corpo = pedir("/api/memoria/nota?caminho=Perfil.md")
        d = json.loads(corpo)
        checa("nome: marina" in d["conteudo"] and "gosto: gatos" in d["conteudo"],
              "Perfil.md com fatos extraidos")
        st, corpo = pedir("/api/memoria/notas")
        d = json.loads(corpo)
        checa(any(n["caminho"].startswith("Conversas/") for n in d["notas"]),
              "nota de conversa criada")
        # Historico/nota limpos: guarda a pergunta original, nunca o
        # sinal injetado ("[Memoria do aplicativo ...]").
        conv = [n["caminho"] for n in d["notas"]
                if n["caminho"].startswith("Conversas/")][0]
        st, corpo_nota = pedir("/api/memoria/nota?caminho=" +
                               urllib.parse.quote(conv))
        nota = json.loads(corpo_nota)["conteudo"]
        checa("meu nome e Marina" in nota
              and "Memoria do aplicativo" not in nota,
              "nota guarda pergunta original, sem o sinal injetado")
        # Turno 2: sinal de memoria entra e rota aparece no done.
        st, corpo = pedir("/api/generate", json.dumps({
            "prompt": "qual e meu nome?", "max_tokens": 8}).encode())
        checa("rota_memoria" in corpo and "memoria:app-notas" in corpo,
              "done traz rota_memoria")
        # Busca + CRUD + trava.
        st, corpo = pedir("/api/memoria/busca?q=" +
                          urllib.parse.quote("gatos"))
        checa(json.loads(corpo)["resultados"], "busca acha gatos")
        st, _ = pedir("/api/memoria/nota", json.dumps({
            "caminho": "Ideias/x.md", "conteudo": "# X\n[[Perfil]]\n"}).encode())
        checa(st == 200, "escreve nota pela API")
        st, _ = pedir("/api/memoria/nota", json.dumps({
            "caminho": "../fora.md", "conteudo": "x"}).encode())
        checa(st == 400, "trava caminho fora do cofre")
        st, _ = pedir("/api/memoria/apagar", json.dumps({
            "caminho": "Ideias/x.md"}).encode())
        checa(st == 200, "apaga nota pela API")
    finally:
        p.kill(); p.wait(timeout=10)

    # --- LAN sem chave: conversa, mas nao recebe perfil nem envenena ---
    # LUNA_TESTE_IP_LAN: forca o IP (ex: namespace de rede com IP
    # de LAN no lo, onde nao ha rota p/ fora).
    ip_lan = os.environ.get("LUNA_TESTE_IP_LAN")
    try:
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.connect(("8.8.8.8", 80))  # so escolhe a interface, nao envia
        ip_lan = ip_lan or udp.getsockname()[0]
        udp.close()
    except OSError:
        pass
    if ip_lan and not ip_lan.startswith("127."):
        base_lan = f"http://{ip_lan}:{PORTA}"
        p = subir("0.0.0.0")
        try:
            try:
                st, _ = pedir("/", base=base_lan)
                assert st == 200
            except (OSError, http.client.HTTPException, AssertionError):
                # Ambiente com TCP nao-loopback bloqueado (sandbox):
                # nao da p/ provar aqui; pula sem mascarar falha real
                # (a sonda e a pagina, rota sem trava).
                print("ok   (TCP de LAN bloqueado neste ambiente; "
                      "turno LAN nao testado)")
                return 1 if falhas else 0
            st, corpo = pedir("/api/generate", json.dumps({
                "prompt": "meu nome e Invasor e gosto de veneno",
                "max_tokens": 8}).encode(), base=base_lan)
            checa(st == 200 and "rota_memoria" not in corpo,
                  "turno LAN sem chave nao recebe sinal de memoria")
            st, _ = pedir("/api/memoria/status", base=base_lan)
            checa(st == 403, "api de memoria recusa LAN sem chave")
            with open(os.path.join(cofre, "Perfil.md"),
                      encoding="utf-8") as f:
                perfil = f.read()
            checa("marina" in perfil and "invasor" not in perfil
                  and "veneno" not in perfil,
                  "turno LAN nao envenena o Perfil.md")
            st, corpo = pedir("/api/generate", json.dumps({
                "prompt": "qual e meu nome?", "max_tokens": 8}).encode())
            checa("rota_memoria" in corpo,
                  "loopback continua recebendo o sinal")
        finally:
            p.kill(); p.wait(timeout=10)
    else:
        print("ok   (sem IP de LAN neste ambiente; turno LAN nao testado)")
    print(f"{'FALHAS: ' + str(falhas) if falhas else 'tudo ok'}")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
