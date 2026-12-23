#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Testes do conversa_voz.py. O `luna` aqui é um STUB DECLARADO (script
Python que imita o protocolo chat/transcrever/falar) — serve pra provar
a lógica do orquestrador, nunca como modelo real. A prova com modelos
reais está no RELATORIO.md (rodada na VM, rotulada como VM).

Rodar: python3 testes_conversa_voz.py
"""
import json
import os
import stat
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conversa_voz as cv

STUB = r'''#!/usr/bin/env python3
import json, os, sys, time, wave
cmd = sys.argv[1]
if cmd == "transcrever":
    texto = os.environ.get("STUB_TEXTO", "Qual é a capital do Brasil?")
    print(json.dumps({"texto": texto, "idioma": "pt",
                      "idioma_prob": 0.99, "sintetico": True,
                      "segmentos": []}, ensure_ascii=False))
elif cmd == "falar":
    frase, saida = sys.argv[2], sys.argv[3]
    time.sleep(float(os.environ.get("STUB_TTS_S", "0.05")))
    with wave.open(saida, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
        w.writeframes(b"\x00\x00" * 2205)
    print(f"{saida}: 0.10 s, 22050 Hz, rota stub-declarado")
elif cmd == "chat":
    print("\n=== Luna Chat ===\n(stub declarado)\n", flush=True)
    while True:
        sys.stdout.write("\x1b[36mvoce > \x1b[0m"); sys.stdout.flush()
        linha = sys.stdin.readline()
        if not linha or linha.strip() == "/exit":
            print("\ntchau!"); break
        sys.stdout.write("\x1b[32mluna > \x1b[0m"); sys.stdout.flush()
        resposta = os.environ.get(
            "STUB_RESPOSTA",
            "A capital do Brasil é Brasília. Ela fica no Distrito "
            "Federal, no Planalto Central! Quer saber mais alguma coisa?")
        for palavra in resposta.split(" "):
            sys.stdout.write(palavra + " "); sys.stdout.flush()
            time.sleep(float(os.environ.get("STUB_TOKEN_S", "0.01")))
        sys.stdout.write("\n\n"); sys.stdout.flush()
'''

PLAYER_STUB = r'''#!/usr/bin/env python3
import os, sys, time
with open(os.environ["STUB_PLAYER_LOG"], "a") as fh:
    fh.write(os.path.basename(sys.argv[-1]) + "\n")
time.sleep(float(os.environ.get("STUB_PLAY_S", "0.05")))
'''

falhas = []


def checar(nome, cond, detalhe=""):
    print(("ok   " if cond else "FALHA") + f" {nome} {detalhe}")
    if not cond:
        falhas.append(nome)


def preparar(tmp):
    stub = os.path.join(tmp, "luna-stub")
    with open(stub, "w") as fh:
        fh.write(STUB)
    os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
    player = os.path.join(tmp, "player-stub")
    with open(player, "w") as fh:
        fh.write(PLAYER_STUB)
    os.chmod(player, os.stat(player).st_mode | stat.S_IEXEC)
    os.environ["STUB_PLAYER_LOG"] = os.path.join(tmp, "tocou.log")
    cfg = cv.Config()
    cfg.luna = stub
    cfg.modelo_llm = "stub.gguf"
    cfg.modelo_whisper = "stub.bin"
    cfg.modelo_tts = ""
    cfg.motor = "formante"
    cfg.permitir_fallback = False
    cfg.sem_voz = False
    cfg.max_tokens = 160
    cfg.pasta = tmp
    cfg.player_nome = "stub"
    cfg.player_cmd = lambda w: [player, w]
    return cfg


def main():
    # 1) cortador de frases
    c = cv.CortadorDeFrases()
    frases = []
    texto = ("O Dr. Silva chegou cedo. Custou 3.5 mil... eu acho! "
             "Depois ele foi embora? Sim.")
    for tok in texto.split(" "):
        frases += c.alimentar(tok + " ")
    frases += c.flush()
    checar("cortador: abreviação/decimal/reticências",
           frases == ["O Dr. Silva chegou cedo.",
                      "Custou 3.5 mil... eu acho!",
                      "Depois ele foi embora?", "Sim."], str(frases))

    # 2) filtro think partido entre tokens
    f = cv.FiltroThink()
    saida = "".join(f.alimentar(p) for p in
                    ["<thi", "nk>segredo", " interno</th", "ink>Olá!"])
    saida += f.flush()
    checar("filtro think entre tokens", saida == "Olá!", repr(saida))

    # 3) limpar marcação
    checar("limpar markdown",
           cv.limpar_para_fala("**Oi** Sergio, veja `isso` aqui.")
           == "Oi Sergio, veja isso aqui.")

    with tempfile.TemporaryDirectory() as tmp:
        cfg = preparar(tmp)
        chat = cv.LunaChat(cfg.luna, cfg.modelo_llm)
        try:
            # 4) turno completo com stub: frases, ordem, tempos, rota
            wav = os.path.join(tmp, "entrada.wav")
            with open(wav, "wb") as fh:
                fh.write(b"RIFF....")  # stub não lê o conteúdo
            t0 = time.monotonic()
            rel = cv.um_turno(cfg, chat, wav, t0, 1, log=lambda *a: None)
            checar("turno stub: transcrição usada",
                   rel["transcricao"] == "Qual é a capital do Brasil?")
            checar("turno stub: 3 frases faladas",
                   len(rel["frases_faladas"]) == 3, str(rel["frases_faladas"]))
            checar("turno stub: rota declarada stub",
                   set(rel["rotas_tts"]) == {"stub-declarado"})
            checar("turno stub: tempos por etapa",
                   all(k in rel["tempos_s"] for k in
                       ("whisper_s", "llm_ate_1a_frase_s", "ate_1o_audio_s",
                        "turno_total_s")), str(rel["tempos_s"]))
            with open(os.environ["STUB_PLAYER_LOG"]) as fh:
                tocou = fh.read().split()
            checar("turno stub: player tocou 3 WAVs em ordem",
                   tocou == ["frase-01.wav", "frase-02.wav", "frase-03.wav"],
                   str(tocou))
            # 1ª frase toca antes do LLM terminar (streaming de verdade):
            # com token a 0,01s e ~25 palavras, llm_total > ate_1o_audio
            # menos o whisper — aqui comparamos dentro do responder:
            checar("1o áudio antes do fim do LLM",
                   rel["tempos_s"]["llm_ate_1a_frase_s"]
                   < rel["tempos_s"]["llm_total_s"])

            # 5) segundo turno no MESMO processo de chat (histórico)
            rel2 = cv.um_turno(cfg, chat, wav, time.monotonic(), 2,
                               log=lambda *a: None)
            checar("2o turno mesmo chat", rel2["resposta"].startswith(
                "A capital"))

            # 6) transcrição vazia não vai pro LLM
            os.environ["STUB_TEXTO"] = ""
            rel3 = cv.um_turno(cfg, chat, wav, time.monotonic(), 3,
                               log=lambda *a: None)
            checar("silêncio não vira pergunta", rel3["resposta"] is None)
            del os.environ["STUB_TEXTO"]

            # 7) cancelamento: player lento, cancela no meio
            os.environ["STUB_PLAY_S"] = "5"
            os.environ["STUB_TOKEN_S"] = "0.001"
            turno = cv.TurnoVoz(cfg, chat, os.path.join(tmp, "turno-x"),
                                log=lambda *a: None)
            resultado = {}
            fio = threading.Thread(
                target=lambda: resultado.update(
                    turno.responder("pergunta", time.monotonic())))
            t_ini = time.monotonic()
            fio.start()
            time.sleep(0.6)          # 1ª frase já tocando (player 5s)
            turno.cancelar("teste")
            fio.join(timeout=10)
            dt = time.monotonic() - t_ini
            checar("cancelar para a fala e volta rápido",
                   not fio.is_alive() and dt < 4, f"{dt:.2f}s")
            checar("cancelado marcado no relatório",
                   resultado.get("cancelado") is True
                   and resultado.get("frases_faladas") == [])
            del os.environ["STUB_PLAY_S"], os.environ["STUB_TOKEN_S"]

            # 8) depois do cancelamento o chat continua utilizável
            rel4 = cv.um_turno(cfg, chat, wav, time.monotonic(), 4,
                               log=lambda *a: None)
            checar("chat vive após cancelamento",
                   rel4["resposta"].startswith("A capital"))
        finally:
            chat.fechar()

    # 9) push-to-talk: o início do termux-microphone-record BLOQUEIA
    # até a gravação acabar (foi o TimeoutExpired no A32). O stub
    # imita isso: só sai quando o -q cria o sinal de parada, e grava
    # o arquivo nesse momento. gravar_push_to_talk tem que iniciar em
    # segundo plano com -l, esperar o Enter e parar com -q — rápido,
    # sem timeout e sem traceback.
    with tempfile.TemporaryDirectory() as tmp:
        bin_dir = os.path.join(tmp, "bin")
        os.makedirs(bin_dir)
        sinal = os.path.join(tmp, "parar")
        log_cmds = os.path.join(tmp, "cmds.log")
        stub_mic = os.path.join(bin_dir, "termux-microphone-record")
        with open(stub_mic, "w") as fh:
            fh.write("#!/usr/bin/env python3\n"
                     "import os, sys, time\n"
                     f"with open({log_cmds!r}, 'a') as fh:\n"
                     "    fh.write(' '.join(sys.argv[1:]) + '\\n')\n"
                     "if '-q' in sys.argv:\n"
                     f"    open({sinal!r}, 'w').write('q')\n"
                     "    sys.exit(0)\n"
                     "arq = sys.argv[sys.argv.index('-f') + 1]\n"
                     "limite = float(sys.argv[sys.argv.index('-l') + 1])\n"
                     "t0 = time.time()\n"
                     f"while not os.path.exists({sinal!r}):\n"
                     "    if time.time() - t0 > limite:\n"
                     "        break\n"
                     "    time.sleep(0.05)\n"
                     "with open(arq, 'wb') as fh:\n"
                     "    fh.write(b'fake-m4a' * 100)\n")
        os.chmod(stub_mic, os.stat(stub_mic).st_mode | stat.S_IEXEC)
        path_antigo = os.environ.get("PATH", "")
        os.environ["PATH"] = bin_dir + os.pathsep + path_antigo
        entradas = iter(["", ""])  # Enter começa, Enter para
        input_antigo = __builtins__["input"] if isinstance(
            __builtins__, dict) else __builtins__.input
        import builtins
        builtins.input = lambda prompt="": next(entradas)
        try:
            t0 = time.monotonic()
            caminho, dur, t_soltou = cv.gravar_push_to_talk(
                tmp, log=lambda *a: None, limite_s=30)
            dt = time.monotonic() - t0
        finally:
            builtins.input = input_antigo
            os.environ["PATH"] = path_antigo
        with open(log_cmds) as fh:
            cmds = fh.read()
        checar("push-to-talk não trava no início bloqueante",
               dt < 10 and os.path.getsize(caminho) > 0, f"{dt:.1f}s")
        checar("push-to-talk usa -l limite e para com -q",
               "-l 30" in cmds and "\n-q" in "\n" + cmds, repr(cmds))

    print(f"\n{ 'TODOS OK' if not falhas else 'FALHAS: ' + str(falhas)}")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
