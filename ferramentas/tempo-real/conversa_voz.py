#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
conversa_voz.py — push-to-talk por frases do Luna.cpp-beta (Termux/A32).

Caminho ponta a ponta, reusando o binário `luna` que já existe (nenhuma
peça nova de modelo aqui dentro):

    gravar (termux-microphone-record, arquivo)
      -> converter p/ WAV 16 kHz mono (ffmpeg, só se não for WAV)
      -> luna transcrever  (Whisper ggml, --json)
      -> luna chat         (processo PERSISTENTE: modelo carrega 1 vez,
                            histórico fica; tokens chegam em streaming)
      -> cortar a resposta em frases conforme os tokens chegam
      -> luna falar        (1 processo por frase: Piper neural se
                            --motor neural, senão formante rotulado)
      -> reproduzir        (termux-media-player / ffplay / mpv / paplay)

Honestidade de rota e de tempo:
  - Isto é "quase tempo real por frases", NÃO conversa fluida: entre
    soltar o botão e ouvir a 1ª frase vão segundos (Whisper + prefill +
    1ª frase do LLM + Piper). Cada turno imprime os tempos por etapa
    medidos NESTA máquina; número de VM não é número de A32.
  - Sem --motor neural o TTS é o formante (voz robótica) e o relatório
    diz "formante-ptbr". Neural sem onnxruntime/modelo: o `luna falar`
    recusa e este script mostra o erro — nunca disfarça robô de Piper,
    salvo se você passar --permitir-fallback (aí o aviso aparece).
  - Transcrição vazia (silêncio/ruído) NÃO vira pergunta pro LLM.

Cancelamento (barge-in manual):
  - Durante a fala da Luna, apertar Enter (ou Ctrl+C 1 vez) para a
    reprodução na hora, mata o TTS em andamento e descarta as frases
    da fila (época). Limite conhecido: o LLM dentro do `luna chat`
    não tem botão de parar — ele termina de gerar em segundo plano e
    o texto é descartado; o próximo turno espera essa geração acabar
    (com --max pequeno, são segundos). Matar o chat perderia o
    histórico, então não fazemos isso por padrão.

Uso:
  python3 conversa_voz.py conversa --modelo-llm ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
      --modelo-whisper ~/Modelos/ggml-base-q5_1.bin \
      --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx
  python3 conversa_voz.py arquivo ~/frase.wav [mesmas opções]   # 1 turno de arquivo
  python3 conversa_voz.py arquivo ~/frase.m4a --sem-voz         # só transcreve+responde texto

Só biblioteca padrão do Python. Pensado pra morar em
ferramentas/tempo-real/ ao lado do coordenador.py (protótipo de VAD/
fila); este arquivo é o caminho utilizável push-to-talk de hoje.
"""
import argparse
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time

# ------------------------------------------------------------ frases ----
ABREVIACOES = {"sr", "sra", "dr", "dra", "prof", "etc", "obs", "av", "nº"}


class CortadorDeFrases:
    """Tokens do LLM -> frases completas (mesma lógica do coordenador.py
    do protótipo: não corta em abreviação/decimal/reticências, junta
    frase curta demais com a próxima)."""

    def __init__(self, min_chars=12):
        self.buf = ""
        self.min_chars = min_chars

    def alimentar(self, token):
        self.buf += token
        frases = []
        while True:
            corte = self._achar_corte(self.buf)
            if corte is None:
                break
            frase, self.buf = self.buf[:corte].strip(), self.buf[corte:]
            if frase:
                frases.append(frase)
        return frases

    def _achar_corte(self, s):
        for i, c in enumerate(s):
            if c not in ".!?…":
                continue
            if i + 1 >= len(s):
                return None
            if s[i + 1] not in " \n\"'”":
                continue
            if c == ".":
                antes = s[:i].rsplit(" ", 1)[-1].strip("\"'“(").lower()
                if antes in ABREVIACOES or (len(antes) == 1 and antes.isalpha()):
                    continue
                if s[i:i + 3] == "...":
                    continue
            if c == "." and s[max(0, i - 2):i + 1] == "...":
                resto = s[i + 1:].lstrip()
                if not resto:
                    return None  # "... " no fim do buffer: pode vir
                    # continuação minúscula; espera o próximo token
                    # (se for fim de verdade, o flush entrega)
                if resto[0].islower():
                    continue
            if i + 1 < self.min_chars:
                continue
            return i + 1
        return None

    def flush(self):
        resto, self.buf = self.buf.strip(), ""
        return [resto] if resto else []


def limpar_para_fala(texto):
    """Tira marcação que o TTS leria em voz alta (**negrito**, `código`,
    # título, link). Não mexe em acento nem pontuação."""
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", texto)
    t = t.replace("**", "").replace("__", "").replace("`", "")
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)
    t = re.sub(r"(?m)^\s*[-*]\s+", "", t)
    return " ".join(t.split()).strip()


class FiltroThink:
    """Remove blocos <think>...</think> do stream, mesmo partidos entre
    tokens. (O padrão do luna chat já é think desligado; isto é cinto
    de segurança pra nunca falar pensamento em voz alta.)"""

    def __init__(self):
        self.dentro = False
        self.resto = ""

    def alimentar(self, trecho):
        s = self.resto + trecho
        self.resto = ""
        saida = []
        while s:
            if self.dentro:
                fim = s.find("</think>")
                if fim < 0:
                    # guarda cauda que pode ser começo de </think>
                    self.resto = s[-8:] if len(s) > 8 else s
                    break
                s = s[fim + len("</think>"):]
                self.dentro = False
            else:
                ini = s.find("<think>")
                if ini < 0:
                    # guarda cauda que pode ser começo de <think>
                    corte = len(s)
                    for k in range(1, min(8, len(s) + 1)):
                        if "<think>".startswith(s[-k:]):
                            corte = len(s) - k
                            break
                    saida.append(s[:corte])
                    self.resto = s[corte:]
                    break
                saida.append(s[:ini])
                s = s[ini + len("<think>"):]
                self.dentro = True
        return "".join(saida)

    def flush(self):
        resto, self.resto = ("" if self.dentro else self.resto), ""
        return resto


# ------------------------------------------------------- luna chat ------
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PROMPT_VOCE = "voce > "
PROMPT_LUNA = "luna > "


class ErroVoz(RuntimeError):
    pass


class LunaChat:
    """`luna chat` persistente falando por stdin/stdout.

    Protocolo (src/main.cpp, chat_loop): banner, depois repete
    "voce > " (prompt), lê 1 linha, imprime "luna > " e a resposta em
    streaming token a token com fflush (src/engine.cpp), "\n\n" e o
    próximo "voce > ". Estatísticas vão pro stderr (drenado à parte).
    """

    def __init__(self, luna, modelo, max_tokens=160, temp=None, ctx=None):
        cmd = [luna, "chat", "-m", modelo, "--max", str(max_tokens)]
        if temp is not None:
            cmd += ["--temp", str(temp)]
        if ctx:
            cmd += ["--ctx", str(ctx)]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        self.buf = ""
        self.stderr_linhas = []
        self._dreno = threading.Thread(target=self._drenar_stderr,
                                       daemon=True)
        self._dreno.start()
        self._esperar_prompt(timeout=600)  # carga do modelo no A32 demora

    def _drenar_stderr(self):
        for linha in self.proc.stderr:
            self.stderr_linhas.append(linha.decode("utf-8", "replace")
                                      .rstrip())

    def _ler_mais(self, timeout):
        """Lê o que houver no stdout até `timeout` s sem dado novo.
        Devolve False se o processo morreu/fechou."""
        fd = self.proc.stdout.fileno()
        prontos, _, _ = select.select([fd], [], [], timeout)
        if not prontos:
            return True  # só silêncio por enquanto
        dados = os.read(fd, 65536)
        if not dados:
            return False
        self.buf += ANSI.sub("", dados.decode("utf-8", "replace"))
        return True

    def _esperar_prompt(self, timeout):
        fim = time.monotonic() + timeout
        while PROMPT_VOCE not in self.buf:
            if time.monotonic() > fim:
                raise ErroVoz("luna chat não mostrou o prompt "
                              f"em {timeout}s (modelo carregou?)")
            if not self._ler_mais(0.5):
                raise ErroVoz("luna chat encerrou antes do prompt; "
                              "stderr: " + " | ".join(self.stderr_linhas[-5:]))
        self.buf = self.buf.split(PROMPT_VOCE, 1)[1]

    def perguntar(self, texto, ao_token=None, cancelado=None):
        """Envia 1 turno e entrega a resposta em pedaços via ao_token.
        Devolve o texto completo. Se cancelado() virar True, continua
        drenando até o fim da geração (o chat não sabe parar) mas não
        entrega mais pedaços — quem chama descarta pela época."""
        if self.proc.poll() is not None:
            raise ErroVoz("luna chat morreu; stderr: "
                          + " | ".join(self.stderr_linhas[-5:]))
        linha = " ".join(texto.split())  # chat lê 1 linha por turno
        self.proc.stdin.write((linha + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        # espera o "luna > " (pode vir colado com o 1º token)
        fim = time.monotonic() + 120
        while PROMPT_LUNA not in self.buf:
            if time.monotonic() > fim or not self._ler_mais(0.5):
                raise ErroVoz("luna chat não começou a responder; "
                              "stderr: " + " | ".join(self.stderr_linhas[-5:]))
        self.buf = self.buf.split(PROMPT_LUNA, 1)[1]
        resposta = ""
        while True:
            # fim do turno = próximo prompt; a resposta vem antes dele
            idx = self.buf.find("\n" + PROMPT_VOCE)
            if idx >= 0:
                pedaco, self.buf = self.buf[:idx], \
                    self.buf[idx + 1 + len(PROMPT_VOCE):]
                pedaco = pedaco.rstrip("\n")
                if pedaco and ao_token and not (cancelado and cancelado()):
                    ao_token(pedaco)
                resposta += pedaco
                return resposta.strip()
            if self.buf:
                # entrega tudo menos uma cauda que pode ser o começo
                # de "\nvoce > " partido entre leituras
                seguro = max(0, len(self.buf) - (len(PROMPT_VOCE) + 1))
                if seguro:
                    pedaco, self.buf = self.buf[:seguro], self.buf[seguro:]
                    if ao_token and not (cancelado and cancelado()):
                        ao_token(pedaco)
                    resposta += pedaco
                    continue
            if not self._ler_mais(0.5):
                raise ErroVoz("luna chat encerrou no meio da resposta; "
                              "stderr: " + " | ".join(self.stderr_linhas[-5:]))

    def fechar(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(b"/exit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


# --------------------------------------------------- etapas externas ----
def rodar(cmd, timeout=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r


def converter_para_wav16k(entrada, saida):
    """m4a/aac do termux-microphone-record -> WAV 16 kHz mono (o que o
    luna transcrever aceita). WAV já pronto passa direto (o próprio
    transcrever mistura canais/reamostra)."""
    if entrada.lower().endswith(".wav"):
        return entrada, 0.0
    if not shutil.which("ffmpeg"):
        raise ErroVoz("a gravação não é WAV e não achei ffmpeg pra "
                      "converter (Termux: pkg install ffmpeg)")
    t0 = time.monotonic()
    r = rodar(["ffmpeg", "-y", "-v", "error", "-i", entrada,
               "-ar", "16000", "-ac", "1", saida], timeout=120)
    if r.returncode != 0 or not os.path.exists(saida):
        raise ErroVoz("ffmpeg não converteu a gravação: "
                      + (r.stderr or "").strip()[-300:])
    return saida, time.monotonic() - t0


def transcrever(luna, modelo_whisper, wav, idioma="pt"):
    t0 = time.monotonic()
    r = rodar([luna, "transcrever", "-m", modelo_whisper, wav,
               "--idioma", idioma, "--json"])
    dt = time.monotonic() - t0
    if r.returncode != 0:
        raise ErroVoz("luna transcrever falhou: "
                      + (r.stderr or r.stdout).strip()[-400:])
    try:
        dados = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        raise ErroVoz("saída do transcrever não é JSON: "
                      + r.stdout.strip()[-300:])
    return dados.get("texto", "").strip(), dados, dt


def sintetizar(luna, frase, saida_wav, motor, modelo_tts, permitir_fallback):
    cmd = [luna, "falar", frase, saida_wav, "--motor", motor]
    if modelo_tts:
        cmd += ["--modelo-tts", modelo_tts]
    if permitir_fallback:
        cmd += ["--permitir-fallback"]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    return proc, t0


def rota_do_falar(stdout):
    m = re.search(r"rota\s+(\S+)", stdout or "")
    return m.group(1) if m else "desconhecida"


def escolher_player(preferencia):
    """Devolve (nome, função wav->Popen) ou (None, None) sem player."""
    candidatos = {
        "termux-media-player": lambda w: ["termux-media-player", "play", w],
        "ffplay": lambda w: ["ffplay", "-nodisp", "-autoexit",
                             "-loglevel", "error", w],
        "mpv": lambda w: ["mpv", "--no-video", "--really-quiet", w],
        "paplay": lambda w: ["paplay", w],
        "aplay": lambda w: ["aplay", "-q", w],
    }
    ordem = [preferencia] if preferencia != "auto" else \
        ["termux-media-player", "ffplay", "mpv", "paplay", "aplay"]
    for nome in ordem:
        if nome in candidatos and shutil.which(nome):
            return nome, candidatos[nome]
    return None, None


# -------------------------------------------------------- turno voz -----
class TurnoVoz:
    """1 turno: texto transcrito -> LLM (streaming) -> frases -> TTS ->
    player, com tempos por etapa e cancelamento por época.

    Fios: o chamador roda o LLM neste fio; TTS e player têm fio próprio
    pra 1ª frase tocar enquanto o LLM ainda gera o resto."""

    def __init__(self, cfg, chat, pasta_turno, log=print):
        self.cfg = cfg
        self.chat = chat
        self.pasta = pasta_turno
        self.log = log
        self.epoca = 0
        self.cancelado_em = None
        self._tts_proc = None
        self._play_proc = None
        self._lock = threading.Lock()
        self.fila_frases = []          # (epoca, frase)
        self._cond = threading.Condition()
        self.tempos = {}
        self.frases = []
        self.rotas_tts = []
        self.erros = []
        self._t0 = None
        self._primeiro_audio_em = None
        os.makedirs(pasta_turno, exist_ok=True)

    # -- cancelamento -------------------------------------------------
    def cancelar(self, motivo="usuario"):
        with self._lock:
            if self.cancelado_em is not None:
                return
            self.cancelado_em = time.monotonic()
            self.epoca += 1
            for proc in (self._play_proc, self._tts_proc):
                if proc and proc.poll() is None:
                    proc.kill()
        with self._cond:
            self._cond.notify_all()
        self.log(f"[cancelado: {motivo} — fala parada, fila descartada]")

    @property
    def foi_cancelado(self):
        return self.cancelado_em is not None

    # -- fio TTS+player (serial: sintetiza frase, toca, próxima) ------
    def _fio_fala(self):
        n = 0
        while True:
            with self._cond:
                while not self.fila_frases and not self._llm_acabou:
                    self._cond.wait(timeout=0.2)
                if not self.fila_frases:
                    return
                epoca, frase = self.fila_frases.pop(0)
            if epoca != self.epoca or self.foi_cancelado:
                continue
            n += 1
            wav = os.path.join(self.pasta, f"frase-{n:02d}.wav")
            t_tts = time.monotonic()
            proc, _ = sintetizar(self.cfg.luna, frase, wav, self.cfg.motor,
                                 self.cfg.modelo_tts,
                                 self.cfg.permitir_fallback)
            with self._lock:
                self._tts_proc = proc
            saida, erro = proc.communicate()
            dt_tts = time.monotonic() - t_tts
            if self.foi_cancelado:
                continue
            if proc.returncode != 0 or not os.path.exists(wav):
                self.erros.append("TTS falhou numa frase: "
                                  + (erro or saida).strip()[-300:])
                continue
            self.rotas_tts.append(rota_do_falar(saida))
            self.tempos.setdefault("tts_frases_s", []).append(round(dt_tts, 3))
            if "ate_1a_frase_pronta_s" not in self.tempos:
                # WAV da 1ª frase pronto (antes de tocar; com player,
                # ate_1o_audio_s é o instante em que o som começa)
                self.tempos["ate_1a_frase_pronta_s"] = round(
                    time.monotonic() - self._t0, 3)
            if self.cfg.sem_voz or self.cfg.player_cmd is None:
                continue
            if self._primeiro_audio_em is None:
                self._primeiro_audio_em = time.monotonic()
            proc_play = subprocess.Popen(self.cfg.player_cmd(wav),
                                         stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
            with self._lock:
                self._play_proc = proc_play
            proc_play.wait()

    def _enfileirar(self, frase):
        frase = limpar_para_fala(frase)
        if not frase:
            return
        self.frases.append(frase)
        with self._cond:
            self.fila_frases.append((self.epoca, frase))
            self._cond.notify_all()

    # -- turno completo a partir do texto já transcrito ---------------
    def responder(self, texto_usuario, t_partida=None):
        """t_partida = instante em que o usuário soltou o botão (pra
        medir até o 1º áudio). Devolve o relatório do turno."""
        self._t0 = t_partida or time.monotonic()
        self._llm_acabou = False
        fio = threading.Thread(target=self._fio_fala, daemon=True)
        fio.start()
        cortador = CortadorDeFrases()
        filtro = FiltroThink()
        t_llm = time.monotonic()
        primeira_frase_em = []

        def ao_pedaco(pedaco):
            limpo = filtro.alimentar(pedaco)
            for frase in cortador.alimentar(limpo):
                if not primeira_frase_em:
                    primeira_frase_em.append(time.monotonic())
                self._enfileirar(frase)

        resposta = self.chat.perguntar(
            texto_usuario, ao_token=ao_pedaco,
            cancelado=lambda: self.foi_cancelado)
        resto = filtro.flush()
        for frase in cortador.alimentar(resto) + cortador.flush():
            if not primeira_frase_em:
                primeira_frase_em.append(time.monotonic())
            self._enfileirar(frase)
        self.tempos["llm_total_s"] = round(time.monotonic() - t_llm, 3)
        if primeira_frase_em:
            self.tempos["llm_ate_1a_frase_s"] = round(
                primeira_frase_em[0] - t_llm, 3)
        with self._cond:
            self._llm_acabou = True
            self._cond.notify_all()
        fio.join(timeout=600)
        if self._primeiro_audio_em is not None:
            self.tempos["ate_1o_audio_s"] = round(
                self._primeiro_audio_em - self._t0, 3)
        self.tempos["turno_total_s"] = round(time.monotonic() - self._t0, 3)
        return {
            "texto_usuario": texto_usuario,
            "resposta": resposta,
            "frases_faladas": [] if self.foi_cancelado else self.frases,
            "cancelado": self.foi_cancelado,
            "rotas_tts": self.rotas_tts,
            "tempos_s": self.tempos,
            "erros": self.erros,
        }


# ------------------------------------------------------------- gravar ---
def _parar_gravacao():
    """termux-microphone-record -q encerra a gravação em andamento.
    Erro aqui não é fatal sozinho: quem chama confere o arquivo."""
    try:
        return rodar(["termux-microphone-record", "-q"], timeout=15)
    except Exception:
        return None


def gravar_push_to_talk(pasta, log=print, limite_s=120):
    """Enter começa, Enter para. Devolve (caminho, segundos, t_soltou).

    Uso correto do termux-microphone-record (medido no A32 do Sergio):
    o comando de INÍCIO bloqueia até a gravação acabar — com `-l <seg>`
    ele espera esse limite, sem `-l` espera o padrão/infinito. Rodar o
    início com subprocess.run(timeout=30) era o bug: estourava
    TimeoutExpired, o prompt "Enter pra parar" nunca aparecia e o `-q`
    nunca era mandado. O jeito certo: iniciar em SEGUNDO PLANO (Popen)
    com `-l <limite>` como teto de segurança, esperar o Enter do
    usuário e encerrar com um segundo comando `-q`; aí sim esperar o
    processo de início terminar e o arquivo fechar."""
    if not shutil.which("termux-microphone-record"):
        raise ErroVoz("não achei termux-microphone-record "
                      "(Termux: pkg install termux-api, e o app "
                      "Termux:API instalado com permissão de microfone)")
    caminho = os.path.join(pasta, "gravacao.m4a")
    if os.path.exists(caminho):
        os.remove(caminho)
    input("Aperte Enter e fale... ")
    # Limpa gravação presa de uma tentativa anterior (ex.: o timeout
    # antigo matou o cliente mas o serviço pode ter seguido gravando).
    _parar_gravacao()
    proc = subprocess.Popen(
        ["termux-microphone-record", "-f", caminho,
         "-l", str(int(limite_s)), "-r", "16000", "-c", "1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t_ini = time.monotonic()
    # Se o início morrer na hora com erro (sem permissão, sem API),
    # avisa já em vez de esperar o Enter à toa. Sair com código 0
    # rápido também é aceito: em algumas versões o início retorna e
    # quem grava é o serviço, encerrado depois pelo -q.
    time.sleep(0.4)
    if proc.poll() is not None and proc.returncode != 0:
        saida, erro = proc.communicate()
        raise ErroVoz("termux-microphone-record não começou: "
                      + (erro or saida).strip()[-300:])
    try:
        input(f"Gravando (máx. {int(limite_s)}s)... "
              "aperte Enter pra parar. ")
    except KeyboardInterrupt:
        _parar_gravacao()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        raise
    t_fim = time.monotonic()
    _parar_gravacao()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        # -q não destravou o cliente: mata o cliente (o arquivo é
        # conferido logo abaixo; se fechou, seguimos com ele).
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    # o arquivo fecha de forma assíncrona no Android: espera estabilizar
    ultimo = -1
    for _ in range(50):
        if os.path.exists(caminho):
            tam = os.path.getsize(caminho)
            if tam > 0 and tam == ultimo:
                break
            ultimo = tam
        time.sleep(0.1)
    if not os.path.exists(caminho) or os.path.getsize(caminho) == 0:
        raise ErroVoz("a gravação não gerou arquivo (permissão de "
                      "microfone do Termux:API?)")
    return caminho, round(t_fim - t_ini, 2), t_fim


# ---------------------------------------------------------------- CLI ---
class Config:
    pass


def montar_config(args):
    cfg = Config()
    cfg.luna = args.luna
    cfg.modelo_llm = args.modelo_llm
    cfg.modelo_whisper = args.modelo_whisper
    cfg.modelo_tts = args.modelo_tts
    cfg.motor = args.motor
    cfg.permitir_fallback = args.permitir_fallback
    cfg.sem_voz = args.sem_voz
    cfg.max_tokens = args.max_tokens
    cfg.pasta = args.pasta
    nome_player, cmd_player = (None, None) if args.sem_voz else \
        escolher_player(args.player)
    cfg.player_nome = nome_player
    cfg.player_cmd = cmd_player
    return cfg


def vigiar_enter_para_cancelar(turno, parar):
    """Durante a fala, Enter no terminal = barge-in manual."""
    if not sys.stdin.isatty():
        return
    while not parar.is_set():
        prontos, _, _ = select.select([sys.stdin], [], [], 0.2)
        if prontos:
            sys.stdin.readline()
            turno.cancelar("Enter durante a fala")
            return


def um_turno(cfg, chat, audio_entrada, t_soltou, n_turno, log=print):
    pasta = os.path.join(cfg.pasta, f"turno-{n_turno:02d}")
    os.makedirs(pasta, exist_ok=True)
    wav, t_conv = converter_para_wav16k(
        audio_entrada, os.path.join(pasta, "entrada-16k.wav"))
    texto, dados_stt, t_stt = transcrever(cfg.luna, cfg.modelo_whisper, wav)
    log(f"Você disse: {texto!r}  (whisper {t_stt:.1f}s nesta máquina)")
    rel = {"turno": n_turno, "audio_entrada": audio_entrada,
           "transcricao": texto,
           "tempos_s": {"converter_s": round(t_conv, 3),
                        "whisper_s": round(t_stt, 3)}}
    if not texto:
        log("Não entendi nada (silêncio/ruído?) — não mando pro modelo.")
        rel["resposta"] = None
        return rel
    turno = TurnoVoz(cfg, chat, pasta, log=log)
    parar_vigia = threading.Event()
    vigia = threading.Thread(target=vigiar_enter_para_cancelar,
                             args=(turno, parar_vigia), daemon=True)
    vigia.start()
    try:
        r = turno.responder(texto, t_partida=t_soltou)
    except KeyboardInterrupt:
        turno.cancelar("Ctrl+C")
        raise
    finally:
        parar_vigia.set()
    log(f"Luna: {r['resposta']}")
    tempos = dict(rel["tempos_s"])
    rel.update(r)
    tempos.update(r["tempos_s"])
    rel["tempos_s"] = tempos
    t = rel["tempos_s"]
    log("[tempos nesta máquina] "
        + " · ".join(f"{k}={v}s" for k, v in t.items()
                     if not isinstance(v, list))
        + (f" · rota TTS: {','.join(sorted(set(r['rotas_tts'])))}"
           if r["rotas_tts"] else ""))
    for e in r["erros"]:
        log("[erro] " + e)
    return rel


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Push-to-talk por frases: gravar -> Whisper -> "
                    "luna chat -> frases -> TTS -> tocar.")
    ap.add_argument("modo", choices=["conversa", "arquivo"])
    ap.add_argument("audio", nargs="?",
                    help="no modo arquivo: .wav/.m4a de 1 turno")
    ap.add_argument("--luna", default="./build/luna",
                    help="caminho do binário luna (padrão ./build/luna)")
    ap.add_argument("--modelo-llm", required=True, help="GGUF do chat")
    ap.add_argument("--modelo-whisper", required=True,
                    help="ggml-base-q5_1.bin")
    ap.add_argument("--motor", default="neural",
                    choices=["neural", "auto", "formante"],
                    help="TTS (padrão neural/Piper; formante = robô)")
    ap.add_argument("--modelo-tts", default="",
                    help="voz Piper .onnx (ex. pt_BR-faber-medium.onnx)")
    ap.add_argument("--permitir-fallback", action="store_true",
                    help="auto sem neural cai pro formante ROTULADO")
    ap.add_argument("--max-tokens", type=int, default=160,
                    help="teto da resposta (menor = turno mais curto)")
    ap.add_argument("--limite-gravacao", type=int, default=120,
                    help="teto da gravação em segundos (-l do "
                         "termux-microphone-record; Enter para antes)")
    ap.add_argument("--player", default="auto",
                    help="auto|termux-media-player|ffplay|mpv|paplay")
    ap.add_argument("--sem-voz", action="store_true",
                    help="não toca áudio (só gera os WAVs das frases)")
    ap.add_argument("--pasta", default=os.path.expanduser("~/luna-voz"),
                    help="pasta dos arquivos de cada turno")
    ap.add_argument("--relatorio", default="",
                    help="grava o relatório JSON dos turnos aqui")
    args = ap.parse_args(argv)
    if args.modo == "arquivo" and not args.audio:
        ap.error("modo arquivo precisa do caminho do áudio")
    cfg = montar_config(args)
    os.makedirs(cfg.pasta, exist_ok=True)
    if not cfg.sem_voz and cfg.player_cmd is None:
        print("[aviso] nenhum player achado (termux-media-player/ffplay/"
              "mpv/paplay) — vou gerar os WAVs sem tocar. "
              "Termux: pkg install termux-api (player) ou mpv.",
              file=sys.stderr)
    print("Carregando o modelo de linguagem (1 vez pra conversa toda)...")
    t0 = time.monotonic()
    chat = LunaChat(cfg.luna, cfg.modelo_llm, max_tokens=cfg.max_tokens)
    print(f"Modelo pronto em {time.monotonic() - t0:.1f}s nesta máquina. "
          f"Player: {cfg.player_nome or 'nenhum'} · TTS: {cfg.motor}")
    relatorios = []
    try:
        if args.modo == "arquivo":
            relatorios.append(um_turno(cfg, chat, args.audio,
                                       time.monotonic(), 1))
        else:
            n = 0
            print("Conversa push-to-talk. Ctrl+C sai. Durante a fala "
                  "dela, Enter interrompe.")
            while True:
                n += 1
                pasta = os.path.join(cfg.pasta, f"turno-{n:02d}")
                os.makedirs(pasta, exist_ok=True)
                caminho, dur, t_soltou = gravar_push_to_talk(
                    pasta, limite_s=max(5, args.limite_gravacao))
                rel = um_turno(cfg, chat, caminho, t_soltou, n)
                rel["gravacao_s"] = dur
                relatorios.append(rel)
    except (KeyboardInterrupt, EOFError):
        print("\nTchau!")
    except ErroVoz as e:
        print(f"[erro] {e}", file=sys.stderr)
        return 1
    finally:
        chat.fechar()
        if args.relatorio and relatorios:
            with open(args.relatorio, "w", encoding="utf-8") as fh:
                json.dump(relatorios, fh, ensure_ascii=False, indent=2)
            print(f"Relatório: {args.relatorio}")
    if any(r.get("erros") for r in relatorios):
        return 1  # ex.: TTS neural recusado — não finge sucesso
    return 0


if __name__ == "__main__":
    sys.exit(main())
