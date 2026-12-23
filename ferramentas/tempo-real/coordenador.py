#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Coordenador de voz "quase tempo real por frases" — protótipo da frente
tempo-real do Luna.cpp-beta (só biblioteca padrão do Python).

O que ele prova (na VM, com WAV simulando o fluxo):
  1. VAD por energia com piso de ruído adaptativo, pré-roll e endpoint
     (hangover) — recebe quadros de 20 ms um a um, como viria de um
     stream de microfone, e emite "fala começou / fala terminou".
  2. Fila por frases: o texto do LLM chega em tokens (streaming), é
     cortado em frases, cada frase vai pro TTS e pra fila de reprodução
     sem esperar a resposta inteira.
  3. Barge-in por época: se o usuário começa a falar enquanto a Luna
     fala, a época incrementa e tudo que é da época velha (frases na
     fila, TTS em andamento, reprodução) é descartado.
  4. Orçamento de latência calculado a partir de números medidos
     (Whisper/Piper na VM) + faixas estimadas pro A32, rotulado.

O que ele NÃO é: não captura microfone, não roda Whisper/Piper/LLM de
verdade por padrão. As etapas são plugáveis por comando externo
(--whisper-cmd, --llm-cmd, --tts-cmd, --player-cmd); sem comando, usa
mock DECLARADO no relatório JSON (campo "rota": "mock"). Mock nunca é
apresentado como modelo real.

Uso:
  python3 coordenador.py demo                 # WAV sintético + mock
  python3 coordenador.py orcamento            # tabela de latências
  python3 coordenador.py fluxo entrada.wav    # VAD + pipeline mock
"""
import argparse
import json
import math
import os
import queue
import struct
import subprocess
import sys
import threading
import time
import wave

TAXA = 16000          # Hz — o que o Whisper espera
QUADRO_MS = 20        # quadro do VAD
AMOSTRAS_QUADRO = TAXA * QUADRO_MS // 1000


# ---------------------------------------------------------------- WAV ----
def ler_wav_mono16k(path):
    """Lê WAV PCM16 (qualquer taxa/canais) -> lista de float [-1,1] a 16 kHz.
    Reamostragem linear: suficiente pra VAD/Whisper, não é estúdio."""
    with wave.open(path, "rb") as w:
        canais, largura, taxa, n = (w.getnchannels(), w.getsampwidth(),
                                    w.getframerate(), w.getnframes())
        bruto = w.readframes(n)
    if largura != 2:
        raise ValueError(f"WAV de {largura*8} bits não suportado (só PCM16)")
    vals = struct.unpack("<%dh" % (len(bruto) // 2), bruto)
    mono = []
    for i in range(0, len(vals), canais):
        mono.append(sum(vals[i:i + canais]) / canais / 32768.0)
    if taxa != TAXA and mono:
        razao = taxa / TAXA
        saida = []
        pos = 0.0
        while pos < len(mono) - 1:
            j = int(pos)
            frac = pos - j
            saida.append(mono[j] * (1 - frac) + mono[j + 1] * frac)
            pos += razao
        mono = saida
    return mono


def escrever_wav(path, amostras, taxa=TAXA):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = b"".join(struct.pack("<h", max(-32768, min(32767, int(a * 32767))))
                   for a in amostras)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(taxa)
        w.writeframes(pcm)


def tom(dur_s, freq=220.0, amp=0.3, taxa=TAXA):
    return [amp * math.sin(2 * math.pi * freq * i / taxa)
            for i in range(int(dur_s * taxa))]


# ---------------------------------------------------------------- VAD ----
class VadEnergia:
    """VAD por energia RMS com piso de ruído adaptativo.

    - limiar = max(limiar_min, piso * fator): o piso sobe devagar no
      silêncio (acompanha ventilador/TV baixa) e NÃO sobe durante a fala.
    - pré-roll: guarda os últimos `pre_roll_ms` antes do gatilho pra não
      cortar o começo da palavra ("o" de "olá").
    - endpoint: só fecha o turno após `hangover_ms` de silêncio contínuo
      (pausa de 300 ms no meio da frase não corta).
    - fala mais curta que `min_fala_ms` é descartada (batida, tosse curta).
    - teto `max_fala_s`: força corte pra o Whisper não receber 2 min.

    Alimente quadro a quadro com `alimentar(amostras)`; devolve lista de
    eventos: ("inicio", t_s) / ("fim", t_inicio, t_fim, amostras).
    O tempo é o relógio do áudio (amostras/taxa), não o relógio de parede:
    é assim que dá pra testar sem esperar em tempo real.
    """

    def __init__(self, limiar_min=0.02, fator=3.0, pre_roll_ms=300,
                 hangover_ms=600, min_fala_ms=250, max_fala_s=15.0):
        self.limiar_min = limiar_min
        self.fator = fator
        self.pre_roll = int(TAXA * pre_roll_ms / 1000)
        self.hangover_quadros = max(1, hangover_ms // QUADRO_MS)
        self.min_fala = int(TAXA * min_fala_ms / 1000)
        self.max_fala = int(TAXA * max_fala_s)
        self.piso = limiar_min / fator
        self.total = 0                # amostras já vistas
        self.buffer_pre = []          # anel de pré-roll
        self.fala = None              # amostras do turno atual ou None
        self.inicio_turno = 0
        self.silencio_quadros = 0
        self.quadros_voz = 0
        self.descartados = 0

    @property
    def limiar(self):
        return max(self.limiar_min, self.piso * self.fator)

    @property
    def falando(self):
        return self.fala is not None

    def _rms(self, quadro):
        if not quadro:
            return 0.0
        return math.sqrt(sum(a * a for a in quadro) / len(quadro))

    def alimentar(self, quadro):
        eventos = []
        rms = self._rms(quadro)
        t_agora = self.total / TAXA
        self.total += len(quadro)
        if self.fala is None:
            self.buffer_pre.extend(quadro)
            if len(self.buffer_pre) > self.pre_roll:
                del self.buffer_pre[:len(self.buffer_pre) - self.pre_roll]
            if rms >= self.limiar:
                self.fala = list(self.buffer_pre)
                self.inicio_turno = t_agora - len(self.buffer_pre) / TAXA
                self.silencio_quadros = 0
                self.quadros_voz = 1
                eventos.append(("inicio", round(t_agora, 3)))
            else:
                # piso acompanha o ruído devagar (só fora de fala)
                self.piso = 0.98 * self.piso + 0.02 * max(rms, 1e-5)
        else:
            self.fala.extend(quadro)
            if rms >= self.limiar:
                self.silencio_quadros = 0
                self.quadros_voz += 1
                if rms < self.limiar * 2.0:
                    # energia constante colada no limiar = ruído de fundo
                    # (ventilador), não fala: piso sobe devagar até fechar.
                    # Fala de verdade varia e fica bem acima do limiar.
                    self.piso = 0.99 * self.piso + 0.01 * rms
            else:
                self.silencio_quadros += 1
            forcado = len(self.fala) >= self.max_fala
            if self.silencio_quadros >= self.hangover_quadros or forcado:
                eventos.extend(self._fechar(forcado))
        return eventos

    def _fechar(self, forcado=False):
        amostras, self.fala = self.fala, None
        self.buffer_pre = []
        # apara o silêncio da cauda, mantendo 100 ms de respiro
        respiro = int(TAXA * 0.1)
        corte = len(amostras)
        while corte > respiro:
            janela = amostras[corte - AMOSTRAS_QUADRO:corte]
            if self._rms(janela) >= self.limiar:
                break
            corte -= AMOSTRAS_QUADRO
        amostras = amostras[:min(len(amostras), corte + respiro)]
        t_fim = self.inicio_turno + len(amostras) / TAXA
        if self.quadros_voz * AMOSTRAS_QUADRO < self.min_fala and not forcado:
            self.descartados += 1
            return [("descartado", round(self.inicio_turno, 3),
                     round(t_fim, 3))]
        return [("fim", round(self.inicio_turno, 3), round(t_fim, 3),
                 amostras, forcado)]

    def flush(self):
        """Fecha turno pendente no fim do stream (arquivo acabou)."""
        return self._fechar() if self.fala is not None else []


def segmentar(amostras, vad=None):
    """Roda o VAD sobre o áudio inteiro quadro a quadro (como stream)."""
    vad = vad or VadEnergia()
    eventos = []
    for i in range(0, len(amostras), AMOSTRAS_QUADRO):
        eventos.extend(vad.alimentar(amostras[i:i + AMOSTRAS_QUADRO]))
    eventos.extend(vad.flush())
    return eventos, vad


# ------------------------------------------------------- frases (LLM) ----
ABREVIACOES = {"sr", "sra", "dr", "dra", "prof", "etc", "obs", "av", "nº"}


class CortadorDeFrases:
    """Recebe tokens do LLM em streaming e emite frases completas.

    Regras: corta em . ! ? … seguido de espaço/fim; não corta em
    abreviação (Dr. Silva), decimal (3.5) nem reticências no meio;
    frase mínima de `min_chars` pra não mandar "Oi." sozinho pro TTS
    se o próximo pedaço já vem — espera juntar, salvo fim do stream.
    """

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
                return None            # pode vir mais texto; espera
            prox = s[i + 1]
            if prox not in " \n\"'”":
                continue               # decimal, "exemplo.com", "3.5"
            if c == ".":
                antes = s[:i].rsplit(" ", 1)[-1].strip("\"'“(").lower()
                if antes in ABREVIACOES or (len(antes) == 1 and antes.isalpha()):
                    continue           # Dr. / J. Silva
                if s[i:i + 3] == "...":
                    continue           # reticências: espera o fim delas
            if c == "." and s[max(0, i - 2):i + 1] == "...":
                resto = s[i + 1:].lstrip()
                if resto and resto[0].islower():
                    continue           # "... eu acho": continua a frase
            if i + 1 < self.min_chars:
                continue               # frase curta demais: junta com a próxima
            return i + 1
        return None

    def flush(self):
        resto, self.buf = self.buf.strip(), ""
        return [resto] if resto else []


# ------------------------------------------------- pipeline por frases ---
class Coordenador:
    """Fila TTS -> reprodução com barge-in por época.

    Três fios: quem produz frases (LLM), quem sintetiza (TTS) e quem
    reproduz (player). Cada item carrega a época em que nasceu; barge-in
    incrementa a época e os fios descartam item velho ao pegar da fila.
    Reprodução em andamento recebe `parar_player()` (no A32: matar o
    processo do player / pausar o stream — ver RELATORIO.md).
    """

    def __init__(self, tts, player, parar_player=None):
        self.tts = tts                    # frase -> caminho wav (ou None)
        self.player = player              # wav -> None (bloqueia tocando)
        self.parar_player = parar_player or (lambda: None)
        self.epoca = 0
        self.fila_tts = queue.Queue()
        self.fila_play = queue.Queue()
        self.registro = []                # eventos p/ relatório/teste
        self._lock = threading.Lock()
        self.pendentes = 0
        self._fios = []

    def _log(self, tipo, **kw):
        with self._lock:
            self.registro.append({"tipo": tipo, "epoca": self.epoca,
                                  "t": round(time.monotonic(), 3), **kw})

    def iniciar(self):
        for alvo in (self._fio_tts, self._fio_play):
            fio = threading.Thread(target=alvo, daemon=True)
            fio.start()
            self._fios.append(fio)

    def dizer_frase(self, frase):
        with self._lock:
            self.pendentes += 1
        self.fila_tts.put((self.epoca, frase))
        self._log("frase_enfileirada", frase=frase)

    def barge_in(self, motivo="usuario_falou"):
        self.epoca += 1
        self.parar_player()
        self._log("barge_in", motivo=motivo, nova_epoca=self.epoca)

    def _fio_tts(self):
        while True:
            epoca, frase = self.fila_tts.get()
            if epoca != self.epoca:
                self._log("frase_descartada_tts", frase=frase)
                self._concluir()
                continue
            wav = self.tts(frase)
            if epoca != self.epoca:       # interrompido durante a síntese
                self._log("frase_descartada_pos_tts", frase=frase)
                self._concluir()
                continue
            self.fila_play.put((epoca, frase, wav))

    def _fio_play(self):
        while True:
            epoca, frase, wav = self.fila_play.get()
            if epoca != self.epoca:
                self._log("frase_descartada_play", frase=frase)
                self._concluir()
                continue
            self._log("tocando", frase=frase, wav=wav)
            self.player(wav)
            self._log("tocou", frase=frase)
            self._concluir()

    def _concluir(self):
        with self._lock:
            self.pendentes -= 1

    def esperar_esvaziar(self, timeout=10.0):
        fim = time.monotonic() + timeout
        while time.monotonic() < fim:
            with self._lock:
                if self.pendentes == 0:
                    return True
            time.sleep(0.02)
        return False


# ------------------------------------------------------------- mocks -----
def tts_mock(pasta):
    """Mock DECLARADO: gera tom cuja duração imita fala (~14 chars/s).
    Não é voz; serve pra medir a fila, não a qualidade."""
    contador = [0]

    def _tts(frase):
        contador[0] += 1
        dur = max(0.4, len(frase) / 14.0)
        caminho = os.path.join(pasta, f"frase-{contador[0]:02d}.wav")
        escrever_wav(caminho, tom(dur, freq=180 + 20 * contador[0]))
        return caminho
    return _tts


def llm_mock_tokens(texto, atraso=0.01):
    for palavra in texto.split(" "):
        time.sleep(atraso)
        yield palavra + " "


def rodar_comando(modelo, **kw):
    """Comando externo plugável: 'luna transcrever -m X {wav}' etc."""
    cmd = modelo.format(**kw)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"comando falhou ({r.returncode}): {cmd}\n{r.stderr[-500:]}")
    return r.stdout.strip()


# -------------------------------------------------- orçamento latência ---
# Números MEDIDOS (VM, relatórios da árvore beta) e faixas ESTIMADAS (A32).
# Nada aqui é medição do A32 — o relatório diz o que falta medir lá.
MEDIDO_VM = {
    "whisper_base_frase_curta_s": 6.4,   # 2,55 s de áudio -> RTF ~2,5
    "whisper_base_11s_s": 7.4,           # 11 s de áudio -> RTF ~0,67
    "piper_frase_s": (0.19, 0.40),       # inferência, frase 2,0–3,3 s
    "piper_rtf": (0.07, 0.19),
    "piper_processo_com_carga_s": (0.86, 0.98),  # luna falar neural, VM
    "mel_30s_s": 0.28,
}
ESTIMADO_A32 = {  # faixa honesta até cronometrar no aparelho
    "endpoint_hangover_s": 0.6,
    "whisper_base_frase_curta_s": (3.0, 8.0),
    "llm_ate_primeira_frase_s": (1.0, 4.0),   # modelo 0.5B, prefill+decode
    "piper_primeira_frase_s": (0.7, 2.0),     # processo já quente
    "captura_e_filas_s": 0.1,
}


def orcamento():
    e = ESTIMADO_A32
    minimo = (e["endpoint_hangover_s"] + e["whisper_base_frase_curta_s"][0]
              + e["llm_ate_primeira_frase_s"][0]
              + e["piper_primeira_frase_s"][0] + e["captura_e_filas_s"])
    maximo = (e["endpoint_hangover_s"] + e["whisper_base_frase_curta_s"][1]
              + e["llm_ate_primeira_frase_s"][1]
              + e["piper_primeira_frase_s"][1] + e["captura_e_filas_s"])
    return {"primeiro_audio_a32_estimado_s": [round(minimo, 1), round(maximo, 1)],
            "medido_vm": MEDIDO_VM, "estimado_a32": ESTIMADO_A32,
            "veredito": "quase tempo real por frases: espera de segundos "
                        "por turno, não conversa fluida de <1 s"}


# ---------------------------------------------------------------- demo ---
def wav_sintetico():
    """2 'falas' (tons modulados) separadas por silêncio + ruído curto.
    Não é voz humana — só exercita o VAD."""
    def fala(dur, f0):
        return [0.35 * math.sin(2 * math.pi * (f0 + 40 * math.sin(i / 900)) * i / TAXA)
                * (0.7 + 0.3 * math.sin(i / 700))
                for i in range(int(dur * TAXA))]
    return (tom(0.8, 0, 0) + fala(1.6, 160) + tom(0.3, 0, 0) + fala(0.5, 190)
            + tom(1.2, 0, 0) + tom(0.08, 900, 0.4) + tom(0.9, 0, 0)
            + fala(1.2, 150) + tom(1.0, 0, 0))


def demo(pasta_saida):
    os.makedirs(pasta_saida, exist_ok=True)
    entrada = os.path.join(pasta_saida, "entrada-sintetica.wav")
    amostras = wav_sintetico()
    escrever_wav(entrada, amostras)

    t0 = time.monotonic()
    eventos, vad = segmentar(amostras)
    t_vad = time.monotonic() - t0
    turnos = [e for e in eventos if e[0] == "fim"]

    respostas = ["Entendi o que você disse. Posso ajudar com isso agora mesmo!",
                 "Certo, anotei aqui. Quer que eu continue?"]
    relatorio = {"rota": "mock (sem Whisper/LLM/Piper reais nesta demo)",
                 "entrada": entrada,
                 "duracao_entrada_s": round(len(amostras) / TAXA, 2),
                 "vad_s": round(t_vad, 4),
                 "turnos": [], "orcamento": orcamento()}

    coord = Coordenador(tts_mock(pasta_saida), lambda wav: time.sleep(0.05))
    coord.iniciar()
    for idx, (_, t_ini, t_fim, audio, forcado) in enumerate(turnos):
        caminho = os.path.join(pasta_saida, f"turno-{idx+1}.wav")
        escrever_wav(caminho, audio)
        cortador = CortadorDeFrases()
        frases = []
        for token in llm_mock_tokens(respostas[idx % len(respostas)]):
            for frase in cortador.alimentar(token):
                frases.append(frase)
                coord.dizer_frase(frase)
        for frase in cortador.flush():
            frases.append(frase)
            coord.dizer_frase(frase)
        relatorio["turnos"].append(
            {"inicio_s": t_ini, "fim_s": t_fim, "wav": caminho,
             "corte_forcado": forcado, "frases_resposta": frases})
    coord.esperar_esvaziar()
    relatorio["eventos_coordenador"] = coord.registro
    relatorio["descartados_vad"] = vad.descartados
    return relatorio


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("orcamento")
    d = sub.add_parser("demo")
    d.add_argument("--saida", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "saida"))
    f = sub.add_parser("fluxo")
    f.add_argument("wav")
    args = ap.parse_args()

    if args.cmd == "orcamento":
        print(json.dumps(orcamento(), ensure_ascii=False, indent=2))
    elif args.cmd == "demo":
        rel = demo(args.saida)
        caminho = os.path.join(args.saida, "relatorio-demo.json")
        with open(caminho, "w", encoding="utf-8") as fh:
            json.dump(rel, fh, ensure_ascii=False, indent=2)
        print(f"turnos detectados: {len(rel['turnos'])} "
              f"(descartados pelo VAD: {rel['descartados_vad']})")
        for t in rel["turnos"]:
            print(f"  {t['inicio_s']}s–{t['fim_s']}s -> {t['frases_resposta']}")
        print("primeiro áudio no A32 (estimado): "
              f"{rel['orcamento']['primeiro_audio_a32_estimado_s']} s")
        print(f"relatório: {caminho}")
    elif args.cmd == "fluxo":
        amostras = ler_wav_mono16k(args.wav)
        eventos, vad = segmentar(amostras)
        for e in eventos:
            print(e[:3] if e[0] == "fim" else e)
        print(f"descartados: {vad.descartados}")


if __name__ == "__main__":
    main()
