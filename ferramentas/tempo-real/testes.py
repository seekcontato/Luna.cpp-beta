#!/usr/bin/env python3
# Testes do coordenador tempo-real (VM, só biblioteca padrão).
import math
import os
import tempfile
import threading
import time

from coordenador import (Coordenador, CortadorDeFrases, TAXA, VadEnergia,
                         demo, orcamento, segmentar, tom, wav_sintetico)


def fala(dur, f0=160, amp=0.35):
    return [amp * math.sin(2 * math.pi * f0 * i / TAXA)
            for i in range(int(dur * TAXA))]


def silencio(dur):
    return [0.0] * int(dur * TAXA)


def test_vad_separa_dois_turnos():
    eventos, vad = segmentar(wav_sintetico())
    turnos = [e for e in eventos if e[0] == "fim"]
    assert len(turnos) == 2, eventos
    # pausa de 300 ms dentro do 1º turno não corta (hangover 600 ms)
    assert turnos[0][2] - turnos[0][1] > 2.0
    assert vad.descartados == 1  # o ruído curto de 80 ms


def test_silencio_nao_vira_fala():
    eventos, _ = segmentar(silencio(3))
    assert [e for e in eventos if e[0] == "fim"] == []


def test_piso_adapta_a_ruido_constante():
    # ventilador constante a RMS ~0.03: acima do limiar mínimo (0.02),
    # mas o piso adaptativo tem que subir e não abrir turno pra sempre
    ruido = [0.045 * math.sin(2 * math.pi * 120 * i / TAXA)
             for i in range(4 * TAXA)]
    vad = VadEnergia()
    eventos, _ = segmentar(ruido, vad)
    turnos = [e for e in eventos if e[0] == "fim"]
    assert vad.piso > 0.01, vad.piso          # piso subiu
    assert all(t[2] - t[1] < 3.0 for t in turnos)  # não travou aberto


def test_corte_forcado():
    eventos, _ = segmentar(fala(20) + silencio(1),
                           VadEnergia(max_fala_s=5.0))
    turnos = [e for e in eventos if e[0] == "fim"]
    assert len(turnos) >= 3 and turnos[0][4] is True  # forcado=True


def test_frases_streaming():
    c = CortadorDeFrases()
    frases = []
    for token in ["O Dr", ". Silva chegou", ". Ele trouxe 3", ".5 kg",
                  " de ração", "! Os gatos", " vão adorar", "...",
                  " eu acho", "."]:
        frases.extend(c.alimentar(token))
    frases.extend(c.flush())
    assert frases[0] == "O Dr. Silva chegou.", frases
    assert "3.5 kg" in frases[1], frases
    assert len(frases) == 3, frases


def test_frase_curta_junta():
    c = CortadorDeFrases(min_chars=12)
    frases = []
    for token in ["Oi. ", "Tudo bem com você hoje? ", "Que bom!"]:
        frases.extend(c.alimentar(token))
    frases.extend(c.flush())
    assert frases[0].startswith("Oi. Tudo bem"), frases


def test_barge_in_descarta_fila():
    tocadas, parar = [], threading.Event()

    def player(wav):
        tocadas.append(wav)
        parar.wait(timeout=2)      # segura a 1ª frase tocando

    coord = Coordenador(tts=lambda f: f + ".wav", player=player,
                        parar_player=parar.set)
    coord.iniciar()
    coord.dizer_frase("primeira frase longa")
    time.sleep(0.15)               # 1ª entra no player
    coord.dizer_frase("segunda frase")
    coord.dizer_frase("terceira frase")
    coord.barge_in()               # usuário interrompeu
    parar.set()
    time.sleep(0.3)
    tipos = [e["tipo"] for e in coord.registro]
    assert "barge_in" in tipos
    descartadas = [t for t in tipos if "descartada" in t]
    assert len(descartadas) == 2, coord.registro   # 2ª e 3ª nunca tocam
    assert len(tocadas) == 1


def test_pipeline_ordem_e_epoca_nova():
    tocadas = []
    coord = Coordenador(tts=lambda f: f, player=tocadas.append)
    coord.iniciar()
    for f in ["um.", "dois.", "três."]:
        coord.dizer_frase(f)
    assert coord.esperar_esvaziar(5)
    time.sleep(0.1)
    assert tocadas == ["um.", "dois.", "três."], tocadas
    coord.barge_in()
    coord.dizer_frase("resposta nova.")
    assert coord.esperar_esvaziar(5)
    time.sleep(0.1)
    assert tocadas[-1] == "resposta nova."


def test_orcamento_honesto():
    o = orcamento()
    lo, hi = o["primeiro_audio_a32_estimado_s"]
    assert 4.0 < lo < hi < 20.0
    assert o["medido_vm"]["whisper_base_frase_curta_s"] == 6.4
    assert "não conversa fluida" in o["veredito"]


def test_demo_ponta_a_ponta():
    with tempfile.TemporaryDirectory() as pasta:
        rel = demo(pasta)
        assert len(rel["turnos"]) == 2
        assert rel["descartados_vad"] == 1
        assert "mock" in rel["rota"]
        tocando = [e for e in rel["eventos_coordenador"]
                   if e["tipo"] == "tocando"]
        assert len(tocando) >= 4    # 2 frases x 2 turnos
        assert os.path.exists(os.path.join(pasta, "turno-1.wav"))


if __name__ == "__main__":
    testes = [(n, f) for n, f in sorted(globals().items())
              if n.startswith("test_")]
    falhas = 0
    for nome, fn in testes:
        try:
            fn()
            print(f"ok    {nome}")
        except AssertionError as e:
            falhas += 1
            print(f"FALHA {nome}: {e}")
    print(f"{len(testes) - falhas}/{len(testes)} testes ok")
    raise SystemExit(1 if falhas else 0)
