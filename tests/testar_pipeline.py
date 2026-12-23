#!/usr/bin/env python3
"""Testes sintéticos de encadeamento do `luna pipeline` (frente D integrada).

Não usa modelo real: um `luna` falso reproduz o CONTRATO de saída atual do
cmd_describe/cmd_run (src/main.cpp da trabalho-beta: relatório do mmproj +
linha 'visao: ... tokens de imagem em' antes do texto; run --out grava só a
resposta). Mede rotas rotuladas, WAV válido, falhas honestas e ausência de
injeção de shell. Uso: python3 tests/testar_pipeline.py [caminho-do-luna]
Áudio padrão integrado: TTS formante interno (voz robótica); --stub e
--stub-tons mantêm o stub de tons rotulado.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import wave

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(RAIZ, "build", "luna")
CMD = [BIN, "pipeline"]
ok = falhas = 0


def checa(nome, cond, extra=""):
    global ok, falhas
    if cond:
        ok += 1
        print(f"  ok   {nome}")
    else:
        falhas += 1
        print(f"  FALHA {nome} {extra}")


def rodar(args, cwd):
    return subprocess.run(CMD + args, cwd=cwd, capture_output=True, text=True,
                          timeout=60)


def manifesto(pasta):
    with open(os.path.join(pasta, "manifesto.json"), encoding="utf-8") as f:
        return json.load(f)


def rotas(m):
    return {e["nome"]: e["rota"] for e in m["etapas"]}


def wav_info(caminho):
    with wave.open(caminho, "rb") as w:
        quadros = w.readframes(w.getnframes())
        return {
            "canais": w.getnchannels(), "taxa": w.getframerate(),
            "bits": w.getsampwidth() * 8, "amostras": w.getnframes(),
            "dur": w.getnframes() / w.getframerate(),
            "pico": max((abs(s) for s in struct.unpack("<%dh" % (len(quadros) // 2),
                                                       quadros)), default=0) / 32768,
        }


FAKE_LUNA = r"""#!/bin/sh
# Reproduz o contrato do luna real (describe/run) sem modelo nenhum.
if [ "$1" = "describe" ]; then
  if [ -n "$FAKE_DESCRIBE_FALHA" ]; then echo "erro fingido" >&2; exit 1; fi
  echo "mmproj: relatorio fingido do projetor"
  echo "imagem: foto.ppm, 64x48 -> smart resize 256x192 (sem tiling) = 192 tokens de imagem"
  echo "visao: 192 tokens de imagem em 1 vista(s), 1024 dims cada (encoder fingido)"
  echo "Um gato cinza sentado numa cadeira, olhando para a camera."
  exit 0
fi
if [ "$1" = "run" ]; then
  # $3 = prompt; grava no --out um eco rotulado do prompt recebido
  saida=""
  anterior=""
  for a in "$@"; do
    if [ "$anterior" = "--out" ]; then saida="$a"; fi
    anterior="$a"
  done
  if [ -n "$FAKE_RUN_VAZIO" ]; then : > "$saida"; exit 0; fi
  printf 'resposta fingida ao prompt: %s\n' "$3" > "$saida"
  exit 0
fi
echo "comando fingido desconhecido" >&2; exit 9
"""

FAKE_TTS = r"""#!/bin/sh
# Contrato --tts-bin: bin <texto.txt> <saida.wav>
if [ -n "$FAKE_TTS_FALHA" ]; then echo "tts fingido quebrou" >&2; exit 3; fi
python3 - "$2" <<'PY'
import struct, sys, wave
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes(b"".join(struct.pack("<h", 8000) for _ in range(16000)))
PY
"""


def escrever_executavel(caminho, conteudo):
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(conteudo)
    os.chmod(caminho, 0o755)


with tempfile.TemporaryDirectory(prefix="pipeline-teste-") as tmp:
    # imagem sintética PPM 64x48 (vermelho) — só cabeçalho importa p/ stub
    foto = os.path.join(tmp, "foto.ppm")
    with open(foto, "wb") as f:
        f.write(b"P6\n64 48\n255\n" + bytes([200, 30, 30]) * 64 * 48)
    fake_luna = os.path.join(tmp, "luna-falso")
    fake_tts = os.path.join(tmp, "tts-falso")
    escrever_executavel(fake_luna, FAKE_LUNA)
    escrever_executavel(fake_tts, FAKE_TTS)

    def pasta(nome):
        p = os.path.join(tmp, nome)
        os.makedirs(p)
        return p

    print("[1] stub completo: não inventa conteúdo, WAV válido, rotas stub")
    d = pasta("t1")
    r = rodar(["--imagem", foto, "o que tem na foto?", "--stub",
               "--dir", d, "--saida", os.path.join(d, "r.wav")], tmp)
    checa("sai 0", r.returncode == 0, r.stderr)
    m = manifesto(d)
    checa("rotas stub rotuladas", rotas(m) == {
        "entrada": "cabecalho-local", "descricao": "stub-cabecalho",
        "resposta": "stub-template", "audio": "stub-tons"}, str(rotas(m)))
    desc = open(os.path.join(d, "descricao.txt"), encoding="utf-8").read()
    checa("stub admite que não viu", "Não vi o conteúdo" in desc and "64x48" in desc)
    checa("stub não inventa gato/cadeira", "gato" not in desc.lower())
    w = wav_info(os.path.join(d, "r.wav"))
    checa("WAV PCM16 mono 22050", (w["canais"], w["bits"], w["taxa"]) == (1, 16, 22050), str(w))
    checa("WAV com duração e som", w["dur"] > 0.5 and 0.1 < w["pico"] <= 0.95, str(w))

    print("[2] rotas reais (contrato describe/run) + TTS externo")
    d = pasta("t2")
    r = rodar(["--imagem", foto, "qual a cor do gato?", "--luna", fake_luna,
               "--modelo-vl", "vl.gguf", "--mmproj", "mm.gguf",
               "--tts-bin", fake_tts,
               "--dir", d, "--saida", os.path.join(d, "r.wav")], tmp)
    checa("sai 0", r.returncode == 0, r.stderr)
    m = manifesto(d)
    checa("rotas reais rotuladas", rotas(m) == {
        "entrada": "cabecalho-local", "descricao": "luna-describe",
        "resposta": "luna-run", "audio": "tts-externo"}, str(rotas(m)))
    desc = open(os.path.join(d, "descricao.txt"), encoding="utf-8").read()
    checa("descrição extraída sem relatório", "gato cinza" in desc
          and "mmproj" not in desc and "visao:" not in desc, desc)
    resp = open(os.path.join(d, "resposta.txt"), encoding="utf-8").read()
    checa("prompt da resposta carrega descrição+pergunta",
          "gato cinza" in resp and "qual a cor do gato?" in resp, resp[:200])
    w = wav_info(os.path.join(d, "r.wav"))
    checa("WAV do TTS externo (16kHz, 1s)", w["taxa"] == 16000 and abs(w["dur"] - 1) < 0.01, str(w))

    print("[3] sem modelo e sem --stub: para honesto (código 4)")
    d = pasta("t3")
    r = rodar(["--imagem", foto, "oi?", "--dir", d,
               "--saida", os.path.join(d, "r.wav")], tmp)
    checa("sai 4", r.returncode == 4, str(r.returncode))
    checa("manifesto marca falha", manifesto(d)["sucesso"] is False)
    checa("sem WAV fingido", not os.path.exists(os.path.join(d, "r.wav")))

    print("[4] imagem inexistente: código 3")
    d = pasta("t4")
    r = rodar(["--imagem", os.path.join(tmp, "nao-existe.jpg"), "oi?", "--stub",
               "--dir", d, "--saida", os.path.join(d, "r.wav")], tmp)
    checa("sai 3", r.returncode == 3, str(r.returncode))

    print("[5] describe falhando: código 4, sem descrição inventada")
    d = pasta("t5")
    env = dict(os.environ, FAKE_DESCRIBE_FALHA="1")
    r = subprocess.run(CMD + ["--imagem", foto, "oi?", "--luna", fake_luna,
                        "--modelo-vl", "vl.gguf", "--mmproj", "mm.gguf",
                        "--dir", d, "--saida", os.path.join(d, "r.wav")],
                       cwd=tmp, capture_output=True, text=True, timeout=60, env=env)
    checa("sai 4", r.returncode == 4, str(r.returncode) + r.stderr)
    checa("sem descricao.txt", not os.path.exists(os.path.join(d, "descricao.txt")))

    print("[6] run com resposta vazia: código 5")
    d = pasta("t6")
    env = dict(os.environ, FAKE_RUN_VAZIO="1")
    r = subprocess.run(CMD + ["--imagem", foto, "oi?", "--luna", fake_luna,
                        "--modelo-vl", "vl.gguf", "--mmproj", "mm.gguf",
                        "--dir", d, "--saida", os.path.join(d, "r.wav")],
                       cwd=tmp, capture_output=True, text=True, timeout=60, env=env)
    checa("sai 5", r.returncode == 5, str(r.returncode) + r.stderr)

    print("[7] TTS externo falhando: código 6 sem fallback; com fallback, stub rotulado")
    d = pasta("t7")
    env = dict(os.environ, FAKE_TTS_FALHA="1")
    base = CMD + ["--texto-direto", "olá mundo", "--tts-bin", fake_tts,
            "--dir", d, "--saida", os.path.join(d, "r.wav")]
    r = subprocess.run(base, cwd=tmp, capture_output=True, text=True, timeout=60, env=env)
    checa("sem fallback sai 6", r.returncode == 6, str(r.returncode))
    r = subprocess.run(base + ["--tts-fallback-stub"], cwd=tmp,
                       capture_output=True, text=True, timeout=60, env=env)
    checa("com fallback sai 0", r.returncode == 0, r.stderr)
    checa("rota fallback rotulada",
          rotas(manifesto(d)).get("audio") == "stub-tons-fallback", str(rotas(manifesto(d))))

    print("[8] pergunta com injeção de shell chega literal (sem shell)")
    d = pasta("t8")
    marcador = os.path.join(tmp, "INJETOU")
    pergunta = f'oi"; touch {marcador}; echo "$(touch {marcador})'
    r = rodar(["--imagem", foto, pergunta, "--luna", fake_luna,
               "--modelo-vl", "vl.gguf", "--mmproj", "mm.gguf",
               "--dir", d, "--saida", os.path.join(d, "r.wav")], tmp)
    checa("sai 0", r.returncode == 0, r.stderr)
    checa("nenhum comando injetado rodou", not os.path.exists(marcador))

    print("[9] texto-direto e sem-resposta")
    d = pasta("t9")
    r = rodar(["--texto-direto", "bom dia, Sergio.", "--dir", d,
               "--saida", os.path.join(d, "r.wav")], tmp)
    checa("texto-direto sai 0", r.returncode == 0, r.stderr)
    checa("rotas texto-direto (audio formante padrao)", rotas(manifesto(d)) == {
        "entrada": "texto-direto", "audio": "tts-formante-interno"}, str(rotas(manifesto(d))))
    w = wav_info(os.path.join(d, "r.wav"))
    checa("WAV formante PCM16 mono 22050 com som",
          (w["canais"], w["bits"], w["taxa"]) == (1, 16, 22050)
          and w["dur"] > 0.3 and w["pico"] > 0.05, str(w))
    d = pasta("t9b")
    r = rodar(["--imagem", foto, "descreve", "--descricao", "Uma praia ao pôr do sol.",
               "--sem-resposta", "--dir", d, "--saida", os.path.join(d, "r.wav")], tmp)
    checa("sem-resposta sai 0", r.returncode == 0, r.stderr)
    checa("rotas manual+passagem (audio formante padrao)", rotas(manifesto(d)) == {
        "entrada": "cabecalho-local", "descricao": "manual",
        "resposta": "passagem-direta", "audio": "tts-formante-interno"},
        str(rotas(manifesto(d))))
    d = pasta("t9c")
    r = rodar(["--texto-direto", "bom dia.", "--stub-tons", "--dir", d,
               "--saida", os.path.join(d, "r.wav")], tmp)
    checa("--stub-tons explicito sai 0", r.returncode == 0, r.stderr)
    checa("rota stub-tons quando pedido",
          rotas(manifesto(d)).get("audio") == "stub-tons", str(rotas(manifesto(d))))
    d = pasta("t9d")
    r = rodar(["--imagem", foto, "oi?", "--stub", "--tts-formante",
               "--dir", d, "--saida", os.path.join(d, "r.wav")], tmp)
    checa("--stub + --tts-formante sai 0", r.returncode == 0, r.stderr)
    checa("stub de descricao com voz formante rotulada",
          rotas(manifesto(d)).get("descricao") == "stub-cabecalho"
          and rotas(manifesto(d)).get("audio") == "tts-formante-interno",
          str(rotas(manifesto(d))))

    print("[10] cabeçalhos PNG/JPEG/BMP e formato desconhecido")
    png = os.path.join(tmp, "x.png")
    with open(png, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
                + struct.pack(">II", 800, 600) + b"\x08\x02\x00\x00\x00" + b"\x00" * 4)
    jpg = os.path.join(tmp, "x.jpg")
    with open(jpg, "wb") as f:  # SOI + APP0 + SOF0 1024x768
        f.write(b"\xff\xd8\xff\xe0" + struct.pack(">H", 4) + b"ab"
                + b"\xff\xc0" + struct.pack(">H", 11) + b"\x08"
                + struct.pack(">HH", 768, 1024) + b"\x01\x01\x11\x00")
    for nome, arq, esperado in [("PNG", png, "800x600"), ("JPEG", jpg, "1024x768")]:
        d = pasta("t10" + nome)
        r = rodar(["--imagem", arq, "oi?", "--stub", "--dir", d,
                   "--saida", os.path.join(d, "r.wav")], tmp)
        desc = open(os.path.join(d, "descricao.txt"), encoding="utf-8").read()
        checa(f"cabeçalho {nome} {esperado}", r.returncode == 0 and esperado in desc, desc)
    d = pasta("t10x")
    estranho = os.path.join(tmp, "x.bin")
    with open(estranho, "wb") as f:
        f.write(b"nao sou imagem nenhuma, so bytes")
    r = rodar(["--imagem", estranho, "oi?", "--stub", "--dir", d,
               "--saida", os.path.join(d, "r.wav")], tmp)
    desc = open(os.path.join(d, "descricao.txt"), encoding="utf-8").read()
    checa("desconhecido rotulado, sem dimensão chutada",
          r.returncode == 0 and "desconhecido" in desc, desc)

print(f"\nresultado: {ok} ok, {falhas} falha(s)")
sys.exit(1 if falhas else 0)
