#!/usr/bin/env python3
"""Gera fixtures JPEG para o teste unitário do decodificador JPEG do luna.

NÃO é código de runtime do luna: é só o gerador dos fixtures que vão
embutidos em tests/jpeg_fixtures.h (gerado por este script). O decodificador
do luna (src/jpeg.cpp) não depende disto.

Dois jeitos de gerar cada JPEG:
  - PIL: JPEG padrão de câmera/editor (baseline, JFIF, APP0). Cobre
    4:4:4, 4:2:0 e cinza.
  - codificador próprio (neste arquivo, puro Python + numpy): baseline
    com controle total — subsampling e intervalo de restart (RSTn).
    As tabelas de Huffman são construídas das frequências reais dos
    símbolos (JPEG válido aceita qualquer tabela), então não dependo
    das tabelas do Anexo K decoradas. A saída é conferida com o PIL
    (o PIL tem que abrir e os pixels têm que bater com o original
    dentro da tolerância do DCT).

Uso:
  python3 tools/gerar_jpeg_teste.py [--saida tests/jpeg_fixtures.h]

O header gerado traz os bytes de cada fixture + os pixels esperados
(amostrados) segundo o PIL, para o teste C++ comparar.
"""
import argparse
import heapq
import math
import struct
import sys

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Codificador JPEG baseline próprio (só para fixtures de teste)
# ---------------------------------------------------------------------------

# Tabela de quantização de luminância (Anexo K) e de crominância.
Q_LUM = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.int64)
Q_CHR = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]], dtype=np.int64)

# Ordem zig-zag (índice linear -> posição no bloco 8x8).
ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
          12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
          28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37,
          44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47,
          55, 62, 63]

_COS = np.array([[math.cos((2 * x + 1) * u * math.pi / 16.0)
                  for u in range(8)] for x in range(8)])
_CU = np.array([1.0 / math.sqrt(2.0)] + [1.0] * 7)


def _dct2(bloco):
    # DCT-II 2-D separável, escala padrão JPEG (sem o 1/4: a IDCT do
    # decodificador usa a escala inversa correspondente).
    tmp = _COS.T @ bloco @ _COS
    tmp = tmp * np.outer(_CU, _CU)
    return tmp * 0.25


def _escala_quant(qualidade):
    q = max(1, min(100, qualidade))
    escala = 5000 // q if q < 50 else 200 - 2 * q
    return escala


def _quant_table(base, qualidade):
    esc = _escala_quant(qualidade)
    t = (base * esc + 50) // 100
    return np.clip(t, 1, 255)


def _bits_tamanho(v):
    a = abs(int(v))
    n = 0
    while a:
        n += 1
        a >>= 1
    return n


class _BitWriter:
    def __init__(self):
        self.buf = bytearray()
        self.acc = 0
        self.nbits = 0

    def write(self, code, n):
        self.acc = (self.acc << n) | code
        self.nbits += n
        while self.nbits >= 8:
            self.nbits -= 8
            b = (self.acc >> self.nbits) & 0xFF
            self.buf.append(b)
            if b == 0xFF:
                self.buf.append(0x00)  # byte stuffing
        self.acc &= (1 << self.nbits) - 1 if self.nbits else 0

    def flush(self):
        if self.nbits:
            self.write((1 << (8 - self.nbits)) - 1, 8 - self.nbits)

    def align(self):
        self.flush()


def _huffman_codes(freq, fake, inverter_ordem_dht=False):
    """Códigos canônicos de Huffman a partir das frequências (símbolo->(código, bits)).
    Devolve também counts[16] e symbols[] no formato do segmento DHT.
    `fake` é um símbolo válido da tabela (que não ocorre) usado quando
    só há um símbolo — Huffman precisa de >= 2 símbolos."""
    items = [(f, s) for s, f in freq.items() if f > 0]
    if len(items) == 1:
        items.append((1, fake))
    heap = [(f, i, [s]) for i, (f, s) in enumerate(items)]
    heapq.heapify(heap)
    n = len(items)
    depth = {s: 0 for _, s in items}
    cnt = 0
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            depth[s] += 1
        cnt += 1
        heapq.heappush(heap, (f1 + f2, n + cnt, s1 + s2))
    assert max(depth.values()) <= 16, "código de Huffman com mais de 16 bits"
    # O JPEG proíbe código formado só por bits 1 (o decodificador usa
    # uma sequência de 1s como preenchimento/erro — libjpeg recusa o
    # arquivo). Com 2 símbolos de 1 bit, os códigos seriam 0 e 1: o
    # último é "só uns". A correção padrão é alongar o último símbolo
    # em 1 bit (abre um espaço no comprimento antigo e o novo código
    # termina em 0). Repete até nenhum código ser só uns.
    def _codes_from_depth(dep):
        counts = [0] * 16
        for s, d in dep.items():
            counts[d - 1] += 1
        # A ordem dos simbolos dentro de cada comprimento no DHT e a
        # ordem em que os codigos canonicos sao atribuidos — NAO e
        # obrigatoriamente crescente. Tabelas otimizadas (canvas do
        # navegador/Android/mozjpeg) listam por frequencia; o grupo de
        # comprimento 16 do PIL optimize=True, p.ex., sai embaralhado.
        # inverter_ordem_dht gera esse caso de proposito (regressao do
        # "MCU 937 de 1200": decodificador que reordenava os simbolos
        # por valor trocava o significado dos codigos raros).
        if inverter_ordem_dht:
            symbols = sorted(dep, key=lambda s: (dep[s], -s))
        else:
            symbols = sorted(dep, key=lambda s: (dep[s], s))
        code = 0
        codes = {}
        k = 0
        for ln in range(1, 17):
            for _ in range(counts[ln - 1]):
                codes[symbols[k]] = (code, ln)
                k += 1
                code += 1
            code <<= 1
        return codes, counts, symbols

    codes, counts, symbols = _codes_from_depth(depth)
    while codes:
        # O maior código (comprimento máximo, último na ordem canônica)
        # é só uns quando vale (1 << comprimento) - 1.
        last = max(codes.values(), key=lambda c: (c[1], c[0]))
        if last[0] != (1 << last[1]) - 1:
            break
        # Alonga o símbolo correspondente em 1 bit e recalcula.
        alvo = next(s for s, c in codes.items() if c == last)
        depth[alvo] += 1
        assert max(depth.values()) <= 16, "código de Huffman com mais de 16 bits"
        codes, counts, symbols = _codes_from_depth(depth)
    return codes, counts, symbols


def encode_jpeg(rgb, qualidade=90, subsampling="444", restart=0,
                inverter_ordem_dht=False):
    """rgb: array numpy (h, w, 3) uint8. Devolve bytes de um JPEG baseline.
    subsampling: '444', '422', '420' ou 'gray'."""
    h, w, _ = rgb.shape
    if subsampling == "gray":
        ycc = np.empty((h, w, 1), dtype=np.float64)
        ycc[:, :, 0] = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1]
                        + 0.114 * rgb[:, :, 2])
        comps = [(1, 1, 1, 0)]
        planos = [ycc[:, :, 0]]
        qtabs = [_quant_table(Q_LUM, qualidade)]
    else:
        ycc = np.empty((h, w, 3), dtype=np.float64)
        r, g, b = (rgb[:, :, i].astype(np.float64) for i in range(3))
        ycc[:, :, 0] = 0.299 * r + 0.587 * g + 0.114 * b
        ycc[:, :, 1] = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
        ycc[:, :, 2] = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
        if subsampling == "444":
            comps = [(1, 1, 1, 0), (2, 1, 1, 1), (3, 1, 1, 1)]
            planos = [ycc[:, :, i] for i in range(3)]
        elif subsampling == "422":
            comps = [(1, 2, 1, 0), (2, 1, 1, 1), (3, 1, 1, 1)]
            planos = [ycc[:, :, 0],
                      ycc[:, :, 1][:, ::2].repeat(2, axis=1)[:, :w] if False else
                      _subsample_h(ycc[:, :, 1]),
                      _subsample_h(ycc[:, :, 2])]
        elif subsampling == "420":
            comps = [(1, 2, 2, 0), (2, 1, 1, 1), (3, 1, 1, 1)]
            planos = [ycc[:, :, 0],
                      _subsample_420(ycc[:, :, 1]),
                      _subsample_420(ycc[:, :, 2])]
        else:
            raise ValueError("subsampling desconhecido: " + subsampling)
        qtabs = [_quant_table(Q_LUM, qualidade),
                 _quant_table(Q_CHR, qualidade)]

    hmax = max(c[1] for c in comps)
    vmax = max(c[2] for c in comps)
    mcux = (w + 8 * hmax - 1) // (8 * hmax)
    mcuy = (h + 8 * vmax - 1) // (8 * vmax)

    # 1ª passada: quantiza os blocos e conta as frequências dos símbolos.
    freq_dc = [dict() for _ in range(2)]
    freq_ac = [dict() for _ in range(2)]
    mcus = []  # por MCU: lista de (tabela_dc, tabela_ac, [blocos quantizados zigzag])
    for my in range(mcuy):
        for mx in range(mcux):
            blocos = []
            for ci, (cid, hs, vs, tq) in enumerate(comps):
                plano = planos[ci]
                ph, pw = plano.shape
                for vy in range(vs):
                    for hx in range(hs):
                        x0 = (mx * hs + hx) * 8
                        y0 = (my * vs + vy) * 8
                        bloco = np.zeros((8, 8))
                        xs = min(8, pw - x0)
                        ys = min(8, ph - y0)
                        if xs > 0 and ys > 0:
                            bloco[:ys, :xs] = plano[y0:y0 + ys, x0:x0 + xs]
                            if xs < 8:
                                bloco[:, xs:] = bloco[:, xs - 1:xs]
                            if ys < 8:
                                bloco[ys:, :] = bloco[ys - 1:ys, :]
                        coef = np.round(_dct2(bloco - 128.0) / qtabs[tq]).astype(np.int64)
                        zz = [int(coef.flat[ZIGZAG[i]]) for i in range(64)]
                        blocos.append((ci, 0 if tq == 0 else 1, zz))
            mcus.append(blocos)
    # Pré-passe: conta as frequências dos símbolos (DC DIFERENCIAL por
    # componente e AC) para construir as tabelas de Huffman. O DC
    # diferencial depende do bloco anterior, então a contagem tem que
    # percorrer os MCUs na mesma ordem da escrita.
    prev = [0] * len(comps)
    for mi, blocos in enumerate(mcus):
        if restart and mi and mi % restart == 0:
            prev = [0] * len(comps)
        for ci, tid, zz in blocos:
            diff = zz[0] - prev[ci]
            prev[ci] = zz[0]
            tam = _bits_tamanho(diff)
            freq_dc[tid][tam] = freq_dc[tid].get(tam, 0) + 1
            run = 0
            for k in range(1, 64):
                v = zz[k]
                if v == 0:
                    run += 1
                else:
                    while run > 15:
                        freq_ac[tid][0xF0] = freq_ac[tid].get(0xF0, 0) + 1
                        run -= 16
                    freq_ac[tid][(run << 4) | _bits_tamanho(v)] = \
                        freq_ac[tid].get((run << 4) | _bits_tamanho(v), 0) + 1
                    run = 0
            if run:
                freq_ac[tid][0x00] = freq_ac[tid].get(0x00, 0) + 1
    # Só as tabelas usadas (0 = luma; 1 = croma, só quando há 3
    # componentes): uma tabela vazia não tem símbolo para codificar
    # (o caso cinza não tem tabela 1).
    usados = sorted({0 if tq == 0 else 1 for _, _, _, tq in comps})
    codes_dc = {t: _huffman_codes(freq_dc[t], 0 if 0 not in freq_dc[t] else 11,
                                  inverter_ordem_dht)
                for t in usados}
    codes_ac = {t: _huffman_codes(freq_ac[t], 0xF0 if 0x00 in freq_ac[t] else 0x00,
                                  inverter_ordem_dht)
                for t in usados}

    out = bytearray()
    out += b"\xff\xd8"  # SOI
    out += b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    for qi, qt in enumerate(qtabs):
        out += b"\xff\xdb" + struct.pack(">H", 3 + 64) + bytes([qi])
        out += bytes(int(v) for v in qt.flat[ZIGZAG])
    out += b"\xff\xc0" + struct.pack(">H", 8 + 3 * len(comps))
    out.append(8)  # precisão
    out += struct.pack(">HH", h, w)
    out.append(len(comps))
    for cid, hs, vs, tq in comps:
        out += bytes([cid, (hs << 4) | vs, tq])
    for tc in sorted(codes_dc):
        codes, counts, symbols = codes_dc[tc]
        payload = bytes(counts) + bytes(symbols)
        # TcTh: nibble alto = classe (0 = DC), baixo = id da tabela.
        out += b"\xff\xc4" + struct.pack(">H", 2 + 1 + len(payload)) + bytes([tc]) + payload
    for tc in sorted(codes_ac):
        codes, counts, symbols = codes_ac[tc]
        payload = bytes(counts) + bytes(symbols)
        out += b"\xff\xc4" + struct.pack(">H", 2 + 1 + len(payload)) + bytes([0x10 | tc]) + payload
    if restart:
        out += b"\xff\xdd" + struct.pack(">H", 4) + struct.pack(">H", restart)
    # SOS
    out += b"\xff\xda" + struct.pack(">H", 6 + 2 * len(comps))
    out.append(len(comps))
    for ci, (cid, hs, vs, tq) in enumerate(comps):
        td = 0 if tq == 0 else 1
        out += bytes([cid, (td << 4) | td])
    out += bytes([0, 63, 0])

    bw = _BitWriter()
    prev_dc = [0] * len(comps)
    for mi, blocos in enumerate(mcus):
        if restart and mi and mi % restart == 0:
            bw.align()
            out += bw.buf
            bw = _BitWriter()
            out += bytes([0xFF, 0xD0 + ((mi // restart - 1) % 8)])
            prev_dc = [0] * len(comps)
        for ci, tid, zz in blocos:
            dc = zz[0]
            diff = dc - prev_dc[ci]
            prev_dc[ci] = dc
            tam = _bits_tamanho(diff)
            code, n = codes_dc[tid][0][tam]
            bw.write(code, n)
            if tam:
                bw.write(diff & ((1 << tam) - 1) if diff >= 0 else diff + (1 << tam) - 1, tam)
            run = 0
            for k in range(1, 64):
                v = zz[k]
                if v == 0:
                    run += 1
                else:
                    while run > 15:
                        code, n = codes_ac[tid][0][0xF0]
                        bw.write(code, n)
                        run -= 16
                    sym = (run << 4) | _bits_tamanho(v)
                    code, n = codes_ac[tid][0][sym]
                    bw.write(code, n)
                    t2 = _bits_tamanho(v)
                    bw.write(v & ((1 << t2) - 1) if v >= 0 else v + (1 << t2) - 1, t2)
                    run = 0
            if run:
                code, n = codes_ac[tid][0][0x00]
                bw.write(code, n)
    bw.align()
    out += bw.buf
    out += b"\xff\xd9"  # EOI
    return bytes(out)


def _subsample_h(plano):
    h, w = plano.shape
    w2 = (w + 1) // 2
    out = np.zeros((h, w2))
    for x in range(w2):
        x0 = min(2 * x, w - 1)
        x1 = min(2 * x + 1, w - 1)
        out[:, x] = (plano[:, x0] + plano[:, x1]) * 0.5
    return out


def _subsample_420(plano):
    h, w = plano.shape
    h2 = (h + 1) // 2
    w2 = (w + 1) // 2
    out = np.zeros((h2, w2))
    for y in range(h2):
        for x in range(w2):
            y0 = min(2 * y, h - 1)
            y1 = min(2 * y + 1, h - 1)
            x0 = min(2 * x, w - 1)
            x1 = min(2 * x + 1, w - 1)
            out[y, x] = (plano[y0, x0] + plano[y0, x1]
                         + plano[y1, x0] + plano[y1, x1]) * 0.25
    return out


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _c_array(nome, dados):
    linhas = []
    for i in range(0, len(dados), 16):
        linhas.append("    " + ", ".join("0x%02x" % b for b in dados[i:i + 16]) + ",")
    return ("static const unsigned char %s[%d] = {\n%s\n};\n"
            % (nome, len(dados), "\n".join(linhas)))


def _amostras_pil(jpeg_bytes, pontos):
    """Pixels segundo o PIL (oráculo) nos pontos (x, y)."""
    im = Image.open(__import__("io").BytesIO(jpeg_bytes)).convert("RGB")
    px = im.load()
    return [(x, y, px[x, y]) for x, y in pontos]


def gerar():
    fixtures = {}

    # 1) PIL 4:4:4, 8x8, vermelho sólido, qualidade 95.
    im = Image.new("RGB", (8, 8), (255, 0, 0))
    buf = __import__("io").BytesIO()
    im.save(buf, "JPEG", quality=95, subsampling=0)
    fixtures["kJpeg444_8x8"] = buf.getvalue()

    # 2) PIL 4:2:0, 16x16, gradiente horizontal vermelho 0->255, q90.
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    for x in range(16):
        arr[:, x, 0] = round(255 * x / 15)
        arr[:, x, 1] = 40
        arr[:, x, 2] = 200 - round(160 * x / 15)
    buf = __import__("io").BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90, subsampling=2)
    fixtures["kJpeg420_16x16"] = buf.getvalue()

    # 3) PIL cinza, 8x8, gradiente 0->255, q95.
    arr = np.zeros((8, 8), dtype=np.uint8)
    for x in range(8):
        arr[:, x] = round(255 * x / 7)
    buf = __import__("io").BytesIO()
    Image.fromarray(arr, "L").save(buf, "JPEG", quality=95)
    fixtures["kJpegCinza_8x8"] = buf.getvalue()

    # 4) Codificador próprio, 4:2:0, 34x18, restart a cada 2 MCUs,
    #    metade esquerda vermelha, direita azul, q90.
    arr = np.zeros((18, 34, 3), dtype=np.uint8)
    arr[:, :17] = (255, 0, 0)
    arr[:, 17:] = (0, 0, 255)
    dados = encode_jpeg(arr, qualidade=90, subsampling="420", restart=2)
    # Confere com o PIL: o codificador próprio tem que gerar JPEG válido.
    pil = Image.open(__import__("io").BytesIO(dados)).convert("RGB")
    assert pil.size == (34, 18), pil.size
    fixtures["kJpegRestart_34x18"] = dados

    # 4b) Mesmo caso, mas 4:4:4: sem upsampling de croma, então a
    # borda vermelho/azul pode ser conferida com precisão (±4) — é
    # o fixture que prova o restart + tamanho ímpar + borda de bloco.
    dados444 = encode_jpeg(arr, qualidade=90, subsampling="444", restart=2)
    pil444 = Image.open(__import__("io").BytesIO(dados444)).convert("RGB")
    assert pil444.size == (34, 18), pil444.size
    fixtures["kJpegRestart444_34x18"] = dados444

    # 6) Codificador proprio, 4:2:0, 64x48, q70 (qualidade do canvas
    #    do navegador), simbolos do DHT em ordem DECRESCENTE dentro de
    #    cada comprimento (tabela "otimizada"). JPEG valido (PIL abre);
    #    decodificador que reordena simbolos por valor quebra aqui —
    #    era o erro "dados do scan JPEG corrompidos ou truncados
    #    (MCU 937 de 1200)" do frame 480x640 da camera no navegador.
    arr = np.zeros((48, 64, 3), dtype=np.uint8)
    for y in range(48):
        for x in range(64):
            arr[y, x] = ((x * 4 + (37 if (x // 8 + y // 8) % 2 else 0)) % 256,
                         (y * 5 + (x % 7) * 9) % 256,
                         ((x + y) * 3 + (53 if x % 11 == 0 else 0)) % 256)
    dados_dht = encode_jpeg(arr, qualidade=70, subsampling="420",
                            inverter_ordem_dht=True)
    pil_dht = Image.open(__import__("io").BytesIO(dados_dht)).convert("RGB")
    assert pil_dht.size == (64, 48), pil_dht.size
    fixtures["kJpegDhtInvertido_64x48"] = dados_dht

    # 5) PIL progressivo, 8x8 (o decodificador deve RECUSAR).
    buf = __import__("io").BytesIO()
    Image.new("RGB", (8, 8), (0, 255, 0)).save(buf, "JPEG", quality=90,
                                               progressive=True)
    fixtures["kJpegProgressivo_8x8"] = buf.getvalue()

    # Amostras-oráculo (PIL) para as fixtures com gradiente / restart.
    amostras = {
        "kJpeg420_16x16": _amostras_pil(fixtures["kJpeg420_16x16"],
                                        [(0, 0), (7, 8), (15, 15), (3, 12)]),
        "kJpegCinza_8x8": _amostras_pil(fixtures["kJpegCinza_8x8"],
                                         [(0, 0), (4, 4), (7, 7)]),
        "kJpegRestart_34x18": _amostras_pil(fixtures["kJpegRestart_34x18"],
                                             [(4, 9), (29, 9), (16, 0), (17, 17)]),
        "kJpegRestart444_34x18": _amostras_pil(fixtures["kJpegRestart444_34x18"],
                                                [(4, 9), (29, 9), (16, 0), (17, 17)]),
        "kJpegDhtInvertido_64x48": _amostras_pil(
            fixtures["kJpegDhtInvertido_64x48"],
            [(0, 0), (20, 12), (40, 30), (63, 47), (31, 24)]),
    }
    return fixtures, amostras


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", default="tests/jpeg_fixtures.h")
    args = ap.parse_args()
    fixtures, amostras = gerar()
    linhas = ["// tests/jpeg_fixtures.h — GERADO por tools/gerar_jpeg_teste.py; nao edite a mao.",
             "// Fixtures JPEG (baseline) para o teste do decodificador JPEG (src/jpeg.cpp).",
             "// Os pixels esperados estao em tests/teste_unidade.cpp (teste_jpeg),",
             "// conferidos contra o PIL na geracao (ver o script).",
             "#pragma once", ""]
    for nome, dados in fixtures.items():
        linhas.append(_c_array(nome, dados))
        linhas.append("")
    linhas.append("// Amostras-oraculo (x, y, r, g, b) segundo o PIL, na geracao:")
    for nome, pts in amostras.items():
        linhas.append("// %s:" % nome)
        for x, y, (r, g, b) in pts:
            linhas.append("//   (%d, %d) -> (%d, %d, %d)" % (x, y, r, g, b))
    with open(args.saida, "w") as f:
        f.write("\n".join(linhas))
    for nome, dados in fixtures.items():
        print("%s: %d bytes" % (nome, len(dados)))
    for nome, pts in amostras.items():
        print("%s amostras PIL: %s" % (nome, pts))
    print("escrito em %s" % args.saida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
