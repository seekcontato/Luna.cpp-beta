#!/usr/bin/env python3
"""Gera um GGUF GPT-2 mínimo de teste, no formato do MiniGPT do Sergio.

Configuração (igual à do notebook do Colab):
  6 camadas, 6 heads, embedding 384, contexto 128, feed-forward 1536,
  tokenizer por caractere (sem merges), vocab de caracteres em português
  com acentos + token <|endoftext|> como EOS.

Os pesos são aleatórios (semente fixa) e o modelo NÃO foi treinado:
a geração vai produzir texto sem sentido. O objetivo do arquivo é
testar o caminho completo do luna — carregar, validar, tokenizar,
rodar, verificar e medir — sem precisar de um checkpoint real nem de
torch. Para exportar o MiniGPT treinado de verdade, use
tools/exportar_minigpt_para_gguf.py.

Formato GGUF v3, tensores F32, sem dependências externas (só a
biblioteca padrão do Python 3).

Uso:
  python3 tools/gerar_gguf_teste.py [--saida models/mini-gpt-teste.gguf]
                                     [--tipo F32|Q4_0|Q4_1|...]

  --tipo escolhe a quantização dos tensores de peso (padrão F32).
  Os blocos são montados com escala 1.0 e quantizadores zerados: os
  valores dequantizados são finitos e válidos, mas o modelo continua
  sem treino (a geração sai sem sentido, como no F32). Serve para
  exercitar o caminho completo do luna — parser, validate, backend,
  run — com cada tipo novo. Tipos reconhecidos mas sem suporte no
  luna (Q4_0_4_4, Q4_0_4_8, Q4_0_8_8) geram um arquivo válido que o
  `luna validate` deve RECUSAR com o motivo em pt-BR.
"""
import argparse
import math
import random
import struct
import sys

# Tipos GGML: nome -> (id, valores por bloco, bytes por bloco,
#                      onde escrever a escala 1.0 dentro do bloco)
# A escala é escrita como fp16 1.0 (0x3C00, little-endian) quando o
# bloco usa fp16, ou como float32 1.0 / E8M0 / UE4M3 conforme o tipo.
# (off, kind): off = byte inicial da escala; kind = "f16", "f32",
# "e8m0" (MXFP4: e=128 -> d=1.0), "ue4m3" (NVFP4: 0x40 -> 1.0),
# None = sem escala (valores diretos, zero é válido). "iq1m" = o d
# fp16 espalhado nos nibbles altos das palavras de escala do IQ1_M.
TIPOS = {
    "F32":      (0, 1, 4, None),
    "F16":      (1, 1, 2, None),
    "Q4_0":     (2, 32, 18, (0, "f16")),
    "Q4_1":     (3, 32, 20, (0, "f16")),
    "Q5_0":     (6, 32, 22, (0, "f16")),
    "Q5_1":     (7, 32, 24, (0, "f16")),
    "Q8_0":     (8, 32, 34, (0, "f16")),
    "Q8_1":     (9, 32, 36, (0, "f16")),
    "Q2_K":     (10, 256, 84, (80, "f16")),
    "Q3_K":     (11, 256, 110, (108, "f16")),
    "Q4_K":     (12, 256, 144, (0, "f16")),
    "Q5_K":     (13, 256, 176, (0, "f16")),
    "Q6_K":     (14, 256, 210, (208, "f16")),
    "Q8_K":     (15, 256, 292, (0, "f32")),
    "IQ2_XXS":  (16, 256, 66, (0, "f16")),
    "IQ2_XS":   (17, 256, 74, (0, "f16")),
    "IQ3_XXS":  (18, 256, 98, (0, "f16")),
    "IQ1_S":    (19, 256, 50, (0, "f16")),
    "IQ4_NL":   (20, 32, 18, (0, "f16")),
    "IQ3_S":    (21, 256, 110, (0, "f16")),
    "IQ2_S":    (22, 256, 82, (0, "f16")),
    "IQ4_XS":   (23, 256, 136, (0, "f16")),
    "I8":       (24, 1, 1, None),
    "I16":      (25, 1, 2, None),
    "I32":      (26, 1, 4, None),
    "I64":      (27, 1, 8, None),
    "F64":      (28, 1, 8, None),
    "IQ1_M":    (29, 256, 56, (48, "iq1m")),
    "BF16":     (30, 1, 2, None),
    "Q4_0_4_4": (31, 32, 18, (0, "f16")),
    "Q4_0_4_8": (32, 32, 18, (0, "f16")),
    "Q4_0_8_8": (33, 32, 18, (0, "f16")),
    "TQ1_0":    (34, 256, 54, (52, "f16")),
    "TQ2_0":    (35, 256, 66, (64, "f16")),
    "MXFP4":    (39, 32, 17, (0, "e8m0")),
    "NVFP4":    (40, 64, 36, (0, "ue4m3")),
    "Q1_0":     (41, 128, 18, (0, "f16")),
    "Q2_0":     (42, 64, 18, (0, "f16")),
    "F8_E4M3":  (43, 1, 1, None),
}


def _bloco_um(tipo):
    """Um bloco do tipo, com escala 1.0 (quando houver) e o resto zero."""
    _, _, tam, escala = TIPOS[tipo]
    bloco = bytearray(tam)
    if escala is None:
        if tipo == "F8_E4M3":
            bloco[0] = 0x38  # 1.0 em E4M3
        return bytes(bloco)
    off, kind = escala
    if kind == "f16":
        bloco[off] = 0x00
        bloco[off + 1] = 0x3C  # fp16 1.0
    elif kind == "f32":
        bloco[off:off + 4] = struct.pack("<f", 1.0)
    elif kind == "e8m0":
        bloco[off] = 128  # 0.5 * 2^(128-127) = 1.0
    elif kind == "ue4m3":
        for i in range(4):
            bloco[off + i] = 0x40  # UE4M3 2.0, que o ggml devolve * 0.5 = 1.0
    elif kind == "iq1m":
        # d=1,0 (fp16 0x3C00): nibbles altos das palavras em off..off+7
        bloco[off + 5] = 0xC0
        bloco[off + 7] = 0x30
    return bytes(bloco)


def codificar_tensor(dims, vals, tipo):
    """Bytes do tensor no tipo pedido. Retorna (id_ggml, bytes).

    O parser do luna calcula n_bytes = row_bytes(dims[0]) * linhas,
    então o tamanho aqui tem que ser exatamente esse: por linha,
    ceil(dims[0]/bloco) blocos.
    """
    gid, blck, tam, _ = TIPOS[tipo]
    if tipo == "F32":
        return gid, struct.pack(f"<{len(vals)}f", *vals)
    if tipo == "F16":
        return gid, struct.pack(f"<{len(vals)}e", *vals)
    if tipo == "BF16":
        out = bytearray()
        for v in vals:
            out += struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
        return gid, bytes(out)
    if tipo == "F64":
        return gid, struct.pack(f"<{len(vals)}d", *vals)
    if tipo in ("I8", "I16", "I32", "I64"):
        fmt = {"I8": "b", "I16": "h", "I32": "i", "I64": "q"}[tipo]
        return gid, struct.pack(f"<{len(vals)}{fmt}", *([0] * len(vals)))
    if tipo == "F8_E4M3":
        return gid, bytes([0x38]) * len(vals)
    por_linha = (dims[0] + blck - 1) // blck
    linhas = 1
    for d in dims[1:]:
        linhas *= d
    bloco = _bloco_um(tipo)
    return gid, bloco * (por_linha * linhas)

# ---------------------------------------------------------------------------
# Vocabulário por caractere (em português, com acentos)
# ---------------------------------------------------------------------------
CARACTERES = (
    list("\n !?.,;:—-'\"()")
    + list("0123456789")
    + list("abcdefghijklmnopqrstuvwxyz")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("áàâãéêíóôõúç")
    + list("ÁÀÂÃÉÊÍÓÔÕÚÇ")
)
EOS = "<|endoftext|>"
TOKENS = CARACTERES + [EOS]

HIDDEN = 384
HEADS = 6
LAYERS = 6
CTX = 128
FF = 1536  # 4 * 384

# ---------------------------------------------------------------------------
# Escritor GGUF v3 mínimo
# ---------------------------------------------------------------------------
# Tipos GGUF: U8=0 I8=1 U16=2 I16=3 U32=4 I32=5 F32=6 Bool=7 String=8
#             Array=9 U64=10 I64=11 F64=12
# Tipos GGML: F32=0


def _str(buf, s):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b)) + b


def _meta_str(buf, key, value):
    _str(buf, key)
    buf += struct.pack("<I", 8)
    _str(buf, value)


def _meta_u32(buf, key, value):
    _str(buf, key)
    buf += struct.pack("<I", 4) + struct.pack("<I", value)


def _meta_f32(buf, key, value):
    _str(buf, key)
    buf += struct.pack("<I", 6) + struct.pack("<f", value)


def _meta_array_str(buf, key, values):
    _str(buf, key)
    buf += struct.pack("<I", 9)  # Array
    buf += struct.pack("<I", 8)  # elemento: String
    buf += struct.pack("<Q", len(values))
    for v in values:
        _str(buf, v)


def gerar(saida, semente=42, tipo="F32"):
    rng = random.Random(semente)
    vocab = len(TOKENS)

    def randn(n, escala=0.02):
        return [rng.gauss(0.0, escala) for _ in range(n)]

    def uns(n):
        return [1.0 + rng.gauss(0.0, 0.01) for _ in range(n)]

    def zeros(n):
        return [0.0] * n

    # Tensores: (nome, dims [dim0, dim1...], dados float em ordem de linha)
    # dim0 é a dimensão mais rápida: a linha i tem dims[0] elementos.
    tensores = []
    wte = randn(HIDDEN * vocab)
    tensores.append(("token_embd.weight", [HIDDEN, vocab], wte))
    tensores.append(("position_embd.weight", [CTX, HIDDEN], randn(CTX * HIDDEN)))
    for camada in range(LAYERS):
        p = f"blk.{camada}."
        tensores.append((p + "attn_norm.weight", [HIDDEN], uns(HIDDEN)))
        tensores.append((p + "attn_norm.bias", [HIDDEN], zeros(HIDDEN)))
        tensores.append((p + "attn_qkv.weight", [3 * HIDDEN, HIDDEN], randn(3 * HIDDEN * HIDDEN)))
        tensores.append((p + "attn_qkv.bias", [3 * HIDDEN], zeros(3 * HIDDEN)))
        tensores.append((p + "attn_output.weight", [HIDDEN, HIDDEN], randn(HIDDEN * HIDDEN)))
        tensores.append((p + "attn_output.bias", [HIDDEN], zeros(HIDDEN)))
        tensores.append((p + "ffn_norm.weight", [HIDDEN], uns(HIDDEN)))
        tensores.append((p + "ffn_norm.bias", [HIDDEN], zeros(HIDDEN)))
        tensores.append((p + "ffn_up.weight", [FF, HIDDEN], randn(FF * HIDDEN)))
        tensores.append((p + "ffn_up.bias", [FF], zeros(FF)))
        tensores.append((p + "ffn_down.weight", [HIDDEN, FF], randn(HIDDEN * FF)))
        tensores.append((p + "ffn_down.bias", [HIDDEN], zeros(HIDDEN)))
    tensores.append(("output_norm.weight", [HIDDEN], uns(HIDDEN)))
    tensores.append(("output_norm.bias", [HIDDEN], zeros(HIDDEN)))
    # LM head empatada com o embedding (mesmos valores do token_embd).
    tensores.append(("output.weight", [vocab, HIDDEN], list(wte)))

    # ---- Metadados ----
    meta = bytearray()
    _meta_str(meta, "general.architecture", "gpt2")
    _meta_str(meta, "general.name", "mini-gpt-teste")
    _meta_str(meta, "general.size_label", "11M")
    _meta_u32(meta, "gpt2.block_count", LAYERS)
    _meta_u32(meta, "gpt2.context_length", CTX)
    _meta_u32(meta, "gpt2.embedding_length", HIDDEN)
    _meta_u32(meta, "gpt2.feed_forward_length", FF)
    _meta_u32(meta, "gpt2.attention.head_count", HEADS)
    _meta_f32(meta, "gpt2.attention.layer_norm_epsilon", 1e-5)
    _meta_str(meta, "tokenizer.ggml.model", "gpt2")
    _meta_array_str(meta, "tokenizer.ggml.tokens", TOKENS)
    _meta_array_str(meta, "tokenizer.ggml.merges", [])
    _meta_u32(meta, "tokenizer.ggml.bos_token_id", vocab - 1)
    _meta_u32(meta, "tokenizer.ggml.eos_token_id", vocab - 1)
    n_meta = 14

    # ---- Informações dos tensores ----
    # Alinhamento 32: cada tensor começa num offset múltiplo de 32.
    infos = bytearray()
    offset = 0
    offsets = []
    codificados = []
    for nome, dims, dados in tensores:
        gid, raw = codificar_tensor(dims, dados, tipo)
        codificados.append((gid, raw))
        if offset % 32:
            offset += 32 - (offset % 32)
        offsets.append(offset)
        offset += len(raw)
        _str(infos, nome)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", gid)  # tipo GGML
        infos += struct.pack("<Q", offsets[-1])

    cabecalho = struct.pack("<IIQQ", 0x46554747, 3, len(tensores), n_meta)
    corpo = cabecalho + bytes(meta) + bytes(infos)
    # Seção de dados começa alinhada em 32.
    if len(corpo) % 32:
        corpo += b"\x00" * (32 - (len(corpo) % 32))
    dados = bytearray(corpo)
    for (nome, dims, vals), (gid, raw), off in zip(tensores, codificados, offsets):
        pos = len(corpo) + off
        if len(dados) < pos:
            dados += b"\x00" * (pos - len(dados))
        dados += raw

    with open(saida, "wb") as f:
        f.write(bytes(dados))
    return len(dados), vocab, len(tensores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", default="models/mini-gpt-teste.gguf")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--tipo", default="F32", choices=sorted(TIPOS),
                    help="quantizacao dos tensores de peso (padrao: F32)")
    args = ap.parse_args()

    if len(set(TOKENS)) != len(TOKENS):
        print("erro: vocab com tokens duplicados", file=sys.stderr)
        return 1
    # Garante que o texto de teste do `luna validate` cabe no vocab.
    teste = "Era uma vez um robozinho chamado Elber, com acentos: ação, coração, não, você, lá."
    faltando = sorted({c for c in teste if c not in TOKENS})
    if faltando:
        print(f"erro: caracteres do texto de teste fora do vocab: {faltando}", file=sys.stderr)
        return 1

    tamanho, vocab, n_tensores = gerar(args.saida, args.semente, args.tipo)
    print(f"GGUF de teste gerado: {args.saida}")
    print(f"  tipo: {args.tipo}")
    print(f"  tamanho: {tamanho} bytes ({tamanho / 1024 / 1024:.1f} MB)")
    print(f"  vocab: {vocab} tokens ({len(CARACTERES)} caracteres + EOS)")
    print(f"  tensores: {n_tensores} | camadas: {LAYERS} | hidden: {HIDDEN} | ctx: {CTX}")
    print("  pesos aleatorios (nao treinado): a geracao sai sem sentido, e esperado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
