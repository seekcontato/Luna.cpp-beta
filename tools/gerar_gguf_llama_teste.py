#!/usr/bin/env python3
"""Gera um GGUF arch "llama" minimo de teste (pesos aleatorios).

Serve para exercitar o backend llama do luna sem baixar um modelo de
verdade: carregar, validar, tokenizar, verificar lote==sequencial e
gerar (texto sem sentido, o modelo NAO foi treinado).

Config: 2 camadas, hidden 64, 8 heads / 4 KV (GQA), head_dim 8,
FF 128, ctx 512, rope_theta 500000 (Llama 3), eps 1e-5, tokenizer
BPE byte-level (256 tokens de byte + especiais do Llama 3) ou, com
--spm, SentencePiece estilo Llama 2/Mistral (<unk>/<s>/</s>/[INST]/
[/INST], 256 byte fallback <0xXX>, pecas com ▁, scores e token_type),
LM head empatada por padrao. Tensores F32, GGUF v3, so biblioteca
padrao.

Uso:
  python3 tools/gerar_gguf_llama_teste.py [--saida models/llama-teste.gguf]
  ./build/luna validate models/llama-teste.gguf
  ./build/luna verify   models/llama-teste.gguf
  ./build/luna run      models/llama-teste.gguf "ola" --max 8

  --spm         tokenizer SentencePiece valido (template [INST])
Variantes de recusa (o load tem de recusar com o motivo em pt-BR):
  --spm-sem-scores  SentencePiece sem tokenizer.ggml.scores
  --moe         expert_count=8 (Mixtral na mesma arch; backend e denso)
  --yarn        rope.scaling.type='yarn' (sem suporte)
  --sem-down    falta blk.0.ffn_down.weight (validacao estrita)
Outras: --rope-freqs (tensor do Llama 3.1), --output-separado.
"""
import argparse
import random
import struct
import sys

H, HEADS, KV_HEADS, HEAD_DIM, FF, LAYERS, CTX = 64, 8, 4, 8, 128, 2, 512
Q, KV = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM

ESPECIAIS = ["<|begin_of_text|>", "<|start_header_id|>",
             "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>"]


def byte_tokens():
    """Os 256 tokens byte->unicode do GPT-2 (o BPE do Llama 3)."""
    bs = (list(range(33, 127)) + list(range(161, 173)) +
          list(range(174, 256)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


TOKENS = ESPECIAIS + byte_tokens() + ["ĠĠ"]  # ĠĠ: destino do unico merge
MERGES = ["Ġ Ġ"]  # nunca dispara no texto de teste; so marca "tem merges"


def vocab_spm():
    """Vocab SentencePiece sintetico: (tokens, scores, tipos).

    Tipos GGUF: 1 normal, 2 unk, 3 control, 4 user_defined, 6 byte.
    Score maior = merge antes; peca mais longa ganha da curta para o
    texto de teste sair em palavras, mas qualquer segmentacao volta
    igual no decode (os caracteres soltos existem).
    """
    tokens, scores, tipos = [], [], []

    def add(tok, tipo, score):
        if tok not in tokens:
            tokens.append(tok)
            scores.append(score)
            tipos.append(tipo)

    add("<unk>", 2, 0.0)
    add("<s>", 3, 0.0)
    add("</s>", 3, 0.0)
    add("[INST]", 4, 0.0)
    add("[/INST]", 4, 0.0)
    for b in range(256):
        add(f"<0x{b:02X}>", 6, -1000.0)
    add("▁", 1, -10.0)
    for c in ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
              "0123456789.,:;!?()[]{}<>|/\\@#$%^&*+-=_'\"\n\t"
              "áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ"):
        add(c, 1, -10.0)
    palavras = ["Era", "uma", "vez", "um", "robozinho", "chamado",
                "Elber", "com", "acentos", "ação", "coração", "não",
                "você", "lá", "ola", "olá", "mundo", "resposta",
                "Você", "assistente", "pessoal", "português", "Senhor",
                "de", "o", "a", "e", "que", "em", "para", "com"]
    for w in palavras:
        # Prefixos intermediarios: sem eles nao ha caminho de merge
        # ate a palavra inteira (no vocab real eles existem todos).
        for k in range(1, len(w)):
            add("▁" + w[:k], 1, -5.0 + k * 0.1)
            add(w[:k], 1, -6.0 + k * 0.1)
        add("▁" + w, 1, -1.0 + len(w) * 0.01)
        add(w, 1, -2.0 + len(w) * 0.01)
    for pedaco in ["ção", "▁a", "▁o", "▁e", "\n\n", "▁▁"]:
        add(pedaco, 1, -3.0)
    return tokens, scores, tipos


def _str(buf, s):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b)) + b


def _meta(buf, key, tipo, valor):
    _str(buf, key)
    buf += struct.pack("<I", tipo)
    if tipo == 8:    # String
        _str(buf, valor)
    elif tipo == 4:  # U32
        buf += struct.pack("<I", valor)
    elif tipo == 6:  # F32
        buf += struct.pack("<f", valor)
    elif tipo == 7:    # Bool
        buf += struct.pack("<B", 1 if valor else 0)
    elif tipo == 9:  # Array (valor = (tipo_elemento, lista))
        et, vs = valor
        buf += struct.pack("<I", et) + struct.pack("<Q", len(vs))
        for v in vs:
            if et == 8:
                _str(buf, v)
            elif et == 6:
                buf += struct.pack("<f", v)
            elif et == 5:
                buf += struct.pack("<i", v)
            else:
                raise ValueError(f"array tipo {et} nao suportado")


def gerar(saida, semente=7, spm=False, moe=False, yarn=False,
          sem_down=False, rope_freqs=False, output_separado=False,
          spm_sem_scores=False):
    rng = random.Random(semente)
    if spm or spm_sem_scores:
        tokens, spm_scores, spm_tipos = vocab_spm()
    else:
        tokens, spm_scores, spm_tipos = TOKENS, [], []
    vocab = len(tokens)

    def randn(n, escala=0.05):
        return [rng.gauss(0.0, escala) for _ in range(n)]

    def uns(n):
        return [1.0 + rng.gauss(0.0, 0.01) for _ in range(n)]

    # Tensores: (nome, dims [entrada, saida], dados por linha de saida)
    tensores = [("token_embd.weight", [H, vocab], randn(H * vocab))]
    for camada in range(LAYERS):
        p = f"blk.{camada}."
        tensores += [
            (p + "attn_norm.weight", [H], uns(H)),
            (p + "attn_q.weight", [H, Q], randn(H * Q)),
            (p + "attn_k.weight", [H, KV], randn(H * KV)),
            (p + "attn_v.weight", [H, KV], randn(H * KV)),
            (p + "attn_output.weight", [Q, H], randn(Q * H)),
            (p + "ffn_norm.weight", [H], uns(H)),
            (p + "ffn_gate.weight", [H, FF], randn(H * FF)),
            (p + "ffn_up.weight", [H, FF], randn(H * FF)),
        ]
        if not (sem_down and camada == 0):
            tensores.append((p + "ffn_down.weight", [FF, H], randn(FF * H)))
    tensores.append(("output_norm.weight", [H], uns(H)))
    if output_separado:
        tensores.append(("output.weight", [H, vocab], randn(H * vocab)))
    if rope_freqs:
        tensores.append(("rope_freqs.weight", [HEAD_DIM // 2],
                         [1.0, 1.0, 2.0, 8.0]))

    meta = bytearray()
    n_meta = 0

    def m(key, tipo, valor):
        nonlocal n_meta
        _meta(meta, key, tipo, valor)
        n_meta += 1

    m("general.architecture", 8, "llama")
    m("general.name", 8, "llama-teste-sintetico")
    m("general.size_label", 8, "0M")
    m("llama.block_count", 4, LAYERS)
    m("llama.context_length", 4, CTX)
    m("llama.embedding_length", 4, H)
    m("llama.feed_forward_length", 4, FF)
    m("llama.attention.head_count", 4, HEADS)
    m("llama.attention.head_count_kv", 4, KV_HEADS)
    m("llama.attention.key_length", 4, HEAD_DIM)
    m("llama.attention.value_length", 4, HEAD_DIM)
    m("llama.attention.layer_norm_rms_epsilon", 6, 1e-5)
    m("llama.rope.freq_base", 6, 500000.0)
    if moe:
        m("llama.expert_count", 4, 8)
    if yarn:
        m("llama.rope.scaling.type", 8, "yarn")
        m("llama.rope.scaling.factor", 6, 4.0)
    eh_spm = spm or spm_sem_scores
    m("tokenizer.ggml.model", 8, "llama" if eh_spm else "gpt2")
    if not eh_spm:
        m("tokenizer.ggml.pre", 8, "llama-bpe")
    m("tokenizer.ggml.tokens", 9, (8, tokens))
    if eh_spm:
        if not spm_sem_scores:
            m("tokenizer.ggml.scores", 9, (6, spm_scores))
        m("tokenizer.ggml.token_type", 9, (5, spm_tipos))
        m("tokenizer.ggml.bos_token_id", 4, 1)        # <s>
        m("tokenizer.ggml.eos_token_id", 4, 2)        # </s>
        m("tokenizer.ggml.unknown_token_id", 4, 0)    # <unk>
        m("tokenizer.ggml.add_bos_token", 7, True)
        m("tokenizer.ggml.add_eos_token", 7, False)
    else:
        m("tokenizer.ggml.merges", 9, (8, MERGES))
        m("tokenizer.ggml.bos_token_id", 4, 0)   # <|begin_of_text|>
        m("tokenizer.ggml.eos_token_id", 4, 3)   # <|eot_id|>

    infos = bytearray()
    offset = 0
    offsets = []
    for nome, dims, dados in tensores:
        if offset % 32:
            offset += 32 - (offset % 32)
        offsets.append(offset)
        offset += 4 * len(dados)
        _str(infos, nome)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", 0)  # GGML F32
        infos += struct.pack("<Q", offsets[-1])

    corpo = struct.pack("<IIQQ", 0x46554747, 3, len(tensores), n_meta)
    corpo += bytes(meta) + bytes(infos)
    if len(corpo) % 32:
        corpo += b"\x00" * (32 - (len(corpo) % 32))
    dados = bytearray(corpo)
    for (nome, dims, vals), off in zip(tensores, offsets):
        pos = len(corpo) + off
        if len(dados) < pos:
            dados += b"\x00" * (pos - len(dados))
        dados += struct.pack(f"<{len(vals)}f", *vals)

    with open(saida, "wb") as f:
        f.write(bytes(dados))
    return len(dados), vocab, len(tensores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", default="models/llama-teste.gguf")
    ap.add_argument("--semente", type=int, default=7)
    ap.add_argument("--spm", action="store_true")
    ap.add_argument("--spm-sem-scores", action="store_true")
    ap.add_argument("--moe", action="store_true")
    ap.add_argument("--yarn", action="store_true")
    ap.add_argument("--sem-down", action="store_true")
    ap.add_argument("--rope-freqs", action="store_true")
    ap.add_argument("--output-separado", action="store_true")
    args = ap.parse_args()
    tamanho, vocab, n = gerar(
        args.saida, args.semente, spm=args.spm, moe=args.moe,
        yarn=args.yarn, sem_down=args.sem_down,
        rope_freqs=args.rope_freqs, output_separado=args.output_separado,
        spm_sem_scores=args.spm_sem_scores)
    print(f"GGUF llama de teste gerado: {args.saida}")
    print(f"  tamanho: {tamanho} bytes | vocab: {vocab} | tensores: {n}")
    print("  pesos aleatorios (nao treinado): a geracao sai sem sentido.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
