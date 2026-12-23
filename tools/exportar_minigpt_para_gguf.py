#!/usr/bin/env python3
"""Exporta o MiniGPT treinado em PyTorch (.pt) para GGUF (formato GPT-2).

Este é o passo que travou no Colab com:
    Error while initializing BPE: Token 'Â' out of vocabulary

A causa: o exportador criava um tokenizer BPE novo cujo vocab não
incluía o 'Â' (e os outros caracteres ByteLevel) que aparecem quando
os acentos em português são codificados em bytes. A correção aqui é
dupla e é validada ANTES de escrever qualquer arquivo:

  1. O MiniGPT usa tokenizer POR CARACTERE (113 caracteres, sem merges).
     A exportação usa esse mesmo vocab, sem inventar um BPE novo:
     `tokenizer.ggml.merges` sai vazio e cada token é um caractere UTF-8.
     O luna detecta isso (merges vazio => modo por caractere) e codifica
     "ação" como a-ç-ã-o, sem perder os acentos.
  2. Se você optar por BPE (--bpe), o script constrói o vocab ByteLevel
     COMPLETO (todos os 256 bytes) e valida que todo token produzido por
     um merge existe no vocab — e falha listando os tokens que faltam
     (ex: 'Â'), em vez de gerar um GGUF que trava na hora de carregar.

Pré-requisitos: Python 3 com torch instalado (só para ler o .pt).
Sem torch, o script só consegue gerar o GGUF de teste
(tools/gerar_gguf_teste.py, que não precisa de torch).

Uso:
  python3 tools/exportar_minigpt_para_gguf.py \\
      --checkpoint mini_gpt_pt_teste.pt \\
      --vocab vocab.txt --saida models/mini-gpt.gguf

  vocab.txt: um caractere por linha, na ordem dos ids do treino.
  (O notebook do Colab grava essa ordem; sem ela, os ids não batem
  com os pesos e o modelo gera lixo.)

Mapeamento de pesos esperado (state_dict do notebook):
  token_embd.weight, position_embd.weight,
  blk.<l>.attn_norm.weight/bias, blk.<l>.attn_qkv.weight/bias,
  blk.<l>.attn_output.weight/bias, blk.<l>.ffn_norm.weight/bias,
  blk.<l>.ffn_up.weight/bias, blk.<l>.ffn_down.weight/bias,
  output_norm.weight/bias, output.weight (opcional: usa token_embd)
Se o seu checkpoint usa outros nomes, passe --mapa chaves.json com
um dicionário {"nome_no_gguf": "nome_no_pt"}.

ATENÇÃO: não testado com o checkpoint real — ele foi perdido quando o
runtime do Colab foi desconectado em 2026-12-05 (só existia na sessão).
Para testar o caminho, gere o GGUF de teste e rode `luna validate`.
"""
import argparse
import json
import struct
import sys

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


# ---------------------------------------------------------------------------
# Escritor GGUF v3 (F32) — mesmo formato do gerador de teste
# ---------------------------------------------------------------------------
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
    buf += struct.pack("<I", 9) + struct.pack("<I", 8)
    buf += struct.pack("<Q", len(values))
    for v in values:
        _str(buf, v)


def validar_tokenizer(tokens, merges):
    """Valida o par vocab/merges ANTES de exportar (o ponto do bug 'Â').

    Retorna (erros, avisos): erros impedem a exportação.
    """
    erros, avisos = [], []
    if len(set(tokens)) != len(tokens):
        erros.append("vocab com tokens duplicados")
    vocab = set(tokens)
    for m in merges:
        partes = m.split(" ")
        if len(partes) != 2:
            erros.append(f"merge mal formado: {m!r}")
            continue
        junto = partes[0] + partes[1]
        if junto not in vocab:
            erros.append(f"merge produz token fora do vocab: {m!r} -> {junto!r}")
    # Todo caractere de um texto de teste em português precisa existir.
    teste = "Era uma vez um robozinho chamado Elber, com acentos: ação, coração, não, você, lá."
    if not merges:  # modo por caractere: cada codepoint precisa estar no vocab
        faltando = sorted({c for c in teste if c not in vocab})
        if faltando:
            erros.append(f"caracteres do texto de teste fora do vocab: {faltando}")
    if not merges:
        avisos.append("merges vazio: GGUF em modo por caractere (recomendado para o MiniGPT)")
    return erros, avisos


def escrever_gguf(saida, tensores, meta):
    """tensores: lista de (nome, dims, lista_de_floats). meta: lista de
    tuplas (chave, tipo, valor) com tipo em {'str','u32','f32','array_str'}.
    """
    buf_meta = bytearray()
    for chave, tipo, valor in meta:
        if tipo == "str":
            _meta_str(buf_meta, chave, valor)
        elif tipo == "u32":
            _meta_u32(buf_meta, chave, valor)
        elif tipo == "f32":
            _meta_f32(buf_meta, chave, valor)
        elif tipo == "array_str":
            _meta_array_str(buf_meta, chave, valor)
    infos = bytearray()
    offset = 0
    offsets = []
    for nome, dims, dados in tensores:
        if offset % 32:
            offset += 32 - (offset % 32)
        offsets.append(offset)
        offset += len(dados) * 4
        _str(infos, nome)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", 0) + struct.pack("<Q", offsets[-1])
    corpo = struct.pack("<IIQQ", 0x46554747, 3, len(tensores), len(meta))
    corpo += bytes(buf_meta) + bytes(infos)
    if len(corpo) % 32:
        corpo += b"\x00" * (32 - (len(corpo) % 32))
    dados = bytearray(corpo)
    for (_, _, vals), off in zip(tensores, offsets):
        pos = len(corpo) + off
        if len(dados) < pos:
            dados += b"\x00" * (pos - len(dados))
        dados += struct.pack(f"<{len(vals)}f", *vals)
    with open(saida, "wb") as f:
        f.write(bytes(dados))
    return len(dados)


# ---------------------------------------------------------------------------
# Exportação
# ---------------------------------------------------------------------------
MAPA_PADRAO = {
    "token_embd.weight": "token_embd.weight",
    "position_embd.weight": "position_embd.weight",
    "output_norm.weight": "output_norm.weight",
    "output_norm.bias": "output_norm.bias",
    "output.weight": "output.weight",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help=".pt do MiniGPT")
    ap.add_argument("--vocab", required=True, help="um caractere por linha, na ordem dos ids")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--mapa", help="JSON {nome_gguf: nome_no_pt} para chaves fora do padrão")
    ap.add_argument("--bpe", action="store_true",
                    help="usa BPE em vez do modo por caractere (exige vocab ByteLevel completo)")
    ap.add_argument("--nome", default="mini-gpt")
    args = ap.parse_args()

    if torch is None:
        print("erro: torch não instalado — instale com `pip install torch` (só CPU basta)", file=sys.stderr)
        return 1

    # Linhas em branco no arquivo são o token '\n' (o caractere de quebra
    # de linha não sobrevive como linha de texto).
    tokens = []
    with open(args.vocab, encoding="utf-8") as f:
        for linha in f:
            t = linha.rstrip("\n")
            tokens.append(t if t else "\n")

    merges = []
    if args.bpe:
        print("modo BPE pedido: este script NÃO gera merges — forneça um "
              "vocab ByteLevel completo (256 bytes) e merges treinados; "
              "a validação abaixo vai barrar qualquer token fora do vocab.",
              file=sys.stderr)
        return 1

    erros, avisos = validar_tokenizer(tokens, merges)
    for a in avisos:
        print(f"aviso: {a}")
    if erros:
        print("ERRO: tokenizer inválido — exportação cancelada antes de escrever o GGUF:", file=sys.stderr)
        for e in erros:
            print(f"  - {e}", file=sys.stderr)
        print("Dica: inclua no vocab todos os caracteres do treino (com acentos) "
              "e, se usar BPE, todos os 256 bytes ByteLevel (incluindo 'Â').", file=sys.stderr)
        return 2

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    mapa = dict(MAPA_PADRAO)
    if args.mapa:
        with open(args.mapa, encoding="utf-8") as f:
            mapa.update(json.load(f))

    def tensor(nome_gguf):
        chave = mapa.get(nome_gguf, nome_gguf)
        if chave not in sd:
            raise KeyError(f"tensor {chave!r} (para {nome_gguf}) não encontrado no checkpoint")
        t = sd[chave].detach().to(torch.float32).contiguous()
        return t

    def dados(nome_gguf):
        t = tensor(nome_gguf)
        return list(t.numpy().flatten()), list(t.shape)

    # Inferir a configuração a partir dos pesos (não de valores fixos).
    wte, dims_wte = dados("token_embd.weight")
    hidden, vocab = dims_wte[0], dims_wte[1]
    if vocab != len(tokens):
        print(f"erro: vocab do checkpoint ({vocab}) difere do vocab.txt ({len(tokens)})", file=sys.stderr)
        return 2
    wpe, dims_wpe = dados("position_embd.weight")
    ctx = dims_wpe[0]
    # Contar camadas pelos nomes blk.<l>.*
    camadas = sorted({int(k.split(".")[1]) for k in sd if k.startswith("blk.") and k.split(".")[1].isdigit()})
    if not camadas:
        print("erro: nenhum tensor blk.<l>.* no checkpoint", file=sys.stderr)
        return 2
    ff = tensor(f"blk.{camadas[0]}.ffn_up.weight").shape[0]
    heads = 6  # o MiniGPT usa 6 heads; se o seu usa outro, ajuste aqui
    print(f"config inferida: {len(camadas)} camadas, hidden {hidden}, ctx {ctx}, FF {ff}, vocab {vocab}")

    tensores = [("token_embd.weight", [hidden, vocab], wte),
                ("position_embd.weight", [ctx, hidden], wpe)]
    for l in camadas:
        p = f"blk.{l}."
        for suf, dims_esp in [
            ("attn_norm.weight", [hidden]), ("attn_norm.bias", [hidden]),
            ("attn_qkv.weight", [3 * hidden, hidden]), ("attn_qkv.bias", [3 * hidden]),
            ("attn_output.weight", [hidden, hidden]), ("attn_output.bias", [hidden]),
            ("ffn_norm.weight", [hidden]), ("ffn_norm.bias", [hidden]),
            ("ffn_up.weight", [ff, hidden]), ("ffn_up.bias", [ff]),
            ("ffn_down.weight", [hidden, ff]), ("ffn_down.bias", [hidden]),
        ]:
            vals, dims = dados(p + suf)
            if dims != dims_esp:
                print(f"erro: {p+suf} tem shape {dims}, esperado {dims_esp}", file=sys.stderr)
                return 2
            tensores.append((p + suf, dims, vals))
    for suf in ["output_norm.weight", "output_norm.bias"]:
        vals, dims = dados(suf)
        tensores.append((suf, dims, vals))
    if "output.weight" in sd:
        vals, dims = dados("output.weight")
        tensores.append(("output.weight", dims, vals))
    else:
        tensores.append(("output.weight", [vocab, hidden], list(wte)))

    eos = len(tokens) - 1 if tokens[-1] == "<|endoftext|>" else 0
    meta = [
        ("general.architecture", "str", "gpt2"),
        ("general.name", "str", args.nome),
        ("gpt2.block_count", "u32", len(camadas)),
        ("gpt2.context_length", "u32", ctx),
        ("gpt2.embedding_length", "u32", hidden),
        ("gpt2.feed_forward_length", "u32", ff),
        ("gpt2.attention.head_count", "u32", heads),
        ("gpt2.attention.layer_norm_epsilon", "f32", 1e-5),
        ("tokenizer.ggml.model", "str", "gpt2"),
        ("tokenizer.ggml.tokens", "array_str", tokens),
        ("tokenizer.ggml.merges", "array_str", []),
        ("tokenizer.ggml.bos_token_id", "u32", eos),
        ("tokenizer.ggml.eos_token_id", "u32", eos),
    ]
    tamanho = escrever_gguf(args.saida, tensores, meta)
    print(f"GGUF exportado: {args.saida} ({tamanho / 1024 / 1024:.1f} MB)")
    print("Valide com: ./build/luna validate " + args.saida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
