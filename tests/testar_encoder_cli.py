#!/usr/bin/env python3
"""CLI do encoder visual: `luna encoder extrair` + describe universal.

Uso: python3 tests/testar_encoder_cli.py build/luna

7 checagens. O mmproj e SINTETICO (torre minima, pesos zerados,
mesmo formato do escreve_mmproj_minimo de tests/teste_unidade.cpp)
— nao prova extracao de mmproj real. Na integracao do projetor
global a extracao e a de verdade (frente encoder): grava o
luna-encoder e imprime o resumo; o desfecho de stub honesto so
vale p/ build sem a frente, e o teste cobra que nenhum dos dois
finja sucesso. O describe e o da frente rota (avaliar_projetor
depois de carregar o modelo, com descoberta nas pastas e mmproj
portador): aqui cobra-se sintaxe aceita + recusa honesta sem
responder cego; a decisao de rota em si e coberta, com modelo
sintetico, por tests/teste_visao_sinal.cpp.
"""
import hashlib
import os
import struct
import subprocess
import sys
import tempfile

falhas = 0
total = 0


def checa(cond, msg):
    global falhas, total
    total += 1
    print(("ok  " if cond else "FALHOU ") + msg)
    if not cond:
        falhas += 1


def escreve_mmproj_minimo(caminho):
    """GGUF clip minimo valido p/ load_mmproj: 2 camadas, hidden 64,
    patch 4, imagem 16, projetor lfm2, pesos F32 zerados."""
    emb, patch, img, proj = 64, 4, 16, 64
    tens = [("v.patch_embd.weight", [patch, patch, 3, emb]),
            ("v.patch_embd.bias", [emb]),
            ("v.position_embd.weight", [emb, (img // patch) ** 2])]
    for i in range(2):
        p = f"v.blk.{i}."
        tens += [(p + "attn_q.weight", [64, 64]),
                 (p + "attn_k.weight", [64, 64]),
                 (p + "attn_v.weight", [64, 64]),
                 (p + "attn_out.weight", [64, 64]),
                 (p + "ln1.weight", [64]),
                 (p + "ln2.weight", [64]),
                 (p + "ffn_up.weight", [64, 128]),
                 (p + "ffn_down.weight", [128, 64])]
    tens += [("v.post_ln.weight", [emb]),
             ("mm.input_norm.weight", [emb * 4]),
             ("mm.1.weight", [256, 128]),
             ("mm.1.bias", [128]),
             ("mm.2.weight", [128, proj]),
             ("mm.2.bias", [proj])]

    def s(txt):
        b = txt.encode()
        return struct.pack("<Q", len(b)) + b

    meta = b""
    meta += s("general.architecture") + struct.pack("<I", 8) + s("clip")
    meta += s("general.name") + struct.pack("<I", 8) + s("mmproj-teste")
    meta += s("clip.projector_type") + struct.pack("<I", 8) + s("lfm2")
    for k, v in [("clip.has_vision_encoder", 1), ("clip.has_text_encoder", 0),
                 ("clip.use_gelu", 1)]:
        meta += s(k) + struct.pack("<IB", 7, v)
    for k, v in [("clip.vision.block_count", 2),
                 ("clip.vision.embedding_length", emb),
                 ("clip.vision.feed_forward_length", 128),
                 ("clip.vision.attention.head_count", 2),
                 ("clip.vision.patch_size", patch),
                 ("clip.vision.image_size", img),
                 ("clip.vision.projection_dim", proj),
                 ("clip.vision.projector.scale_factor", 2)]:
        meta += s(k) + struct.pack("<II", 4, v)
    meta += s("clip.vision.attention.layer_norm_epsilon") \
        + struct.pack("<If", 6, 1e-5)
    for k in ("clip.vision.image_mean", "clip.vision.image_std"):
        meta += s(k) + struct.pack("<IIQ", 9, 6, 3) \
            + struct.pack("<fff", 0.5, 0.5, 0.5)
    for k, v in [("clip.vision.preproc_min_tiles", 2),
                 ("clip.vision.preproc_max_tiles", 10),
                 ("clip.vision.preproc_tile_size", 512)]:
        meta += s(k) + struct.pack("<II", 4, v)
    meta += s("clip.vision.preproc_max_pixels_tolerance") \
        + struct.pack("<If", 6, 2.0)
    for k, v in [("clip.vision.image_min_pixels", 4096),
                 ("clip.vision.image_max_pixels", 16384)]:
        meta += s(k) + struct.pack("<II", 4, v)

    offs, off = [], 0
    for _, dims in tens:
        n = 1
        for d in dims:
            n *= d
        off = (off + 31) // 32 * 32
        offs.append(off)
        off += 4 * n
    corpo = b"GGUF" + struct.pack("<IQQ", 3, len(tens), 23) + meta
    for (nome, dims), o in zip(tens, offs):
        corpo += s(nome) + struct.pack("<I", len(dims))
        for d in dims:
            corpo += struct.pack("<Q", d)
        corpo += struct.pack("<IQ", 0, o)  # F32
    corpo += b"\0" * ((32 - len(corpo) % 32) % 32)
    dados = bytearray(corpo)
    for (_, dims), o in zip(tens, offs):
        n = 1
        for d in dims:
            n *= d
        alvo = len(corpo) + o
        dados += b"\0" * (alvo - len(dados))
        dados += b"\0" * (4 * n)
    with open(caminho, "wb") as f:
        f.write(dados)


def main():
    binario = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "build/luna")
    with tempfile.TemporaryDirectory() as tmp:
        modelos = os.path.join(tmp, "Modelos")
        os.makedirs(modelos)
        mmproj = os.path.join(modelos, "mmproj-LFM-teste-Q8_0.gguf")
        escreve_mmproj_minimo(mmproj)
        hash_antes = hashlib.sha256(open(mmproj, "rb").read()).hexdigest()
        env = dict(os.environ, HOME=tmp, LUNA_MODELS_DIR=modelos)

        def roda(*args):
            r = subprocess.run([binario, *args], cwd=tmp, env=env,
                               capture_output=True, text=True, timeout=60)
            return r.returncode, r.stdout + r.stderr

        # 1) ajuda do encoder, pt-BR e completa
        rc, out = roda("encoder", "--help")
        checa(rc == 0 and "encoder extrair <mmproj.gguf> <saida.gguf>" in out
              and "--forcar" in out and "--encoder-visao" in out
              and "--projetor universal" in out and ".lproj" in out
              and "pastas de modelo" in out,
              "luna encoder --help explica extrair/--forcar/como usar")

        # 2) ajuda geral lista encoder + describe universal
        rc, out = roda("--help")
        checa(rc == 0 and "encoder extrair" in out
              and "--encoder-visao" in out and "--projetor universal" in out,
              "ajuda geral lista encoder extrair e describe universal")

        # 3) recusas de uso
        rc1, out1 = roda("encoder", "apagar", "x.gguf", "y.gguf")
        rc2, out2 = roda("encoder", "extrair", "so-entrada.gguf")
        rc3, out3 = roda("encoder", "extrair", "a.gguf", "b.gguf", "--magia")
        checa(rc1 != 0 and "desconhecido" in out1
              and rc2 != 0 and "uso:" in out2
              and rc3 != 0 and "desconhecida" in out3,
              "subcomando/falta de saida/opcao desconhecida recusam")

        # 4) resolve mmproj por nome parcial nas pastas de modelo
        saida = os.path.join(tmp, "luna-encoder-teste.gguf")
        rc, out = roda("encoder", "extrair", "mmproj-LFM-teste", saida)
        checa("nao achei" not in out
              and ((rc == 0 and os.path.getsize(saida) > 0)
                   or (rc == 2 and "nao integrada" in out
                       and not os.path.exists(saida))),
              "nome parcial resolve o mmproj nas pastas de modelo")

        # 5) recusas de arquivo (nada gravado por cima)
        nao_mmproj = os.path.join(tmp, "texto.gguf")
        open(nao_mmproj, "w").write("isto nao e um gguf")
        existente = os.path.join(tmp, "ja-existe.gguf")
        open(existente, "wb").write(b"conteudo anterior")
        saida2 = os.path.join(tmp, "outra-saida.gguf")
        rc1, out1 = roda("encoder", "extrair", "nao-existe-nada", saida2)
        rc2, out2 = roda("encoder", "extrair", nao_mmproj, saida2)
        rc3, out3 = roda("encoder", "extrair", mmproj, os.path.join(tmp, "saida.bin"))
        rc4, out4 = roda("encoder", "extrair", mmproj, existente)
        rc5, out5 = roda("encoder", "extrair", mmproj, mmproj, "--forcar")
        checa(rc1 != 0 and "nao achei" in out1
              and rc2 != 0 and "encoder extrair:" in out2
              and rc3 != 0 and ".gguf" in out3
              and rc4 != 0 and "--forcar" in out4
              and open(existente, "rb").read() == b"conteudo anterior"
              and rc5 != 0 and "proprio mmproj" in out5,
              "inexistente/nao-mmproj/saida sem .gguf/existente/sem sobrescrever entrada recusam")

        # 6) describe universal: sintaxe aceita, recusa honesta sem
        #    responder cego; valores errados recusam no parse
        enc = os.path.join(tmp, "enc.gguf")
        open(enc, "wb").write(b"luna-encoder de mentira p/ o parse")
        lproj = os.path.join(tmp, "par.lproj")
        open(lproj, "wb").write(b"lproj de mentira p/ o parse")
        foto = os.path.join(tmp, "foto.ppm")
        open(foto, "wb").write(b"P6\n2 2\n255\n" + b"\xff\x00\x00" * 4)
        rc, out = roda("describe", "-m", "modelo-qualquer",
                       "--encoder-visao", enc, "--projetor", "universal",
                       "--lproj", lproj, "--image", foto, "o que tem?")
        rc_b, out_b = roda("describe", "-m", "m", "--projetor", "magico",
                           "--image", foto, "oi")
        rc_c, out_c = roda("describe", "-m", "m", "--projetor", "universal",
                           "--image", foto, "oi")
        rc_d, out_d = roda("describe", "-m", "m", "--mmproj", "x.gguf",
                           "--encoder-visao", enc, "--image", foto, "oi")
        # Semantica integrada (frente rota): o describe carrega o
        # modelo ANTES de avaliar a rota (descoberta de .lproj/
        # encoder nas pastas + mmproj portador sao validos), entao
        # com modelo inexistente a recusa honesta e a do modelo —
        # o que nao pode e "opcao desconhecida" (sintaxe existe)
        # nem resposta gerada sem ver. --projetor invalido recusa
        # no parse, antes de qualquer carga.
        checa(rc != 0 and "desconhecida" not in out
              and rc_b != 0 and "invalido" in out_b
              and rc_c != 0 and "desconhecida" not in out_c
              and rc_d != 0 and "desconhecida" not in out_d,
              "describe universal aceita a sintaxe e recusa sem fingir que viu")

        # 7) desfecho da extracao valida: sucesso com resumo+como
        #    usar, OU stub honesto sem arquivo; mmproj intacto
        saida7 = os.path.join(tmp, "encoder-final.gguf")
        rc, out = roda("encoder", "extrair", mmproj, saida7)
        hash_depois = hashlib.sha256(open(mmproj, "rb").read()).hexdigest()
        if rc == 0:
            ok = (os.path.getsize(saida7) > 0
                  and "encoder extraido" in out
                  and "--encoder-visao" in out
                  and "--projetor universal" in out and ".lproj" in out)
            rotulo = "extracao grava luna-encoder com resumo e como usar"
        else:
            ok = (rc == 2 and "nao integrada" in out
                  and not os.path.exists(saida7))
            rotulo = "sem frente encoder, extracao recusa honesta sem criar arquivo"
        checa(ok and hash_antes == hash_depois, rotulo + "; mmproj intacto")

    print(f"encoder_cli: {total - falhas}/{total}")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
