# Frente quantizações IQ1_S/IQ1_M — relatório (2026-12-23)

Árvore: cópia isolada em `frentes-motor/iq1/` (de `trabalho-beta`,
sem `build/`, sem `models/`, sem `.git`). `trabalho-beta`, a árvore
principal e o original **não** foram editados. Nada publicado.
Patch da frente: `../iq1.patch` (diff contra `trabalho-beta`,
aplicável com `patch -p1` dentro da árvore; verificado que
reproduz esta cópia exatamente).

## O que faltava

IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS e IQ3_S já tinham dequantização
(frente anterior, `RELATORIO-QUANT-IQ.md`). Restavam **IQ1_S** e
**IQ1_M**: reconhecidos, com tamanho de bloco certo (50/56 bytes por
256 valores), mas recusados no carregamento porque a grade
`iq1s_grid` (2048 linhas) não tinha sido importada/verificada.

## O que foi implementado

Dequantização completa de **IQ1_S e IQ1_M**, no mesmo contrato das
outras funções de `src/quant.cpp` (super-bloco de 256, cauda `n` não
múltiplo sem escrever além de `n`). Os dois tipos compartilham a
grade ternária `iq1s_grid` (2048 linhas × 8 valores 0/+1/−1) e a
fórmula `y = escala * (grade + delta)`, com `delta = ±0,125` e
escala local ímpar `d * (2t + 1)`, `t` de 0 a 7:

- **IQ1_S (50 B, 1,5625 bpw):** `d` fp16 + `qs[32]` (byte baixo do
  índice de cada lane) + `qh[8]` u16, um por grupo de 32 valores:
  bits `3l..3l+2` = bits altos do índice da lane `l`, bits 12..14 =
  `t` do grupo, bit 15 = sinal do delta do grupo.
- **IQ1_M (56 B, 1,75 bpw):** `qs[32]` + `qh[16]` (um nibble por
  lane: 3 bits altos do índice + bit do delta, por lane) +
  `scales[4]` u16. Não há campo `d` próprio: os nibbles altos das
  4 palavras de escala remontam os bits do `d` fp16 do bloco, e os
  12 bits baixos de cada palavra guardam quatro `t` de 3 bits (um
  por par de lanes = 16 valores).

Todo o despacho já era via `get_dequant()`; os caminhos rápidos
(fastmm/sdot/GPU) são opt-in por tipo, então IQ1_S/IQ1_M caem no
fallback de dequantização sem tocar em backend nenhum. Com isso,
**todos os tipos IQ com grade do ggml têm dequantização no luna**;
só restam sem suporte as variantes de GPU (Q4_0_4_4/4_8/8_8) e os
tipos removidos (Q4_2/Q4_3), recusados com motivo em pt-BR.

Arquivos alterados (7 + este relatório):

- `src/iq_codebooks.h`: grade `iq1s_grid` em forma compactada
  (4096 bytes em `.rodata`; as seis grades somam 9 KiB, contra
  ~42 KiB das tabelas uint64/uint32 do ggml), proveniência,
  âncoras, SHA-256 e licença no cabeçalho.
- `src/quant.cpp`: layouts `block_iq1_s`/`block_iq1_m` com
  `static_assert` de tamanho, `dequant_iq1_s`/`dequant_iq1_m`,
  registro na tabela de tipos, remoção do motivo de recusa do IQ1.
- `include/luna/quant.h`: 2 declarações novas.
- `tests/teste_unidade.cpp`: vetores calculados à mão por tipo
  (linha 0/1/256 da grade, delta por grupo no S e por lane no M,
  escala ímpar por grupo/par de lanes, bits altos de índice,
  `d` espalhado no M incluindo `d=2`, cauda com sentinela), blocos
  pseudoaleatórios com teto teórico `15 * 1,125` (no M, com os
  nibbles do `d` fixados em 1,0 e os `t` aleatórios), invariantes
  da grade e atualização da seção "sem suporte".
- `tools/verificar_codebooks_iq.py`: passa a verificar as 6 grades
  (com asserts de linhas distintas e ordem estrita, e SHA-256 de
  cada grade compactada).
- `tools/gerar_gguf_teste.py`: IQ1_M passa a gerar bloco com
  `d=1,0` de verdade (nibbles altos das palavras de escala), e a
  lista de tipos sem suporte da docstring foi corrigida.
- `README.md`: tabela de tipos atualizada (estava desatualizada
  até para IQ2/IQ3).

Não atualizado de propósito: `MELHORIAS.md` §8 e
`RELATORIO-QUANT-IQ.md` são registro histórico das frentes
anteriores e continuam dizendo que IQ1 (e, no MELHORIAS, IQ2/IQ3)
não tem suporte. Quem integrar decide como consolidar.

## Fonte, licenças e verificação da transcrição

Grades, layouts e fórmulas são do ggml (`ggml/src/ggml-common.h`:
`iq1s_grid`, `block_iq1_s`, `block_iq1_m`; `ggml/src/ggml-quants.c`:
`dequantize_row_iq1_s`, `dequantize_row_iq1_m`), na forma compactada
sem perda publicada pela especificação ONNX *DequantizePacked
decoding specification* (ONNX 1.25.0,
https://onnx.ai/onnx/repo-docs/DequantizePacked.html), que fixa a
origem no GGML `da8e2a54b919557b816b1c2beb432ccb766f7ce0` e declara
validar cada grade contra o `ggml-common.h` desse commit e os
algoritmos contra os decodificadores C do ggml.

**Licença:** o material derivado do ggml (a grade, os layouts e as
fórmulas) é MIT — Copyright (c) 2023-2026 The ggml authors. O aviso
completo já estava no cabeçalho de `src/iq_codebooks.h` (frente
IQ2/IQ3) e foi mantido, agora cobrindo também a `iq1s_grid`; ele
precisa acompanhar qualquer cópia/publicação desse arquivo. A forma
compactada e a descrição dos algoritmos vieram da especificação
ONNX citada acima (documentação pública do projeto ONNX); nenhuma
dependência nova foi adicionada e nenhum código de terceiros foi
copiado — as funções foram escritas no estilo do `quant.cpp`
existente a partir das fórmulas da especificação. O restante do
luna não muda de licença por esta frente.

Verificação aplicada à grade transcrita (suíte + script):

- tamanho exato: 4096 bytes, 2048 linhas × 8 valores;
- nenhum dos 16384 campos de 2 bits vale 3 (a lista de valores só
  tem 3 entradas: 0, +1, −1) — contagem final: 6649 zeros, 4860
  `+1`, 4875 `−1`;
- **todas as 2048 linhas distintas e estritamente ordenadas pela
  tupla invertida**, a mesma propriedade das outras grades do ggml;
- âncoras conferidas à mão: linha 0 = (−1,…,−1), linha 1 =
  (1,−1,…,−1), linha 256 = (−1,0,1,0,1,−1,0,−1), linha 1024 =
  (0,1,−1,0,0,0,0,0), última = (1,…,1);
- SHA-256 dos 4096 bytes compactados:
  `98d8a8c5e7d39326bae347e03fbfa3f6b919da695174a7211ca17656ca4d766e`.

A rede de invariantes funcionou na prática: a primeira transcrição
tinha um dígito trocado (`9` por `6` na linha 1577 da grade), que
criou uma linha duplicada e quebrou a ordem estrita; foi localizado
pelo invariante, conferido de novo na fonte e corrigido. Mesmo
assim, a recomendação da frente IQ2/IQ3 continua valendo: antes de
promover, um diff mecânico das 6 grades contra o `ggml-common.h`
upstream fecha a verificação a 100%.

## Medição

- Build Release (`-DLUNA_BUILD_TESTS=ON`) + `luna_testes`:
  **1804 verificações ok, todos os testes passaram** (exit 0).
- Verificação cruzada independente (harness fora da árvore, só
  `quant.cpp`): implementação de referência em Python das fórmulas
  da especificação contra o C++, **204 casos bit a bit idênticos** —
  64 blocos IQ1_S aleatórios, os mesmos 64 convertidos para IQ1_M
  (a conversão S→M é exata: mesmos índices, escala/delta do grupo
  repetidos nos campos mais finos do M), 64 blocos IQ1_M aleatórios
  e caudas `n` = 1/7/10/255/257/700 nos dois tipos, com sentinela
  além de `n`. Repetido com ASan+UBSan: limpo.
- Ponta a ponta sintético: GGUF MiniGPT gerado com
  `tools/gerar_gguf_teste.py --tipo IQ1_S` e `--tipo IQ1_M`
  (77 tensores): `luna validate` OK nos dois (0 tensores sem
  suporte) e `luna run --max 8` gera nos dois, com a mesma saída
  (esperado: blocos zerados equivalentes, pesos −0,875). Modelo sem
  treino — a saída não tem sentido, como nos outros tipos.
- Throughput de dequantização: a VM estava disputada por outras
  frentes em paralelo (o mesmo bench variou 2× entre repetições, e
  o IQ3_S mediu ~25× abaixo do número da frente anterior), então
  número absoluto daqui não vale. Na mesma rodada, IQ1_S/IQ1_M
  ficaram na mesma ordem do IQ4_XS e acima do IQ3_S — ou seja, o
  fallback não é o gargalo óbvio; medir de novo numa VM quieta (e
  no A32) se um modelo IQ1 virar o principal.

## Limites honestos

- **Nenhum modelo GGUF real IQ1_S/IQ1_M foi rodado** (não há um
  nesta frente; são tipos raros, de modelos muito grandes). A
  correção está provada por vetores calculados à mão, invariantes
  da grade, referência Python bit a bit e GGUF sintético ponta a
  ponta — não por geração de um modelo treinado. Antes de
  promover, rodar um IQ1_S/IQ1_M pequeno de verdade e comparar a
  saída com o llama.cpp.
- Quantização (float → IQ1) não foi implementada; só
  dequantização, como o resto do `quant.cpp`.
- Sem caminho rápido (sdot/GPU/fastmm) para IQ1_S/IQ1_M.
- A grade foi transcrita da especificação ONNX, não de um clone do
  llama.cpp (não há um utilizável nesta frente); ver a
  recomendação de diff mecânico acima.
