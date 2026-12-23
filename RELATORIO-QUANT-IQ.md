# Frente quantizações IQ — relatório (2026-12-23)

Árvore: cópia própria em `frentes-llama/quant/` (de `trabalho-beta`,
sem `build/` e sem `models/`). `trabalho-beta` e o original **não**
foram editados. Nada publicado.

## O que já existia

IQ4_NL e IQ4_XS já tinham dequantização (tabela de 16 valores, sem
grade). Faltavam os 7 tipos com grade: IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S, IQ1_S, IQ1_M — reconhecidos, com tamanho de bloco
certo, mas recusados no carregamento com motivo em pt-BR.

## O que foi implementado (5 dos 7)

Dequantização completa de **IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS e IQ3_S**
(super-bloco de 256 valores, cauda `n` não múltiplo sem escrever além
de `n`, mesmo contrato das outras funções de `src/quant.cpp`).
Isso destrava na prática os mixes comuns do llama.cpp: IQ3_M
(IQ3_S+IQ4_XS), IQ3_XS (IQ3_XXS), IQ2_M (IQ2_S+IQ2_XS+IQ4_XS),
IQ2_XXS/XS/S e IQ3_S puros. Todo o despacho já era via
`get_dequant()`; os caminhos rápidos (fastmm/sdot/GPU) são opt-in por
tipo, então os tipos novos caem no fallback de dequantização sem
tocar em backend nenhum.

Arquivos (patch em `../quant-iq23.patch`):

- `src/iq_codebooks.h` (novo): as 5 grades em forma compactada
  (5 KiB em `.rodata`, decodificadas dos literais hexadecimais em
  tempo de compilação; as tabelas uint64/uint32 do ggml somariam
  ~26 KiB), com proveniência e licença MIT do ggml no cabeçalho.
- `src/quant.cpp`: layouts de bloco com `static_assert` de tamanho,
  as 5 funções `dequant_iq*`, registro na tabela de tipos e motivo
  de recusa atualizado (só IQ1 continua recusado).
- `include/luna/quant.h`: 5 declarações novas.
- `tests/teste_unidade.cpp`: vetores calculados à mão por tipo
  (índice de grade, sinais explícitos, sinais com paridade, escala
  local de grupo/lane, bit alto de índice, cauda), blocos
  pseudoaleatórios com teto teórico, invariantes das grades e
  atualização da seção "sem suporte".
- `tools/verificar_codebooks_iq.py` (novo): o mesmo invariante das
  grades, rodável fora da suíte.

## Fonte das tabelas (citável) e verificação da transcrição

Grades e fórmulas são do ggml (`ggml/src/ggml-common.h`:
`iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`,
`iq3s_grid`; `ggml/src/ggml-quants.c`: `dequantize_row_iq*`), na
forma compactada sem perda publicada pela especificação ONNX
*DequantizePacked decoding specification* (ONNX 1.25.0,
https://onnx.ai/onnx/repo-docs/DequantizePacked.html), que fixa a
origem no GGML `da8e2a54b919557b816b1c2beb432ccb766f7ce0` e declara
validar cada grade contra o `ggml-common.h` desse commit e os
algoritmos contra os decodificadores C do ggml. Licença MIT dos
autores do ggml incluída em `src/iq_codebooks.h`.

As tabelas foram transcritas dessa especificação (não há clone do
llama.cpp utilizável nesta frente). Verificação aplicada, na suíte e
no script: tamanhos exatos, todos os campos dentro da lista de
valores, **todas as linhas distintas e cada grade estritamente
ordenada pela tupla invertida** — propriedade das grades do ggml que
um dígito hexadecimal trocado quase certamente quebraria. Âncoras
conferidas à mão: linha 0 e linha 1 de cada grade, `iq3s_grid[256] =
(7,5,9,5)`, `iq2s_grid[256] = (25,25,25,25,25,8,25,8)`.
Recomendação ao integrar: um diff mecânico das 5 grades contra o
`ggml-common.h` upstream fecha a verificação a 100%; os invariantes
acima são a rede de segurança permanente.

## O que NÃO foi feito: IQ1_S / IQ1_M

Continuam recusados com motivo (atualizado para citar a
`iq1s_grid`). A grade do IQ1 é a maior (2048 linhas × 8, 4 KiB
compactada), é a única sem o invariante de ordenação conferido aqui
e os tipos são raros (1,56/1,75 bpw, modelos muito grandes). As
fórmulas já estão mapeadas na mesma especificação (escala ímpar
`d*(2t+1)`, deslocamento ±0,125, e no IQ1_M a escala fp16 espalhada
nos nibbles altos das palavras de escala); falta importar a grade
com a mesma verificação. É o próximo passo natural desta frente.

## Medição

- Build Release + `luna_testes`: **1479 verificações ok, todos os
  testes passaram** (exit 0).
- Harness ASan+UBSan só do `quant.cpp` (5 tipos, 3 blocos
  pseudoaleatórios, `n` = 1/7/255/256/700/768, sentinela além de
  `n`): limpo, sem escrita além da cauda.
- Throughput de dequantização (VM, -O3, 1 thread): IQ3_S ≈ 592
  Mval/s, IQ2_XS ≈ 571 Mval/s, contra IQ4_XS ≈ 1109 e Q4_K ≈ 1019
  Mval/s. Ou seja, ~metade do IQ4_XS: aceitável para o fallback,
  mas é o custo a olhar se um modelo IQ2/IQ3 virar o principal no
  A32. Otimização futura óbvia: expandir as grades para tabelas
  int8 (~26 KiB) ou kernel de dot direto tipo sdot; não feito aqui.

## Limites honestos

- **Nenhum modelo GGUF real IQ2/IQ3 foi rodado** (não há um nesta
  frente): a correção está provada por vetores calculados à mão a
  partir das fórmulas/grades da fonte citada + invariantes, não por
  geração de texto. Antes de promover, rodar um IQ3_M/IQ2_M pequeno
  de verdade e comparar a saída com o llama.cpp.
- Quantização (float → IQ) não foi implementada; só dequantização,
  como o resto do `quant.cpp`.
- Sem caminho rápido (sdot/GPU) para os tipos novos.
