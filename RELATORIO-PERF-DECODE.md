# Performance decode — fusão QKV / gate+up (frente perf-decode, 2026-12-23)

Cópia isolada de `trabalho-beta` em `frentes-motor/perf-decode/`.
Nada publicado; original `seekcontato/Luna.cpp` e a árvore principal
`trabalho-beta` intocados (diff final: 7 arquivos + 1 ferramenta de bench).

## O gargalo atacado

No decode (1 token), Q/K/V e gate/up compartilham a MESMA entrada `xb`,
mas o caminho antigo fazia por camada, em cada backend:

- **5× `quantize_q8` da mesma ativação** (3 no QKV + 2 no gate/up) —
  serial, com `lround` por elemento (H=896 no Qwen2.5-0.5B);
- **5× `parallel_for`** (acordar o pool + barreira), e K/V sozinhos têm
  só 128 linhas nesse modelo: a sincronização pesava comparável ao trabalho.

Total Qwen2.5-0.5B (24 camadas): 169 `parallel_for`/token
(7 matmuls/camada + LM head) e 7 quantizações/camada.
O prefill em lote já compartilhava a quantização; o decode, não.

## O que foi implementado

`matvec_fused_q8()` novo em `include/luna/fastmm.h` + `src/fastmm.cpp`:
recebe 2–3 itens `{saída, tensor, n_out}` com a mesma entrada, quantiza
**1×** e faz **1 `parallel_for`** sobre a soma das linhas. Cada linha
continua sendo o mesmo `row_dot_q8` com a mesma ativação quantizada →
**resultado bit a bit igual** ao caminho separado (não é aproximação).

- Ligado no decode de **qwen2 (inclui llama), qwen3 (só B=1), lfm2, lfm3**:
  QKV e gate/up. GPT-2 já tinha QKV num tensor só; prefill em lote
  inalterado (lá a sincronização já é amortizada).
- Ordem preservada: GPU (`gpu_matmul_multi`) primeiro; fusão CPU depois;
  se algum item não tiver kernel rápido (ex. F32/IQ), a fusão devolve
  `false` **sem escrever nada** e o backend refaz pelo caminho antigo.
- `LUNA_NO_FUSE=1` desliga (emergência e medição A/B no mesmo binário).
- Depois: 97 `parallel_for`/token e 4 quantizações/camada no 0.5B
  (−72 sincronizações e −64,5 mil `lround` por token).

**Repack descartado de propósito:** concatenar/interleavar os pesos no
load duplicaria o modelo na RAM (cópia própria + mmap) — ruim no A32
(4 GB). A fusão sem repack pega o ganho de sincronização/quantização
com **zero RAM extra**; o streaming de pesos é o mesmo.

## Equivalência e testes

- Novo `teste_matvec_fusao` (formas reais H=896, Q=896, KV=128, tipos
  mistos Q5_0+Q8_0 como o `attn_v` de metade das camadas do 0.5B):
  bit a bit igual ao separado; recusas (1 item, item F32) sem escrever.
- `luna_testes` completo: **1790 checks ok** (1782 + 8 novos), todos passam.
- Modelo real Qwen2.5-0.5B-Instruct-Q4_K_M: decode greedy de 32 tokens
  fundido × `LUNA_NO_FUSE=1` → **ids idênticos** (hash igual nos 6 runs);
  `luna verify` → max |dlogit| = 0, top-1 igual, OK.

## Medição (VM — ler com desconfiança)

A VM estava saturada pelas outras frentes (decode "absoluto" variou de
0,56 a 3,56 tok/s entre minutos no mesmo binário). Só vale A/B
intercalado; número absoluto daqui **não** prevê o A32.

Microbench intercalado (`tools/bench_fusao_decode.cpp micro`, formas e
tipos reais do 0.5B, pesos sintéticos residentes; razão separado/fundido,
mediana das rodadas / razão das somas):

| threads | QKV (896+128+128) | gate+up (4864+4864) |
|---|---|---|
| 1 | 0,96× / 0,93× (neutro, ruído) | 1,02× / 1,04× |
| 2 | 1,08× / 1,20× | 1,00× / 1,04× |
| 4 | 1,51× / 1,66× (ruído alto) | 1,21× / 1,35× (ruído alto) |

Leitura honesta: direção consistente a favor da fusão com ≥2 threads,
ganho maior no QKV (linhas pequenas) que no gate+up; com 1 thread é
neutro (só economiza quantização). As razões de 4 threads estão
infladas pelo ruído da VM — não usar como promessa.

Ponta a ponta (decode greedy 32 tokens, threads=2, 3 pares alternados
fundido × `LUNA_NO_FUSE=1`): fundido mais rápido em 2 de 3 pares
(+10%, +17%), 1 par perdido por ruído (−42%); soma dos tempos ≈ empate.
**Inconclusivo na VM** — o efeito esperado no decode total é de poucos
% (o LM head Q8_0, ~145 MB dos 380 MB lidos por token, não muda), menor
que o ruído desta máquina hoje.

## O que esperar no A32 (não medido)

- Ganho tende a ser maior que na VM em termos relativos de
  sincronização: acordar threads no Android/Termux custa mais, e o
  modelo pequeno (0.5B) tem matmuls curtos por camada. Mas é hipótese.
- Medir no aparelho, alternando, com o mesmo binário:

```
LUNA_THREADS=2 ./luna bench <modelo>
```

```
LUNA_THREADS=2 LUNA_NO_FUSE=1 ./luna bench <modelo>
```

(repetir 3× cada, comparar a mediana do `decode`; testar também
`LUNA_THREADS=4`.)

## Riscos / limites

- Buffers da ativação quantizada são `thread_local` da thread chamadora;
  os backends já não suportam chamadas simultâneas no mesmo objeto, o
  contrato não muda.
- Só pega onde todos os itens têm kernel rápido (Q4_K/Q6_K/Q5_0/Q8_0
  com n_in compatível). No 0.5B pega em todas as camadas; num modelo
  IQ/F16 cai no caminho antigo, sem regressão.
- Não ataca o maior custo do decode desse modelo (LM head) nem o
  SwiGLU serial (`exp` por elemento) — frentes futuras possíveis.
