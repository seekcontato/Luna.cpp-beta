# Performance — KV f16 no qwen2/llama + chunk de prefill até 128 (frente performance, 2026-12-23)

Cópia isolada de `trabalho-beta` em `frentes-continuacao/performance/arvore/`
(base pristine ao lado, em `base/`, pra gerar o patch). **Nada publicado;
original `seekcontato/Luna.cpp` e a árvore principal intocados.**

Escolha da fatia (maior retorno / menor risco dos próximos degraus
registrados): KV f16 no qwen2 (era o único backend "grande" ainda em
f32 com alocação cheia; qwen3 já tinha) + chunk de prefill configurável
até 128 + conversão f16 vetorizada que os dois usam. Kernel Q5_0/Q8_0
multi-acumulador sdot ficou pra próxima: é o degrau de maior risco
(precisa de A32 pra provar ganho; na VM x86 nem o caminho sdot roda).

## O que entrou

1. **KV f16 + sob demanda no qwen2/llama** (`qwen2.h`, `qwen2_backend.cpp`):
   troca o `vector<float>` cheio `[camadas][2048][kv_dim*2]` alocado e
   zerado no load pelo componente `KvCache` (blocos de 128 posições,
   f16 padrão, `LUNA_KV_F16=0` = f32), igual ao qwen3.
   - Qwen2.5-0.5B: teto 48 MiB f32 → 24 MiB f16; conversa de 300 tokens
     aloca **4,5 MiB** (antes: 48 MiB sempre, desde o start).
   - Llama 3B (28 camadas, kv_dim 1024): teto ~448 MiB f32 → 224 MiB
     f16, e só conforme a conversa cresce.
   - `reset()` vira rollback da marca d'água (não zera nada).
2. **Atenção agrupada por cabeça de KV** (decode e lote, mesmo código):
   as `kv_per` cabeças de query do grupo leem a mesma linha K/V, então
   ela é carregada/convertida **1×**, não `kv_per`× (7× no 0.5B). Sem
   isso o f16 sairia mais caro que o f32 no decode longo. A aritmética
   por cabeça é a antiga (dot×scale, `softmax_simd`, axpy em t
   crescente): em `LUNA_KV_F16=0` o resultado é **bit a bit** o do
   caminho antigo (provado abaixo); em f16 só muda o arredondamento
   dos valores guardados, como já acontecia no qwen3.
3. **Chunk de prefill até 128** (`backend.h::prefill_batch_cap()`,
   fonte única pra engine + qwen2/llama + qwen3): padrão continua
   **32**; `LUNA_BATCH=64/128` sobe o teto. Os buffers de lote são
   dimensionados pelo cap **no load**, então quem não pede lote maior
   não paga RAM (~2,7 MiB a cada +32 tokens de buffer no 0.5B;
   128 = ~10,6 MiB de buffers). Antes cada um parseava o env por conta
   e todos travavam em 32.
4. **Conversão f16↔f32 vetorizada no `KvCache`** (`kv_cache.h`): NEON
   `fcvtl/fcvtn` no AArch64 (base da arquitetura, Helio G80 incluído),
   F16C com despacho em runtime no x86, escalar de reserva. Beneficia
   qwen3 também. Equivalência com o escalar: exata em finito/inf/
   subnormal/zero-com-sinal e empates RNE (teste novo); só payload de
   NaN pode diferir (K/V NaN já seria modelo quebrado).
5. Ferramentas: `tools/bench_prefill_kv.cpp` (prefill/decode e2e com
   hash de logits/ids + micro do KV) e `tools/comparar_llama_cpp.sh`
   (gap vs llama.cpp, ver abaixo). Ajuda do `main.cpp` e README
   atualizados (`LUNA_BATCH` teto 128; `LUNA_KV_F16` vale qwen2/llama).

## Equivalência (medido, modelo sintético nas formas do Qwen2.5-0.5B)

Sem modelo real na VM: gerador próprio (24 camadas, H=896, 14/2 heads,
FF=4864, Q5_0/Q6_K/Q8_0, vocab reduzido 260 — LM head minúsculo vs o
real; pesos aleatórios, não treinado). Prefill de 200 ids, logits
finais comparados contra o binário **antigo** (base pristine):

| caminho | max \|Δlogit\| vs antigo | argmax |
|---|---|---|
| novo `LUNA_KV_F16=0` | **0 (bit a bit, hash igual)** | igual |
| novo f32 + `LUNA_BATCH=128` | **0 (bit a bit)** | igual |
| novo f16 (padrão) | 1,39 (média 0,35; logits na faixa ±24) | igual |
| novo f16 + batch 128 / batch 1 | idêntico ao f16 batch 32 (hash igual) | igual |

Decode greedy 32 tokens após ctx=256: ids do novo-f32 **idênticos**
aos do antigo (hash igual nas 3 rodadas); os do f16 divergem no
sintético — esperado: rede aleatória sem redundância treinada amplifica
o arredondamento f16 (Δlogit acima é grande justamente por isso).
**Não** é medida de qualidade no modelo real; o qwen3 já roda f16 por
padrão em produção com o mesmo arredondamento. Conferência no A32 com
modelo real: comandos no fim (greedy f16 × f32).
`luna verify` Δ=0 em llama/qwen3 sintéticos com batch 1/7/32/128,
inclusive texto de 564 tokens (split acima do cap).

Testes: `luna_testes` **2288 ok, 0 falhas** (2272 da base + 16 novos:
parse do cap; conversão vetorizada == escalar bit a bit). Build
AddressSanitizer + `verify` texto longo com `LUNA_BATCH=128` limpo nos
sintéticos llama e qwen3 (o histórico de estouro de heap com
`LUNA_BATCH` > 32 era exatamente aqui).

## Medição (VM compartilhada, load ~2 — NÃO prevê o A32)

Só vale A/B intercalado; tok/s absoluto daqui não é número do aparelho
(x86 sem sdot, kernel portátil, outras frentes disputando CPU).

Prefill 256 tokens, threads=4, 3 rodadas intercaladas (processos
alternados), hash de logits idêntico nos três chunks:

| LUNA_BATCH | tok/s por rodada | mediana |
|---|---|---|
| 32 | 8,00 / 8,06 / 8,15 | 8,06 |
| 64 | 9,06 / 8,15 / 7,81 | 8,15 |
| 128 | 8,71 / 9,41 / 10,35 | **9,41** |

128 venceu as 3 rodadas contra 32 (razões pareadas 1,09×/1,17×/1,27×,
mediana 1,17×); 64 ficou no ruído (mediana pareada 1,01×). Leitura
honesta: direção a favor do chunk maior em prompt longo, magnitude
**não** é promessa pro A32 (cache menor lá pode mudar o ótimo — por
isso o padrão continua 32 e o 128 é opt-in até medir no aparelho).
O ganho estimado registrado antes (+30–100%) não se confirmou nesta
VM; o medido aqui é ~+17% mediano pareado, com ruído alto.

Decode ctx=256, 32 tokens greedy, threads=4, intercalado:

| caminho | tok/s por rodada | mediana |
|---|---|---|
| antigo (f32 cheio) | 2,25 / 2,32 / 2,32 | 2,32 |
| novo f32 agrupado | 2,59 / 2,21 / 2,88 | 2,59 |
| novo f16 agrupado | 2,17 / 3,02 / 2,35 | 2,35 |

Ruído maior que o efeito (razões pareadas contra o antigo variam de
0,95× a 1,30×): **inconclusivo pra velocidade, sem regressão
detectável** — o ganho certo desta fatia no decode é RAM/start, não
tok/s prometido. Quem decide é o A32 (comandos abaixo).

Micro do KV (dims do 0.5B, leitura K+V serial de 1 token de decode,
só carregar/converter, sem dot/axpy): agrupado f16 0,73 ms/token em
ctx=512 contra 4,96 ms se convertesse por cabeça de query (6,8×) —
é o custo que o agrupamento evita. Agrupado f32: 0,42 ms (memcpy);
o f16 agrupado continua ~1,7× o f32 agrupado nesta varredura serial,
mas em troca de metade da RAM e sem os 48 MiB zerados no start; no
decode real a atenção roda em paralelo e o matmul domina. Bytes:
300 posições = 4,5 MiB f16 (cap 384) contra 48 MiB fixos do caminho
antigo; teto cheio 24 MiB contra 48 MiB.

## Gap vs llama.cpp: continua NÃO medido

Não há binário nem fonte do llama.cpp na VM, e baixar/compilar o
projeto inteiro só pra isso não coube nesta frente sem virar outra
frente. Não invento tok/s nem paridade. Ficou pronto
`tools/comparar_llama_cpp.sh <modelo> <llama-bench> [threads]`:
3 rodadas intercaladas, pp=512/tg=64 nos dois, mesmo modelo/threads,
mediana de cada lado (ressalvas de método no cabeçalho do script; o
parse da saída do llama-bench não foi conferido contra binário real).

## Limites honestos

- f16 é o novo padrão no qwen2/llama: muda os números (arredondamento),
  como já mudava no qwen3. `LUNA_KV_F16=0` volta ao bit-idêntico antigo.
- Chunk 128 é opt-in; padrão 32 até o A32 dizer o ótimo. Buffers de
  lote crescem com o cap pedido (conta acima).
- Atenção do decode agora paraleliza por cabeça KV (2 tarefas no 0.5B
  com ctx≥96, antes 14 por cabeça de query): menos paralelismo na
  atenção, em troca de 7× menos conversão/cópia. Se o A32 mostrar
  regressão em ctx longo com 4 threads, o degrau seguinte é partir o
  eixo t (softmax online) — muda a aritmética, precisa de Δ medido.
- gpt2/lfm2/lfm3 continuam KV f32 alocação cheia (fases próprias).
- NEON f16 não foi executado (VM é x86; caminho F16C foi). O código
  NEON é `fcvtl/fcvtn` direto, mas só o A32 confirma compilação/ganho.
- Sintético tem vocab 260: decode aqui não tem o custo do LM head real
  (~145 MB/token no 0.5B), então a fatia da atenção/KV no decode está
  **superestimada** vs o modelo real.

## Medir no A32 (Sergio, Termux, um comando por bloco)

Compilar e conferir equivalência no modelo real:

```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
```

```
cmake --build build -j4
```

```
./build/luna_testes | tail -3
```

```
LUNA_KV_F16=0 ./build/luna verify <modelo>
```

```
./build/luna verify <modelo>
```

Chunk de prefill e threads (repetir 3× cada, comparar a mediana do
`prefill(lote)` e do `decode`; alternar a ordem entre repetições):

```
LUNA_THREADS=2 ./build/luna bench <modelo>
```

```
LUNA_THREADS=2 LUNA_BATCH=64 ./build/luna bench <modelo>
```

```
LUNA_THREADS=2 LUNA_BATCH=128 ./build/luna bench <modelo>
```

```
LUNA_THREADS=3 LUNA_BATCH=128 ./build/luna bench <modelo>
```

```
LUNA_THREADS=4 LUNA_BATCH=128 ./build/luna bench <modelo>
```

KV f16 × f32 e fusão ligada/desligada (mediana do `decode`):

```
LUNA_THREADS=4 ./build/luna bench <modelo>
```

```
LUNA_THREADS=4 LUNA_KV_F16=0 ./build/luna bench <modelo>
```

```
LUNA_THREADS=4 LUNA_NO_FUSE=1 ./build/luna bench <modelo>
```

Greedy f16 × f32 no modelo real (o texto tem que sair igual ou quase;
se divergir cedo, me manda as duas saídas):

```
./build/luna run <modelo> "Explique recursao em uma frase." --max 32
```

```
LUNA_KV_F16=0 ./build/luna run <modelo> "Explique recursao em uma frase." --max 32
```

Nota: o `luna bench` usa prompt curto — ele mede bem decode e mal o
chunk (prompt curto nem enche 32). Pra chunk em prompt longo no A32,
o caminho é compilar o `tools/bench_prefill_kv.cpp` (comando no
cabeçalho dele) e rodar `prefill <modelo> 512 3` com
`LUNA_BATCH=32/64/128` alternando.

## Próximo degrau

1. A32 decide: padrão do chunk (32→64/128?) e f16 confirmado no greedy real.
2. Kernel Q5_0/Q8_0 multi-acumulador sdot (estimado +10–25% decode,
   não medido) — precisa do A32 no loop.
3. KV f16 no gpt2 (MHA, simples) e lfm2/lfm3; SwiGLU vetorizado
   (exp escalar por elemento hoje, decode e lote).
4. Gap vs llama.cpp com o script, no A32 ou numa VM com o binário.
