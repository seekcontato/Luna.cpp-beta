# OTIMIZAÇÃO — baseline medido e gargalos (luna.cpp, beta local)

Frente de otimização medida. **Nenhum código existente foi editado** nesta
frente: só foram criados `tools/bench_otimizacao.sh` (medição reproduzível) e
este documento. Os números "depois" ficam para a integração de cada proposta
da §5, medidos com o mesmo script.

## 1. Como medir

```sh
tools/bench_otimizacao.sh                                   # padrão: REPS=3
REPS=3 THREADS_LIST="1 2 4" BATCH_LIST="1 4 8 32" LONGO=1 tools/bench_otimizacao.sh
LUNA_BIN=./build/luna MODELO=models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf tools/bench_otimizacao.sh
```

O script mede três coisas, sempre em processo novo por rodada (CSV em stdout,
mediana no fim, `loadavg1` por rodada pra denunciar contenção):

| Modo | Comando | O que mede |
|---|---|---|
| `carga` | `luna about <modelo>` | mmap + parse do GGUF + tokenizer + alocação do KV cache. **Não roda forward** — é o tempo de carregamento "a frio de cálculo", sem page-fault dos pesos. |
| `bench` | `luna bench <modelo>` | Prompt interno de 14 tokens: prefill 1×1, prefill em lote (`LUNA_BATCH`) e decode guloso de 16 tokens. |
| `longo` (opcional, `LONGO=1`) | `luna run <modelo> "<prompt ~138 tok>" --max 1 --temp 0` | Prefill real do chunk do usuário (146 tokens com os marcadores de chat), lido da linha `[inf] prefill …`. É o único modo em que `LUNA_BATCH` > 14 faz diferença. |

RAM pico: `/usr/bin/time -v` se existir; senão `python3` +
`resource.getrusage(RUSAGE_CHILDREN).ru_maxrss`; senão `n/d`.
`LUNA_GPU=0` por padrão (baseline CPU; a GPU/Mali já perdeu pra CPU no
celular — MELHORIAS.md §17).

## 2. Baseline medido (2026-12-15, nesta VM)

Ambiente: x86_64, 4 vCPU visíveis mas **quota de ~1,5 CPU** da célula,
AMD EPYC, AVX-512/VNNI disponíveis, 8 GB de RAM com outras frentes
compilando/rodando luna ao mesmo tempo (loadavg entre 0,2 e 7,3 durante a
matriz). Binário: cópia congelada do `build/luna` do início da medição
(md5 `0dd35825e4609a9c867cccfb4e93cf86`, Release `-O3 -funroll-loops`,
1.486.384 bytes) — congelada porque outra frente rebuildou o `build/luna`
no meio da matriz. Modelo: `models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
(397.808.192 bytes = 379,4 MiB). Cache de páginas quente (WARMUP=0; já havia
rodadas anteriores), `LUNA_GPU=0`, REPS=2 (mediana de 2 = média), LONGO_REPS=1.

> **Aviso honesto:** com quota de 1,5 CPU e contenção das outras frentes,
> estes tok/s são **ordem de grandeza e comparação relativa**, não o teto da
> máquina — e muito menos o do celular (histórico no MELHORIAS.md: decode
> ~6–8 tok/s, prefill em lote ~13 tok/s no Galaxy A32). A variação entre
> repetições da mesma configuração chegou a 2,5× (prefill 1×1 com
> threads=4: 3,02 e 1,21 tok/s). RAM pico e tempo de carga, ao contrário,
> foram estáveis. **Antes de integrar qualquer otimização, rodar o script no
> celular ocioso (REPS=3) e usar esse como baseline de verdade.**

### 2.1 Carregamento e RAM pico (estáveis)

| Medida | Valor |
|---|---|
| Carga (`about`, sem forward) | **1,01 s** (0,87 / 1,16 s), RAM pico **120,6 MB** |
| RAM pico no `bench`/`run` (forward rodando) | **485,0–485,7 MB** em todas as configurações |
| RAM pico por threads/batch | não muda (485 MB com threads 1, 2 e 4; batch 1–32) |

Leitura: 485 MB ≈ 379 MiB de pesos tocados via mmap + 48 MiB de KV cache
f32 (24 camadas × 2048 × 128 × 2 × 4 B) + tokenizer/metadados (~50 MB, ver
§4.6) + buffers de lote/logits. A carga sozinha já ocupa 121 MB sem tocar
nos pesos: KV cache zerado (48 MiB tocados na alocação) + cópias do
tokenizer.

### 2.2 Threads (batch=32, mediana de 2)

| LUNA_THREADS | prefill 1×1 | prefill lote | decode | parede do bench |
|---|---|---|---|---|
| 1 | 1,58 tok/s | 2,01 tok/s | **1,65 tok/s** | 26,8 s |
| 2 | 1,12 tok/s | 2,25 tok/s | 1,21 tok/s | 34,6 s |
| 4 | 2,12 tok/s | **3,52 tok/s** | 1,59 tok/s | 23,3 s |

Com quota de 1,5 CPU, threads > 1 não escalam aqui (o decode com 1 thread
empatou com 4). **Não concluir nada sobre threads pro celular a partir
desta tabela** — lá o padrão é 4 (big.LITTLE) e a medição tem que ser no
aparelho.

### 2.3 Batch (threads=4)

Bench interno (prompt de 14 tokens — batch ≥ 14 é um chunk só):

| LUNA_BATCH | prefill lote | decode |
|---|---|---|
| 1 | 1,45 tok/s | 1,25 tok/s |
| 4 | 3,39 tok/s | 2,42 tok/s¹ |
| 8 | 2,98 tok/s | 1,29 tok/s |
| 32 | 3,52 tok/s | 1,59 tok/s |

¹ decode não depende de batch; o 2,42 é ruído de contenção (loadavg 5,0 na
segunda repetição) — serve como termômetro do ruído desta VM.

Prefill longo real (146 tokens do usuário, 1 rodada cada, contenção alta):

| LUNA_BATCH | prefill longo | ganho vs batch=1 |
|---|---|---|
| 1 | 2,5 tok/s | 1,0× |
| 4 | 4,9 tok/s | 2,0× |
| 8 | 5,9 tok/s | 2,4× |
| 32 | **6,3 tok/s** | **2,5×** |

Mesmo com contenção, a curva de batch é monotônica e clara: o lote é a
maior alavanca de prefill que já existe, e 32 (o teto atual, `MAX_BATCH`)
ainda é o melhor ponto medido — testar 64 é proposta (§5.6).

### 2.4 Contas que enquadram o problema (Qwen2.5-0.5B)

Dimensões reais do arquivo (`luna inspect`/`dump`): 24 camadas, hidden 896,
14 heads Q / 2 KV, head_dim 64, FF 4864, vocab 151.936. Apesar do nome
Q4_K_M, os pesos são majoritariamente **Q5_0 e Q8_0**:

| Tipo | Onde | MiB lidos por token de decode |
|---|---|---|
| Q5_0 | gate/up/Q/O/K (todas as camadas) | 165,1 (44%) |
| Q8_0 | LM head (= token_embd amarrado) + 12× V | 139,3 (37%) — só o LM head: 137,9 |
| Q6_K | down de 12 camadas | 40,9 (11%) |
| Q4_K | down de 12 camadas | 28,1 (8%) |
| **Total** | | **373,4 MiB/token, 494 M MAC/token (1,26 MAC/byte)** |

Decode a 1,65 tok/s (1 thread, aqui) = 0,60 GiB/s de pesos e 0,82 GMAC/s:
**longe de saturar banda de memória** — nesta VM o decode é limitado por
cálculo (desempacotar quantização em escalar, §4.1), não por banda. No
celular a 8 tok/s seriam 2,9 GiB/s e 4,0 GMAC/s: provavelmente mistura dos
dois limites, o que torna kernel vetorizado a alavanca principal (§5.4).

## 3. Limites da medição atual (`luna bench`)

Achados no `cmd_bench` (src/main.cpp) que distorcem a leitura — corrigir é
pré-requisito pra medir otimização fina (§5.0):

1. **Prefill 1×1 inclui o LM head em todo token** (`forward()` com logits),
   enquanto o lote só calcula logits no último. O LM head é 37% dos bytes:
   a comparação "1×1 vs lote" exagera o ganho do lote. O mesmo desperdício
   existe no caminho real com `LUNA_BATCH=1` (`prefill()` no engine chama
   `forward()` token a token).
2. Prompt de 14 tokens e decode de 16: amostra curta, sem warmup interno —
   a primeira fase paga page-fault dos 379 MiB.
3. Decode do bench é argmax escalar sobre 151.936 logits e **não passa pelo
   sampler** — otimização de sampler (§5.2) não aparece no bench, só no chat.
4. Não mede carga, TTFT (tempo até o 1º token) nem RAM — o script cobre por
   fora, mas o ideal é o bench imprimir os três.

## 4. Gargalos no código (leitura)

### 4.1 Kernels de quantização: Q5_0 escalar e Q6_K sem caminho rápido
`src/fastmm.cpp`: o kernel Q5_0 (44% dos bytes!) desempacota bit a bit em
escalar (`lo`/`hi` com máscaras e shifts por elemento); no ARM, o caminho
sdot (`src/sdot.cpp`) monta `vals[32]` em escalar antes do `vdotq`. Q6_K
(11% dos bytes, down de metade das camadas) **não tem caminho sdot/NEON**:
`row_dot_q8` manda Q6_K sempre pro kernel portátil escalar, com `switch`
por grupo dentro do laço. Q4_K e Q8_0 estão bem servidos (sdot no ARM,
target_clones AVX2/AVX-512 no x86).

### 4.2 Sincronização e trabalho duplicado por token de decode
Por token: **169 chamadas a `parallel_for`** (Q,K,V,O,gate,up,down × 24 +
LM head), cada uma com mutex + `notify_all` + espera em condition variable
(`src/pool.cpp`). K e V têm só 128 linhas de saída e mesmo assim acordam o
pool inteiro (o limiar é `n_out < 64` linhas, não custo). O pool cria `n`
workers **e** a thread chamadora também trabalha (`remaining = n_ + 1`):
`LUNA_THREADS=4` = 5 threads executando. E a ativação é requantizada à toa:
Q, K e V quantizam o mesmo `xb_` (3×), gate e up também (2×) — o caminho em
lote já deduplica (`prequantized`), o decode não. São 246.656 elementos
quantizados por token onde 182.144 bastariam (−26%).

### 4.3 Funções escalares por token: exp e lround
- Sampler (`src/sampler.cpp`, padrão temp 0,5 / top_k 25): faz `exp` sobre
  os **151.936** logits, preenche `idx_` com iota e `partial_sort` sobre o
  vocab inteiro — tudo isso pra ficar com 25 candidatos. O engine ainda
  copia os logits (594 KiB) a cada token antes de amostrar.
- SwiGLU: 4.864 × 24 = **116.736 `exp` escalares** por token de decode; no
  prefill em lote é pior: `B × 116.736` em **uma thread só** (o laço de
  SwiGLU do `forward_chunk` é serial, assim como `quantize_act`, rmsnorm em
  lote e os residuais — só os matmuls e a atenção paralelizam).
- `quantize_q8` (`src/sdot.cpp`): `std::lround` escalar por elemento
  (246.656/token no decode; ~162 mil/token serial no prefill em lote).

Total: ~269 mil `exp` + ~247 mil `lround` escalares por token, fora os
matmuls.

### 4.4 KV cache f32 fixo de 2048 no Qwen2
`cfg_.max_seq_len = 2048` cravado e `kv_cache_.assign(..., 0.f)` zerando
48 MiB na carga, independente do `--ctx` pedido. O Qwen2 ignora
`LUNA_KV_F16` (só o Qwen3 tem KV f16). Com contexto cheio, a atenção relê
48 MiB de KV por token (+13% sobre os pesos); com ctx 512, 12 MiB. A
atenção de decode é serial até pos < 96 e depois acorda o pool pra 14
cabeças; cada cabeça relê o mesmo K/V (GQA 7:1 sem compartilhamento).

### 4.5 Prefill em lote: escrita espalhada e teto 32
`matmul_batch` escreve `o[b*n_out + i]` com `b` no laço interno: escritas
com stride `n_out` (cache-unfriendly) e relê `qx` de todos os tokens por
linha de peso. `MAX_BATCH=32` é teto de buffer, não de algoritmo — a curva
medida (§2.3) ainda sobe em 32.

### 4.6 Carga: cópias do tokenizer e mmap sem dica
Os tokens/merges (151.936 + ~151 mil strings) são copiados **três vezes**:
metadados do GGUF (variant com strings) → vetores locais do backend →
`id_to_tok_` do tokenizer, fora dois `unordered_map` com `reserve(2×)` e a
validação de merges que aloca 2 substrings + concatenação por merge. Duas
cópias ficam residentes pra sempre (metadados + tokenizer): é a maior parte
dos ~50 MB além de pesos+KV. O mmap é `MAP_PRIVATE` sem
`madvise(MADV_WILLNEED/SEQUENTIAL)`: o primeiro token paga page-fault dos
379 MiB sem readahead dirigido. (A identidade ainda faz `memcmp` de até
1 MiB pra detectar embedding amarrado — irrelevante.)

### 4.7 Build
`-O3 -funroll-loops`, sem `-fno-math-errno` (exp/lround pagam checagem de
errno), sem LTO. `target_clones` cobre fastmm e dot f32, mas **não**
quantize/SwiGLU/softmax/rmsnorm x86 — esses dependem de auto-vetorização
sem `-ffast-math` (que não é usado, corretamente, por mudar a numérica).

## 5. Propostas ordenadas por ganho/risco

Estimativas são **estimativas** (faixas, a confirmar com o script no celular
ocioso, antes/depois, mesma configuração). "Ganho" = decode de chat salvo
indicação contrária.

### 5.0 Corrigir a régua (pré-requisito)
Bench com warmup, prompt ≥ 128 tokens, decode ≥ 64, prefill 1×1 sem LM head
(`forward_no_logits`), e imprimir carga/TTFT/RAM. Ganho direto: zero.
Risco: mínimo. Sem isso, otimização de 5% é indistinguível do ruído (§2).

### 5.1 Fundir QKV e gate+up no decode + deduplicar quantização + pool honesto
Um `parallel_for` por grupo (linhas Q+K+V; gate+up), quantizar a entrada
uma vez por grupo, K/V dentro do grupo em vez de acordar o pool sozinhos,
limiar de paralelismo por MACs e não por linhas, e pool com `n−1` workers
(a chamadora é a n-ésima). Sincronizações/token: 169 → ~73; quantização:
−26% dos elementos. **Ganho estimado: +2–6% decode. Risco: baixo-médio**
(mesma matemática; conferir com `luna verify` e greedy idêntico).

### 5.2 Sampler: top-k antes do exp
Selecionar os top_k (25) nos logits crus (heap/nth_element), `exp` só neles,
sem iota+partial_sort do vocab e sem copiar os 594 KiB de logits (amostrar
no buffer do backend, que o próximo forward sobrescreve). **Ganho estimado:
+2–8% no decode do chat** (não aparece no `bench` atual). **Risco: baixo**,
com uma ressalva de semântica: hoje top_p/min_p cortam sobre a distribuição
completa; renormalizar só sobre o top-k muda levemente a distribuição —
decidir e documentar (greedy/temp=0 não muda).

### 5.3 Vetorizar exp/sigmoid e quantize_q8
Aproximação polinomial de exp/sigmoid com NEON (ARM) e AVX2 (target_clones,
como o fastmm já faz), `quantize_q8` com conversão vetorial em vez de
`lround` escalar, e `-fno-math-errno` no build. Ataca ~516 mil operações
escalares/token (§4.3) e o SwiGLU serial do prefill. **Ganho estimado:
+3–10% decode, mais no prefill. Risco: médio** (diferença numérica pequena;
validar com verify + respostas greedy estáveis).

### 5.4 Kernels Q5_0 e Q6_K vetorizados (a maior alavanca de decode)
Q5_0 com desempacote vetorial (NEON: `vand`/`vshr` + `vdotq`; x86:
`maddubs`/VNNI) em vez de montar `vals[32]` em escalar; Q6_K ganhando
caminho sdot/NEON e AVX2 (hoje 100% escalar). Juntos são 55% dos bytes por
token. **Ganho estimado: +10–30% decode se limitado por cálculo** (como
nesta VM, §2.4), perto de zero se o celular estiver saturado de banda —
medir no aparelho decide. **Risco: médio-alto** (kernel novo = lugar
clássico de erro silencioso; exigir verify lote×1×1 e comparação de logits
contra o kernel atual).

### 5.5 KV cache f16 no Qwen2 + alocação pelo ctx real
Portar o KV f16 que o Qwen3 já tem, alocar pelo `--ctx` efetivo e sem
zerar 48 MiB na carga (alocação não-inicializada; a atenção causal só lê
posições já escritas, como o próprio `reset()` já observa). **Ganho: RAM
−24 MiB (KV 48→24) e carga mais rápida; decode com contexto longo +0–8%**
(menos tráfego de KV). **Risco: médio** (precisão do KV; medir qualidade).

### 5.6 Prefill: paralelizar o serial e testar MAX_BATCH=64
SwiGLU/quantize_act/rmsnorm/residuais do `forward_chunk` em `parallel_for`,
tile de saída no `matmul_batch` (bloco de tokens × linhas, escrita
contígua) e `MAX_BATCH` 64 atrás de medição (buffers sobem poucos MB).
**Ganho estimado: +15–40% no prefill longo. Risco: médio.**

### 5.7 Carga e RAM: tokenizer sem cópias + madvise
Mover (não copiar) tokens/merges pro tokenizer, liberar os metadados
grandes do GGUF após a carga (ou `string_view` pro mmap), validação de
merges sem alocação por merge, `madvise(MADV_WILLNEED)` nos pesos.
**Ganho estimado: carga −30–60% (1,01 s → ~0,4–0,7 s aqui), RAM −20–40 MB,
TTFT menor no celular (flash). Risco: baixo-médio** (cuidado com tempo de
vida do mmap).

### 5.8 Atenção: flash/online-softmax + GQA compartilhado
Online softmax sem buffer de scores, K/V lidos uma vez por grupo de
cabeças (7:1), limiar de paralelismo medido. **Ganho: ~0 com contexto
curto, crescente com contexto longo** (compõe com §5.5). **Risco: médio.**

### 5.9 Build: LTO + flags medidas em A/B
`-flto`, `-fno-math-errno`, `-ffp-contract=fast`, cada uma ligada/desligada
com o script (não no escuro). **Ganho estimado: 0–5%. Risco: baixo**
(numérica pode mudar no último bit; verify de novo). `-march=native`
continua opt-in (`LUNA_NATIVE`) — binário do celular compilado no celular.

### 5.10 Depois (grande, não agora)
Cache de prefixo/KV do prompt de sistema entre sessões (TTFT), decodificação
especulativa com modelo rascunho, e experimento de **arquivo** de modelo com
embedding Q4_K (LM head 137,9 → ~73 MiB, −17% dos bytes/token — decisão de
qualidade do Sergio, não de código). GPU segue fora: já medida e perdeu
(MELHORIAS.md §17).

## 6. Protocolo pra validar cada proposta

1. Baseline no celular ocioso: `REPS=3 LONGO=1 tools/bench_otimizacao.sh`
   (anotar loadavg; descartar rodada com contenção).
2. Uma proposta por vez; `luna verify <modelo>` (lote == 1×1) e greedy
   (`--temp 0`) com saída idêntica ou diferença explicada.
3. Mesmo script depois; comparar **medianas** da mesma configuração
   (threads/batch), nunca a melhor rodada.
4. Registrar antes/depois neste arquivo, com data e aparelho.
