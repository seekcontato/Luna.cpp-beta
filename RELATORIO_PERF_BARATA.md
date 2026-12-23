# Performance barata — trabalho-beta (2026-12-22, VM 4 vCPU compartilhada)

Nada publicado, original `~/workspace/luna.cpp` intocado. Números da VM
(compartilhada, load ~2 — ruído grande entre execuções; comparações
válidas são as dentro da mesma execução / intercaladas).

## 1. Prefill sem LM head (LFM2/LFM3 principalmente)

Achado: `forward_no_logits` já existia em TODOS os backends, mas o
prefill não usava: LFM2/LFM3 não têm `forward_batch`, então caíam no
padrão da interface = `forward()` completo (com LM head vocab×hidden)
em cada token do prompt, descartando os logits de todos menos o último.

Mudanças:
- `include/luna/backend.h`: `forward_batch` padrão agora usa
  `forward_no_logits` nos intermediários; novo parâmetro
  `want_logits=true` — chunk intermediário de prefill nem o último
  token calcula o head.
- qwen2/qwen3/gpt2: overrides repassam `want_logits` (já tinham a
  lógica interna).
- `src/engine.cpp`: prefill em chunks passa `want_logits` só no chunk
  final; caminho `LUNA_BATCH=1` idem.
- `src/main.cpp`: prefill de visão (ids_pre/marcadores/ids_pos) sem
  head, só o último token com logits.

Medição (LFM2 sintético gerado p/ bench: H=512, vocab=65536, 4 camadas,
F32, pesos aleatórios — mede caminho, não qualidade; a fração do LM
head é maior que num modelo quantizado real, então o ganho real tende
a ser menor):
- baseline: prefill(lote) ≈ prefill(1x1) (mesmo caminho), ex. 19,5 vs
  21,4 tok/s (threads=1)
- depois: prefill(lote) 108–110 vs 1x1 24–27 tok/s (threads=1);
  136–138 vs 34 (threads=2); 130–135 vs 32–34 (threads=4)
  → ~4x dentro da mesma execução, neste sintético.
- Equivalência: `luna verify` no sintético LFM2 e no mini-GPT de
  teste: max |dlogit| = 0, top-1 igual, OK.

## 2. Sampler top-k primeiro

Antes: temperatura + exp() + normalização no vocab inteiro (151936
exps/token no Qwen) pra depois ficar com 25. Agora: seleção do top-k
nos logits já penalizados (varredura com limiar p/ k≤256; nth_element
p/ k maior) e softmax só nos k. Distribuição final idêntica
(top_p/min_p já eram dentro do top-k e havia renormalização no fim);
NaN tratado como -inf, +inf = argmax.

Microbench intercalado (vocab=151936, top_k=25, inclui cópia dos
logits nos dois): antigo 1,68–2,34 ms/amostra → novo 0,12–0,13
ms/amostra (~14–18x), com os MESMOS tokens escolhidos na mesma seed
(soma de controle idêntica). Nota honesta: a primeira tentativa com
nth_element saiu mais lenta que o antigo (3,3 ms) e foi descartada.

## 3. Thread pool / LUNA_THREADS

- Bug de contagem: eram n workers + chamador trabalhando = n+1
  threads. `LUNA_THREADS=4` rodava 5; `=1` não era serial. Agora
  n-1 workers + chamador = n; `size()` = threads trabalhando.
- `LUNA_THREADS` sem teto: `=1000` criava 1000 threads em silêncio.
  Agora teto 2× núcleos com aviso no stderr; valor inválido
  ("abc", "4x") avisa e cai no padrão (antes atoi aceitava parcial).
- Padrões inalterados (ARM teto 4, PC teto 8).
- Bench VM (4 vCPU compartilhada): threads=2 ≈ 4 > 1 no sintético;
  não dá pra concluir tuning fino de A32 daqui — no aparelho, comparar
  `LUNA_THREADS=2` vs `4` com `luna bench` (agora os números são
  honestos: N = N threads de verdade).

## Testes

`luna_testes` completo: todos passam, incluindo novos: sampler nunca
fora do top-k (200 seeds), top_k=1 = argmax, penalidade antes da
seleção, NaN/inf; pool soma paralela n=1/2/4, teto do env, inválido,
valor válido. Fake backend dos testes atualizado p/ nova assinatura.

## Não feito (de propósito)

- Prefill em lote de verdade pro LFM2/LFM3 (matmul B>1): item caro,
  fora do escopo "barato". O ganho acima é só pular o head.
- Cutoff serial p/ parallel_for pequeno: total pequeno nem sempre é
  trabalho pequeno (atenção por head), risco sem medição no A32.
- Spin-wait no pool: risco de bateria/throttle, sem medição.
