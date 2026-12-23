#!/bin/sh
# Comparacao honesta luna x llama.cpp no MESMO modelo/threads/contagens.
# NAO foi executado contra um llama.cpp de verdade na VM da frente
# performance (sem binario nem fonte la; baixar/compilar o llama.cpp
# inteiro so pra isso nao coube) — o parse da saida do llama-bench e
# defensivo (imprime a saida crua) e deve ser conferido na 1a rodada.
#
# Uso:
#   sh tools/comparar_llama_cpp.sh <modelo.gguf> <caminho/llama-bench> [threads]
# Requer tools/bench_prefill_kv.cpp compilado como /tmp/bench_prefill_kv
# (comando no cabecalho do .cpp) e o luna compilado em ./build.
#
# Metodo: 3 rodadas INTERCALADAS (luna, llama, luna, llama...) pra
# deriva termica/contencao nao favorecer um lado; pp=512, tg=64 nos
# dois; mesmos threads. Ressalvas que continuam valendo mesmo assim:
#  - o prefill do luna aqui e forward_batch de ids sinteticos (sem
#    tokenizacao), o llama-bench tambem mede so o forward;
#  - decode do luna parte de ctx=512 ja preenchido; o tg do
#    llama-bench parte do pp dele — ctx parecido, nao identico;
#  - KV f16 nos dois (padrao do luna agora; llama.cpp idem).
set -eu
MODELO=${1:?uso: comparar_llama_cpp.sh <modelo.gguf> <llama-bench> [threads]}
LLAMA_BENCH=${2:?informe o caminho do llama-bench}
THREADS=${3:-2}
BENCH_LUNA=${BENCH_LUNA:-/tmp/bench_prefill_kv}

[ -x "$LLAMA_BENCH" ] || { echo "llama-bench nao executavel: $LLAMA_BENCH"; exit 1; }
[ -x "$BENCH_LUNA" ] || { echo "compile tools/bench_prefill_kv.cpp p/ $BENCH_LUNA (ver cabecalho do .cpp)"; exit 1; }
[ -f "$MODELO" ] || { echo "modelo nao encontrado: $MODELO"; exit 1; }

echo "modelo=$MODELO threads=$THREADS pp=512 tg=64 rodadas=3 intercaladas"
i=1
while [ "$i" -le 3 ]; do
    echo "--- rodada $i: luna prefill"
    LUNA_THREADS=$THREADS "$BENCH_LUNA" prefill "$MODELO" 512 1 2>/dev/null | tail -1
    echo "--- rodada $i: luna decode (ctx 512)"
    LUNA_THREADS=$THREADS "$BENCH_LUNA" decode "$MODELO" 512 64 2>/dev/null | tail -1
    echo "--- rodada $i: llama.cpp (llama-bench)"
    "$LLAMA_BENCH" -m "$MODELO" -p 512 -n 64 -t "$THREADS" -r 1 2>/dev/null \
        | grep -E "pp512|tg64" || echo "(parse falhou; rode o llama-bench na mao e compare pp512/tg64)"
    i=$((i + 1))
done
echo "Compare as MEDIANAS das 3 rodadas de cada lado. Numero de VM"
echo "compartilhada nao preve o A32; o que vale e rodar isto NO A32."
