#!/usr/bin/env bash
# bench_otimizacao.sh — baseline de desempenho do luna (CPU), sem tocar no código.
#
# Mede, com o binário e o modelo que já existem:
#   1) carregamento  : `luna about <modelo>`  (mmap + parse GGUF + tokenizer
#                      + alocação do KV cache; NÃO roda forward nenhum)
#   2) prefill/decode: `luna bench <modelo>`  (prompt interno de 14 tokens;
#                      prefill 1x1, prefill em lote e decode de 16 tokens)
#   3) opcional (LONGO=1): prefill de prompt longo via `luna run --max 1`,
#                      lendo a linha "[inf] prefill N tok em Xs (Y tok/s)".
#                      É o único jeito de variar LUNA_BATCH acima de 14, porque
#                      o prompt do `bench` interno só tem 14 tokens.
#   RAM pico: /usr/bin/time -v quando existe; senão python3 +
#             resource.getrusage(RUSAGE_CHILDREN).ru_maxrss; senão "n/d".
#
# Uso:
#   tools/bench_otimizacao.sh
#   REPS=3 THREADS_LIST="1 2 4" BATCH_LIST="1 4 8 32" tools/bench_otimizacao.sh
#   LONGO=1 tools/bench_otimizacao.sh          # + prefill longo por LUNA_BATCH
#   LUNA_BIN=/tmp/luna MODELO=models/outro.gguf tools/bench_otimizacao.sh
#
# Variáveis: LUNA_BIN, MODELO, REPS, THREADS_LIST, BATCH_LIST, THREADS_BATCH
# (threads usados na varredura de batch; padrão 4), LONGO, LONGO_REPS,
# WARMUP (1 = 1 rodada descartada de about+bench), TIMEOUT_S, SAIDA_CSV.
#
# Saída: uma linha CSV por rodada (stdout e $SAIDA_CSV, se definido) e um
# resumo com a mediana por configuração. Rode com o aparelho ocioso: o
# loadavg de cada rodada vai no CSV justamente pra denunciar contenção.
set -u

cd "$(dirname "$0")/.." || exit 1

LUNA_BIN="${LUNA_BIN:-./build/luna}"
MODELO="${MODELO:-models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf}"
REPS="${REPS:-3}"
THREADS_LIST="${THREADS_LIST:-1 2 4}"
BATCH_LIST="${BATCH_LIST:-1 4 8 32}"
THREADS_BATCH="${THREADS_BATCH:-4}"
LONGO="${LONGO:-0}"
LONGO_REPS="${LONGO_REPS:-1}"
WARMUP="${WARMUP:-1}"
TIMEOUT_S="${TIMEOUT_S:-900}"
SAIDA_CSV="${SAIDA_CSV:-}"

# CPU sempre: GPU (Vulkan/Mali) é outra medição e já perdeu pra CPU no
# celular (MELHORIAS.md §17). Quem quiser GPU define LUNA_GPU antes.
export LUNA_GPU="${LUNA_GPU:-0}"
export LC_ALL=C

[ -x "$LUNA_BIN" ] || { echo "erro: binário não executável: $LUNA_BIN" >&2; exit 1; }
[ -f "$MODELO" ]   || { echo "erro: modelo não encontrado: $MODELO" >&2; exit 1; }

echo "# luna bench_otimizacao — $(date '+%Y-%m-%d %H:%M:%S %Z')" >&2
echo "# bin=$LUNA_BIN modelo=$MODELO ($(du -h "$MODELO" | cut -f1))" >&2
echo "# host=$(uname -srm) nproc=$(nproc 2>/dev/null || echo ?) loadavg=$(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo ?)" >&2
echo "# REPS=$REPS THREADS_LIST='$THREADS_LIST' BATCH_LIST='$BATCH_LIST' LONGO=$LONGO WARMUP=$WARMUP LUNA_GPU=$LUNA_GPU" >&2

CSV_TMP="$(mktemp)"
trap 'rm -f "$CSV_TMP"' EXIT
HEADER="modo,threads,batch,rep,parede_s,ram_pico_mb,prefill_1x1_toks,prefill_lote_toks,decode_toks,prefill_longo_tok,prefill_longo_toks,loadavg1,rc"
echo "$HEADER" | tee "$CSV_TMP"
[ -n "$SAIDA_CSV" ] && echo "$HEADER" > "$SAIDA_CSV"

# Roda um comando medindo parede + RAM pico do filho.
# Imprime em stdout do chamador: "<parede_s> <ram_mb|n/d> <rc>"
# e deixa stdout+stderr do comando em $OUT_TMP.
OUT_TMP="$(mktemp)"
trap 'rm -f "$CSV_TMP" "$OUT_TMP"' EXIT

run_med() {
    # $@ = comando (já com env via variáveis exportadas pelo chamador)
    if [ -x /usr/bin/time ]; then
        local t0 t1 rc ram
        t0="$(date +%s.%N)"
        timeout "$TIMEOUT_S" /usr/bin/time -v "$@" >"$OUT_TMP" 2>"$OUT_TMP.time"
        rc=$?
        t1="$(date +%s.%N)"
        ram="$(awk '/Maximum resident set size/ {printf "%.1f", $NF/1024}' "$OUT_TMP.time")"
        cat "$OUT_TMP.time" >> "$OUT_TMP"   # stderr do luna fica junto p/ parse
        rm -f "$OUT_TMP.time"
        awk -v a="$t0" -v b="$t1" -v r="${ram:-n/d}" -v rc="$rc" \
            'BEGIN {printf "%.3f %s %d", b-a, r, rc}'
    elif command -v python3 >/dev/null 2>&1; then
        OUT_TMP="$OUT_TMP" TIMEOUT_S="$TIMEOUT_S" python3 - "$@" <<'PYEOF'
import os, resource, subprocess, sys, time
out = os.environ["OUT_TMP"]
t0 = time.monotonic()
try:
    with open(out, "wb") as f:
        rc = subprocess.run(sys.argv[1:], stdout=f, stderr=subprocess.STDOUT,
                            timeout=float(os.environ["TIMEOUT_S"])).returncode
except subprocess.TimeoutExpired:
    rc = 124
parede = time.monotonic() - t0
# ru_maxrss: KiB no Linux/Android. É o pico do filho (este wrapper só roda 1).
ram_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
print(f"{parede:.3f} {ram_mb:.1f} {rc}")
PYEOF
    else
        local t0 t1 rc
        t0="$(date +%s.%N)"
        timeout "$TIMEOUT_S" "$@" >"$OUT_TMP" 2>&1
        rc=$?
        t1="$(date +%s.%N)"
        awk -v a="$t0" -v b="$t1" -v rc="$rc" \
            'BEGIN {printf "%.3f n/d %d", b-a, rc}'
    fi
}

loadavg1() { cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo "n/d"; }

emit() {  # $1 = linha CSV
    echo "$1" | tee -a "$CSV_TMP"
    [ -n "$SAIDA_CSV" ] && echo "$1" >> "$SAIDA_CSV"
}

# ---- 1) carregamento (about: sem forward) ----------------------------------
if [ "$WARMUP" = "1" ]; then
    echo "# warmup (descartado): about + bench threads=$THREADS_BATCH batch=32" >&2
    LUNA_THREADS="$THREADS_BATCH" LUNA_BATCH=32 run_med "$LUNA_BIN" about "$MODELO" >/dev/null
    LUNA_THREADS="$THREADS_BATCH" LUNA_BATCH=32 run_med "$LUNA_BIN" bench "$MODELO" >/dev/null
fi

rep=1
while [ "$rep" -le "$REPS" ]; do
    read -r parede ram rc <<EOF
$(LUNA_THREADS="$THREADS_BATCH" LUNA_BATCH=32 run_med "$LUNA_BIN" about "$MODELO")
EOF
    emit "carga,$THREADS_BATCH,32,$rep,$parede,$ram,,,,,,$(loadavg1),$rc"
    rep=$((rep + 1))
done

# ---- 2) bench interno: varredura de threads (batch=32) ---------------------
for th in $THREADS_LIST; do
    rep=1
    while [ "$rep" -le "$REPS" ]; do
        read -r parede ram rc <<EOF
$(LUNA_THREADS="$th" LUNA_BATCH=32 run_med "$LUNA_BIN" bench "$MODELO")
EOF
        # threads=4  prefill(1x1) X tok/s  prefill(lote) Y tok/s  decode Z tok/s
        set -- $(sed -n 's/.*prefill(1x1) \([0-9.]*\) tok\/s.*prefill(lote) \([0-9.]*\) tok\/s.*decode \([0-9.]*\) tok\/s.*/\1 \2 \3/p' "$OUT_TMP" | head -1)
        emit "bench,$th,32,$rep,$parede,$ram,${1:-},${2:-},${3:-},,,$(loadavg1),$rc"
        rep=$((rep + 1))
    done
done

# ---- 3) bench interno: varredura de batch (threads fixos) ------------------
# Prompt do bench = 14 tokens: batch >= 14 é um chunk só (teto do prompt,
# não do código — MAX_BATCH=32). Pra batch de verdade, use LONGO=1.
for ba in $BATCH_LIST; do
    [ "$ba" = "32" ] && continue   # já medido na varredura de threads se 4 ∈ lista;
                                   # se THREADS_BATCH fora da lista, mede aqui:
    case " $THREADS_LIST " in *" $THREADS_BATCH "*) [ "$ba" = "32" ] && continue;; esac
    rep=1
    while [ "$rep" -le "$REPS" ]; do
        read -r parede ram rc <<EOF
$(LUNA_THREADS="$THREADS_BATCH" LUNA_BATCH="$ba" run_med "$LUNA_BIN" bench "$MODELO")
EOF
        set -- $(sed -n 's/.*prefill(1x1) \([0-9.]*\) tok\/s.*prefill(lote) \([0-9.]*\) tok\/s.*decode \([0-9.]*\) tok\/s.*/\1 \2 \3/p' "$OUT_TMP" | head -1)
        emit "bench,$THREADS_BATCH,$ba,$rep,$parede,$ram,${1:-},${2:-},${3:-},,,$(loadavg1),$rc"
        rep=$((rep + 1))
    done
done
# batch=32 com THREADS_BATCH fora de THREADS_LIST (não medido acima)
case " $THREADS_LIST " in
*" $THREADS_BATCH "*) ;;
*)
    rep=1
    while [ "$rep" -le "$REPS" ]; do
        read -r parede ram rc <<EOF
$(LUNA_THREADS="$THREADS_BATCH" LUNA_BATCH=32 run_med "$LUNA_BIN" bench "$MODELO")
EOF
        set -- $(sed -n 's/.*prefill(1x1) \([0-9.]*\) tok\/s.*prefill(lote) \([0-9.]*\) tok\/s.*decode \([0-9.]*\) tok\/s.*/\1 \2 \3/p' "$OUT_TMP" | head -1)
        emit "bench,$THREADS_BATCH,32,$rep,$parede,$ram,${1:-},${2:-},${3:-},,,$(loadavg1),$rc"
        rep=$((rep + 1))
    done
    ;;
esac

# ---- 4) opcional: prefill longo via run --max 1 ----------------------------
if [ "$LONGO" = "1" ]; then
    # 6 repetições ≈ 138 tokens de usuário neste modelo (+ prompt de sistema
    # à parte, que vai na linha [ctx] e NÃO entra nesta conta).
    PROMPT_LONGO=""
    i=0
    while [ "$i" -lt 6 ]; do
        PROMPT_LONGO="$PROMPT_LONGO Explique com calma o que e recursao em programacao e de um exemplo simples em portugues."
        i=$((i + 1))
    done
    for ba in $BATCH_LIST; do
        rep=1
        while [ "$rep" -le "$LONGO_REPS" ]; do
            read -r parede ram rc <<EOF
$(LUNA_THREADS="$THREADS_BATCH" LUNA_BATCH="$ba" run_med "$LUNA_BIN" run "$MODELO" "$PROMPT_LONGO" --max 1 --temp 0)
EOF
            # [inf] prefill N tok em Xs (Y tok/s) | janela A/B   (só o chunk do usuário)
            set -- $(sed -n 's/.*\[inf\] prefill \([0-9]*\) tok em [0-9.]*s (\([0-9.]*\) tok\/s).*/\1 \2/p' "$OUT_TMP" | head -1)
            emit "longo,$THREADS_BATCH,$ba,$rep,$parede,$ram,,,,${1:-},${2:-},$(loadavg1),$rc"
            rep=$((rep + 1))
        done
    done
fi

# ---- resumo: mediana por configuração --------------------------------------
echo "# ---- mediana por configuração (rc=0) ----" >&2
if command -v python3 >/dev/null 2>&1; then
    python3 - "$CSV_TMP" <<'PYEOF' >&2
import csv, statistics, sys
from collections import defaultdict
grupos = defaultdict(list)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        if r["rc"] == "0":
            grupos[(r["modo"], r["threads"], r["batch"])].append(r)
def med(rows, col):
    v = [float(r[col]) for r in rows if r[col] not in ("", "n/d")]
    return f"{statistics.median(v):.2f}" if v else "-"
for (modo, th, ba), rows in sorted(grupos.items()):
    print(f"{modo:6s} threads={th:>2s} batch={ba:>2s} n={len(rows)} "
          f"parede={med(rows,'parede_s')}s ram_pico={med(rows,'ram_pico_mb')}MB "
          f"prefill1x1={med(rows,'prefill_1x1_toks')} prefill_lote={med(rows,'prefill_lote_toks')} "
          f"decode={med(rows,'decode_toks')} prefill_longo={med(rows,'prefill_longo_toks')} tok/s "
          f"loadavg1={med(rows,'loadavg1')}")
PYEOF
else
    echo "# (sem python3: use o CSV acima e tire a mediana na mão)" >&2
fi
