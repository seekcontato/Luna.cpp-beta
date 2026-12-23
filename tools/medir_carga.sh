#!/bin/sh
# medir_carga.sh — mede o tempo de CARGA de um modelo no luna, frio e quente.
#
# Uso:
#   sh tools/medir_carga.sh [modelo.gguf] [reps_quente] [reps_frio]
#   LUNA_BIN=./build/luna LUNA_THREADS=4 sh tools/medir_carga.sh models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf 5 3
#
# Cenários (do mais barato ao mais completo, usando comandos que já existem):
#   inspect : só GgufFile::load (mmap + metadados + tabela de tensores)
#   about   : load_model_smart inteiro (gguf + backend + tokenizer + KV +
#             identidade), SEM inferência — é o "modelo pronto"
#   run1    : about + chat_init (prefill do prompt de sistema) + "oi" com
#             --max 1 — aproximação do tempo até o 1º token
#   cat     : leitura sequencial do arquivo inteiro (teto do armazenamento;
#             não é carga, é referência p/ saber quanto o frio pode custar)
#
# Frio de verdade: antes de cada repetição fria, despeja as páginas do
# arquivo do cache do kernel com posix_fadvise(POSIX_FADV_DONTNEED) via
# python3. Sem python3, o "frio" é só um rótulo — o script avisa e os
# números frios NÃO valem como frios. (Não usa drop_caches: exige root e
# derrubaria o cache do sistema inteiro.)
#
# Quente: 1 execução de aquecimento descartada + N repetições seguidas.
# Reporta min / mediana / max em ms. A mediana é o número p/ comparar;
# o min mostra o melhor caso; max alto = aparelho ocupado/throttling.
set -u

MODELO="${1:-models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf}"
REPS_QUENTE="${2:-5}"
REPS_FRIO="${3:-3}"
BIN="${LUNA_BIN:-./build/luna}"

if [ ! -f "$MODELO" ]; then
    echo "erro: modelo nao encontrado: $MODELO" >&2
    echo "uso: sh tools/medir_carga.sh [modelo.gguf] [reps_quente] [reps_frio]" >&2
    exit 1
fi
if [ ! -x "$BIN" ]; then
    echo "erro: binario nao executavel: $BIN (defina LUNA_BIN=...)" >&2
    exit 1
fi

TEM_PYTHON=0
command -v python3 >/dev/null 2>&1 && TEM_PYTHON=1

despejar_cache() {
    # Despeja só as páginas DESTE arquivo (fadvise DONTNEED).
    [ "$TEM_PYTHON" = 1 ] || return 0
    python3 - "$MODELO" <<'PYEOF'
import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
try:
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
finally:
    os.close(fd)
PYEOF
}

agora_ms() {
    # date +%s%N é GNU coreutils (Linux e Termux). Se %N não existir,
    # cai p/ segundos inteiros (resolução ruim, mas não quebra).
    n=$(date +%s%N 2>/dev/null)
    case "$n" in
        *N*|"") echo $(( $(date +%s) * 1000 )) ;;
        *)      echo $(( n / 1000000 )) ;;
    esac
}

TMPERR=$(mktemp 2>/dev/null || echo /tmp/medir_carga_err.$$)
trap 'rm -f "$TMPERR"' EXIT INT TERM

# Roda um comando 1x e imprime o tempo de parede em ms (ou "ERRO").
medir_uma() {
    ini=$(agora_ms)
    "$@" >/dev/null 2>"$TMPERR"
    rc=$?
    fim=$(agora_ms)
    if [ $rc -ne 0 ]; then
        echo "ERRO(rc=$rc)"
        sed 's/^/    /' "$TMPERR" >&2
        return 1
    fi
    echo $(( fim - ini ))
}

# min/mediana/max de uma lista de ms separados por espaço.
resumo() {
    echo "$1" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -n | awk '
        { v[NR] = $1 }
        END {
            if (NR == 0) { print "sem medicoes validas"; exit }
            med = (NR % 2) ? v[(NR+1)/2] : (v[NR/2] + v[NR/2+1]) / 2
            printf "min %d ms | mediana %d ms | max %d ms  (n=%d)", v[1], med, v[NR], NR
        }'
}

cenario() {
    nome="$1"; shift
    echo ""
    echo "== $nome"
    echo "   comando: $*"

    frios=""
    i=1
    while [ $i -le "$REPS_FRIO" ]; do
        despejar_cache
        t=$(medir_uma "$@") || { echo "   frio $i: $t"; return 1; }
        echo "   frio   $i: $t ms"
        frios="$frios $t"
        i=$((i + 1))
    done
    echo "   frio   -> $(resumo "$frios")"

    medir_uma "$@" >/dev/null || return 1   # aquecimento, descartado
    quentes=""
    i=1
    while [ $i -le "$REPS_QUENTE" ]; do
        t=$(medir_uma "$@") || { echo "   quente $i: $t"; return 1; }
        echo "   quente $i: $t ms"
        quentes="$quentes $t"
        i=$((i + 1))
    done
    echo "   quente -> $(resumo "$quentes")"
}

TAM_MB=$(awk -v b="$(wc -c < "$MODELO")" 'BEGIN { printf "%.1f", b/1048576 }')
echo "medir_carga: $MODELO ($TAM_MB MB)"
echo "binario: $BIN | reps: $REPS_FRIO frio(s), $REPS_QUENTE quente(s) (+1 aquecimento)"
echo "sistema: $(uname -srm 2>/dev/null) | LUNA_THREADS=${LUNA_THREADS:-(padrao do luna)}"
if [ -r /proc/meminfo ]; then
    awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2}
         END { printf "RAM: %.0f MB livres de %.0f MB\n", a/1024, t/1024 }' /proc/meminfo
fi
if [ "$TEM_PYTHON" = 0 ]; then
    echo "AVISO: sem python3, nao da p/ despejar o cache do arquivo:"
    echo "       os numeros 'frio' abaixo NAO sao frios de verdade."
fi

cenario "inspect (so parse do GGUF: mmap + metadados + tensores)" \
    "$BIN" inspect "$MODELO" || exit 1
cenario "about (carga completa sem inferencia = 'modelo pronto')" \
    "$BIN" about "$MODELO" || exit 1
cenario "run1 (carga + prefill do sistema + 'oi' --max 1 = ate o 1o token)" \
    "$BIN" run "$MODELO" "oi" --max 1 || exit 1
cenario "cat (leitura sequencial do arquivo inteiro; teto do armazenamento)" \
    cat "$MODELO" || exit 1

echo ""
echo "leitura dos numeros:"
echo "  about - inspect  = custo de backend + tokenizer + KV + identidade"
echo "  run1  - about    = custo de tocar os pesos (prefill + 1 token),"
echo "                     onde o frio de verdade aparece"
echo "  cat frio         = se run1 frio >> cat frio, o gargalo nao e o disco"
