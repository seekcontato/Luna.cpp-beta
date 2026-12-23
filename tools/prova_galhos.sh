#!/usr/bin/env bash
# prova_galhos.sh — ramificações de contexto persistentes do cérebro.
#   1. galho "jogo": ensina um detalhe do tema (senha do cofre = girassol;
#      detalhe de conversa, não fato de identidade).
#   2. processo NOVO (sem --galho): retoma o galho ativo e pergunta —
#      contexto tem de vir do galho guardado.
#   3. galho "receita": mesma pergunta — NÃO pode vazar o detalhe do jogo.
#   4. volta ao galho "jogo" no mesmo processo (/galho): prefixo de
#      sistema reaproveitado do KV (log "[ctx] ... prefixo reaproveitado"
#      ou "sem rebuild"), pergunta de novo.
# Mede parede por sessão. Saída em outputs/prova-galhos/<carimbo>/.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LUNA_BIN:-$ROOT/build/luna}"
MODELO="${LUNA_MODELO:-$ROOT/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf}"
[ -x "$BIN" ] && [ -f "$MODELO" ] || { echo "binario/modelo ausente" >&2; exit 2; }
SAIDA="$ROOT/outputs/prova-galhos/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$SAIDA"
DIR="$(mktemp -d "${TMPDIR:-/tmp}/luna-galhos-prova.XXXXXX")"
trap 'rm -rf "$DIR"' EXIT
FALHAS=0
item() { printf '[%s] %s — %s\n' "$1" "$2" "$3" | tee -a "$SAIDA/resumo.txt";
         [ "$1" = PASS ] || FALHAS=$((FALHAS+1)); }
roda() { # roda <rotulo> <entrada> <saida> [args...]
    local rotulo="$1" entrada="$2" saida="$3"; shift 3
    local ini fim
    ini="$(date +%s.%N)"
    LUNA_CEREBRO_DIR="$DIR" "$BIN" chat -m "$MODELO" --temp 0 --max 80 \
        --cerebro "$@" < "$entrada" > "$saida" 2>&1
    local cod=$?
    fim="$(date +%s.%N)"
    printf '%s: codigo=%s parede=%.2fs\n' "$rotulo" "$cod" \
        "$(awk -v a="$ini" -v b="$fim" 'BEGIN{print b-a}')" | tee -a "$SAIDA/resumo.txt"
}
printf 'A senha do cofre do jogo é girassol.\n/exit\n' > "$SAIDA/1-ensina.txt"
printf 'Qual é a senha do cofre do jogo?\n/exit\n' > "$SAIDA/2-pergunta.txt"
printf '/galhos\nQual é a senha do cofre do jogo?\n/exit\n' > "$SAIDA/3-receita.txt"
printf '/galho receita\n/galho jogo\nQual é a senha do cofre do jogo?\n/exit\n' > "$SAIDA/4-troca.txt"

roda "1 ensina galho jogo"    "$SAIDA/1-ensina.txt"   "$SAIDA/1.out" --galho jogo
roda "2 retoma processo novo" "$SAIDA/2-pergunta.txt" "$SAIDA/2.out"
roda "3 galho receita"        "$SAIDA/3-receita.txt"  "$SAIDA/3.out" --galho receita
roda "4 troca no processo"    "$SAIDA/4-troca.txt"    "$SAIDA/4.out" --galho jogo

grep -qi "galho 'jogo' retomado\|galho retomado: jogo" "$SAIDA/2.out" \
  && item PASS "retoma galho em processo novo" "log de retomada presente" \
  || item FAIL "retoma galho em processo novo" "sem log de retomada"
# Resposta segmentada: trecho depois do ultimo prefill da sessao.
resposta() { awk '/\[inf\] prefill/{buf=""} {buf=buf $0 "\n"} END{print buf}' "$1"; }
resposta "$SAIDA/2.out" | grep -qi girass \
  && item PASS "contexto do galho responde" "girassol na resposta retomada" \
  || item FAIL "contexto do galho responde" "sem girassol: $(resposta "$SAIDA/2.out" | head -c 200)"
resposta "$SAIDA/3.out" | grep -qi girass \
  && item FAIL "galhos nao misturam" "girassol vazou pro galho receita" \
  || item PASS "galhos nao misturam" "receita nao sabe a senha do jogo"
grep -q "jogo" "$SAIDA/3.out" && grep -q "receita" "$SAIDA/3.out" \
  && item PASS "lista galhos" "/galhos mostra jogo e receita" \
  || item FAIL "lista galhos" "/galhos incompleto"
grep -q "prefixo reaproveitado\|sem rebuild" "$SAIDA/4.out" \
  && item PASS "prefixo/KV reaproveitado na troca" "log de reaproveitamento presente" \
  || item FAIL "prefixo/KV reaproveitado na troca" "sem log de reaproveitamento"
resposta "$SAIDA/4.out" | grep -qi girass \
  && item PASS "volta ao galho com contexto" "girassol apos /galho jogo" \
  || item FAIL "volta ao galho com contexto" "sem girassol apos troca"
printf 'VEREDITO: %s falha(s). saidas em %s\n' "$FALHAS" "$SAIDA" | tee -a "$SAIDA/resumo.txt"
[ "$FALHAS" = 0 ]
