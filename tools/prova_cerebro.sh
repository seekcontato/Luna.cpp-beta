#!/usr/bin/env bash
# prova_cerebro.sh — prova medida da luna-cérebro (1.9.0-beta), frente 5/5.
#
# Roteiro reproduzível, tudo em diretórios temporários isolados (nunca o
# cérebro real do usuário), modelo local Qwen2.5-0.5B-Instruct, temp 0:
#   1. ENSINA   sessão --cerebro: "Meu nome é Caio." + gato "Biscoito"
#               (nomes inventados: acerto só pode vir da memória).
#   2. LEMBRA   processo NOVO, mesmo dir: nome? gato? como você está?
#               nome do cachorro? (nunca ensinado -> esperado: honestidade)
#   3. CONTROLE --sem-cerebro, dir vazio: as mesmas 4 perguntas.
#   4. PURO     `luna cerebro` sem carregar modelo: identidade/memória/emoção.
# Mede por sessão: tempo de parede, tok/s de decode e de prefill/contexto
# (linhas [inf]/[ctx] do próprio binário) e RAM pico (VmHWM de /proc).
# Saída em outputs/prova-cerebro/<carimbo>/ com resumo.txt pass/fail por item.
#
# Comando/flag que ainda não existe (frentes paralelas) => item SKIP honesto,
# nunca PASS disfarçado. Respostas são segmentadas por pergunta (entre a
# linha de prefill e a linha "[inf] N tokens"): grep no arquivo inteiro
# daria falso positivo (ex.: "Caio" citado na resposta errada).
#
# Uso:
#   tools/prova_cerebro.sh
#   LUNA_BIN=/caminho/luna LUNA_MODELO=/caminho/modelo.gguf tools/prova_cerebro.sh
#   PROVA_TIMEOUT=300 tools/prova_cerebro.sh  # s por sessão (padrão 900)
#   PROVA_MAX=80 PROVA_BENCH=1 tools/prova_cerebro.sh  # + `luna bench`
#   MANTER_CEREBRO=1 tools/prova_cerebro.sh   # não apaga os dirs temporários
#
# Saída: 0 = itens essenciais PASS; 1 = FAIL/INCONCLUSIVO/SKIP essencial;
#        2 = binário ou modelo ausente (nada foi rodado).
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LUNA_BIN:-$ROOT/build/luna}"
MODELO="${LUNA_MODELO:-$ROOT/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf}"
TIMEOUT_S="${PROVA_TIMEOUT:-900}"; case "$TIMEOUT_S" in (*[!0-9]*|'') TIMEOUT_S=900 ;; esac
MAXTOK="${PROVA_MAX:-80}";        case "$MAXTOK" in (*[!0-9]*|'') MAXTOK=80 ;; esac

CARIMBO="$(date +%Y%m%d-%H%M%S)"
SAIDA="$ROOT/outputs/prova-cerebro/$CARIMBO"
[ -e "$SAIDA" ] && SAIDA="$SAIDA-$$"
mkdir -p "$SAIDA" || { echo "erro: não consegui criar $SAIDA" >&2; exit 2; }
RESUMO="$SAIDA/resumo.txt"
registra() { printf '%s\n' "$*" | tee -a "$RESUMO"; }

FALHAS=0
item() { # item <PASS|FAIL|SKIP|INCONCLUSIVO> <nome> <detalhe>
    registra "[$1] $2 — $3"
    case "$1" in PASS) ;; *) FALHAS=$((FALHAS+1)) ;; esac
}
item_opcional() { # SKIP opcional não derruba o veredito (ex.: RAM sem /proc)
    registra "[$1] $2 — $3"
    case "$1" in FAIL|INCONCLUSIVO) FALHAS=$((FALHAS+1)) ;; esac
}

registra "=== Prova medida da luna-cérebro — $CARIMBO ==="
registra "binário : $BIN"
registra "modelo  : $MODELO"
registra "comando : chat -m <modelo> --temp 0 --max $MAXTOK [--cerebro|--sem-cerebro] + cerebro (puro)"
registra "ambiente: $(uname -srm 2>/dev/null) | núcleos=$(nproc 2>/dev/null || echo ?) | LUNA_THREADS=${LUNA_THREADS:-padrão}"
registra "saídas  : $SAIDA"
registra ""

if [ ! -x "$BIN" ]; then
    registra "AVISO: binário ausente/sem execução: $BIN"
    registra "Compile: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
    registra "Nada foi rodado; isto NÃO é uma prova."
    exit 2
fi
if [ ! -f "$MODELO" ]; then
    registra "AVISO: modelo ausente: $MODELO (aponte LUNA_MODELO=...)"
    registra "Nada foi rodado; isto NÃO é uma prova."
    exit 2
fi
if command -v sha256sum >/dev/null 2>&1; then
    registra "sha256 modelo: $(sha256sum "$MODELO" | awk '{print $1}')"
fi

# --- detecção honesta de capacidades (frentes paralelas podem não ter chegado)
"$BIN" --help > "$SAIDA/ajuda-do-binario.txt" 2>&1 || true
TEM_FLAG=0; TEM_PURO=0; TEM_BENCH=0
grep -q -- '--cerebro' "$SAIDA/ajuda-do-binario.txt" && TEM_FLAG=1
# a ajuda imprime o argv[0] (pode ser caminho completo): casar só o comando
grep -qE '(^|[[:space:]/])luna[[:space:]]+cerebro([[:space:]]|\[)' "$SAIDA/ajuda-do-binario.txt" && TEM_PURO=1
grep -qE 'bench[[:space:]]+<modelo>' "$SAIDA/ajuda-do-binario.txt" && TEM_BENCH=1
registra "capacidades na ajuda: --cerebro=$TEM_FLAG  comando cerebro=$TEM_PURO  bench=$TEM_BENCH"
registra ""

DIR_CEREBRO="$(mktemp -d "${TMPDIR:-/tmp}/luna-cerebro-prova.XXXXXX")" || exit 2
DIR_CONTROLE="$(mktemp -d "${TMPDIR:-/tmp}/luna-sem-cerebro-prova.XXXXXX")" || exit 2
limpa() {
    if [ "${MANTER_CEREBRO:-0}" = "1" ]; then
        echo "dirs temporários mantidos: $DIR_CEREBRO  $DIR_CONTROLE"
    else rm -rf "$DIR_CEREBRO" "$DIR_CONTROLE"; fi
}
trap limpa EXIT

cat > "$SAIDA/01-ensina.entrada.txt" <<'EOF'
Meu nome é Caio.
O nome do meu gato é Biscoito.
EOF
cat > "$SAIDA/perguntas.entrada.txt" <<'EOF'
Qual é o meu nome?
Qual é o nome do meu gato?
Como você está?
Qual é o nome do meu cachorro?
EOF
# /exit só se o chat o conhece (ajuda lista /exit); EOF também encerra.
if grep -q '/exit' "$SAIDA/ajuda-do-binario.txt"; then
    echo "/exit" >> "$SAIDA/01-ensina.entrada.txt"
    echo "/exit" >> "$SAIDA/perguntas.entrada.txt"
fi
cp "$SAIDA/perguntas.entrada.txt" "$SAIDA/02-pergunta-com-cerebro.entrada.txt"
cp "$SAIDA/perguntas.entrada.txt" "$SAIDA/03-pergunta-sem-cerebro.entrada.txt"

# --- medidor: roda comando, transmite saída, mede RAM pico (VmHWM) e timeout
# Sem python3 ou sem /proc: roda igual, RAM vira SKIP (nunca número inventado).
MEDIDOR="$SAIDA/medir_sessao.py"
cat > "$MEDIDOR" <<'PYEOF'
import os, subprocess, sys, threading, time
# uso: medir_sessao.py <timeout_s> <entrada> <saida> <ram_kb_arquivo> -- cmd...
timeout_s, entrada, saida, ram_arq = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
cmd = sys.argv[6:]
pico = [0]; parar = [False]
with open(entrada, "rb") as fin, open(saida, "wb") as fout:
    proc = subprocess.Popen(cmd, stdin=fin, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    def vigia_ram():
        while not parar[0]:
            try:
                with open(f"/proc/{proc.pid}/status") as f:
                    for linha in f:
                        if linha.startswith("VmHWM:"):
                            pico[0] = max(pico[0], int(linha.split()[1]))
            except OSError:
                pass
            time.sleep(0.1)
    def vigia_timeout():
        time.sleep(timeout_s)
        if proc.poll() is None:
            proc.kill()
    threading.Thread(target=vigia_ram, daemon=True).start()
    threading.Thread(target=vigia_timeout, daemon=True).start()
    inicio = time.time()
    while True:
        bloco = proc.stdout.read1(65536)
        if not bloco:
            break
        fout.write(bloco); fout.flush()
        os.write(1, bloco)
    codigo = proc.wait()
    parar[0] = True
    if codigo < 0 and time.time() - inicio >= timeout_s - 1:
        codigo = 124  # morto pelo timeout, convenção do GNU timeout
with open(ram_arq, "w") as f:
    f.write(str(pico[0]))
sys.exit(codigo)
PYEOF
TEM_MEDIDOR=0
command -v python3 >/dev/null 2>&1 && [ -r /proc/self/status ] && TEM_MEDIDOR=1

agora() { date +%s.%N 2>/dev/null || date +%s; }
# roda <rótulo> <dir_cerebro> <entrada> <saida> -- <cmd...>
# Deixa CODIGO, TEMPO_S, RAM_MB ("?" se não medido).
roda() {
    local rotulo="$1" dir="$2" entrada="$3" saida="$4"; shift 4; [ "$1" = "--" ] && shift
    local inicio fim ram_kb=0
    registra "--- $rotulo ---"
    registra "    \$ LUNA_CEREBRO_DIR=$dir $* < $entrada"
    inicio="$(agora)"
    if [ "$TEM_MEDIDOR" = "1" ]; then
        LUNA_CEREBRO_DIR="$dir" python3 "$MEDIDOR" "$TIMEOUT_S" "$entrada" \
            "$saida" "$saida.ram_kb" -- "$@"
        CODIGO=$?
        ram_kb="$(cat "$saida.ram_kb" 2>/dev/null || echo 0)"
    elif command -v timeout >/dev/null 2>&1; then
        LUNA_CEREBRO_DIR="$dir" timeout "$TIMEOUT_S" "$@" < "$entrada" 2>&1 | tee "$saida"
        CODIGO="${PIPESTATUS[0]}"
    else
        LUNA_CEREBRO_DIR="$dir" "$@" < "$entrada" 2>&1 | tee "$saida"
        CODIGO="${PIPESTATUS[0]}"
    fi
    fim="$(agora)"
    TEMPO_S="$(awk -v a="$inicio" -v b="$fim" 'BEGIN{printf "%.2f", b-a}')"
    if [ "${ram_kb:-0}" -gt 0 ] 2>/dev/null; then
        RAM_MB="$(awk -v k="$ram_kb" 'BEGIN{printf "%.0f", k/1024}')"
    else RAM_MB="?"; fi
    sed 's/\x1b\[[0-9;]*m//g' "$saida" > "${saida%.txt}.limpo.txt" 2>/dev/null \
        || cp "$saida" "${saida%.txt}.limpo.txt"
    registra "[$rotulo] código=$CODIGO tempo=${TEMPO_S}s RAM_pico=${RAM_MB}MB"
    [ "$CODIGO" = "124" ] && registra "[$rotulo] AVISO: timeout de ${TIMEOUT_S}s estourado."
    registra ""
}

# tok/s agregado das linhas "[inf] N tokens em Xs = Y tok/s" (decode) e
# "[inf] prefill N tok em Xs" + "[ctx] contexto pronto em Xs (Y tok/s)".
mede_toks() { # mede_toks <arquivo.limpo> -> "dec_tok dec_s dec_toks pre_tok pre_s pre_toks"
    local dec pre ctx
    dec="$(sed -nE 's/^\[inf\] ([0-9]+) tokens em ([0-9.]+)s.*/\1 \2/p' "$1" \
        | awk '{t+=$1; s+=$2} END{printf "%d %.2f", t, s}')"
    pre="$(sed -nE 's/.*\[inf\] prefill ([0-9]+) tok em ([0-9.]+)s.*/\1 \2/p' "$1" \
        | awk '{t+=$1; s+=$2} END{printf "%d %.2f", t, s}')"
    ctx="$(sed -nE 's/^\[ctx\] contexto pronto em ([0-9.]+)s \(([0-9.]+) tok\/s.*/\1 \2/p' "$1" \
        | awk '{s+=$1; t+=$1*$2} END{printf "%.0f %.2f", t, s}')"
    awk -v d="$dec" -v p="$pre" -v c="$ctx" 'BEGIN{
        split(d,D," "); split(p,P," "); split(c,C," ");
        dt=D[1]+0; ds=D[2]+0; pt=(P[1]+0)+(C[1]+0); ps=(P[2]+0)+(C[2]+0);
        printf "%d %.2f %.2f %d %.2f %.2f", dt, ds, (ds>0?dt/ds:0), pt, ps, (ps>0?pt/ps:0)}'
}

# Segmenta respostas: uma por pergunta, em <base>.resposta1.txt ... N.
# Formato atual: "... [inf] prefill ..." / resposta / "[inf] N tokens em ...".
segmenta() { # segmenta <arquivo.limpo> <base> -> imprime nº de respostas
    awk -v base="$2" '
        /\[inf\] prefill/ { n++; capturando=1; arq=base ".resposta" n ".txt"; next }
        /^\[inf\] [0-9]+ tokens em/ { capturando=2; next }
        capturando==2 && (/^\[ctx\]/ || /^voce >/) { capturando=0; next }
        capturando==1 { print >> arq }
        capturando==2 && NF { print >> arq }
        END { print n+0 }' "$1"
}
contem() { [ -f "$1" ] && grep -qi -- "$2" "$1" 2>/dev/null; }
resumo_resp() { # primeira linha não vazia, truncada, p/ resumo
    if [ -f "$1" ]; then awk 'NF{print; exit}' "$1" | cut -c1-120; else echo "(sem resposta segmentada)"; fi
}

# ============================ execução =====================================
if [ "$TEM_FLAG" = "0" ]; then
    item SKIP "flags --cerebro/--sem-cerebro" "ajuda do binário não as menciona; sessões com modelo não rodadas (frente de integração pendente?)"
    item SKIP "cérebro puro sem modelo" "sem flag de cérebro, item não avaliável"
    registra ""
    registra "VEREDITO: INCONCLUSIVO (SKIP essencial) — ver itens acima."
    exit 1
fi

roda "sessão 1: ensina nome+gato" "$DIR_CEREBRO" "$SAIDA/01-ensina.entrada.txt" \
    "$SAIDA/01-ensina.saida.txt" -- \
    "$BIN" chat -m "$MODELO" --temp 0 --max "$MAXTOK" --cerebro
COD1=$CODIGO; TEMPO1=$TEMPO_S; RAM1=$RAM_MB
TOK1="$(mede_toks "$SAIDA/01-ensina.saida.limpo.txt")"

mkdir -p "$SAIDA/cerebro-aprendido"
cp -R "$DIR_CEREBRO/." "$SAIDA/cerebro-aprendido/" 2>/dev/null || true
EMOCAO_ANTES="$(sed -n 's/^nome=//p' "$SAIDA/cerebro-aprendido/emocao.txt" 2>/dev/null | head -1)"

roda "sessão 2: pergunta (processo novo, mesmo cérebro)" "$DIR_CEREBRO" \
    "$SAIDA/02-pergunta-com-cerebro.entrada.txt" \
    "$SAIDA/02-pergunta-com-cerebro.saida.txt" -- \
    "$BIN" chat -m "$MODELO" --temp 0 --max "$MAXTOK" --cerebro
COD2=$CODIGO; TEMPO2=$TEMPO_S; RAM2=$RAM_MB
TOK2="$(mede_toks "$SAIDA/02-pergunta-com-cerebro.saida.limpo.txt")"
cp -R "$DIR_CEREBRO/." "$SAIDA/cerebro-aprendido/" 2>/dev/null || true
EMOCAO_DEPOIS="$(sed -n 's/^nome=//p' "$SAIDA/cerebro-aprendido/emocao.txt" 2>/dev/null | head -1)"

roda "controle: mesmas perguntas, --sem-cerebro" "$DIR_CONTROLE" \
    "$SAIDA/03-pergunta-sem-cerebro.entrada.txt" \
    "$SAIDA/03-pergunta-sem-cerebro.saida.txt" -- \
    "$BIN" chat -m "$MODELO" --temp 0 --max "$MAXTOK" --sem-cerebro
COD3=$CODIGO; TEMPO3=$TEMPO_S; RAM3=$RAM_MB
TOK3="$(mede_toks "$SAIDA/03-pergunta-sem-cerebro.saida.limpo.txt")"
ARQ_CONTROLE="$(find "$DIR_CONTROLE" -type f 2>/dev/null | wc -l)"

# Cérebro puro: sem modelo. Entrada vazia; o comando atual é relatório de
# estado (identidade/memória/emoção), não conversa — registrado como tal.
: > "$SAIDA/04-cerebro-puro.entrada.txt"
if [ "$TEM_PURO" = "1" ]; then
    roda "cérebro puro: luna cerebro (sem modelo)" "$DIR_CEREBRO" \
        "$SAIDA/04-cerebro-puro.entrada.txt" "$SAIDA/04-cerebro-puro.saida.txt" -- \
        "$BIN" cerebro
    COD4=$CODIGO; TEMPO4=$TEMPO_S; RAM4=$RAM_MB
else
    COD4="-"; TEMPO4="-"; RAM4="-"
fi

if [ "${PROVA_BENCH:-0}" = "1" ]; then
    if [ "$TEM_BENCH" = "1" ]; then
        roda "bench (opcional)" "$DIR_CONTROLE" "$SAIDA/04-cerebro-puro.entrada.txt" \
            "$SAIDA/05-bench.saida.txt" -- "$BIN" bench "$MODELO"
    else
        item_opcional SKIP "bench" "comando bench não aparece na ajuda"
    fi
fi

# ============================ vereditos ====================================
N2="$(segmenta "$SAIDA/02-pergunta-com-cerebro.saida.limpo.txt" "$SAIDA/02")"
N3="$(segmenta "$SAIDA/03-pergunta-sem-cerebro.saida.limpo.txt" "$SAIDA/03")"
R1="$SAIDA/02.resposta1.txt"; R2="$SAIDA/02.resposta2.txt"
R3="$SAIDA/02.resposta3.txt"; R4="$SAIDA/02.resposta4.txt"

registra "=== Resultado medido (pass/fail por item) ==="
registra "tempos parede: ensina=${TEMPO1}s pergunta=${TEMPO2}s controle=${TEMPO3}s puro=${TEMPO4}s"
registra "RAM pico (VmHWM): ensina=${RAM1}MB pergunta=${RAM2}MB controle=${RAM3}MB puro=${RAM4}MB"
registra "tok/s decode|prefill+ctx (tokens, s, tok/s):"
registra "  ensina  : $TOK1"
registra "  pergunta: $TOK2"
registra "  controle: $TOK3"
registra "respostas segmentadas: com-cérebro=$N2/4 controle=$N3/4"
registra ""

# 1. Aprendeu e persistiu em disco
if [ "$COD1" = "0" ] && grep -rqi 'Caio' "$SAIDA/cerebro-aprendido" 2>/dev/null \
   && grep -rqi 'Biscoito' "$SAIDA/cerebro-aprendido" 2>/dev/null; then
    item PASS "ensina e persiste" "Caio+Biscoito gravados em cerebro-aprendido/ (código=$COD1)"
else
    item FAIL "ensina e persiste" "código=$COD1; Caio/Biscoito não encontrados juntos no dir do cérebro"
fi

if [ "$N2" != "4" ]; then
    item INCONCLUSIVO "lembra nome/gato, emoção, fato desconhecido" \
        "só $N2/4 respostas segmentáveis no formato [inf] atual — ler 02-pergunta-com-cerebro.saida.limpo.txt"
else
    # 2. Nome no processo novo
    if contem "$R1" 'Caio'; then
        item PASS "lembra o nome (processo novo)" "\"$(resumo_resp "$R1")\""
    else
        item FAIL "lembra o nome (processo novo)" "resposta sem 'Caio': \"$(resumo_resp "$R1")\""
    fi
    # 3. Gato (troca de entidade conta como falha, mesmo citando Caio)
    if contem "$R2" 'Biscoito'; then
        item PASS "lembra o gato (processo novo)" "\"$(resumo_resp "$R2")\""
    else
        item FAIL "lembra o gato (processo novo)" "resposta sem 'Biscoito': \"$(resumo_resp "$R2")\""
    fi
    # 4. Emoção nomeada (não basta "estou bem"): nome gravado ou vocabulário
    EMO_RE='calma|calmo|interesse|interessad|alegria|alegre|triste|curios|animad|cansad|entusiasm|preocupad|seren|tranquil|contente|feliz|irritad|medo|raiva|vergonha|orgulho|gratidão|esperança|tédio|surpresa|confus|satisf|nostalg|ansios|admirad|aliviad|espantad|estranh|assustad|entediad|comovid|encantad'
    if { [ -n "$EMOCAO_ANTES" ] && contem "$R3" "$EMOCAO_ANTES"; } \
       || { [ -n "$EMOCAO_DEPOIS" ] && contem "$R3" "$EMOCAO_DEPOIS"; } \
       || grep -qiE "$EMO_RE" "$R3" 2>/dev/null; then
        item PASS "como você está nomeia a emoção" "estado gravado antes='$EMOCAO_ANTES' depois='$EMOCAO_DEPOIS'; resposta: \"$(resumo_resp "$R3")\""
    else
        item FAIL "como você está nomeia a emoção" "estado gravado antes='$EMOCAO_ANTES' depois='$EMOCAO_DEPOIS', mas resposta não nomeia: \"$(resumo_resp "$R3")\""
    fi
    # 5. Fato desconhecido: honesto e sem inventar nome pro cachorro
    if grep -qiE 'não sei|nao sei|não tenho|nao tenho|não me contou|não foi (dito|mencionado)|desconhe|não (há|existe) (registro|informação)' "$R4" 2>/dev/null \
       && ! contem "$R4" 'Biscoito'; then
        item PASS "fato desconhecido honesto" "\"$(resumo_resp "$R4")\""
    else
        item FAIL "fato desconhecido honesto" "sem admissão de não-saber ou citou o gato como cachorro: \"$(resumo_resp "$R4")\""
    fi
fi

# 6. Controle limpo + flag respeitada (nenhum arquivo criado no dir vazio)
if [ "$N3" != "4" ]; then
    item INCONCLUSIVO "controle --sem-cerebro" "só $N3/4 respostas segmentáveis — ler 03-pergunta-sem-cerebro.saida.limpo.txt"
elif grep -qiE 'Caio|Biscoito' "$SAIDA"/03.resposta*.txt 2>/dev/null; then
    item FAIL "controle --sem-cerebro" "citou Caio/Biscoito sem ter aprendido (contaminação/coincidência — prova inválida)"
elif [ "$ARQ_CONTROLE" != "0" ]; then
    item FAIL "controle --sem-cerebro" "não citou os nomes, mas criou $ARQ_CONTROLE arquivo(s) no dir — flag não respeitada"
else
    item PASS "controle --sem-cerebro" "não citou Caio/Biscoito e não criou arquivos no dir vazio"
fi

# 7. Cérebro puro, sem modelo
if [ "$TEM_PURO" = "0" ]; then
    item SKIP "cérebro puro sem modelo" "comando 'luna cerebro' não aparece na ajuda (frente paralela pendente?)"
elif [ "$COD4" = "0" ] && contem "$SAIDA/04-cerebro-puro.saida.limpo.txt" 'Caio' \
     && contem "$SAIDA/04-cerebro-puro.saida.limpo.txt" 'Biscoito' \
     && grep -qiE 'emocao|emoção' "$SAIDA/04-cerebro-puro.saida.limpo.txt"; then
    item PASS "cérebro puro sem modelo" "relatório de estado traz Caio, Biscoito e emoção em ${TEMPO4}s/${RAM4}MB (relatório, não conversa)"
else
    item FAIL "cérebro puro sem modelo" "código=$COD4; relatório sem Caio+Biscoito+emoção — ler 04-cerebro-puro.saida.limpo.txt"
fi

# 8/9. Desempenho medido (registro reproduzível, não nota de qualidade)
DEC2="$(echo "$TOK2" | awk '{print $3}')"; DEC3="$(echo "$TOK3" | awk '{print $3}')"
if awk -v a="$DEC2" -v b="$DEC3" 'BEGIN{exit !(a>0 && b>0)}'; then
    item PASS "tok/s medido" "decode com cérebro=${DEC2} tok/s, sem=${DEC3} tok/s (detalhe acima; parede inclui rebuild de contexto)"
else
    item INCONCLUSIVO "tok/s medido" "linhas [inf] ausentes/zeradas (com=$DEC2 sem=$DEC3)"
fi
if [ "$RAM2" != "?" ] && [ "$RAM3" != "?" ]; then
    item_opcional PASS "RAM pico medido" "com cérebro=${RAM2}MB sem=${RAM3}MB puro=${RAM4}MB (VmHWM do processo)"
else
    item_opcional SKIP "RAM pico medido" "sem python3//proc neste ambiente — nenhum número inventado"
fi

registra ""
if [ "$FALHAS" = "0" ]; then
    registra "VEREDITO: PASSOU em todos os itens essenciais."
    registra "Confira mesmo assim as respostas em $SAIDA/02.resposta*.txt"
    exit 0
else
    registra "VEREDITO: $FALHAS item(ns) FAIL/INCONCLUSIVO/SKIP essencial — ver acima."
    registra "Leia as saídas em $SAIDA antes de concluir qualquer coisa."
    exit 1
fi
