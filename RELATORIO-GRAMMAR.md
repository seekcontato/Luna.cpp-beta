# Frente grammar — GBNF simples + modo JSON (Luna.cpp-beta)

Data: 2026-12-23 (madrugada, America/Sao_Paulo). Trabalho **só nesta
cópia isolada** (`frentes-motor/grammar/`, cópia de `trabalho-beta/` sem
`build/`). Nada publicado; `trabalho-beta/` e o original intocados
(sha256 de sampler/engine/main/testes conferido antes/depois: iguais).

## O que foi implementado

Máscara de gramática no sampling: antes de o sampler escolher, os
logits dos tokens cujo texto a gramática não aceita na posição atual
viram `-inf`; EOS/`<|im_end|>` só liberam com a gramática completa.
O modelo gera pelos próprios neurônios — a gramática só fecha o formato.

- `include/luna/grammar.h` + `src/grammar.cpp` (novo, ~890 linhas):
  - parser de subconjunto GBNF: regras nomeadas (`root` inicial),
    literais com escapes (`\n \r \t \\ \" \/ \xHH \uHHHH`), classes
    `[a-z]`/`[^...]`/faixas, grupos, alternância, `* + ? {m} {m,} {m,n}`,
    comentários `#`, `.` qualquer caractere (extensão nossa);
  - motor de estado = conjunto de pilhas de parser (aceita recursão à
    direita/aninhamento, ex. JSON dentro de JSON);
  - modo JSON interno compilado pelo mesmo parser (objeto/lista/string
    com escapes/número estrito/true/false/null, aninhamento livre);
  - erros claros com linha: sem `root`, regra duplicada/indefinida,
    literal/classe/grupo sem fechar, `{3,2}`, `\d`/`\w` (não suportado);
  - tetos anti-travamento (profundidade 512, configs 8192): recursão à
    esquerda bate no teto, marca `estourou_limite()` e avisa — não trava
    nem finge garantia;
  - máscara otimizada: índice do vocab por primeiro caractere +
    codepoints pré-decodificados + cache de transição por assinatura
    de classes + tabela ASCII por estado.
- `include/luna/engine.h` / `src/engine.cpp`: `ChatState.json_mode`,
  `grammar_text`, `grammar_note` + cache de peças do vocab. Em
  `chat_reply`: compila antes de consumir o turno (inválida = turno não
  consumido, motivo em `grammar_note`); máscara antes do sampler;
  token recusado/beco sem saída/corte por max_tokens viram aviso
  honesto, nunca texto inventado. Resumo de ramificação não é
  restringido (interno). Token especial nunca entra no texto sob
  gramática (com `--think`, pensamento é proibido).
- `src/main.cpp`: `--json` e `--grammar arq.gbnf` em run/chat/auto,
  validados **antes** de carregar o modelo; os dois juntos = erro;
  serve/agente ignoram com aviso no stderr (fora desta fatia);
  `grammar_note` impressa no run/chat.
- `GRAMMAR.md` (uso/subconjunto/limites) e `exemplos-grammar/`
  (`sim-nao.gbnf`, `resumo.gbnf`).
- CMake não precisou mudar: o glob `src/*.cpp` pega `grammar.cpp`.

Achado colateral: `usage()` do trabalho-beta tinha 22 `%s` para 20
argumentos (linhas families/gpu liam lixo — UB, warning `-Wformat`).
Corrigido **só nesta cópia** (22 argumentos); vale portar separado.

## Medido (VM, não A32)

- Build completo limpo (sem warnings) + `luna_testes`: **1872 checks,
  todos passaram** (82 são do `teste_grammar`: JSON válido/inválido,
  peças cortadas no meio, escape/UTF-8 partidos, GBNF, erros, recursão
  à esquerda, máscara+sampler guloso, índice == sem índice).
- Custo da máscara, vocab 151936 sintético, por token gerado:
  - dentro de string JSON (pior caso): **~9–16 ms**;
  - raiz JSON / número: **~2–5 ms**;
  - vocab 113 (MiniGPT): **0,01 ms**.
  (Primeira versão ingênua custava 2,5 s/token no pior caso; o cache
  de transição derrubou ~150×. No A32 não foi medido — com vocab de
  Qwen, espere custo visível por token, talvez 3–5× o da VM.)
- Ponta-a-ponta com GGUF sintético de pesos aleatórios
  (`tools/gerar_gguf_teste.py`, vocab por caractere sem `{}`/`[]`):
  - sem gramática: lixo (`áSíôÂ1iiáIIfffqSS54...`);
  - `--grammar sim-nao.gbnf`: exatamente `não`, parou sozinho;
  - `--json`: `55E22166144999` (número JSON sintaticamente válido),
    parou sozinho em 14 tokens, sem aviso de corte;
  - `--grammar resumo.gbnf --max 80`: formato inicial forçado
    (`Titulo: ...`), cortou no max e avisou `[gramatica] resposta
    cortada...` — parcial declarado, não fingido;
  - gramática inválida/arquivo ausente/`--json`+`--grammar`: erro
    claro, exit 1, antes de gerar.

## Limites honestos / não feito

- **Não testado com modelo real** (Qwen 0.5B etc.) nem no A32: a prova
  é sintética (pesos aleatórios forçados ao formato) + unitários.
  Formato ≠ conteúdo: modelo pequeno gera JSON válido e errado.
- Serve/HTTP/API sem gramática: falta `response_format`/campo
  `grammar` no `api_openai`/`httpserver` (próxima fatia natural).
- Agente não usa (formato de ferramenta é outro; JSON mode ali seria
  fatia própria, casando com a chamada de ferramenta).
- UTF-8 partido entre tokens: dentro de classe negada (string JSON)
  passa e remonta; literal acentuado da gramática exige o caractere
  inteiro num token só.
- JSON não valida par de surrogates em `\uXXXX`.
- Gramática vale para a resposta inteira de cada turno; não há
  "gramática só num trecho" nem lazy grammar (ativar após gatilho).

## Para promover (decisão do Sergio/coordenação)

Copiar os arquivos novos + deltas de engine/main/testes para a árvore
de trabalho, rodar a suíte lá, e testar no A32 com modelo real
(`--json` pedindo lista de gatos; medir tok/s com/sem). O `build/`
desta cópia ficou montado (15 MB no total) para rodar sem recompilar.
