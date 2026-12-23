# Gramática restritiva (GBNF simples + modo JSON)

Força o **formato** da resposta sem trocar o modelo: antes de o sampler
escolher cada token, os logits dos tokens cujo texto a gramática não
aceita naquela posição viram `-inf`. O modelo continua gerando pelos
próprios neurônios — só não consegue sair do formato. O EOS/`<|im_end|>`
só é liberado quando a gramática já está completa.

## Uso

```sh
# JSON válido garantido (se completar dentro do --max):
luna run <modelo> "liste 3 gatos com nome e idade em JSON" --json --max 300

# Gramática própria:
luna run <modelo> "voce gosta de gatos?" --grammar exemplos-grammar/sim-nao.gbnf
luna chat -m <modelo> --json
luna auto -m <modelo> --grammar minha.gbnf
```

Vale em `run`/`chat`/`auto`. **Não** vale ainda no `serve` (HTTP/API) nem
no `agente` — nesses, a opção é ignorada com aviso no stderr.

Se a resposta for cortada (`--max`/janela) antes de completar, ou cair
num beco sem saída (nenhum token do vocabulário continua o formato), o
programa avisa `[gramatica] ...` e o texto parcial pode ser inválido —
ele nunca finge que completou.

## Subconjunto GBNF suportado

```
root   ::= "sim" | "não"              # regra inicial é sempre root
valor  ::= "{" chave ":" numero "}"   # referência a outra regra
chave  ::= "\"" [a-z]+ "\""
numero ::= [0-9]+ ("." [0-9]+)?
```

- literais `"..."` com escapes `\n \r \t \\ \" \/ \xHH \uHHHH`;
- classes `[a-z]`, `[^"\\]`, faixas, negação, escapes idem + `\] \[ \^ \-`;
- grupos `( ... )`, alternância `|`;
- repetições `*` `+` `?` `{m}` `{m,}` `{m,n}`;
- comentários `#` até o fim da linha;
- `.` = qualquer caractere (extensão nossa; GBNF clássico não tem);
- uma regra por linha; alternativa pode continuar na linha seguinte
  começando com `|` (ou com `|` no fim da linha anterior, dentro de
  grupo a quebra de linha é livre).

Fora do subconjunto, com **erro claro** na compilação (antes de carregar
o modelo): regra sem `root`, regra duplicada/indefinida, literal/classe/
grupo sem fechar, `{3,2}`, escapes tipo `\d`/`\w` (escreva `[0-9]`).

**Recursão à esquerda não é suportada** (`root ::= root "x" | "y"`): o
motor bate no teto interno de pilhas, marca o limite e avisa que a
garantia ficou incompleta. Reescreva com repetição: `root ::= "y" "x"*`.

## Modo JSON

Gramática interna (mesmo motor) de JSON válido: objeto, lista, string
(com escapes `\" \\ \/ \b \f \n \r \t \uXXXX`), número (sem zero à
esquerda, sem `+`, fração/expoente nos moldes), `true`/`false`/`null`,
aninhamento livre, espaços nas bordas. Não valida par de surrogates em
`\uXXXX` nem o **conteúdo** (chaves que você pediu etc.) — formato, não
significado: modelo pequeno pode gerar JSON válido e errado.

## Limites honestos

- **Custo por token**: a máscara examina o vocabulário inteiro (com
  índice por primeiro caractere). Medido na VM no pior caso (dentro de
  string, vocab 151936): ver `RELATORIO-GRAMMAR.md`. No A32 não foi
  medido — espere custo visível por token em modelo de vocab grande.
- **UTF-8 partido entre tokens**: byte solto dentro de classe negada
  (texto de string JSON) passa e se remonta na saída. Já um literal
  acentuado da gramática (`"não"`) exige o caractere inteiro num token
  só; token que parte o `ã` em bytes é proibido nesse ponto (o modelo
  usa outro token ou cai no aviso de beco sem saída).
- Token especial (`<|im_end|>`, `<think>`...) nunca entra no texto sob
  gramática; com `--think`, os tokens de pensamento são proibidos e a
  resposta sai direto no formato (aviso na tela).
- A gramática vale para a **resposta inteira** de cada turno; o resumo
  interno de ramificação não é restringido (é interno, não é resposta).
