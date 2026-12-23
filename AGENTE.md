# Luna agente (beta, sobre a cópia da estável 1.8.5)

Trabalho no repositório **Luna.cpp-beta**; o original só é atualizado depois
do checklist passar e com aprovação do Sergio.

## O que entrou
- `luna agente -m <modelo> [--pasta <dir>] "tarefa"` — loop de até 4 passos:
  o modelo pede uma ferramenta, o runtime executa e devolve o resultado.
- `luna ferramenta listar|ler|buscar|hora [arg] [--pasta <dir>]` — testa a
  ferramenta sem modelo.
- Ferramentas **só leitura**, presas à pasta-base (`--pasta`): `listar`,
  `ler:arquivo`, `buscar:termo`, `hora`. Sem shell, sem rede, sem escrita.
  Caminho fora da pasta é recusado. Resultado cortado em 3000 bytes pra não
  estourar o contexto do A32.
- Agente roda guloso (temp 0), ctx 1024, max 160 tokens: mais rápido e mais
  previsível em modelo pequeno.
- Parser aceita `<ferramenta>ler:nota.txt</ferramenta>` e também a forma
  curta `ler:nota.txt` (modelo pequeno erra a tag).

## Medido (VM, não A32)
- Suíte: 769 checks ok, 0 falhas (9 novos do agente: parse, sandbox,
  buscar/listar, ferramenta desconhecida não apaga nada).
- Bench Qwen2.5-0.5B Q4_K_M nesta VM: prefill lote 7,75 tok/s, decode
  6,40 tok/s, threads=4. Número da VM, não do telefone.
- Agente com Qwen2.5-0.5B: executou ferramenta de verdade, mas escolheu
  `listar` em vez de `ler` e a resposta final foi fraca. **Limite honesto:
  0.5B ainda não é agente confiável**; a ferramenta é segura e testada, o
  cérebro que chama é o gargalo. Modelo maior deve chamar melhor.

## No Termux (um comando por bloco)
```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
```
```
cmake --build build -j4
```
```
./build/luna_testes
```
```
./build/luna ferramenta listar --pasta ~/luna-agente
```
```
./build/luna agente -m qwen2.5 --pasta ~/luna-agente "quais arquivos tem aqui?"
```
```
./build/luna bench qwen2.5
```
Repetir o bench com `LUNA_THREADS=2`, `3`, `4`, `6` pra achar o melhor no A32.

## Próximas frentes
1. Medir bench/threads no A32 contra a baseline 1.8.5.
2. Agente: memória de notas com aprovação, escrita só com confirmação.
3. Promoção pro original só com checklist + aprovação do Sergio.

## Memória de notas/fatos com aprovação (frente 2, feita)
- Ferramentas novas: `notas` (leitura), `lembrar:fato` e `esquecer:termo`
  (escrita). Memória = `luna-notas.txt` dentro da pasta-base, uma linha
  `- [data hora] fato` por fato; teto 500 bytes/fato e 256 KB no arquivo;
  fato repetido não duplica; quebra de linha no fato vira espaço.
- **Escrita só com confirmação:** `lembrar`/`esquecer` param e mostram a
  proposta exata (fato/termo + arquivo) com `Aprovar? [s/N]`; só `s`/`sim`
  grava — Enter, `n`, outra palavra ou EOF = recusado, nada toca o disco,
  e o modelo recebe a recusa como resultado. O caminho sem aprovação
  (`executar_ferramenta`) recusa escrita sempre.
- Agente injeta as notas guardadas (cortadas em 1200 bytes) no contexto.
- Sandbox endurecido: caminho absoluto recusado e symlink pra fora da
  pasta não é seguido (ler/buscar/notas), inclusive `luna-notas.txt`
  como link — mesmo aprovado, não grava fora.
- Medido (VM): build Release OK; suíte **874 checks ok, 0 falhas**
  (33 novos desta frente; a árvore também tinha outra frente em
  andamento). Smoke de CLI: `n`/EOF/Enter não criam arquivo, `s` grava,
  `notas` lê, `esquecer` só apaga com `sim`.
- Testar sem modelo (um comando por bloco):
```
./build/luna ferramenta lembrar "meu gato se chama Breg" --pasta ~/luna-agente
```
```
./build/luna ferramenta notas --pasta ~/luna-agente
```
```
./build/luna ferramenta esquecer Breg --pasta ~/luna-agente
```

## Endurecimento (auditoria de seguranca, rodada seguinte)
- Use pasta dedicada (`~/luna-agente`), nao a casa inteira. Mesmo com
  pasta ampla: oculto/sensivel (`.ssh`, `.env`, `*token*`, `*secret*`,
  senha/chave) nao lista, nao le e nao entra no `buscar`; pasta-base `/`
  e recusada; base inexistente e erro claro.
- `ler` so arquivo comum e so os primeiros 64 KB (resultado cortado em
  3000 bytes): `.gguf` gigante nao estoura a memoria e FIFO/dispositivo
  e recusado sem travar. Notas tambem tem leitura limitada ao teto de
  256 KB e hardlink pra fora e recusado.
- `buscar` tem teto de varredura (2000 arquivos, profundidade 8).
- Proposta do `esquecer` mostra quantas e quais notas casam antes do
  `[s/N]`, com caminho absoluto. Temporario do `esquecer` e unico
  (cria so se nao existir): nao destroi arquivo preexistente.
- `hora` em 12 horas com manha/tarde/noite/madrugada.
- Sampler: correcao da frente sampler aplicada (semantica top-p
  renormalizado dentro do top-k assumida em comentario/teste, NaN de
  parametro, empate deterministico, `top_p=1` desliga o nucleo).

## Grammar de decisao + roteador deterministico (opt-in, frente agente)
- `luna agente -m <modelo> --decisao-grammar "tarefa"`: o passo de decisao
  gera sob GBNF interna — ou chamada valida
  (`<ferramenta>nome:arg</ferramenta>`, `ler:` so com arquivo que existe na
  pasta, `listar:` so com subpasta que existe ou vazio, sensivel/oculto
  fora) ou a palavra `RESPONDER` (conversa: a resposta final gera livre,
  sem grammar). Formato garantido; a escolha continua do modelo.
- `luna agente -m <modelo> --rota-regra "tarefa"`: roteador deterministico
  (regras pt-BR de alta precisao) tenta primeiro no pedido original e
  rotula `[rota: regra deterministica, nao foi o modelo]`; sem regra, o
  modelo decide. Escrita roteada continua parando no `[s/N]`.
  `luna ferramenta rotear "pedido"` mostra so a decisao da regra.
- Travas sempre ligadas: chamada identica repetida nao reexecuta (nem
  pergunta `[s/N]` de novo) e final que afirma escrita recusada/falha
  ganha `[aviso do luna: nada foi gravado nem apagado ...]`.
- Medicao held-out (60 casos novos selados antes de medir): regra sozinha
  39/60 ferramenta certa, 36/60 com argumento, 1 falso positivo — bem
  abaixo dos 76/76 na bateria que desenhou as regras (teto otimista).
  Por isso os dois flags nascem desligados: ligar e decisao do Sergio
  com o numero na mesa.
