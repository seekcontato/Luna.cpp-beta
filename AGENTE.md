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
./build/luna ferramenta listar --pasta ~
```
```
./build/luna agente -m qwen2.5 --pasta ~ "quais arquivos tem aqui?"
```
```
./build/luna bench qwen2.5
```
Repetir o bench com `LUNA_THREADS=2`, `3`, `4`, `6` pra achar o melhor no A32.

## Próximas frentes
1. Medir bench/threads no A32 contra a baseline 1.8.5.
2. Agente: memória de notas com aprovação, escrita só com confirmação.
3. Promoção pro original só com checklist + aprovação do Sergio.
