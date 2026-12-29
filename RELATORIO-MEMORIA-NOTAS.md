# Relatório — memória tipo Obsidian no aplicativo (beta, não publicado)

Pedido do Sergio (2026-12-29): aplicativo guarda o que ele diz em
blocos de notas, lembra o importante (nome, idade, o que faz,
gostos) e a IA recorda como lembrança importante. No beta.

## O que entrou

- `include/luna/memoria_notas.h` + `src/memoria_notas.cpp`: cofre
  markdown local (`~/.luna/memoria` padrão), `Perfil.md` +
  `Conversas/*.md` com `[[links]]` e frontmatter (tipo/origem/data).
- Extração por regra pt-BR do que o usuário disse: nome, idade,
  cidade, trabalho, gosto/não-gosto, projeto, preferência — com
  origem/data, dedup, categoria única substitui. Sem padrão, nenhum
  fato (não inventa).
- Sinal mínimo (~700 chars: perfil + até 3 notas relevantes) injetado
  antes da pergunta no chat do serve, na ligação (generate + SSE) e
  no chat do terminal. Rota `memoria:app-notas fatos=N notas=M` no
  `done`/terminal. Histórico guarda só a pergunta original.
- Registro do turno depois da resposta (conversa/ligação), nota da
  sessão com marca do que foi guardado e por qual rota.
- CRUD: API `/api/memoria/*` (status/notas/nota/busca/apagar) com a
  mesma trava da visão (sem chave, só loopback), só `.md` no cofre,
  sem `..`; CLI `luna memoria listar|perfil|buscar|ver|apagar`;
  `/memoria` no chat. Flags `--sem-memoria`, `--memoria <pasta>`.
- **Segurança (revisão pré-publicação)**: sinal/registro só em turno
  loopback ou autenticado com chave — turno da LAN sem chave não
  recebe o perfil nem envenena o `Perfil.md` (chat e ligação).
  Tetos: nota 512 KiB, busca até 1000 notas/256 KiB/8 termos, perfil
  até 200 fatos, nota de conversa gira ao encher. Testes usam nome/
  cidade fictícios.
- Docs: `docs/MEMORIA-NOTAS.md`.

## Testes (VM)

- `luna_testes_memoria`: 37 checks, 0 falhas (extração, perfil,
  substituição/dedup, links, sinal+rota+teto, busca, CRUD, trava de
  caminho, desligado não registra/injeta, tetos de busca/fatos).
- `tests/testar_memoria.py`: 9/9 + bloco LAN (serve real com modelo
  mini: status, turno guarda perfil+conversa, `rota_memoria` no
  done, busca, escrever/apagar, trava; turno LAN sem chave não
  injeta/registra — pula onde o ambiente bloqueia TCP de LAN).
- Regressão: `luna_testes` todos passaram; `luna_testes_ligacao`
  56/56. Build Release limpo.

## Limites honestos

- Quem guarda é o app; modelo não salva nem treina. Extração por
  regra pode errar recorte; valores sem acento.
- Modelo pequeno pode usar mal o sinal — não medido com modelo real
  nesta rodada (mini sintético na integração prova o encanamento).
- Não testado no A32/Termux nem com Obsidian de verdade (formato é
  markdown + [[links]] padrão).
- Nada publicado; árvore já estava suja com rodadas anteriores.
