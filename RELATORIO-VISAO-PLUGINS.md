# Relatório — visão por plugins/câmera/tela + porta de jogo

Data: 2026-12-29. Árvore: Luna.cpp-beta (trabalho local, **não publicado** —
aguardando aprovação do Sergio; a árvore local já estava suja com o
trabalho publicado anteriormente não commitado localmente).

## O que entrou

- **Sinal visual no serve**: `POST /api/visao/sinal` (binário
  JPEG/PNG/PPM/BMP ou JSON base64), `GET /api/visao/status`,
  `POST /api/visao/limpar`. Frame mais recente por fonte, expira em
  120 s, consumido por um turno do chat/ligação.
- **Injeção real no modelo**: codifica com SigLIP2+LFM2 (mmproj,
  mesmo pipeline do `describe`, tiling incluído) e injeta os
  embeddings no KV dentro do turno do usuário, com marcadores
  `<|image_start|>` etc. (engine: `SinalVisualPendente`).
- **Fontes alternáveis**: seletor selfie/traseira/tela na página
  (`facingMode` + `getDisplayMedia` com aviso honesto quando o
  navegador/Android não suporta captura de tela), botão 👁️ Olho,
  frame JPEG ~512 px a cada 3 s. Protocolo: campo/header
  `fonte=selfie|traseira|tela|plugin`.
- **Rota honesta**: `rota_visual`/`nota_visual` na resposta do chat
  e no `done` da ligação SSE; sem modelo VL/mmproj o sinal é
  recusado 503 com o motivo (nunca finge que viu).
- **Limites/segurança**: frame até 2 MiB, lados 8-4096 px, ~1 frame/s
  por fonte (429, conferido antes do decode), teto de fontes na
  guarda/limitador, dimensões conferidas no cabeçalho antes de
  alocar e inflate do PNG limitado ao tamanho declarado (bomba
  recusada), sem chave só loopback 127.0.0.0/8, com chave Bearer
  pode vir da LAN; mesma trava de origem/CSRF do legado. Revisão
  pré-publicação: o frame só é consumido em turno loopback ou
  autenticado — turno da LAN sem chave não rouba o sinal (idem
  memória: não injeta perfil nem registra no cofre).
- **Serve**: `--mmproj <arquivo>` (sem flag, procura `*mmproj*` nas
  pastas de modelo, sem chutar quando ambíguo).
- **Plugin de exemplo**: `ferramentas/visao/plugin_tela.py`
  (captura de tela onde o aparelho permite, `--arquivo`, `--demo`,
  `--acoes` só registra).
- **Comandos de jogo (opt-in, desligado por padrão)**:
  `--acoes-jogo`; `POST /api/jogo/acao` (toque/arrastar/tecla/
  esperar, coordenadas 0..1), `GET /api/jogo/acoes`,
  `POST /api/jogo/aprovar`. **Nada executa toque/tecla**: aprovada =
  `aprovada_registrada`, `executada:false`, rota
  `acao:registrada-nao-executada`.
- **Demonstrações**: `POST/GET /api/jogo/demonstracao(es)` atrás do
  mesmo opt-in `--acoes-jogo` (sem a flag, 403) — sinal visual
  (metadados do frame) + comando do usuário + resultado em memória
  local `~/.luna/demonstracoes.jsonl` (teto 4 MiB com compactação,
  `acao_tipo` em lista fechada), recuperado ao reiniciar com a
  flag, padrões por contagem. Rótulo: aprendizado por
  demonstração/memória, **não é treino do GGUF**.
- **Docs**: `docs/VISAO-PLUGINS.md`.

## Testes (VM)

- `luna_testes_visao_sinal`: **47 checks, 0 falhas** (base64, formato,
  fonte, validação, rate, guarda/expiração, recusa sem visão, ações,
  aprovação sem executar, demonstrações/padrões/recuperação, PNG
  bomba/dimensão, tetos de fontes, `acao_tipo` validado).
- `tests/testar_visao_sinal.py`: integração HTTP **13/13** (status,
  503 sem VL, jogo+demonstrações 403 desligado, seletor na página,
  ação aprovada não executada, demonstração com opt-in, generate
  intacto).
- Regressão: `luna_testes` todos passaram; `luna_testes_ligacao`
  56 checks, 0 falhas. Build Release limpo.

## Limites honestos

- **Sem modelo VL na VM**: codificação+injeção com LFM2.5-VL real
  não foi exercitada aqui (só recusa/validação/encanamento). O teste
  que vale é no A32 do Sergio com LFM2.5-VL + mmproj dele.
- Câmera/tela no navegador real do A32 não testados; captura de
  tela no Chrome Android provavelmente ausente (página avisa).
- Uma imagem por turno; imagem antiga não volta em recomposição de
  janela (histórico guarda anotação em texto).
- Frame a cada 3 s ≠ visão contínua em tempo real: enxerga o frame
  do momento da pergunta; encoder custa tempo no aparelho.
- Ações de jogo não executam nada nesta rodada, por decisão.
- Demonstrações são memória/padrões, não treino do modelo.

## Para testar no A32 (após aprovação/publicação)

```
./build/luna serve -m ~/storage/shared/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf --mmproj ~/storage/shared/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf --port 8090 --host 127.0.0.1
```

Abrir `http://127.0.0.1:8090`, tocar 📞 Ligar, escolher
selfie/traseira/tela, 👁️ Olho, e perguntar "o que você está vendo?".
