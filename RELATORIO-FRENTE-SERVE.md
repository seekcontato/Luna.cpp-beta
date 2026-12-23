# Relatório — frente serve/API estilo OpenAI + agente só leitura

Data: 2026-12-23 (madrugada, America/Sao_Paulo). Cópia isolada em
`~/workspace/luna-separacao/frentes-motor/serve/`, feita de
`trabalho-beta` (sem `.git`, sem `build` da origem). **Nada publicado;
original e árvore principal (`trabalho-beta`) intocados.**

## Fatia implementada
1. **API estilo OpenAI** (`include/luna/api_openai.h`, `src/api_openai.cpp`,
   camada pura sem socket/modelo; rotas em `src/httpserver.cpp`):
   `GET /v1/models`, `POST /v1/chat/completions` stateless (histórico
   completo do pedido; não toca histórico/ramificações da web), `usage`
   e `finish_reason` reais, erro `{"error":{message,type,param,code}}`,
   SSE bufferizado com `[DONE]`, `model` divergente → 404
   `model_not_found`, campo não suportado que mudaria o sentido → 400
   nomeando o campo.
2. **Tools do cliente** (`tools`/`tool_calls`/`tool_choice`): quem executa
   é o cliente; a Luna nunca executa tool do cliente nem mapeia nome
   igual p/ ferramenta interna. Chamada conferida antes de sair (nome
   declarado, obrigatórios, tipos/enum/`additionalProperties:false`,
   teto paralelo; padrão `parallel_tool_calls:false`). Inválida em
   `auto` vira texto limpo; em `required`/forçado, 1 retry interno
   temp 0 e depois 502 `tool_call_invalid`.
3. **Agente por rede só leitura** (`POST /api/agente`, desligado por
   padrão → 404 sem `--agente`): exige `--pasta` dedicada explícita
   (recusa `.`/`~`/`/`/home/inexistente) + `LUNA_SERVE_API_KEY`, senão
   recusa subir; bind padrão `127.0.0.1` com agente (`--host` explícito
   p/ LAN, com aviso de HTTP puro); cliente manda só `tarefa`
   (≤16 KB/2000 caracteres); ferramentas só `listar/ler/buscar/hora/notas`
   na sandbox existente (`executar_ferramenta_leitura` recusa
   `lembrar`/`esquecer`/desconhecida sem tocar o disco); resposta lista
   os passos; Bearer sempre, sem CORS na rota, `Content-Type` JSON
   (415), `Host` conferido (403), um agente por vez (429), timeout de
   socket 10 s, teto de 8 conexões (503).
4. **Seam stateless no motor** (`generate_stateless` em
   `engine.h/.cpp`): renderiza mensagens por template da família
   (ChatML/llama3/plain), system do cliente manda, resultado de tool
   delimitado como dado, contexto estourado = erro com números (sem
   truncar em silêncio), sampling do pedido não vaza p/ web.
5. CLI: `luna serve [--host IP] [--agente --pasta <dir>]` + `SERVE-API.md`.
   De quebra: `usage()` tinha 22 `%s` e 21 argumentos (bug preexistente
   na base) — corrigido na cópia.

Arquivos novos: `api_openai.h/.cpp`, `SERVE-API.md`, este relatório.
Alterados: `agente.h/.cpp`, `engine.h/.cpp`, `httpserver.h/.cpp`,
`main.cpp`, `tests/teste_unidade.cpp` (função
`teste_api_openai_e_serve`). CMake não precisou mudar (glob de `src/`).

## Medido (VM, não A32)
- Build Release OK, sem warnings novos.
- Suíte completa: **1896 checks ok, 0 falhas** (com o mini-GPT de teste
  presente, incluindo o `teste_httpserver` legado; sem ele, 1847 ok e o
  httpserver é pulado). Só pulou o embed real (sem Qwen2.5-0.5B na VM).
- Smoke de integração com `mini-gpt-teste.gguf` gerado na hora (pesos
  aleatórios, texto sem sentido — só caminho; arquivo removido depois):
  `/v1/models` 401 sem chave / 200 com; chat 200 com `usage` real e
  `finish_reason:"length"`; stream SSE com chunks + usage + `[DONE]`;
  modelo errado 404; agente sem chave 401, Host estranho 403,
  `text/plain` 415; agente desligado 404; subir com agente sem
  chave/pasta/home → exit 1 com mensagem pt-BR. A tarefa do agente no
  mini (ctx 128) devolveu 400 de contexto estourado com os números —
  o loop com modelo real de ctx maior não foi exercitado aqui.

## Limites honestos / não medido
- Acerto de tool calling e do agente com modelo real (Qwen2.5-0.5B) e
  no A32: **não medido** nesta frente. Protocolo compatível ≠ modelo
  pequeno chamando certo; a conferência barra chamada quebrada.
- Stream bufferizado; um pedido de geração por vez; sem cancelamento
  de geração, TLS, multiusuário ou escopos de chave.
- Sem chave e sem agente, o serve mantém o comportamento histórico
  (bind `0.0.0.0`, web sem auth) — decisão de compatibilidade; fechar
  isso é decisão do Sergio (desenho api-compat §12.1).
- SDK oficial da OpenAI não foi rodado contra o serve (critério do
  desenho §11.2 fica p/ integração).

## Próximo passo sugerido
Integrar na árvore beta só após revisão, rodar bateria de tool calling
com o modelo real + SDK oficial, e medir no A32 antes de qualquer
promoção (checklist + aprovação do Sergio, como sempre).
