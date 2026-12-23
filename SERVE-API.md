# Luna serve — API estilo OpenAI + agente só leitura (fatia beta)

Cópia isolada de trabalho (`frentes-motor/serve/`), a partir de
`trabalho-beta`. Nada publicado; original e árvore principal intocados.
Promoção só depois do checklist + aprovação do Sergio.

## O que entrou

### `GET /v1/models` e `POST /v1/chat/completions`
- Histórico completo a cada pedido (stateless): `system`/`developer` do
  cliente manda; sem system, entra o universal da Luna. Pedido `/v1` não
  lê nem grava o histórico/ramificações da conversa web (só o KV é
  reusado e a janela web recompõe no turno seguinte).
- `model` preenchido e diferente do carregado → 404 `model_not_found`
  (nunca ecoa nome falso, nunca troca de modelo por pedido de rede).
- `usage` com contagem real (prompt renderizado + tokens gerados),
  `finish_reason` real (`stop`/`length`/`tool_calls`), erro no formato
  `{"error":{message,type,param,code}}`.
- `stream:true` → SSE `chat.completion.chunk` + `data: [DONE]`
  (**bufferizado** nesta fatia: gera tudo, depois emite os chunks —
  protocolo válido, e com tools nunca sai argumento parcial não conferido).
- `temperature`/`top_p`/`max_tokens` (teto 4096) valem só neste pedido.
  `stop` (string ou até 4) para e não entra na saída.
- Campo que mudaria o sentido e não é feito (`response_format`,
  `logprobs`, `n>1`, parte de imagem/áudio…) → 400
  `unsupported_parameter` nomeando o campo. Fingir, não.

### Tools do cliente (`tools`/`tool_calls`)
Quem executa é o **cliente**: o modelo pede, a resposta traz
`tool_calls` (`arguments` é string JSON, `content:null`,
`finish_reason:"tool_calls"`), o cliente executa e devolve
`{"role":"tool","tool_call_id":...}` no pedido seguinte. A Luna **nunca
executa** tool declarada pelo cliente e nunca mapeia nome igual para a
ferramenta interna (mesmo nome, donos diferentes).

- Catálogo compacto no prompt; modelo responde
  `<tool_call>{"name":...,"arguments":{...}}</tool_call>`.
- Chamada só sai depois de conferida: nome declarado, argumentos objeto
  JSON, obrigatórios presentes, tipos do subconjunto
  (`type`/`required`/`properties`/`enum`/`additionalProperties:false`),
  `tool_choice` (`auto`/`none`/`required`/forçado) e teto paralelo
  (padrão `parallel_tool_calls:false`, desvio documentado p/ modelo
  pequeno; `true` permite até 4).
- Chamada inválida: em `auto` vira texto limpo sem tags; em
  `required`/forçado, uma nova tentativa interna com o erro anexado
  (temp 0), depois 502 `tool_call_invalid`. Argumento faltando nunca é
  inventado pela Luna.
- Tetos: 32 tools, schema ≤ 8 KB/tool, 200 mensagens. `strict:true` é
  aceito, mas a garantia é a conferência acima — não há constrained
  decoding no sampler, e prometer `strict` sem isso seria fingir.

### Agente por rede (`POST /api/agente`) — só leitura, desligado por padrão
```
export LUNA_SERVE_API_KEY=<chave longa>
./build/luna serve -m <modelo> --agente --pasta ~/luna-agente
```
- Sem `--agente`, a rota nem existe (404). Com `--agente`: exige
  `--pasta` dedicada explícita (recusa `.`, `~`, `/`, home, inexistente)
  e `LUNA_SERVE_API_KEY` — sem chave, **recusa subir** (fail-closed).
- Bind padrão com agente: `127.0.0.1`. Abrir p/ LAN é `--host 0.0.0.0`
  explícito, com aviso: HTTP puro trafega chave/conteúdo em claro na
  rede local; nunca port-forward p/ internet, acesso remoto só via túnel.
- Cliente manda **só** `{"tarefa":"..."}` (corpo ≤ 16 KB, tarefa ≤ 2000
  caracteres). Pasta, ferramentas, passos (4), temp 0 e teto de tokens
  (160/passo) são fixados no servidor — nada disso vem do JSON.
- Ferramentas **só leitura**: `listar`, `ler`, `buscar`, `hora`, `notas`,
  sandbox na pasta (mesmas travas do agente CLI: symlink/traversal/
  oculto-sensível recusados, resultado cortado). `lembrar`/`esquecer` e
  qualquer outra são recusadas sem tocar o disco — escrita por rede não
  entra (sem `[s/N]` na tela, quem pede não pode se aprovar).
- Resposta lista cada passo (ferramenta + argumento + ok + bytes):
  nada de leitura silenciosa. Log só com metadados, nunca conteúdo/chave.
- Defesas da rota: `Authorization: Bearer` sempre, sem CORS,
  `Content-Type: application/json` obrigatório (415), `Host` conferido
  (anti DNS-rebinding), um agente por vez (segundo → 429), timeout de
  socket de 10 s e teto de 8 conexões simultâneas (503 acima disso).
- Com chave definida, `/v1/*` também exige `Authorization: Bearer`
  (comparação em tempo constante). Sem chave e sem agente, o
  comportamento histórico da web continua (bind `0.0.0.0`, sem auth) —
  só rede local confiável.

## Exemplo (cliente OpenAI)
```python
from openai import OpenAI
cli = OpenAI(base_url="http://localhost:8080/v1", api_key="<LUNA_SERVE_API_KEY>")
r = cli.chat.completions.create(model="", messages=[{"role": "user", "content": "oi"}])
print(r.choices[0].message.content)
```

## Limites honestos
- Compatível com o **protocolo** ≠ modelo pequeno chamando tool direito:
  o Qwen2.5-0.5B já escolheu a ferramenta errada no agente CLI. A
  conferência impede chamada quebrada de sair; não faz o modelo acertar.
  Acerto com modelo real no A32 ainda não foi medido nesta fatia.
- Stream bufferizado (acima); um pedido de geração por vez (mutex + KV
  único), sem cancelamento quando o cliente desiste no meio.
- Sem TLS, sem multiusuário, sem escopos de chave: quem tem a chave tem
  `/v1` e, se ligado, o agente de leitura da pasta dedicada.
- `/v1/responses`, `/v1/embeddings`, áudio/imagem de entrada: fora.

## Testar (um comando por bloco, Termux)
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
export LUNA_SERVE_API_KEY=troque-esta-chave-longa
```
```
./build/luna serve -m qwen2.5 --agente --pasta ~/luna-agente
```
```
curl -s localhost:8080/v1/models -H "Authorization: Bearer troque-esta-chave-longa"
```
```
curl -s localhost:8080/api/agente -H "Authorization: Bearer troque-esta-chave-longa" -H "Content-Type: application/json" -d '{"tarefa":"quais arquivos tem aqui?"}'
```
