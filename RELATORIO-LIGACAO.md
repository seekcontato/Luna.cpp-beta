# Relatório — integração da ligação em tempo real (Luna.cpp-beta)

Data: 2026-12-23. Integrado na árvore `trabalho-beta/` a partir das
frentes `frentes-ligacao/{cliente,servidor,latencia,testes}`.
**Nada publicado** (publicar é decisão do Sergio, por versão).
Repositório original intacto. Backup pré-integração:
`../backups/trabalho-beta-pre-ligacao-20261223.tar.gz` (40 MB, sem
`build/`/`outputs/`).

## Decisão de protocolo: rotas alias (cliente) + sessão SSE mantida

As frentes falavam protocolos diferentes. Reconciliação escolhida, a
mais simples e robusta: **o cliente do navegador usa as rotas alias**
que ele já falava, agora implementadas no servidor; **a sessão SSE do
servidor fica mantida e testada** como alternativa orquestrada, sem o
cliente depender dela.

Por quê: reescrever o cliente JS (802 linhas, VAD/barge-in/fila de
fala testados) pra consumir SSE com áudio base64 seria a maior mudança
sem teste de navegador possível aqui, duplicando no servidor o corte
de frases e a fila de reprodução que o cliente já faz bem. As alias
são duas rotas pequenas sobre helpers que já existiam.

```
Cliente (botão Ligar na página)          Servidor
POST /api/voz/transcrever          ->    Whisper final (espera a vez)
POST /api/ligacao/transcrever-parcial -> Whisper parcial (try_lock:
                                         ocupado = 429, nunca enfileira)
POST /api/generate (NDJSON)        ->    LLM streaming; done traz
                                         "cancelado":true|false
POST /api/voz/falar                ->    Piper por frase (ou formante
                                         rotulado, sem onnxruntime)
POST /api/ligacao/cancelar         ->    barge-in: {sessao,turno} para
                                         o generate em voo
POST/GET /api/voz/sessao/*         ->    sessão SSE completa (chunks
                                         PCM, eventos, cancelar) —
                                         mantida, cliente não usa
```

Correlação: cliente manda `X-Luna-Sessao`/`X-Luna-Turno`; o servidor
registra a geração em voo com esses ids. Cancel atrasado de turno
velho ou de outra sessão **não** mata o turno novo (testado).

## O que foi integrado/corrigido

- **P0 SIGPIPE corrigido** (achado da frente testes: abortar o
  generate matava o serve, exit −13): `send_raw` usa `MSG_NOSIGNAL`
  e o serve faz `signal(SIGPIPE, SIG_IGN)` na subida. Send falho vira
  `conn_alive=false` e cancela a geração. Reprodução original agora
  passa 3× (abort com RST, serve vivo e respondendo).
- **Cancelamento real no generate**: flag atômica compartilhada
  registrada por sessão/turno, conferida pelo engine antes de cada
  token (`chat_reply(..., cancelar)` da frente servidor). Barge-in
  para o LLM no próximo token e libera o `g_mutex` — antes só parava
  de enviar e a geração órfã segurava a fila. Cancelar durante a
  espera no mutex também vale. Prefill não é interrompível (limite
  do engine). Whisper/Piper em voo terminam por dentro; o cliente
  descarta o resultado (não há como interromper os dois no meio).
- **Cliente embutido na página**: `ferramentas/ligacao/ligacao.js`
  (fonte única) injetado verbatim no `httpserver.cpp` via
  `ferramentas/ligacao/gerar-patch.py`; painel com botão Ligar,
  orbe de estado, VAD adaptativo com pré-roll de 300 ms, endpoint de
  700 ms, barge-in com limiar maior durante a fala, TTS por frase
  com fila sem gap. Desligar no meio do turno também avisa o
  servidor pra cancelar.
- **Config de ligação curta**: cliente pede `temp 0.5`,
  `max_tokens 48` (1–2 frases faladas); servidor impõe teto de 96
  quando `X-Luna-Sessao` vem presente. Sessão SSE: padrão 48, teto
  160, temp padrão 0.5 (antes 160/512/0.7). Chat de texto mantém os
  campos da página.
- **Parcial desligada por padrão** (checkbox liga): a frente latência
  mediu que cada parcial é um Whisper inteiro (RTF > 1) — não
  acelera o final, compete por CPU e pode atrasar a transcrição que
  vale. Ligada, ela é espaçada (4 s) e o servidor responde 429 se o
  Whisper estiver ocupado, em vez de enfileirar.
- Servidor da frente integrado inteiro: `ligacao.h/.cpp` (sessão,
  VAD de endpoint, agenda/recuo do parcial, cortador de frases,
  filas limitadas), rotas SSE, mutexes separados Whisper/Piper,
  alvo `luna_testes_ligacao`, `SERVE-API.md` atualizado.

## Medido na VM nesta integração (2026-12-23)

Build Release limpo. Suítes uma de cada vez, todas verdes:

| Suíte | Resultado |
|---|---|
| `luna_testes` (unidade) | 2340 checks ok |
| `luna_testes_ligacao` | 56 checks, 0 falhas |
| `luna_testes_tts` | 42/42 |
| `luna_testes_tts_backend` | 65/65 |
| `luna_testes_transcricao` | 64/64 |
| `luna_testes_pipeline` | 16/16 |
| cliente Node (`ferramentas/ligacao/testes-ligacao.js`) | 14/14 |
| `tests/testar_ligacao.py` (sessão SSE, serve real) | 20/20 |
| `tests/testar_ligacao_alias.py` (novo: alias+SIGPIPE+cancelar) | 17/17 |
| bateria da frente testes contra o binário novo | 35 PASS, 11 GAP, 0 FAIL (antes 32/13/0) |

Detalhes medidos: generate cancelado parou com 5 tokens de um teto de
96 e o turno seguinte gerou normal; parcial de janela de 2,0 s levou
**3,16 s** de Whisper (RTF ≈ 1,6) e o final de 1,5 s, **2,95 s** —
tom sintético + mini-gpt de teste: prova encanamento e custo, não
qualidade de conversa nem transcrição de voz humana. TTS da
integração foi o **formante rotulado** (build da VM sem
onnxruntime), não o Piper.

## Limites honestos

- **Nada rodou no A32 nem em navegador de verdade.** Microfone,
  AudioWorklet, cancelamento de eco e tempos no aparelho são desenho
  + testes de lógica/encanamento. O veredito é o teste do Sergio.
- **Primeiro áudio é questão de segundos, não de ligação fluida.**
  Orçamento composto da frente latência (VM, residente): ~7,5–8,5 s
  do fim da fala até ouvir a Luna, dominado pelo Whisper base
  (piso de 750 frames do encoder: qualquer áudio ≤15 s paga o mesmo
  encode; parcial de 1 s custou 4,0–4,3 s em processo novo). No A32
  ninguém mediu: a estimativa da frente servidor é 6–17 s. Quem
  corta isso é Whisper menor (tiny) ou encoder menor — decisão com
  número do aparelho na mão, não promessa.
- **Parcial não acelera nada** com o Whisper base (RTF > 1); serve
  só pra mostrar texto enquanto fala, ao custo de CPU. Por isso
  desligada por padrão.
- Eco depende do aparelho/navegador honrar `echoCancellation`; sem
  isso, alto-falante pode fazer a Luna se ouvir (fone resolve). VAD
  é só energia: TV/conversa ao fundo pode abrir turno falso.
- Mic só em contexto seguro: `http://127.0.0.1:<porta>` no próprio
  aparelho (ou HTTPS). IP da rede em HTTP puro não libera.
- GAPs que continuam (bateria, 11): bind padrão ainda `0.0.0.0` sem
  chave (voz alcançável na LAN — usar `--host 127.0.0.1`, abaixo;
  mudar o padrão é decisão do Sergio porque quebra acesso LAN ao
  chat), estado/histórico global único entre clientes, 2ª geração
  espera no mutex sem 429, corpo >4 MB fecha sem 413, TTS >1200
  chars corta calado, chave em `localStorage`. Nenhum bloqueia o
  teste da ligação em `127.0.0.1`; todos registrados, não escondidos.
- Um LLM/Whisper/Piper por vez (KV e modelos únicos): ligação é de
  um usuário por vez, como o resto do serve.

## Testar no A32 (Termux, um comando por bloco)

Entrar na pasta do clone beta no celular (ajustar se o nome for outro):

```
cd ~/Luna.cpp-beta
```

Configurar o build com testes:

```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
```

Compilar (no A32 demora; `-j4` é o equilíbrio da frente latência):

```
cmake --build build -j4
```

Testes da ligação (lógica da sessão):

```
./build/luna_testes_ligacao
```

Integração alias + SIGPIPE + cancelamento (precisa do modelo de teste
e do Whisper nos caminhos abaixo; ajustar os caminhos aos do aparelho):

```
python3 tests/testar_ligacao_alias.py --bin build/luna --modelo models/mini-gpt-teste.gguf --whisper ~/Modelos/ggml-base-q5_1.bin
```

Subir o serve pra ligação de verdade (modelo pequeno, ctx 1024,
só loopback — é onde o microfone libera):

```
LUNA_THREADS=4 ./build/luna serve -m ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --ctx 1024 --whisper ~/Modelos/ggml-base-q5_1.bin --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx
```

Abrir no navegador do próprio aparelho: `http://127.0.0.1:8080`,
tocar em **📞 Ligar**, permitir o microfone. Orbe verde = ouvindo;
falar e parar ~0,7 s → transcreve, pensa e responde em voz por
frases; falar por cima no meio da resposta tem que cortar o áudio e
ouvir a nova frase. Anotar: tempo até a primeira voz, com/sem fone
(eco), e se a resposta nova demora depois do barge-in.

## Arquivos desta integração

- `src/httpserver.cpp` — cliente embutido, rotas alias, SIGPIPE,
  registro/cancelamento da geração, teto curto da ligação.
- `src/ligacao.cpp`, `include/luna/ligacao.h` — sessão SSE e lógica.
- `src/engine.cpp`, `include/luna/engine.h` — `cancelar` no
  `chat_reply`.
- `ferramentas/ligacao/` — `ligacao.js` (fonte), `testes-ligacao.js`,
  `gerar-patch.py` (regenera a injeção; não editar o JS dentro do
  C++ à mão).
- `tests/teste_ligacao.cpp`, `tests/testar_ligacao.py`,
  `tests/testar_ligacao_alias.py` — testes.
- `SERVE-API.md` — protocolo documentado. `CMakeLists.txt` — alvo
  `luna_testes_ligacao`.
