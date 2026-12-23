# Cérebro na Luna — plano de integração (fase 1)

Status: **só plano**. Nenhum código existente foi editado para escrever este
documento. Versão alvo: **1.9.0-beta**, em branch beta (a `main` fica estável
até o Sergio aprovar; nada é publicado sem o "Pública" dele).

Base lida nesta árvore (1.8.5):

- `src/main.cpp` — `Opts` (l.471), `parse_opts` (l.482), `apply_opts` (l.505),
  `run_with_model` (l.522), `cmd_auto` (l.581), `chat_loop` (l.607),
  `cmd_chat` (l.690), `cmd_serve` (l.1464), `main` (l.1484),
  versão fixa em `main.cpp:1490`.
- `src/engine.cpp` — `sys_text` (l.239), `rebuild_context` (l.375),
  `chat_init` (l.431), `reset_conversation` (l.437), `maybe_branch` (l.589),
  `chat_reply` (l.621), histórico gravado em l.774–778.
- `include/luna/engine.h` — `ChatState` (l.29), `Turn`, `chat_reply`,
  `system_prompt_text` (l.71).
- APIs das frentes irmãs (já nesta árvore):
  `include/luna/cerebro_memoria.h` (`luna::cerebro::Memoria`),
  `include/luna/cerebro_emocao.h` (`luna::cerebro::Emocao`),
  `include/luna/cerebro_gate.h` (`luna::cerebro::conferir`,
  `luna::cerebro::VocabularioReconstruido`).

## 1. Princípio da fase 1

Cérebro **desligado por padrão**. Sem `--cerebro`:

- nenhum arquivo/diretório do cérebro é criado, lido ou escrito;
- `sys_text` devolve byte a byte o texto da 1.8.5 (o teste
  `teste_sys_prompt` em `tests/teste_unidade.cpp` continua valendo sem
  alteração);
- `chat_reply` não chama nenhuma função das três peças;
- comportamento, latência e saída idênticos aos da 1.8.5.

Ligado, o cérebro é um **órgão de sinais** em volta do modelo GGUF: ele não
troca o modelo, não gera a resposta e não bloqueia o streaming. Ele injeta
contexto antes do turno e audita/aprende depois do turno.

Contexto histórico que manda no desenho: o cérebro antigo foi removido na
1.8.2 porque o LFM2.5-1.2B respondeu "oi" misturando fragmentos das memórias
guardadas. Toda regra abaixo existe para isso não se repetir: opt-in
explícito, recall só com relevância real, recall fora do histórico e fora da
janela permanente, e gate honesto pós-geração.

## 2. Arquivos da implementação (quando for aprovada)

| Arquivo | Mudança |
|---|---|
| `include/luna/cerebro_integracao.h` | **novo** — adaptador (ver §3) |
| `src/cerebro_integracao.cpp` | **novo** — implementação do adaptador |
| `include/luna/engine.h` | campos novos no `ChatState` (§4) |
| `src/engine.cpp` | 3 pontos: `sys_text`, pré-turno e pós-turno de `chat_reply`; limpar flags em `reset_conversation` |
| `src/main.cpp` | flags, comandos `/cerebro` e `/palavras`, `luna cerebro`, usage, versão |
| `tests/teste_unidade.cpp` | testes novos (§11); os existentes não mudam |
| `README.md` / `MELHORIAS.md` | documentar flags e comandos (na implementação, não agora) |

Não tocar: backends, sampler, tokenizer, `httpserver.cpp`, lógica de
ramificações/resumo. O `CMakeLists.txt` não precisa de edição:
`file(GLOB_RECURSE LUNA_CORE_SRC src/*.cpp ...)` já recolhe
`src/cerebro_*.cpp` novos automaticamente.

## 3. Adaptador: uma fronteira só com as peças irmãs

`engine.cpp` e `main.cpp` **não** chamam `Memoria`/`Emocao`/`conferir`
diretamente. Tudo passa por um adaptador novo, para que mudança de assinatura
numa peça irmã quebre um arquivo só:

```cpp
// include/luna/cerebro_integracao.h
#pragma once
#include "luna/cerebro_memoria.h"
#include "luna/cerebro_emocao.h"
#include "luna/cerebro_gate.h"
#include <string>

namespace luna::cerebro {

struct Integracao {
    Memoria memoria;
    Emocao emocao;
    VocabularioReconstruido vocabulario;
    std::string dir;
    bool vocab_ok = false;        // abrir() do vocabulário deu certo
    std::string ultimo_gate;      // resumo do último conferir() p/ /cerebro
    std::string emocao_injetada;  // nome do estado já injetado (anti-repetição)
};

// Resolve o diretório: --cerebro-dir > $LUNA_CEREBRO_DIR > ~/.luna/cerebro
std::string dir_padrao(const std::string& opt_dir);

// Abre as três peças no mesmo dir. false = memória não abriu (cérebro
// inteiro desligado, com aviso). Emoção corrompida e vocabulário
// ilegível degradam sozinhos, com aviso, sem derrubar o chat.
bool abrir(Integracao& ig, const std::string& dir, bool verbose);

// Bloco estável p/ o prompt de sistema (identidade + fatos, com teto).
std::string sinal_sistema(const Integracao& ig);

// Bloco efêmero do turno (recall relevante + emoção), "" se nada a dizer.
// Também devolve, em contexto_conhecido, o texto que ancora o gate.
std::string sinal_turno(Integracao& ig, const std::string& fala,
                        std::string& contexto_conhecido);

// Pós-turno: gate + aprendizado. Devolve a nota honesta ("" se aceita) e
// preenche resposta_honesta (o que vai p/ histórico/memória).
std::string pos_turno(Integracao& ig, const std::string& fala,
                      const std::string& resposta,
                      const std::string& contexto_conhecido,
                      const std::string& origem,
                      std::string& resposta_honesta,
                      bool& fatos_mudaram);

std::string relatorio(const Integracao& ig);          // p/ /cerebro e luna cerebro
std::string palavras(const Integracao& ig, const std::string& termo); // /palavras
}
```

Contrato com as peças (o que a integração assume, já presente nos headers):

- `Memoria::abrir(dir)` cria o dir; `registrar(usuario, resposta, origem)`
  salva sozinho e extrai fatos da fala; `recordar(consulta, maximo)`;
  `fatos()`; `relatorio()`; `total_episodios()`.
- `Emocao::abrir(dir)`, `atual()`, `atualizar(fala, resposta)` (persiste
  sozinho), `sinais()` (bloco pronto p/ prompt).
- `conferir(fala, resposta, contexto_conhecido)` → `VereditoGate{aceita,
  nota, palavras_novas}`; `VocabularioReconstruido::abrir/registrar/salvar/
  relatorio/total`.

Duas armadilhas reais das APIs atuais, tratadas no adaptador (não nas peças):

1. **`Memoria::recordar()` completa com os episódios mais recentes** quando
   sobra espaço (documentado no header). Injetar isso cru repetiria a 1.8.2:
   "oi" puxaria os últimos episódios sem relação nenhuma. O adaptador filtra:
   só injeta episódio com palavra de conteúdo em comum com a fala atual
   (normalizando acento/caixa), no máximo 3. Sem episódio relevante →
   recall vazio. Saudação curta ("oi", "bom dia") nunca puxa recall.
2. **`Memoria::identidade_texto()` é volátil e sem teto**: traz "Tenho N
   episódio(s)" (muda a cada turno) e lista todos os fatos. Usado cru no
   prompt de sistema, mudaria o texto a cada turno e poderia estourar a
   janela. O adaptador compõe o bloco a partir de `fatos()`, com teto
   (600 caracteres, fatos mais recentes primeiro no corte) e sem contagem
   de episódios — texto estável entre um fato novo e outro.

Sanitização obrigatória de qualquer texto vindo da memória antes de entrar no
prompt: trocar `<`/`>` por `(`/`)` (mesmo truque de `generate_once`,
`engine.cpp` l.499) para um fato/episódio guardado nunca virar marcador
`<|im_start|>`/`<|im_end|>`/`<think>` dentro da janela.

## 4. Estado no `ChatState` (`include/luna/engine.h`)

```cpp
#include "luna/cerebro_integracao.h"
#include <memory>   // já incluído

struct ChatState {
    // ... campos atuais intactos ...

    // ---- cérebro (1.9.0-beta; desligado por padrão) ----
    bool cerebro = false;
    std::string cerebro_dir;   // resolvido em apply_opts; "" = padrão
    std::string cerebro_origem = "chat";  // "chat" | "run" | "auto"
    std::unique_ptr<cerebro::Integracao> cerebro_estado;  // nullptr = desligado
    bool cerebro_rebuild_pendente = false;  // janela tem bloco efêmero
    std::string cerebro_gate_nota;          // nota do último turno ("" = aceita)
};
```

- `unique_ptr` garante custo zero desligado: nenhum construtor de peça roda,
  nenhum IO acontece. `ChatState` vira move-only; os usos atuais são locais,
  `static` (`g_state` do serve) ou retorno por valor nos testes — todos
  compatíveis com move. Nenhuma cópia existe na árvore.
- Funções novas declaradas em `engine.h`:
  `bool cerebro_preparar(ChatState& S, bool verbose);` (abre as peças se
  `S.cerebro`, avisa e desliga em caso de falha) e
  `void cerebro_desligar(ChatState& S);` (solta o estado; o que já foi
  salvo pelas peças fica salvo).

## 5. Flags (`src/main.cpp`)

Em `Opts` (l.471): `bool cerebro = false; std::string cerebro_dir;`

Em `parse_opts` (l.482), junto do `--think`:

```cpp
else if (a == "--cerebro")     o.cerebro = true;
else if (a == "--sem-cerebro") o.cerebro = false;
else if (a == "--cerebro-dir") o.cerebro_dir = next();
```

- Padrão desligado; se as duas flags vierem, **a última vence** (permite
  alias com `--cerebro` e desligar pontual com `--sem-cerebro`).
- Sem variável de ambiente para ligar: persistência nunca liga por surpresa.
  `LUNA_CEREBRO_DIR` só muda o diretório, não liga nada.
- Diretório padrão `~/.luna/cerebro` — **não** reutilizar `~/.luna/brain`
  (cérebro antigo, removido na 1.8.2; as memórias velhas não voltam).
  Criado somente quando o cérebro liga (`abrir()` das peças) ou em
  `/cerebro on`. Desligado e `luna cerebro` (§8) não criam nada.
- `apply_opts` (l.505) copia `cerebro`/`cerebro_dir` para o `ChatState`.
  A abertura (IO) é separada: `cerebro_preparar(S, verbose)` chamada
  **depois** de `load_model_smart` e **antes** de `chat_init` nos três
  caminhos que conversam: `run_with_model` (l.522, cobre `run`),
  `cmd_auto` ramo chat (l.597) e `cmd_chat` (l.701). Falha ao abrir =
  aviso alto no stderr + segue com o modelo e cérebro desligado
  (beta não pode impedir o chat de abrir; `/cerebro` mostra o erro).
- Banner do chat: quando ligado, uma linha a mais deixando a persistência
  explícita, porque hoje a promessa é "só em memória"
  (`identity_report`, `engine.cpp` l.99):
  `[cerebro] ligado — memória e emoção persistem em <dir> (/cerebro p/ ver)`.
- `usage()`: linha do comando `cerebro` e, em "Opções (run/chat/serve)",
  `--cerebro`, `--sem-cerebro`, `--cerebro-dir <pasta>`.
- Versão: `main.cpp:1490` → `luna-lite 1.9.0-beta (C++20, sem dependencias
  de ML)`. O `project(... VERSION 1.0.0)` do CMake já diverge da versão
  exibida hoje; não mexer nele nesta fase.

## 6. Onde injetar os sinais

### 6.1 Prompt de sistema — só o estável (`sys_text`, `engine.cpp` l.239)

```cpp
static std::string sys_text(const ChatState& S) {
    // ... corpo atual intacto (universal / full / custom) ...
    if (S.cerebro && S.cerebro_estado)
        body += " " + cerebro::sinal_sistema(*S.cerebro_estado);
    // ... template <|im_start|>system ... como hoje ...
}
```

- Entra **depois** do corpo universal/full/custom e **antes** do
  `<|im_end|>`: um bloco de sistema só, sem marcador novo.
- Conteúdo: identidade curta + regra de uso + fatos com teto, ex.:
  "Você é a Luna, com memória local neste aparelho. Fatos que você conhece
  sobre o usuário: - nome do usuário: Sergio. Use só as lembranças
  fornecidas neste turno; se não houver lembrança relevante, não mencione
  memória nem invente lembrança."
- **Nada volátil aqui**: emoção e recall não entram no sistema. `sys_text`
  só é re-encodado em `rebuild_context`; emoção no sistema ou ficaria
  velha na janela ou forçaria rebuild (prefill inteiro) a cada turno.
- Fato novo aprendido no meio da sessão: `pos_turno` avisa
  (`fatos_mudaram`) e `chat_reply` marca `cerebro_rebuild_pendente`; o
  próximo turno reconstrói a janela já com o fato no sistema.
- Exceções GPT-2/MiniGPT continuam valendo: janela ≤128 → sistema vazio;
  ≤256 → sistema curto. Nesses casos o sinal do cérebro **não** entra
  (não há espaço) — e com `context_budget(S) < 512` o recall do §6.2
  também fica desligado, com aviso único no stderr. O gate e o aprendizado
  pós-turno continuam funcionando (não gastam contexto).
- `LUNA_SYS_PROMPT` customizado: o sinal do cérebro é anexado mesmo assim
  (quem ligou `--cerebro` pediu o cérebro); documentado no usage/README.

### 6.2 Recall + emoção por turno — bloco efêmero (`chat_reply`, `engine.cpp` l.621)

Ponto exato: depois de `chat_init` (l.625) e antes de encodar a fala
(l.637), montar o bloco; encodar separado; inserir em `tokens_seen`
**antes** dos tokens do usuário (l.653):

```
[system][resumo de ramificação][turnos da janela]   <- rebuild_context
[bloco efêmero do cérebro]                          <- só este turno
<|im_start|>user ... <|im_end|> <|im_start|>assistant
```

Formato do bloco (não-GPT2; GPT2 usa texto puro entre colchetes):

```
<|im_start|>system
[memória interna — use se ajudar, não cite literalmente]
- usuário: meu gato se chama Breg / Luna: ...
[estado funcional da Luna] Estado atual: interesse (intensidade 0.70). ...
<|im_end|>
```

Regras do bloco efêmero:

- **Só existe se tiver conteúdo**: episódio relevante (§3, armadilha 1) ou
  emoção fora do basal "calma"/mudada desde a última injeção
  (`Emocao::sinais()`). Turno comum sem lembrança e com calma = bloco
  vazio = zero token extra, zero rebuild, comportamento idêntico ao
  desligado mesmo com `--cerebro`.
- **Teto de tokens**: `min(128, context_budget/16)` (2048 → 128;
  512 → 32). Estourou: corta episódio menos relevante primeiro; a pergunta
  do usuário **nunca** é encurtada para caber recall (o corte atual de
  mensagem grande, l.643–648, continua só sobre a fala).
- **Contabilidade de janela**: `incoming = recall_ids.size() +
  user_ids.size()` na checagem de ramificação (l.650–651) e no
  `maybe_branch(S, incoming, ...)` — assim `rebuild_context` já reserva
  espaço para o bloco ao decidir quantos turnos manter.
- **Não polui o histórico**: `Turn{user_msg_in, ...}` (l.776) continua
  guardando a fala original, sem recall. Resumo de ramificação
  (`summarize_turns`) lê só o histórico → resumo limpo, sem lembrança
  injetada virando "fato da conversa". `generate_once` (resumo) não recebe
  sinal nenhum, de propósito.
- **Não fica na janela**: injetou bloco → ao fim do turno,
  `cerebro_rebuild_pendente = true` e `S.initialized = false`. O próximo
  `chat_reply` chama `chat_init` → `rebuild_context` re-encoda sistema +
  resumo + histórico limpos, sem o bloco. Não há rollback de KV: o
  `IArchBackend` só tem `reset()` (sem truncar posição) e os backends
  híbridos LFM2/LFM3 têm estado recorrente que sobrescrever posição não
  desfaz — rebuild é o caminho correto e já existe.
  Custo honesto: um prefill de janela (sistema + até ~40% do espaço livre
  em turnos, regra atual de `rebuild_context`) **só nos turnos seguintes
  a uma injeção**. É o preço de não repetir a 1.8.2; medir no celular na
  beta (o log `[ctx]` já mostra tokens e tok/s do rebuild).
- `reset_conversation` (l.437) limpa `cerebro_rebuild_pendente` e
  `cerebro_gate_nota`, mas **não** apaga o cérebro persistido: `/clear`
  limpa a conversa, não a memória de longo prazo (avisado no banner e no
  `/help`). Esquecer memória é fora da fase 1 (sem comando destrutivo).
- Troca de ramificação no meio: `maybe_branch` reconstrói do histórico
  limpo; o bloco efêmero do turno entra depois, na posição certa. A marca
  `branch_note` não muda.

## 7. Gate pós-streaming (`chat_reply`, fim do turno)

Ponto exato: depois do loop de geração, do flush de `pending` (l.761), das
estatísticas (l.762–766) e do `strip_think` (l.767); **antes** de gravar o
histórico (l.774). O `<think>` nunca vai ao gate nem ao aprendizado.

```cpp
if (S.cerebro && S.cerebro_estado && !out.empty()) {
    std::string honesta; bool fatos_mudaram = false;
    S.cerebro_gate_nota = cerebro::pos_turno(
        *S.cerebro_estado, user_msg_in, out, contexto_conhecido,
        S.cerebro_origem, honesta, fatos_mudaram);
    // histórico guarda a versão honesta; retorno guarda o exibido (+nota)
}
```

Dentro de `pos_turno`, nesta ordem:

1. `conferir(fala, resposta, contexto_conhecido)` — contexto = fatos +
   episódios injetados neste turno + últimos turnos do histórico, com teto
   (~2000 caracteres), montado no pré-turno. Nome ancorado em lembrança
   real não é punido como invenção.
2. `vocabulario.registrar(veredito.palavras_novas, origem)` +
   `salvar()` (só se `vocab_ok`). Vale aceita ou não — o gate já exclui
   nomes próprios/invenção das palavras novas.
3. `memoria.registrar(fala, resposta_honesta, origem)` — salva sozinho e
   extrai fatos **da fala do usuário**. Resposta rejeitada entra na
   memória como a nota honesta, nunca como a invenção: o cérebro não
   aprende a própria alucinação como episódio.
4. `emocao.atualizar(fala, resposta_honesta)` — persiste sozinho; o novo
   estado só é injetado a partir do **próximo** turno (§6.2).

Três textos, sem confusão:

| Texto | O que é | Para onde vai |
|---|---|---|
| exibido | tokens já transmitidos (stdout/NDJSON) | tela — **não dá para recolher** |
| retornado | exibido + `\n\n[nota]` se rejeitada | `last_reply` do `chat_loop`, `/save`, `--out` do `run` |
| honesto | nota do gate (rejeitada) ou a própria resposta | `history`, `Memoria::registrar`, `Emocao::atualizar` |

- O gate da fase 1 é **auditoria + nota**, não filtro: nada de regenerar
  (dobraria latência e transmitiria duas respostas), nada de reescrever o
  que já apareceu. Bufferizar-para-conferir-antes é fase futura, opt-in.
- `chat_loop`: depois de `chat_reply`, se `S.cerebro_gate_nota` não vazia,
  imprimir `[cerebro] <nota>` — mesmo padrão da `branch_note` (l.680).
  No `run`, a nota já vai no texto retornado/impresso.
- Log de depuração só com `live_stats`: `[cerebro] gate: aceita, 3 palavras
  novas` no stderr. `/cerebro` mostra o último veredito.
- Resposta vazia (ex.: think cortado): pula gate/aprendizado inteiro,
  igual ao histórico hoje.
- Falha de escrita em qualquer peça: aviso no stderr, resposta e histórico
  intactos. Geração é fail-open; injeção é fail-closed (sem abrir, sem
  injetar).

## 8. Comandos

### No chat (`chat_loop`, l.607 — antes do fallback que manda a linha ao modelo)

Hoje linha desconhecida cai no modelo como mensagem; `/cerebro` e
`/palavras` precisam de match exato/prefixo com fronteira, como `/think`
(l.623), e argumento inválido responde uso em vez de ir ao modelo.

- `/cerebro` — status: ligado/desligado, diretório, episódios, fatos,
  emoção atual + motivo, palavras no vocabulário, último gate.
  Desligado: explica como ligar (`--cerebro` ou `/cerebro on`), sem criar
  arquivo nenhum.
- `/cerebro on|off` — liga/desliga no meio da conversa, mesmo padrão do
  `/think`: `backend->reset()`, `initialized = false`, `chat_init` (o
  sistema muda; o histórico limpo é re-encodado sem perda). `off` solta o
  estado da RAM; o persistido fica no disco.
- `/palavras` — `VocabularioReconstruido::relatorio()` (total, origens,
  10 mais registradas). `/palavras <termo>`: a API atual **não tem busca**
  (só `relatorio()`/`total()`) — fase 1 responde o relatório + aviso;
  busca por termo pede método novo à frente do gate
  (`listar(termo, limite)`), registrado aqui como lacuna de API, sem
  gambiarra lendo o TSV por fora.
- Atualizar a linha "Comandos:" dos dois banners (`cmd_auto` l.602 e
  `cmd_chat` l.707 — extrair um `print_chat_banner(S)` único para não
  divergirem) e o texto do `/help` (l.618).

### Fora do chat: `luna cerebro`

Novo `cmd_cerebro` + dispatch em `main` (l.1484) + linha no `usage()`.
Sem modelo, sem carregar GGUF:

```
luna cerebro [--cerebro-dir <pasta>] [palavras]
```

- Somente leitura: se o diretório não existe, imprime
  `cérebro ainda não criado em <dir> — rode 'luna chat --cerebro' para começar`
  e sai 0, **sem criar nada** (os `abrir()` das peças criam o dir, então
  conferir existência antes de abrir).
- Existindo: abre as três peças, imprime `relatorio()` de cada uma
  (memória, emoção atual, vocabulário) e sai. Nunca chama `salvar()`,
  `registrar()` nem `atualizar()` — inspecionar não altera estado
  (inclusive não regrava `emocao.txt` corrompido).
- `luna cerebro palavras` = só o relatório do vocabulário.

## 9. `serve`: fora da fase 1, com aviso (nunca silêncio)

`cmd_serve` (l.1464) já usa `parse_opts`, então `--cerebro` seria aceito —
e `run_http_server(port, path, dir, ctx)` não recebe a flag: hoje ela seria
ignorada em silêncio. Fase 1: em `cmd_serve`, se `o.cerebro`, avisar no
stderr e seguir desligado:

```
[aviso] --cerebro ainda nao vale no serve (fase 1: so run/chat/auto) — servidor sobe sem cerebro
```

Motivos para não plugar agora: `g_state` é único e compartilhado entre
clientes (memória persistente misturaria sessões/pessoas), o `reset` da API
não apaga cérebro (surpresa de privacidade), troca de modelo chama
`reset_conversation` mantendo o estado (decisão não tomada), o vocabulário
não é thread-safe (o mutex do `handle_generate` cobre, mas é mais um
invariante) e expor o gate no NDJSON muda o protocolo (`done` ganharia
campo). Fase 2: passar `cerebro/dir` a `run_http_server`, inicializar no
`g_state`, campo `cerebro_gate` no `done`, decisão explícita sobre
reset/troca de modelo.

## 10. Riscos e mitigações

| Risco | Mitigação na fase 1 |
|---|---|
| Repetir a 1.8.2 ("oi" mistura memória) | opt-in; recall só com relevância; saudação sem recall; bloco fora do histórico/janela; teto de tokens; regra "não cite/não invente lembrança" no sistema |
| Contexto: sistema + recall comem a janela | sinal de sistema com teto (600 chars); recall ≤ `min(128, budget/16)`; `incoming` conta recall na ramificação; reserva de resposta intacta; <512 sem injeção |
| Latência do rebuild pós-injeção | só após turno com injeção ou fato novo; log `[ctx]` mede; se doer no A32, fase 2 estuda KV rollback por backend |
| Streaming já exibiu a invenção | gate é auditoria+nota; histórico/memória guardam a versão honesta; sem regeneração |
| Memória vira instrução (fato guardado manda no modelo) | sanitizar `<`/`>`; bloco rotulado como dado interno; dados são só do próprio aparelho/usuário |
| Privacidade: conversa passa a persistir | banner explícito com o dir; `/clear` não apaga (avisado); serve desligado; desligado não cria arquivo |
| Corrupção/concorrência (dois `luna chat` no mesmo dir) | peças já escrevem atômico (tmp+rename); fase 1 documenta "um dono por vez"; lock fica p/ fase 2 |
| Aprender alucinação | episódio guarda resposta honesta; fatos extraídos só da fala; palavras novas excluem nomes próprios (gate) |
| Emoção virar bordão ("estou calmo, Senhor") | `sinais()` já orienta tom sem anunciar; calma basal não injeta; anti-repetição por estado |
| Modelo pequeno ignora/mistura o bloco | bloco curto, rotulado, no sistema; medir com Qwen2.5-0.5B e LFM2.5-1.2B no celular antes de sair da beta |

## 11. Testes da implementação

Em `tests/teste_unidade.cpp`, reusando o `BackendRoteiro` existente:

1. Desligado: `system_prompt_text` idêntico ao da 1.8.5 (teste atual,
   sem edição); `chat_reply` não cria diretório temporário do cérebro.
2. Ligado: sistema contém identidade/fatos com teto e termina com
   `<|im_end|>`; GPT2 128/256 inalterado.
3. Recall: episódio relevante entra no bloco efêmero; "oi" não injeta;
   histórico gravado sem recall; turno seguinte reconstrói sem o bloco
   (tokens da janela não contêm o episódio).
4. Gate: resposta com invenção factual → nota presente, histórico com a
   versão honesta, retorno com exibido+nota; "não sei" aceita;
   `palavras_novas` registradas no vocabulário (dir temporário).
5. Emoção: basal não injeta; estado mudado injeta uma vez só.
6. Flags: padrão desligado; `--cerebro --sem-cerebro` desliga;
   `--sem-cerebro --cerebro` liga (última vence).
7. `luna cerebro` sem dir: sai 0 e não cria o dir.

Roteiro manual no celular (beta): `chat --cerebro` → ensinar um fato
("meu gato se chama Breg") → sair → `luna cerebro` confere → novo
`chat --cerebro` → "oi" (sem mistura) → "qual o nome do meu gato?"
(recall) → `/palavras` → `chat` sem flag (idêntico à 1.8.5) →
`serve --cerebro` (aviso, sobe sem cérebro).

## 12. Ordem de implementação sugerida

1. Adaptador (`cerebro_integracao.h/.cpp`) + testes dele isolado.
2. `engine.h`/`engine.cpp`: campos, `sys_text`, pré/pós-turno.
3. `main.cpp`: flags, banner, `/cerebro`, `/palavras`, `luna cerebro`,
   aviso no serve, usage, versão 1.9.0-beta.
4. Testes §11 + build limpo (`-DLUNA_BUILD_TESTS=ON`, `luna_testes`
   uma vez por vez) + roteiro no celular.
5. Só então decidir, com o Sergio: publicar a beta / promover.

Decisões em aberto para o Sergio/coordenação: diretório padrão
(`~/.luna/cerebro` proposto), custo do rebuild aceitável no A32, busca em
`/palavras <termo>` (pede API nova à frente do gate) e serve na fase 2.
