# CARREGAMENTO.md — novo carregamento de modelos do luna.cpp

Desenho (beta, local, **não publicado**). Nenhum código existente foi
editado para este documento: ele descreve o estado atual medido e o
caminho proposto. A ferramenta de medição é
[`tools/medir_carga.sh`](tools/medir_carga.sh).

Objetivos pedidos: carregamento rápido (mmap preguiçoso), progresso %,
cache de metadados e troca de modelo sem reiniciar o `serve`, com
drenagem segura.

---

## 1. Como carrega hoje

### 1.1 `load_model_smart` (`src/engine.cpp`)

Sequência atual, tudo síncrono na thread que chamou:

1. `gpu_cache_clear()` — limpa o cache de pesos da GPU **antes** de saber
   se o modelo novo carrega (necessário hoje: um tensor novo no mesmo
   endereço de mmap reutilizaria buffer de GPU do modelo antigo).
2. Checagem de RAM (`file_size` + `get_mem_info`), aviso se
   `arquivo + 300 MB > RAM livre`.
3. `S.gguf.load(path)` — parse do GGUF (ver 1.2).
4. Varredura de tipos de quantização sem dequantização suportada.
5. `create_backend(arch)` + `backend->load(gguf)` — resolve os ponteiros
   dos tensores por camada (busca linear `g.tensor(nome)` por tensor),
   copia tokens/merges dos metadados para vetores próprios, monta o
   tokenizer (dois `unordered_map` com `reserve(2×N)`) e aloca os
   buffers + KV cache (Qwen2.5-0.5B: 48 MB, `vector::resize` = zera).
6. `make_identity(...)` — soma parâmetros e, para detectar embedding
   compartilhado, faz `memcmp` de até 1 MiB entre `token_embd.weight` e
   `output.weight`: **toca páginas de peso durante a carga** (page fault
   síncrono, sem progresso).
7. Log único no fim: `modelo pronto em %.1fs` (resolução de 0,1 s, sem
   quebra por fase). Não há callback de progresso em nenhum ponto.

A carga é **destrutiva sobre o `ChatState` recebido**: `S.gguf.load()`
fecha o mmap anterior logo no início (`close()`). Se qualquer passo
depois falhar, o modelo que estava carregado já era.

### 1.2 `GgufFile::load` (`src/gguf.cpp`) — o mmap

- `open(O_RDONLY)` + `mmap(PROT_READ, MAP_PRIVATE)` do arquivo inteiro.
  Os pesos **não são lidos** na carga: `TensorInfo.data` é só um
  ponteiro para dentro do mmap. Ou seja, o luna **já é preguiçoso** no
  sentido importante — página de peso só entra na RAM no primeiro uso
  (prefill/decode), via page fault.
- Não há nenhum `madvise`/`posix_fadvise`/`MAP_POPULATE` no código:
  o kernel não recebe nenhuma dica (nem "vou ler sequencialmente", nem
  "traga adiantado"), então o page-in dos pesos acontece todo dentro do
  primeiro prefill, competindo com o cálculo.
- O que **é** lido e copiado na carga são os metadados inteiros, com
  alocação por item: cada valor vira um `GgufValue` (variant) e cada
  string um `std::string` novo. Num Qwen isso inclui
  `tokenizer.ggml.tokens` (151.936 strings) e `tokenizer.ggml.merges`
  (~151 mil strings). Depois o backend copia tokens/merges de novo para
  vetores próprios e o `Tokenizer::load` copia outra vez para
  `id_to_tok_` + chaves dos dois hash maps. São **3 cópias** do
  vocabulário antes do primeiro token.
- Validações boas já existem (magic, versão, contagens absurdas, dims,
  overflow, offsets dentro do arquivo, alinhamento declarado) e falha
  depois do mmap fecha tudo sem vazar.

### 1.3 `serve` e a troca de modelo (`src/httpserver.cpp`)

- Estado global único: `g_state` + `g_mutex`. Uma thread por conexão
  (destacada); geração, reset, identidade, histórico e troca serializam
  no mesmo mutex. `handle_generate` segura o mutex **durante a geração
  inteira**; `handle_identity`/`handle_history` esperam atrás dela.
- `run_http_server` carrega o modelo inicial **antes** de `bind`/`listen`:
  a porta só abre depois da carga. Sem progresso visível na página
  (a página nem existe ainda nesse momento).
- A troca sem reiniciar **já existe** (`POST /api/model`), com um desenho
  defensivo correto para pouca RAM:
  1. `validate_model_file(path)` **fora** do mutex — mas é um
     `GgufFile::load` completo (metadados + tokenizer inteiros) só para
     conferir arquitetura e quantizações. Depois `load_model_smart`
     parseia tudo **de novo**: a troca paga o parse 2×.
  2. Com o mutex, `load_model_smart(g_state, ...)` por cima do estado
     atual. Se falhar depois da validação, o servidor fica **sem modelo**
     (documentado no código; outro `/api/model` recupera).
  3. `reset_conversation` — conversa limpa a cada troca (correto: outro
     modelo, outro tokenizer/KV).
- Não há drenagem explícita: pedidos novos simplesmente enfileiram no
  mutex sem limite nem prazo; o pedido de troca espera a geração atual
  terminar (bom) mas também bloqueia identidade/histórico e não informa
  progresso — a página só desabilita o `<select>` e mostra "trocando…".
- `GET /api/models` chama `discover_models()` a cada pedido, que faz
  `GgufFile::load` **completo** (tokenizer incluído) de **cada** `.gguf`
  da pasta só para ler a arquitetura — e lê `g_state.model_path` **sem**
  o mutex (corrida benigna hoje, mas é corrida).

---

## 2. Medição real (Qwen2.5-0.5B-Instruct-Q4_K_M, 379,4 MB)

Rodado nesta máquina (VM x86_64, CPU compartilhada de 1,5 núcleo,
`LUNA_THREADS=4`, binário `build/luna` existente) com:

```sh
LUNA_THREADS=4 sh tools/medir_carga.sh models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf 5 3
```

"Frio" = páginas do arquivo despejadas do cache do kernel antes de cada
repetição (`posix_fadvise(POSIX_FADV_DONTNEED)` via python3 — sem root,
sem derrubar o cache do sistema). "Quente" = 1 aquecimento descartado +
5 repetições seguidas. Valores em ms, mediana (min–max):

| cenário | o que mede | frio | quente |
|---|---|---:|---:|
| `inspect` | só `GgufFile::load` (mmap + metadados + tensores) | **106** (94–113) | **60** (33–64) |
| `about` | `load_model_smart` inteiro, sem inferência | **319** (286–383) | **272** (243–384) |
| `run1` | carga + prefill do prompt de sistema + `oi` `--max 1` | **11.910** (11.789–14.439) | **18.516** (15.791–20.997) |
| `cat` | leitura sequencial dos 379 MB (teto do armazenamento) | **198** (116–213) | **206** (180–261) |

Leitura honesta dos números:

- **A carga em si já é sub-segundo, mesmo fria** (~0,32 s). O mmap
  preguiçoso já faz o trabalho pesado: carregar não lê os pesos.
- `about − inspect` ≈ **210 ms** é backend + tokenizer (as 3 cópias do
  vocabulário + hash maps) + alocação/zeragem do KV + identidade.
  É aqui que cache de metadados / zero-copy atacam.
- `inspect` frio−quente ≈ 46 ms: os metadados são poucos MB no início
  do arquivo; o frio de verdade dos **pesos** só aparece no `run1`.
- `run1` é dominado por **cálculo**, não por disco: ler o arquivo
  inteiro frio custa ~0,2 s (`cat`), mas o prefill de ~56 tokens nesta
  VM estrangulada custa ~12–18 s. O quente sair **mais lento** que o
  frio é ruído de CPU compartilhada/throttling da VM (a variância
  min–max confirma), não efeito de cache. **Não** usar `run1` desta VM
  como número de produto.
- Conclusão: o ganho não está em "carregar mais rápido" no relógio do
  `about` — está em (a) **sobrepor** o page-in dos pesos com o trabalho
  de tokenizer/backend, para o 1º token não pagar todos os faults em
  série dentro do prefill; (b) **mostrar progresso** em vez de silêncio;
  (c) não parsear tudo 2× na troca nem N× no `/api/models`; (d) trocar
  **sem perder o modelo atual** se o novo falhar; (e) abrir a porta do
  `serve` antes da carga terminar.
- Os números que valem para decisão são os do **Galaxy A32/Termux**:
  rodar o mesmo script lá (ele é `sh` puro + python3 opcional) antes e
  depois de cada fase. Flash eMMC + 4 GB de RAM mudam o peso relativo
  de page-in, cópias de tokenizer e zeragem de KV.

---

## 3. Desenho proposto

### 3.1 mmap preguiçoso "de verdade" (page-in dirigido + sobreposto)

Manter `MAP_PRIVATE`/`PROT_READ` e os ponteiros diretos para o mmap
(zero cópia de pesos continua sendo a regra). O que muda é a **dica ao
kernel** e **quando** as páginas entram:

1. Logo após o mmap e a validação da tabela de tensores, disparar uma
   thread de pré-leitura (ou `posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED)`
   antes do mmap) que pede as páginas **na ordem de uso**: embeddings →
   camadas 0..N → norma/saída, em blocos (ex.: 8–16 MB) com
   `madvise(MADV_WILLNEED)`. Enquanto ela traz páginas, a thread
   principal monta tokenizer/backend/KV. O primeiro prefill encontra os
   pesos residentes em vez de faultar tensor a tensor.
2. **Orçamento de RAM manda**: pré-ler só se `arquivo + margem < RAM
   livre` (reaproveitar a conta que `load_model_smart` já faz). Sem
   folga, pré-ler só as primeiras camadas ou nada — página trazida à
   força em aparelho apertado vira zram/swap e **piora** o 1º token.
   Nunca `MAP_POPULATE` (bloqueia a carga inteira e pode derrubar o
   processo por OOM/LMK no Android) e nunca `mlock`.
3. `MADV_RANDOM` **não**: o acesso do decode é sequencial por camada;
   se alguma dica de padrão entrar, é `MADV_SEQUENTIAL` só no trecho da
   pré-leitura, com medição antes/depois no aparelho.
4. A pré-leitura é **cancelável** (flag atômica checada por bloco):
   troca de modelo ou erro aborta sem deixar thread tocando mmap que
   vai fechar. O fechamento do `GgufFile` espera a thread sair
   (join) — nunca `munmap` com leitor ativo.
5. Tirar o `memcmp` de até 1 MiB do `make_identity` do caminho quente:
   comparar só os primeiros 4 KiB + tipo/dims/offset (ou guardar o
   resultado no cache de metadados, §3.3). Identidade não pode faultar
   peso.

### 3.2 Progresso %

Um único canal, usado por CLI e `serve`:

```cpp
struct LoadProgress {
    const char* fase;        // "metadados", "tokenizer", "backend",
                             // "pesos" (page-in), "pronto", "erro"
    int         pct;         // 0..100, monotônico
    uint64_t    bytes_feitos, bytes_total;  // p/ a fase "pesos"
};
using LoadProgressFn = std::function<void(const LoadProgress&)>;
bool load_model_smart(ChatState&, const std::string&, bool verbose,
                      const LoadProgressFn& progresso = nullptr);
```

- Pesos das fases (calibrar com a instrumentação da Fase 0):
  metadados 0–10%, tokenizer 10–35%, backend+KV 35–45%,
  page-in dos pesos 45–95%, identidade/pronto 95–100%.
  Sem pré-leitura (RAM apertada), a fase "pesos" é pulada e o % é
  renormalizado — progresso não pode **mentir** esperando página que
  ninguém pediu.
- % da fase "pesos" = páginas residentes / páginas do arquivo, amostrado
  com `mincore()` a cada bloco pré-lido (amostrar de N em N páginas para
  o vetor do `mincore` não custar mais que a leitura). É uma estimativa
  honesta: mede residência, não "prontidão".
- Emissão com throttle (no máximo a cada ~100 ms ou 1%): CLI desenha
  `\r[carregando] 42% pesos…` **só se stderr for TTY** (log redirecionado
  continua limpo, como hoje); `serve` publica o último `LoadProgress`
  num estado atômico consultável (§3.4).
- Erro também é progresso: fase `"erro"` + mensagem pt-BR, % congelado
  onde parou. Nada de barra sumindo sem explicação.

### 3.3 Cache de metadados (três níveis, do mais seguro ao mais ambicioso)

**Nível 1 — parse leve "só cabeçalho" (sem cache em disco).**
Um modo de `GgufFile::load` que **pula** arrays grandes sem alocar:
para `tokenizer.ggml.tokens/merges` e afins, avançar o cursor pelos
tamanhos sem construir strings, guardando só `(offset, contagem)` para
materializar depois se precisar. É o que `discover_models`,
`validate_model_file` e o `/api/models` realmente precisam (arquitetura,
nome, quantizações, tabela de tensores). Corta o parse duplo da troca e
o parse N× da listagem sem nenhum risco de cache velho.

**Nível 2 — cache em memória do `serve`.**
Mapa `caminho → {stat(dev,ino,size,mtime), ModelEntry}` para
`discover_models`: revalida com um `stat` por arquivo em vez de
reparsear. Invalida sozinho se o arquivo mudar.

**Nível 3 — sidecar em disco (opcional, só se a medição no A32 pedir).**
Arquivo em `~/.luna/cache/` com o resultado do parse caro: identidade,
tabela de tensores (nome/dims/tipo/offset) e, se valer a pena, o
tokenizer já montado. Chave de validade gravada dentro do sidecar:
`(dev, inode, size, mtime_ns)` + magic/versão do formato + hash dos
primeiros 64 KiB do GGUF. Qualquer divergência → ignora e parseia
normal. Escrita atômica (temporário + `rename`), leitura tolerante a
corrupção (sidecar ruim = cache miss, nunca erro para o usuário).
Alternativa mais limpa que serializar hash map: **tokenizer zero-copy**
— `string_view` apontando para dentro do mmap em vez das 3 cópias;
a vida útil já é segura porque o backend morre antes do `GgufFile`
(ordem dos membros do `ChatState`), mas isso precisa virar regra
escrita e testada, inclusive no desenho de troca (§3.4), onde dois
`ChatState` coexistem.

Ordem recomendada: Nível 1 + 2 primeiro (ganho certo, risco baixo);
zero-copy depois; sidecar só com número do aparelho justificando.

### 3.4 Troca de modelo no `serve` com drenagem segura

Trocar o desenho atual "validar → destruir por cima" por **sombra +
commit atômico**:

```
POST /api/model {model, modo?}
  1. resolve o caminho (como hoje)
  2. cria um ChatState NOVO (sombra) e carrega nele SEM segurar o
     g_mutex — validação e carga são o mesmo parse (some o 2×),
     com progresso publicado. O modelo atual continua respondendo.
  3. drenagem: marca "trocando"; pedidos novos de geração recebem
     503 {"error":"trocando de modelo","pct":…} + Retry-After
     (ou enfileiram com prazo curto — decisão de produto);
     espera as gerações em andamento terminarem (contador de
     leases, não o mutex global).
  4. commit: troca o ponteiro do estado atual (shared_ptr) sob trava
     curta, limpa a conversa, gpu_cache_clear() AQUI (não no início),
     publica 100%/pronto.
  5. o estado antigo morre quando o último lease soltar (shared_ptr);
     munmap só depois disso.
```

- **Falha em qualquer ponto antes do commit = modelo atual intacto.**
  É a correção do comportamento atual ("o modelo anterior foi
  descarregado").
- **RAM dos dois modelos**: o mmap é preguiçoso, então a sombra custa
  metadados + tokenizer + KV (Qwen 0.5B: ~48 MB de KV + dezenas de MB
  de tokenizer), **não** os 379 MB — desde que a pré-leitura (§3.1)
  fique desligada/reduzida durante a sombra quando a RAM estiver
  apertada. Se nem isso couber (modelo grande + aparelho cheio),
  fallback explícito para o caminho atual (descarregar e carregar),
  avisado na resposta — nunca OOM silencioso.
- **Leases em vez de mutex global**: geração pega um lease
  (`shared_ptr<ChatState>`) no início e solta no fim; identidade/
  histórico leem o ponteiro atual sem esperar geração nenhuma (some a
  espera atrás do decode e a corrida do `/api/models`). Trava curta só
  protege a troca do ponteiro e o contador de drenagem. Uma troca por
  vez (segundo `POST /api/model` durante troca → 409 com o progresso).
- **API de progresso**: `POST /api/model` responde `202 {job, estado}`
  de imediato; `GET /api/model/status` devolve
  `{estado: ocioso|carregando|drenando|erro, fase, pct, atual, alvo,
  erro?}`. Compatibilidade: `?esperar=1` mantém o comportamento
  síncrono atual para quem já usa. A página troca o "trocando…" por
  barra de % consultando o status (polling curto basta; SSE só se
  polling incomodar).
- **Subida do `serve`**: `bind`/`listen` primeiro, carga inicial em
  thread com progresso; `/api/identity` responde `loaded:false` + pct,
  `/api/generate` responde 503 "carregando (42%)". A página abre na
  hora, mesmo com modelo grande frio.
- Conversa: continua limpando na troca (outro tokenizer/KV). Se um dia
  quiser preservar, é re-tokenizar o histórico no modelo novo — fora
  deste desenho.

---

## 4. Fases de implementação (cada uma mensurável e reversível)

| fase | entrega | aceite |
|---|---|---|
| **0. Instrumentação** | tempos por fase dentro de `load_model_smart` (`LUNA_LOAD_TRACE=1`, stderr, ms por fase) + rodar `tools/medir_carga.sh` no A32 | tabela frio/quente do aparelho arquivada; sem mudança de comportamento |
| **1. Parse leve + cache em memória** | `GgufFile::load` modo cabeçalho (pula arrays grandes); `discover_models`/`validate` usam ele; cache `stat`-validado no `serve` | `/api/models` e validação da troca sem parse de tokenizer; troca parseia 1×; testes existentes verdes |
| **2. Tokenizer sem cópias** | zero-copy `string_view` p/ o mmap (ou sidecar, se a Fase 0 mostrar que precisa) | `about` cai na parcela tokenizer; regra de vida útil documentada + teste de troca |
| **3. Pré-leitura + progresso CLI** | thread `MADV_WILLNEED` com orçamento de RAM e cancelamento; `LoadProgress` + barra TTY; `memcmp` da identidade fora do caminho quente | 1º token frio mais rápido no A32 (medir `run1`); sem regressão quente nem com RAM apertada |
| **4. Troca sombra + drenagem** | `shared_ptr`+leases, commit atômico, `202`+`/api/model/status`, barra na página, fallback p/ pouca RAM | trocar durante geração: geração termina no modelo velho, próxima já é no novo; modelo inválido mantém o atual; 409 em troca dupla |
| **5. Subida assíncrona do `serve`** | porta abre antes da carga; 503 com % enquanto carrega | página abre na hora com modelo frio; progresso visível desde o início |

Nenhuma fase publica sozinha: beta local até o Sergio aprovar, como o
resto da expansão.

## 5. Riscos e cuidados

- **Pré-leitura em RAM apertada** (A32, ~1,2 GB livres típicos): trazer
  página à força pode expulsar outra coisa e **piorar** o 1º token ou
  atrair o LMK do Android. Orçamento de RAM + cancelamento são parte do
  desenho, não enfeite; medir com modelo de 1,2–1,7B, não só o 0.5B.
- **Dois modelos na sombra**: KV + tokenizer duplicados; com modelo
  grande pode não caber → fallback descarregar-e-carregar precisa estar
  pronto e testado, com aviso claro.
- **GPU**: cache de pesos chaveado por endereço de mmap; o
  `gpu_cache_clear()` tem que migrar para o commit (ou a chave ganhar
  um id de geração), senão a sombra pode reusar buffer do modelo atual
  — ou limpar o cache dele à toa a cada tentativa falha.
- **Vida útil zero-copy**: `string_view`/ponteiros para o mmap só valem
  enquanto o `GgufFile` dono viver; com sombra+leases isso vira
  invariante de desenho (backend e tokenizer morrem antes do mmap,
  sempre), com teste que troca de modelo sob geração.
- **`mincore`/`madvise` no Termux/Android**: são POSIX/Linux padrão,
  mas confirmar no aparelho; se `mincore` não estiver disponível, o %
  da fase "pesos" vira bytes pedidos/total (estimativa declarada).
- **Sidecar velho/corrompido** (se a Fase 2 for por aí): chave
  `(dev,ino,size,mtime_ns)`+hash, escrita atômica, qualquer dúvida =
  cache miss. Cache nunca pode virar fonte de erro novo.
- **Progresso que mente**: % tem que ser monotônico e a fase "pesos"
  só existe se houver pré-leitura; "100%" só com backend validado
  (vocab/ctx/logits, como a checagem atual já faz).
- **Drenagem sem prazo**: geração longa (resumo de ramificação incluso)
  segura a troca; definir teto e resposta (esperar vs. 503 com
  `Retry-After`) em vez de fila infinita no mutex, como hoje.
- **Binário × fonte**: os números da §2 são do `build/luna` existente
  nesta VM; antes de comparar fases, rebuildar e remediar na mesma
  máquina — e o veredito final é sempre o A32.

## 6. Como medir de novo

```sh
# nesta máquina ou no Termux (um comando por vez no celular):
sh tools/medir_carga.sh models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf 5 3
```

`inspect` isola o parse, `about` a carga completa sem inferência,
`run1` o caminho até o 1º token e `cat` o teto do armazenamento.
Sem python3 o script avisa que o "frio" não é frio de verdade.
