# MELHORIAS — luna-lite 1.1.0 (2026-12-05)

Revisão completa de correção e robustez do projeto enviado pelo Sergio
(`luna.cpp-base_1_5ype.zip`, luna-lite). Origem intacta — o zip original
não foi alterado. Esta pasta é a versão corrigida/melhorada.

A proposta não mudou: runtime leve de inferência LLM em C++20, sem
dependências externas de ML, rodando `.gguf` no PC e no Android
(Termux). Nada aqui adiciona dependência nova, nem muda o formato dos
arquivos, do cérebro ou da API do servidor.

## Resumo em uma frase

Antes, vários erros só apareciam como texto errado, silêncio ou crash
(arquivo GGUF corrompido, tokenizer que apagava acentos, modelo com
configuração inválida, prompt maior que a janela). Agora, cada um deles
é validado na carga, com mensagem clara em português, e o caminho do
MiniGPT (GPT-2 pequeno, por caractere, contexto 128) foi testado de
ponta a ponta com um GGUF gerado para isso.

---

## 1. Correções de bugs

### 1.1 `ggml_row_bytes` truncava linhas quantizadas — `src/quant.cpp`
**O bug.** A função fazia `(n / bloco) * tamanho_do_bloco` (divisão
inteira). Com `n = 384` e Q4_K (bloco 256), devolvia 144 bytes em vez
de 288 — o matmul lia só metade da linha do peso e o resultado saía
errado, sem nenhum aviso. Atinge qualquer modelo cuja dimensão não
seja múltiplo do bloco de quantização (o MiniGPT tem hidden 384).
**A correção.** Arredondamento para cima: `ceil(n/bloco) * tamanho`.
Para modelos normais (dimensão múltipla do bloco) o resultado é
idêntico ao anterior.
**Teste.** `tests/teste_unidade.cpp`: Q4_K/384 = 288, Q4_K/257 = 288,
Q4_0/100 = 72.

### 1.2 Dequantização escrevia além do fim com `n` fora do múltiplo — `src/quant.cpp`
**O bug.** `dequant_q4_0/q5_0/q8_0/q4_K/q5_K/q6_K` escreviam `n`
elementos assumindo `n` múltiplo do bloco. Com `n` quebrado, escreviam
além do buffer de destino (estouro de heap).
**A correção.** Todas passam a escrever só até `n` (a cauda usa um
bloco temporário ou guarda por índice). Testado com `n = 40` em Q4_0
e Q8_0.

### 1.3 Parser GGUF aceitava arquivo corrompido e lia fora do mmap — `src/gguf.cpp`
**O que faltava.**
- O cabeçalho (magic/versão/contagens) era lido sem checar se havia
  bytes suficientes.
- Array aninhado (`Array` de `Array`) recursava sem limite — um
  arquivo malicioso estourava a pilha.
- `reserve(n)` de um array usava a contagem do arquivo sem teto —
  um arquivo pequeno podia pedir gigabytes de alocação.
- Tensores não eram validados: dimensão zero, produto de dimensões
  com overflow, tipo desconhecido e dados além do fim do arquivo
  passavam batido; o backend lia fora do mmap na primeira inferência
  (SIGBUS / lixo).
- `get_int`/`get_float` liam metadado booleano como número (`true` = 1).
- O campo `TensorInfo::n_bytes` nunca era preenchido.
**A correção.** Cabeçalho com `need()`; array aninhado rejeitado;
contagem de array limitada aos bytes restantes; validação de tensor
(dimensão > 0, sem overflow, tipo conhecido, `offset + n_bytes` dentro
do arquivo); `n_bytes` calculado e usado; booleano não é mais lido
como número.
**Um bug meu, encontrado nos testes:** a primeira versão do cálculo
de `n_bytes` usava `n_elements` como número de linhas para tensores
1-D (biases) e recusava GGUFs legítimos. Corrigido (linhas = 1 para
1-D) e validado com o GGUF de teste, que tem 77 tensores incluindo
biases 1-D.

### 1.4 Tokenizer apagava acentos em português — `src/tokenizer.cpp`
**O bug (o mais importante para o projeto).** Dois problemas:
1. `pre_tokenize()` usava `std::isalpha()/isdigit()` sobre bytes crus
   de UTF-8. "ção" era quebrada em pedaços e o BPE não remontava o
   caractere.
2. Não havia modo por caractere. O MiniGPT tem vocab por caractere
   (113 caracteres, sem merges), mas o `bpe()` convertia cada byte
   para o "byte unicode" do GPT-2 (`ç` virava `Ã` + `§`), que não
   existia no vocab — e o `encode()` descartava esses pedaços **em
   silêncio**. É o mesmo mecanismo do erro do Colab
   ("Token 'Â' out of vocabulary"), do lado de quem lê o modelo.
**A correção.**
- Modo por caractere: se o GGUF não traz merges, o tokenizer codifica
  um id por codepoint UTF-8 e decodifica o token como o próprio
  caractere. "ação" vira a-ç-ã-o, sem perda.
- `pre_tokenize()`: bytes >= 0x80 nunca quebram a palavra; a
  fronteira letra/dígito só usa ASCII.
- Validação de merges na carga: merges que produzem token fora do
  vocab são avisados no stderr com exemplos; o `bpe()` desfaz o merge
  em bytes individuais em vez de descartar o texto.
- Contador de descartes: `dropped_tokens()` (e `reset_dropped()`)
  mostra quantos pedaços foram perdidos na codificação — antes era
  zero visibilidade. O comando `validate` usa isso.
- `init_maps()` agora usa `std::call_once` (antes, um `bool` global
  sem sincronização).
- Tokens duplicados no vocab são avisados (ficava o último, agora
  fica o primeiro, com aviso).

### 1.5 Sampler usava ids especiais de outros modelos — `src/sampler.cpp`, `include/luna/sampler.h`
**O bug.** `is_special()` isentava da penalidade de repetição os ids
0–2 (SmolLM2), 151643/151645 (Qwen) e 128000–128009 (Llama) para
**todo** modelo. Num vocab pequeno como o do MiniGPT (101–113
tokens), os ids 0–2 são caracteres comuns (`\n`, espaço, …) e a
isenção mudava o comportamento da geração à toa.
**A correção.** Em vocabs ≤ 1000, só `bos`/`eos` do próprio GGUF são
especiais (passados pelo motor via `set_special_ids()`). Nos vocabs
grandes, os ids fixos continuam valendo.
**Outros guardas no sampler:** `n <= 0` ou logits curtos devolvem 0
em vez de ler `logits[0]` fora do vetor; `top_p`/`min_p`/`top_k`/
`repeat_penalty`/`repeat_last_n` fora da faixa são travados em valores
seguros; temperatura minúscula positiva é travada em 0,05 (abaixo
disso o softmax ia para `inf`/`NaN`); soma do softmax inválida cai
para argmax.

### 1.6 Backend GPT-2 aceitava qualquer configuração e lia fora do KV cache — `src/backends/gpt2/`
**O que faltava.**
- `n_heads = 0` dividia por zero em `head_dim`; `hidden <= 0`,
  `vocab <= 0`, `ctx <= 0` alocavam buffers vazios e o modelo
  "rodava" gerando lixo.
- Camada sem `attn_qkv`/`ffn_up`/`ffn_down` passava batido: o forward
  somava zeros e gerava texto aleatório sem erro.
- `forward(token, pos)` sem guarda: `pos >= ctx` escrevia fora do
  KV cache e `tid >= vocab` lia fora do embedding (estouro de heap).
- `reset()` varria o KV cache inteiro a cada `/clear`.
- `forward()` alocava vários `std::vector` por camada e por token.
- Não havia `forward_batch()`: o prefill calculava a cabeça de
  projeção (`vocab × hidden`) em **todos** os tokens do prompt.
**A correção.** Validação de configuração na carga (camadas 1–128,
heads ≥ 1, hidden múltiplo de heads, vocab 2–1M, FF 1–65536, ctx
1–32768, `position_embd` com hidden compatível); tensores essenciais
obrigatórios por camada, com a lista dos que faltam e a dica de
exportar com `attn_qkv` fundido; KV cache com checagem de overflow e
teto de 512M de floats; guarda de `tid`/`pos` (aviso uma vez só, não
a cada token); `reset()` sem varredura (a atenção só lê `t <= pos`,
como o Qwen2 já fazia); buffers reutilizados (`pos_emb_`, `ln1_*`,
`ln2_*`, `on_*`); `forward_batch()` que só calcula logits no último
token do lote.
**Guardas equivalentes** (token/posição e `dequant` nulo) foram
adicionados aos forwards de Qwen2, Qwen3, LFM2 e LFM3.

### 1.7 Motor: prompt maior que a janela estourava o contexto — `src/engine.cpp`
**O bug, encontrado rodando o GGUF de teste.** Com contexto 128, o
prompt de sistema completo (~180 caracteres) já era maior que a
janela inteira num tokenizer por caractere. O `rebuild_context`
montava 225 tokens, o prefill tentava processá-los num KV de 128 e
a geração saía com 0 tokens (logits velhos), depois de cortar a
pergunta do usuário quatro vezes.
**A correção.**
- `context_budget()`: antes era `max(64, min(pedido, max))` — com um
  modelo de ctx 32, o orçamento voltava **maior** que o limite do
  modelo. Agora respeita o limite.
- `prefill()`: nunca processa além de `max_seq_len` do backend.
- `rebuild_context()`: prompt de sistema maior que a janela é cortado
  (com aviso) em vez de estourar o KV.
- `reserve_for()`: de `budget/3 + 16` para `budget/4 + 8` — com
  budget 128, a reserva era mais da metade da janela.
- `cap` da mensagem do usuário: era `2/3` do espaço livre (a reserva
  já conta a geração); agora é o espaço livre inteiro.
- GPT-2 com ctx ≤ 128: prompt de sistema vazio; com ctx ≤ 256:
  prompt curto ("Voce e <nome>. Responda em portugues…").
- GPT-2: formato de texto cru — `user_chunk` devolve só a mensagem
  (antes, "Usuario:/Assistente:" custava 21 tokens de 128 e saía da
  distribuição do treino, que é texto corrido) e o histórico vira
  `pergunta\nresposta\n`.
- Guarda no loop do `<|im_end|>`: não avança além do limite da janela.
- `load_model_smart()`: recusa backend com vocab/ctx inválido ou
  logits nulo depois da carga.
- O sampler agora recebe `bos`/`eos` do modelo carregado.

### 1.8 SIMD: `layernorm`/`rmsnorm`/`softmax` sem guardas — `src/simd.cpp`
- `softmax_simd(n <= 0)` lia `x[0]` fora do vetor.
- `layernorm_simd` (NEON) lia `b[i]` sem checar se `b` era nulo quando
  `w` existia; `rmsnorm_simd` (NEON e escalar) lia `w[i]` sem checar
  se `w` era nulo (peso ausente = 1, bias ausente = 0, agora).
- `n <= 0` em `rmsnorm`/`layernorm` dividia por zero (`ss / n`).

### 1.9 Servidor HTTP — `src/httpserver.cpp`
- `send_raw()` assumia que `send()` enviava tudo de uma vez: respostas
  grandes (stream de tokens) podiam sair cortadas no meio, sem erro.
  Agora envia em loop até completar ou falhar.
- `Content-Length` sem teto: um corpo gigante era lido sem limite.
  Teto de 4 MB.
- `save_as`/`filename`: só as barras eram removidas — `".."` passava
  e `"outputs/.."` era tentado (falhava por acidente). Agora há
  `sanitize_filename()`: só letras, dígitos, `-`, `_`, `.`, sem
  ponto inicial, teto de 128 caracteres. Testado com
  `"../../etc/passwd"` → salvo como `outputs/etcpasswd`.
- `handle_generate()`: `max_tokens`/`temp` fora da faixa iam direto
  para o motor (travados em 1–4096 e 0–2); a leitura de strings JSON
  passou a usar `luna::json::get_string` (que trata `\uXXXX` — a
  versão local não tratava); o campo `"tokens"` do evento `done`
  era uma estimativa (`tamanho/3`) — agora é a contagem real vinda
  do callback, token a token.
- Removida a função local duplicada `json_get_string` (a versão de
  `jsonlite.h` já fazia o trabalho).

### 1.10 CLI — `src/main.cpp`
- Opção sem valor (`--temp` no fim da linha) virava 0 em silêncio
  (`--temp 0` = guloso, `--max 0` = sem limite prático). Agora avisa
  e mantém o padrão. `--temp` travado em 0–2, `--max` em 1–4096,
  `--port` em 1–65535, `--ctx` em 0–32768.
- Novo comando `luna validate <modelo>` (ver §2.1) e `--help`/`-h`/
  `--version` (antes, `--help` caía no uso com código de erro 1).

### 1.11 Cérebro — `src/brain.cpp`
- `Brain::add()` com importância `NaN`, negativa ou gigante distorcia
  o ranking do BM25 para sempre. Travada em [0, 5].

### 1.12 Limpeza de warnings — `src/backends/*`
- Removida a função morta `tensor_bytes_of()` (Qwen2).
- Parâmetros não usados em `forward_conv`/`forward_attn` (LFM2/LFM3)
  marcados com `(void)`. A compilação com `-Wall -Wextra` agora sai
  com **zero warnings**.
- Observação: `Lfm2Backend::forward_conv()` não usa `pos` nem `l`
  no corpo — o estado do shortconv parece não depender da posição
  passada. Não alterado (ver §5, riscos), só silenciado o warning.

---

## 2. Melhorias

### 2.1 Novo comando `validate`
`./build/luna validate <modelo>` — diagnóstico completo sem gerar
texto: carrega o GGUF, verifica arquitetura suportada, backend,
tensores essenciais e quantização, e faz round-trip do tokenizer com
um texto em português com acentos. Resultado `OK` (código 0) ou
`COM PROBLEMAS` (código 2), listando cada problema.

### 2.2 Suporte a GPT-2 pequeno / MiniGPT (a prioridade do projeto)
- Tokenizer por caractere (merges vazio) com round-trip garantido.
- Backend GPT-2 validado e com `forward_batch()`.
- Motor adaptado para contexto curto (prompt de sistema e formato de
  chat em texto cru).
- `tools/gerar_gguf_teste.py`: gera `models/mini-gpt-teste.gguf`
  (41 MB, 6 camadas, hidden 384, ctx 128, vocab 101 tokens, 77
  tensores F32, pesos aleatórios com semente fixa, sem dependências —
  não precisa de torch). É o GGUF usado nos testes abaixo.
- `tools/exportar_minigpt_para_gguf.py`: exporta o `.pt` treinado
  para GGUF. Valida o tokenizer **antes** de escrever o arquivo e
  falha listando os tokens que faltam (o erro 'Â' do Colab), em vez
  de gerar um GGUF que trava na carga. Infere a configuração dos
  pesos, aceita mapa de nomes (`--mapa`) e aceita o vocab por
  caractere. **Não testado com o checkpoint real** — ele foi perdido
  na desconexão do Colab (ver §5).
- Documentado no README ("GPT-2 pequeno / MiniGPT") o que o backend
  exige e o que não aceita: prefira F32/F16 para o MiniGPT — Q4_K
  com hidden 384 não é múltiplo de 256, então o caminho rápido é
  desativado (o genérico funciona, mais lento).

### 2.3 Testes unitários — `tests/teste_unidade.cpp`
40 verificações, sem modelo e sem rede (ver §4). Ativados por
`cmake -B build -DLUNA_BUILD_TESTS=ON`. Cobrem: `ggml_row_bytes`,
dequantização com cauda, fp16, tokenizer por caractere e BPE com
merge inválido, sampler (guloso, penalidade em vocab pequeno,
logits vazios), cérebro/BM25 (`brain_fold` com acentos, dedup,
busca, esquecer, sanitização de sessão) e GGUF corrompido
(lixo, vazio, truncado, inexistente).

### 2.4 README e organização
- README atualizado (versão 1.1.0, `validate`, GPT-2 pequeno,
  GGUF de teste, testes, estrutura com `tools/` e `tests/`).
- `.gitignore`: acrescentados `outputs/` e `tools/__pycache__/`
  (o `build/` e os `*.gguf` já eram ignorados — o GGUF de teste
  fica na pasta local, mas não entra no git).

---

## 3. O que NÃO foi mudado (e por quê)

- **Arquiteturas suportadas.** Continua Qwen2/2.5, Qwen3, LFM2, LFM3
  e GPT-2. Gemma e Llama continuam fora — seria portar backends
  inteiros, fora do escopo de uma revisão de correção.
- **LFM3 sem GGUF real.** Os nomes de tensor e as chaves de metadata
  do LFM3 continuam como estavam (não confirmados contra um GGUF
  real). Não inventei nomes novos — só adicionei guardas genéricos.
  Ver §5.
- **Cérebro/BM25.** A busca continua lexical (não semântica), como o
  README já diz. Não troquei por embeddings — mudaria a proposta
  (sem dependências) e o formato da memória em disco.
- **Modelo de difusão.** Continua sem "modo difusão", pelo motivo
  que o README já explica: é outra família de modelo, não uma
  configuração.
- **Servidor escutando em `0.0.0.0`.** Continua acessível na rede
  local (é o comportamento documentado do projeto). Quem não quiser
  isso precisa rodar atrás de firewall — não mudei o padrão sem o
  usuário pedir.
- **Thread pool.** Não mexi na lógica de `parallel_for` (o ponteiro
  para o `body` do chamador é um desenho deliberado, documentado no
  código; trocar por cópia mudaria performance e semântica).
- **Nomes de API e formato do GGUF.** Nada foi renomeado; GGUFs
  antigos que já rodavam continuam rodando (as mudanças de
  `ggml_row_bytes` e de validação só alteram casos que antes davam
  resultado errado ou crash).
- **Linguagem dos comentários.** Código e comentários em pt-BR onde
  faz sentido, sem quebrar nomes de API — como pedido.

---

## 4. Como compilar e testar (resultados observados)

Ambiente do teste: Linux x86_64, GCC, `cmake -B build
-DCMAKE_BUILD_TYPE=Release` (com `-DLUNA_BUILD_TESTS=ON` para os
testes). A compilação com `-Wall -Wextra` sai com **zero warnings e
zero erros**.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
cmake --build build -j
./build/luna_testes
./build/luna validate models/mini-gpt-teste.gguf
./build/luna run models/mini-gpt-teste.gguf "Era uma vez" --max 20 --temp 0.8 --no-brain
./build/luna verify models/mini-gpt-teste.gguf
./build/luna bench models/mini-gpt-teste.gguf
```

### 4.1 Testes unitários — passaram (40 verificações, 0 falhas)
```
todos os testes passaram
```
Inclui o aviso esperado do tokenizer no caso de merge inválido
(`1 merge(s) produzem token fora do vocab (ex: 'AB')`) e os erros
esperados do parser GGUF nos arquivos corrompidos.

### 4.2 `validate` — OK
```
GGUF: ok (gpt2, 41.1 MB, 77 tensores, 14 metadados)
arquitetura suportada: sim
backend: ok (mini-gpt-teste, vocab=101, ctx max=128)
tokenizer: modo por caractere, vocab=101, texto de teste -> 82 tokens, 0 descartado(s)
tokenizer: decode == original? SIM
quantizacao: ok (0 tensor(es) sem suporte)
resultado: OK
```

### 4.3 `tokenize` e `about` — OK
`tokenize "Era uma vez um robozinho chamado Elber"`: 38 tokens,
decode idêntico ao original. `about`: 11M parâmetros (10.735.488
valores — bate com os ~10,7M do MiniGPT), F32, vocab 101, contexto
128 (janela ativa 128, treinado p/ 128).

### 4.4 `run` — funciona (texto sem sentido, como esperado)
```
./build/luna run models/mini-gpt-teste.gguf "Era uma vez" --max 15 --temp 0.8 --no-brain
# saída: "âô.;Àl33xG?B;5G" (15 tokens)
[inf] prefill 38 tok em 0.14s (272.9 tok/s) | janela 38/128
```
Os pesos do GGUF de teste são aleatórios e não treinados, então a
geração é gibberish — o teste é do caminho, não da qualidade. Antes
das correções do §1.7, esse mesmo comando gerava **0 tokens** e
cortava a pergunta quatro vezes. Uma execução com `--max 20` gerou
só 2 tokens e parou (o modelo aleatório amostrou EOS cedo) — também
esperado para pesos não treinados.

### 4.5 `verify` — OK (lote == 1 token/vez)
```
tokens       : 24
tempo 1x1    : 0.09s (262.10 tok/s)
tempo lote   : 0.06s (405.70 tok/s)
max |dlogit| : 0   (media 0)
top-1 igual  : SIM
resultado    : OK
```

### 4.6 `bench` — OK
```
threads=4  prefill(1x1) 219.75 tok/s  prefill(lote) 270.40 tok/s  decode 488.14 tok/s
prefill: 0.25s (1x1) -> 0.20s (lote) = 1.2x mais rapido
```
(O ganho do lote é pequeno no MiniGPT porque o vocab é 101 — a
cabeça de projeção é barata. Numa medição anterior, com o mesmo
comando, o lote marcou 0,8x: prompt de 24 tokens é curto demais para
medir com precisão; trate os números como ordem de grandeza, não
como benchmark.)

### 4.7 Servidor web — OK
`serve -m models/mini-gpt-teste.gguf --port 18099`: `/api/identity`
e `/api/models` responderam; `/api/generate` fez streaming ndjson
com 10 tokens e `done` com `"tokens":10` (contagem real, não mais a
estimativa); `/api/save` com `filename="../../etc/passwd"` salvou
em `outputs/etcpasswd` (sanitizado).

### 4.8 Cérebro via CLI — OK
`brain add "meu nome é Sergio"`, `brain search "nome Sergio"`
(encontrou `[1] fato 0.72`), `brain stats` (1 lembrança), `brain
list`, `sessions` — todos com `--brain /tmp/luna_teste_brain`.

### 4.9 Comandos sem modelo / arquivo inválido — OK (código 1, mensagem clara)
`luna models` lista o GGUF de teste; `luna inspect` e `luna
validate` com arquivo inexistente devolvem 1 com "não achei nenhum
modelo…"; `luna inspect` de um arquivo que não é GGUF devolve 1 com
"falha ao carregar GGUF".

---

## 5. O que ainda falta / riscos conhecidos

- **Checkpoint real perdido.** O `mini_gpt_pt_teste.pt` (43,1 MB) só
  existia na sessão do Colab e foi perdido na desconexão de
  2026-12-05, junto com o `mini_gpt_hf` exportado e o clone do
  llama.cpp. O GGUF de teste desta pasta tem pesos aleatórios. Para
  ter o modelo de verdade, é preciso retreinar/rodar o notebook e
  exportar com `tools/exportar_minigpt_para_gguf.py` — o script de
  exportação **não foi testado com um checkpoint real** e o
  mapeamento de nomes dos tensores (`blk.<l>.attn_qkv.weight` etc.)
  assume os nomes do notebook; se o checkpoint usar outros nomes,
  use `--mapa`.
- **Vocab do GGUF de teste é 101, não 113.** O vocab exato de 113
  caracteres do treino original não foi preservado no notebook
  (só existia na sessão). O gerador usa 100 caracteres + EOS e
  valida que o texto de teste cabe nele — o caminho é o mesmo, mas
  os ids não são os do treino original.
- **LFM3 sem validação real.** Nomes de tensor (`attn_head_gate.weight`),
  chaves de metadata e a heurística de alternância SWA/GLOBAL continuam
  sem confirmação contra um GGUF real de LFM3. Rode `luna dump` no
  arquivo real e compare — o README original já avisava isso.
- **LFM2 `forward_conv` não usa `pos`/`l`.** Observado na revisão;
  não alterado porque mexer no shortconv sem um modelo LFM2 para
  testar poderia quebrar o que hoje funciona. Se um LFM2 gerar texto
  estranho em conversas longas, esse é o primeiro lugar a olhar.
- **Quantização Q4_K_M no MiniGPT.** Hidden 384 não é múltiplo de
  256: o caminho rápido desliga e o genérico assume (mais lento).
  Prefira F32/F16 no GGUF do MiniGPT, ou faça padding do hidden
  para 512 na exportação (não implementado — mudaria a arquitetura).
- **RAM livre na VM de teste variou entre ~200 e ~500 MB**
  (o `luna models` chegou a avisar que o modelo de 41 MB estava
  "maior que a RAM livre" por causa da margem de 300 MB). No PC ou
  no celular do usuário isso não deve aparecer; o aviso em si está
  correto para o ambiente em que rodou.
- **Servidor sem autenticação.** `serve` escuta em `0.0.0.0` sem
  senha, como no projeto original — qualquer aparelho na mesma rede
  pode gerar texto e gravar lembranças no cérebro. Não use em rede
  pública.
- **Sem testes com modelos reais grandes.** Qwen2/Qwen3/LFM2/LFM3
  não foram testados aqui porque não há `.gguf` deles nesta pasta
  (`models/` estava vazia). As mudanças neles foram guardas e
  validação — o comportamento com modelos válidos não muda — mas
  rode `luna validate` + `luna verify` em cada modelo real antes de
  confiar.

---

## 6. Modelo real baixado e testado — Qwen2.5-0.5B-Instruct Q4_K_M (2026-12-05)

Baixado a pedido do Sergio para provar que o luna roda um modelo de
verdade, não só o GGUF de teste com pesos aleatórios.

- **Fonte:** Hugging Face, `bartowski/Qwen2.5-0.5B-Instruct-GGUF`
- **Arquivo:** `models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
- **Tamanho:** 397.808.192 bytes (379,4 MB); SHA-256
  `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`
  (igual ao `X-Linked-ETag` do Hugging Face); magic `GGUF` conferido.
- **Validate: OK** — qwen2, 290 tensores, 38 metadados, backend ok
  (vocab 151936, ctx max 2048), tokenizer BPE com 0 tokens
  descartados e decode == original: SIM, quantização ok.
- **About: OK** — Qwen2.5 0.5B Instruct, 24 camadas, 896 dim, 14/2
  heads, FF 4864, KV cache 48,0 MB. (O `about` informa a
  quantização dominante como Q5_0, mesmo o arquivo sendo Q4_K_M —
  detalhe de rotulagem, não afeta a inferência.)
- **Run 1** — "Explique o que é recursão em uma frase, em
  português", `--max 60 --temp 0.7`: 60 tokens em 9,88 s
  (6,08 tok/s). Resposta em português e correta:
  "Recursão envolve repetição ou sucessão de um mesmo bloco de
  instruções dentro da mesma função (ou classe) do Python. Em termos
  mais simples: ela permite executar a programação semelhante ao que
  é feito manualmente, aumentando o tempo e" — cortada no limite de
  60 tokens, no meio da frase.
- **Run 2** — "Era uma vez um robozinho chamado Elber",
  `--max 40 --temp 0.7`: só 6 tokens em 1,38 s, parou no EOS:
  "O que você quer saber?" O modelo instruct interpretou a frase
  como pedido incompleto e pediu esclarecimento — comportamento do
  modelo, não erro do luna. Para continuar a história, o prompt
  precisa pedir isso explicitamente (ex: "continue a história").
- **Limitação do ambiente de teste:** a VM avisou RAM livre entre
  ~335 e ~657 MB contra os 379 MB do modelo — rodou mesmo assim
  (prefill ~7,5 tok/s, decode ~4–6 tok/s), mas num PC/celular com
  mais RAM livre deve rodar mais rápido. O aviso de RAM apertada
  continua correto para este ambiente.
- Com isso, o item "Sem testes com modelos reais grandes" da seção
  5 fica parcialmente superado para o **Qwen2** (testado de ponta a
  ponta com um 0.5B real). Qwen3, LFM2 e LFM3 continuam sem modelo
  real testado aqui.

---

## 7. Suporte por família de modelos locais — versão 1.2.0 (2026-12-05)

Pedido do Sergio: "se o modelo é lfm1 ele tem suporte a todos modelos
da linha 1.x adiante, assim para outros modelos de outras famílias".

### 7.1 O que foi investigado antes de mapear qualquer coisa

Antes de ligar qualquer família nova a um backend existente, foi
verificado se o layout de tensores é o mesmo — mapear errado geraria
lixo ou crash silencioso, que é exatamente o tipo de erro que a 1.1.0
passou a barrar.

- **LFM1 vs LFM2: NÃO é o mesmo layout.** O LFM2 é descrito pela
  própria Liquid AI como uma arquitetura NOVA (híbrido: shortconv com
  gates multiplicativos + GQA); o LFM1-7B foi usado só como teacher na
  destilação do LFM2. Não existe arch `lfm1` no llama.cpp (só `lfm2`,
  `lfm2moe` e `lfm3`). Por isso `lfm1` NÃO foi mapeado para o backend
  `lfm2`.
- **Qwen1 vs Qwen2: NÃO é o mesmo layout.** Qwen1/1.5 usa MHA (não
  GQA), bias nas projeções, LogN + dynamic NTK (não YaRN) e não tem
  sliding window. O backend `qwen2` espera GQA/YaRN. Por isso `qwen`
  (arch do Qwen 1.x) NÃO foi mapeado para o backend `qwen2`.
- **Qwen3.5 (`qwen35`)**: camadas híbridas, outra arquitetura — não é
  "qwen3 versão 5". MoE (`qwen2moe`, `qwen3moe`, `lfm2moe`) e
  vision-language (`qwen2vl`, `qwen3vl`) também têm tensores próprios.

### 7.2 O que foi implementado

- **Tabela central de famílias** em `include/luna/backend.h`
  (`FamilyDef`, `find_family_def()`, `arch_family()`,
  `arch_support()`, `arch_support_message()`,
  `supported_family_names()`, `recognized_family_names()`). Ela é a
  única fonte de verdade sobre "qual arch roda com qual backend".
  Para dar suporte de verdade a uma família reconhecida, basta portar
  o backend e trocar o `backend` dela de `nullptr` para o nome do
  backend nesta tabela — factory, validate, inspect, models e run
  passam a aceitá-la automaticamente.
- **Regra de sub-versão, igual para todas as famílias:** família =
  prefixo + número principal (`lfm1`, `lfm2`, `qwen2`, `qwen3`,
  `gpt2`); qualquer sub-versão com separador (`.`, `_`, `-`) seguido
  só de dígitos cai na mesma família (`lfm1.2`, `lfm2.5`, `qwen2.5`,
  `qwen3.1`, `lfm3.1`, `gpt2.0`...). O luna lê
  `general.architecture` do `.gguf` local e resolve a família — não
  precisa do nome exato do arquivo.
- **Proteções mantidas:** sufixo com letras não casa (`qwen2moe`,
  `qwen2vl`, `lfm2-bidir`) e dígitos colados não casam (`qwen35` não
  é `qwen3`).
- **Famílias reconhecidas mas SEM backend**, com motivo em pt-BR:
  `lfm1`, `qwen` (1.x/1.5), `qwen35`, `qwen2moe`, `qwen3moe`,
  `lfm2moe`, `qwen2vl`, `qwen3vl`, `lfm2-bidir`, `llama`, `llama4`,
  `gemma`, `gemma2`, `gemma3`, `gemma3n`, `phi2`, `phi3`, `gptj`,
  `gptneox`, `mistral3`, `deepseek`, `deepseek2`, `mamba`, `mamba2`.
  `create_backend()` e `is_arch_supported()` nunca devolvem um
  backend de outra família para elas (mudança em `src/factory.cpp`).
- **Novo comando `luna families`**: lista as famílias com backend e
  as reconhecidas sem backend, com o motivo de cada uma.
- **Diagnóstico claro em pt-BR** em `validate`, `inspect`, `models`,
  `tokenize` e `run` (via `load_model_smart` em `src/engine.cpp`):
  ex. `familia 'lfm1' reconhecida (arch 'lfm1'), mas sem backend
  implementado neste build: LFM 1.x: geracao anterior da Liquid AI,
  arquitetura diferente do LFM2...` — em vez do antigo
  "arquitetura 'lfm1' nao suportada" seco, ou de rodar errado.
- **Versão:** 1.1.0 → 1.2.0 (`--version`, README).

### 7.3 Famílias e sub-versões — lista final

| Família | Backend | Sub-versões aceitas (exemplos) |
|---|---|---|
| `qwen2` | sim | `qwen2`, `qwen2.5`, `qwen2.5.1`, `qwen2_5` |
| `qwen3` | sim | `qwen3`, `qwen3.1`, `qwen3.2` |
| `lfm2` | sim | `lfm2`, `lfm2.1`, `lfm2.5` |
| `lfm3` | sim | `lfm3`, `lfm3.1` |
| `gpt2` | sim | `gpt2`, `gpt2.0` (inclui o MiniGPT, por caractere) |
| `lfm1` | não — reconhecida | `lfm1`, `lfm1.0`, `lfm1.2`, `lfm1_0` |
| `qwen` | não — reconhecida | `qwen`, `qwen1`, `qwen1.5` |
| `qwen35`, `qwen2moe`, `qwen3moe`, `lfm2moe`, `qwen2vl`, `qwen3vl`, `lfm2-bidir`, `llama`, `llama4`, `gemma`, `gemma2`, `gemma3`, `gemma3n`, `phi2`, `phi3`, `gptj`, `gptneox`, `mistral3`, `deepseek`, `deepseek2`, `mamba`, `mamba2` | não — reconhecidas | só o nome exato (e sub-versões com separador + dígitos, onde fizer sentido) |

### 7.4 Testes (observados, não inventados)

- **Build do zero** (`rm -rf build`, Release, `-Wall -Wextra`,
  `LUNA_BUILD_TESTS=ON`): 0 erros, 0 warnings.
- **Testes unitários: 122 verificações `ok:`, 0 falhas**
  (`./build/luna_testes`) — a função nova `teste_familias()` cobre
  sub-versões positivas (`qwen2.5`, `lfm1.2`, `qwen1.5`...),
  negativas (`qwen35` ≠ `qwen3`, `qwen2moe` ≠ `qwen2`), status
  (suportada / reconhecida-sem-backend / desconhecida),
  `is_arch_supported()` / `create_backend()` (lfm1 e qwen devolvem
  `nullptr`) e a mensagem em pt-BR.
- **GGUFs sintéticos** (só `general.architecture`, 0 tensores, em
  `/tmp/familias/`, não no repo): `luna inspect` e `luna validate`
  para `lfm1`, `lfm1.2`, `qwen`, `qwen1.5`, `qwen35`, `llama`,
  `gemma3` — todos resolvem a família certa e rejeitam com a mensagem
  clara, exit 1, sem crash. `lfm2.5` e `qwen2.5` sintéticos resolvem
  como suportados (`sim` no inspect/models); o validate deles falha
  depois, no backend, porque o arquivo sintético não tem pesos — é o
  comportamento esperado, não uma regressão.
- **`luna models /tmp/familias`**: lista as 9 archs sintéticas com
  `sim` / `nao (fam. X, sem backend)` corretos.
- **`luna run` com `lfm1` sintético**: exit 1, com a mensagem de
  "sem backend" — sem crash.
- **Sem regressão nos modelos locais reais:**
  - `validate models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`: OK
    (família `qwen2`, 290 tensores, tokenizer BPE, 0 descartados).
  - `validate models/mini-gpt-teste.gguf`: OK (família `gpt2`).
  - `run` Qwen2.5 em português ("Explique recursao em uma frase"):
    20 tokens, 6,45 tok/s, resposta correta em português.
  - `luna families` e `luna models` funcionam como acima.

### 7.5 O que NÃO foi feito e por quê

- **Nenhum backend novo foi implementado** (`lfm1`, `qwen`, `llama`,
  `gemma`, etc.): portar um backend exige o layout de tensores real
  e um GGUF real para validar — sem isso, seria fingir suporte. O
  caminho está documentado: portar o backend e trocar uma linha na
  tabela de famílias.
- **Nenhum modelo grande novo foi baixado**; os GGUFs de teste de
  família são sintéticos e ficaram em `/tmp`, fora do repo.
- **LFM3 continua sem GGUF real para validar** (item antigo, §5);
  Qwen3, LFM2 e LFM3 continuam sem modelo real testado aqui — só o
  Qwen2 foi testado de ponta a ponta com um 0.5B real (§6).

## 8. Todas as quantizações GGML/GGUF — versão 1.3.0 (2026-12-05)

Pedido do Sergio: "Colocar todas quantizacães possíveis". Antes desta
versão o luna só dequantizava 8 tipos (F32, F16, Q4_0, Q5_0, Q8_0,
Q4_K, Q5_K, Q6_K); qualquer modelo com outro tipo — Q4_1, Q2_K, BF16,
IQ4_NL... — era recusado como "sem suporte" sem nem dizer o que
faltava. Agora a lista completa do llama.cpp atual está no projeto:
o que é viável no motor escalar foi implementado; o resto foi
registrado como reconhecido-mas-não-suportado, com o motivo em pt-BR.

### 8.1 Lista completa (llama.cpp master, `ggml.h`, consultado em 2026-12-05)

| Tipo | id | Bloco (bytes/valores) | Bits/peso | Status |
|---|---|---|---|---|
| F32 | 0 | 4 / 1 | 32 | suportado |
| F16 | 1 | 2 / 1 | 16 | suportado |
| Q4_0 | 2 | 18 / 32 | 4,5 | suportado |
| Q4_1 | 3 | 20 / 32 | 5 | suportado |
| Q4_2 | 4 | — | — | removido do ggml |
| Q4_3 | 5 | — | — | removido do ggml |
| Q5_0 | 6 | 22 / 32 | 5,5 | suportado |
| Q5_1 | 7 | 24 / 32 | 6 | suportado |
| Q8_0 | 8 | 34 / 32 | 8,5 | suportado |
| Q8_1 | 9 | 36 / 32 | 9 | suportado |
| Q2_K | 10 | 84 / 256 | 2,625 | suportado |
| Q3_K | 11 | 110 / 256 | 3,4375 | suportado |
| Q4_K | 12 | 144 / 256 | 4,5 | suportado |
| Q5_K | 13 | 176 / 256 | 5,5 | suportado |
| Q6_K | 14 | 210 / 256 | 6,5625 | suportado |
| Q8_K | 15 | 292 / 256 | 9,125 | suportado |
| IQ2_XXS | 16 | 66 / 256 | 2,0625 | sem suporte (grade) |
| IQ2_XS | 17 | 74 / 256 | 2,3125 | sem suporte (grade) |
| IQ3_XXS | 18 | 98 / 256 | 3,0625 | sem suporte (grade) |
| IQ1_S | 19 | 50 / 256 | 1,5625 | sem suporte (grade) |
| IQ4_NL | 20 | 18 / 32 | 4,5 | suportado |
| IQ3_S | 21 | 110 / 256 | 3,4375 | sem suporte (grade) |
| IQ2_S | 22 | 82 / 256 | 2,5625 | sem suporte (grade) |
| IQ4_XS | 23 | 136 / 256 | 4,25 | suportado |
| I8 | 24 | 1 / 1 | 8 | suportado |
| I16 | 25 | 2 / 1 | 16 | suportado |
| I32 | 26 | 4 / 1 | 32 | suportado |
| I64 | 27 | 8 / 1 | 64 | suportado |
| F64 | 28 | 8 / 1 | 64 | suportado |
| IQ1_M | 29 | 56 / 256 | 1,75 | sem suporte (grade) |
| BF16 | 30 | 2 / 1 | 16 | suportado |
| Q4_0_4_4 | 31 | 18 / 32 | 4,5 | sem suporte (GPU) |
| Q4_0_4_8 | 32 | 18 / 32 | 4,5 | sem suporte (GPU) |
| Q4_0_8_8 | 33 | 18 / 32 | 4,5 | sem suporte (GPU) |
| TQ1_0 | 34 | 54 / 256 | 1,6875 | suportado |
| TQ2_0 | 35 | 66 / 256 | 2,0625 | suportado |
| MXFP4 | 39 | 17 / 32 | 4,25 | suportado |
| NVFP4 | 40 | 36 / 64 | 4,5 | suportado |
| Q1_0 | 41 | 18 / 128 | 1,125 | suportado |
| Q2_0 | 42 | 18 / 64 | 2,25 | suportado |
| F8_E4M3 | 43 | 1 / 1 | 8 | suportado |

Os ids 36, 37 e 38 não são atribuídos no ggml atual; os sufixos
`_S`/`_M`/`_L` de nomes como `Q4_K_M` são variantes do mesmo tipo
`Q4_K`, não tipos novos.

### 8.2 O que foi implementado — `src/quant.cpp`, `include/luna/quant.h`

- **Novos dequantizadores (19):** Q4_1, Q5_1, Q8_1, Q2_K, Q3_K, Q8_K,
  BF16, I8, I16, I32, I64, F64, Q1_0, Q2_0, IQ4_NL, IQ4_XS, TQ1_0,
  TQ2_0, MXFP4, NVFP4, F8_E4M3. (Q4_1 e Q5_1 são os `_0` com o mínimo
  `m`; Q8_1 é `qs*d` — o campo `s` é só a soma do bloco, guardada para
  o produto escalar, e não entra no valor; Q8_K usa escala `d` em
  float32, não fp16.)
- **Fontes:** `ggml/src/ggml-quants.c` (as funções
  `dequantize_row_*`) e `ggml/src/ggml-common.h` (layouts de bloco,
  `kvalues_iq4nl`, `kvalues_fp4`). Q8_1, MXFP4 e NVFP4 não têm
  `dequantize_row_*` próprio no ggml — foram conferidos contra os
  quantizadores de referência (`quantize_row_q8_1_ref`,
  `quantize_row_mxfp4_ref`, `quantize_row_nvfp4_ref`) e contra a
  especificação OCP de microscaling (E8M0, UE4M3, E4M3). Detalhe que
  decide o valor: o ggml devolve UE4M3 **vezes 0,5** (para combinar
  com `kvalues_fp4`, que são 2x os valores E2M1) e o MXFP4 usa
  E8M0 "metade" (`0.5 * 2^(e-127)`).
- **Tabela única:** `ggml_type_size`, `ggml_blck_size`,
  `ggml_row_bytes`, `get_dequant` e `ggml_type_name` passam pela mesma
  tabela — um tensor com qualquer um desses tipos é dequantizado
  corretamente ou rejeitado com diagnóstico; nunca lido como outro
  tipo, nunca com bloco errado. Os backends já usavam `get_dequant` /
  `ggml_row_bytes` de forma genérica, então os tipos novos fluem pelo
  `matmul` sem mudar nenhum backend. O caminho rápido (`fastmm`,
  Q4_K/Q5_0/Q8_0/Q6_K) continua igual; os demais usam o caminho
  genérico, mais lento mas correto.
- **Cauda preservada:** todas as funções novas aceitam `n` não
  múltiplo do bloco, sem escrever além de `n` (o ggml assume
  `k % bloco == 0`; o luna não — ver §1.2).
- **Diagnóstico:** nova `ggml_type_unsupported_reason()` (pt-BR).
  O parser (`src/gguf.cpp`) e o carregador (`src/engine.cpp`)
  mostram o nome do tipo e o motivo; o backend GPT-2 também inclui
  o motivo ao recusar o `token_embd`. Exemplo real (modelo sintético
  IQ2_XXS): `IQ2_XXS em 77 tensor(es) -- precisa das tabelas de
  grade (codebooks) do ggml...`.
- **`tools/gerar_gguf_teste.py --tipo <TIPO>`:** gera o MiniGPT de
  teste com os pesos em qualquer tipo (blocos com escala 1.0 e
  quantizadores zerados — valores finitos e válidos, modelo continua
  sem treino). Serve para exercitar parser, validate, backend e run
  com cada tipo novo.

### 8.3 O que ficou sem suporte e por quê

- **IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M (grade):**
  a dequantização depende das tabelas de grade do ggml
  (`iq2xxs_grid`, `iq2xs_grid`, `iq3xxs_grid`, `iq3s_grid`,
  `iq2s_grid`, `iq1s_grid` e `ksigns_iq2xs`) — milhares de constantes
  (só a `iq1s_grid` tem 2048 entradas de 64 bits), construídas a
  partir de outras tabelas de índices (`kgrid_2bit_*`,
  `kgrid_1bit_2048`). Não há cópia local do ggml neste projeto e
  transcrever essas tabelas à mão, pela tela, é erro certo: um dígito
  errado vira dequantização silenciosamente errada. Registrar como
  "sem suporte, com motivo" é o comportamento honesto. Para suportar
  no futuro, o caminho é importar as tabelas de `ggml-common.h`
  direto do código-fonte do llama.cpp (não recriá-las) e rodar os
  testes de vetor conhecido contra o ggml.
- **Q4_0_4_4, Q4_0_4_8, Q4_0_8_8 (GPU):** reordenações de bloco
  específicas de CUDA; o próprio ggml removeu o suporte a elas em
  arquivos GGUF. Mesmo tamanho de bloco do Q4_0 (18 bytes / 32
  valores), só o layout interno muda — por isso o tamanho está na
  tabela e o parser aceita o arquivo, mas o carregador recusa com o
  motivo.
- **Q4_2, Q4_3 (removidos):** existiram no ggml antigo e foram
  removidos; nenhum conversor atual os emite. Ficam no enum só para
  o parser reconhecer o número e recusar com o motivo em vez de
  "tipo desconhecido".
- **Nenhum backend novo, nenhum modelo grande baixado** (mesma regra
  das versões anteriores).

### 8.4 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  0 erros, 0 warnings.
- **Testes unitários** (`./build/luna_testes`): **228 verificações,
  0 falhas** (eram 122 na 1.2.0; +106 novas). Para CADA tipo novo:
  tamanho do bloco, valores por bloco, `row_bytes` e um vetor de
  dequantização com valores calculados à mão a partir do ggml
  (ex: Q3_K com as 16 escalas de 6 bits = 33, `dl = 1`; TQ2_0 com
  `qs[0]=0xE4` dando -1, 0, +1, +2; NVFP4 com escala UE4M3 0x40
  dando 1.0; F8_E4M3 com 0x38=1.0 e 0x01=2^-9). Tipos sem suporte:
  tamanho certo, `get_dequant == nullptr` e motivo em pt-BR
  presente. A fonte de cada valor esperado está comentada no teste.
- **GGUFs sintéticos** (`gerar_gguf_teste.py --tipo`, arquivos em
  `/tmp`, apagados depois): `validate` deu **OK nos 19 tipos
  suportados** (Q4_1, Q5_1, Q8_1, Q2_K, Q3_K, Q8_K, BF16, Q1_0,
  Q2_0, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, F8_E4M3, I8,
  F64, F16) e **recusou com o motivo** IQ2_XXS e Q4_0_4_4.
- **`run` com GGUF sintético Q8_1:** gera 115 tokens sem crash
  (texto sem sentido, como esperado — pesos zerados, sem treino);
  prova que o caminho de inferência funciona com um tipo novo.
- **Sem regressão nos modelos locais reais:**
  - `validate models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`: OK
    (qwen2, 290 tensores, tokenizer BPE, 0 descartados).
  - `validate models/mini-gpt-teste.gguf`: OK (gpt2, 77 tensores).
  - `run` Qwen2.5 em português ("Explique o que é recursão em uma
    frase"): 40 tokens, resposta correta em português.
- **Versão:** `luna-lite 1.3.0` (`--version`, README, esta seção).

## 9. Execução automática por seleção de modelo e busca de modelos — versão 1.4.0 (2026-12-05)

Pedido do Sergio: "Faça ele tem executarão automática por seleção de
modelos e procurar os modelos a luna.cpp tem um comando de execução
que visualizar todos arquivos a procurar por modelos no termux".

### 9.1 Limite de escopo — o scan é SÓ para encontrar modelos

Esclarecimento do Sergio que vale como limite: o scan procura e
encontra modelos (`.gguf`) — nada mais. Ele **não** acessa todos os
diretórios do Android, **não** varre o sistema de arquivos inteiro e
**não** lê outros tipos de arquivo. O que ele faz:

- procura **somente arquivos com extensão `.gguf`**;
- **somente** nestas pastas: `./models/`, pasta atual, `~/models`,
  `~/.luna/models`, `~/Download`, `~/storage/downloads`,
  `/sdcard/Download`, `/storage/emulated/0/Download`, `$LUNA_MODELS_DIR`
  (se definida) e a pasta passada como argumento;
- até **3 níveis** de pasta pra dentro de cada raiz;
- de cada `.gguf` lê **só o cabeçalho** (via mmap, como o `discover_models`
  já fazia): nome, tamanho, arquitetura e suporte — o suficiente para
  mostrar na lista;
- pasta inexistente ou sem permissão é pulada sem travar
  (`skip_permission_denied`, verificação de existência antes de varrer);
- no máximo 1000 arquivos; passado disso, devolve o que achou.

Não é acesso geral ao Android: o scan não abre fotos, áudios,
documentos, mensagens nem nenhuma pasta fora da lista acima.

### 9.2 O que foi implementado

- **Novos comandos** (`src/main.cpp`):
  - `luna scan [pasta...]` — procura `.gguf` nas pastas de modelo e
    lista numerado (nome, tamanho, arquitetura, suporte, caminho).
  - `luna procurar [pasta...]` — alias em pt-BR, mesmo comportamento.
  - `luna auto [-m <modelo>]` — escolhe o modelo e pergunta o que
    você quer; com pergunta digitada, responde uma vez (como `run`);
    com Enter vazio, abre o chat com o modelo escolhido.
  - `luna models --all` / `luna models --scan` — o `models` de sempre,
    mas usando o scan completo. Sem flag, mantém o comportamento
    antigo (só a pasta passada ou `./models/`), para não quebrar
    scripts.
- **Seleção automática** (`run`/`chat` sem modelo): `luna run` sem
  argumentos (ou só com opções) e `luna chat` sem `-m` varrem as
  pastas de modelo, mostram a lista numerada e executam o modelo
  escolhido automaticamente. A escolha aceita o **número** da lista
  ou o **nome parcial** (sem diferenciar maiúsculas/minúsculas).
  Com **1 modelo só**, ele é escolhido direto (com mensagem dizendo
  qual). Sem modelo nenhum, avisa em pt-BR onde colocar os `.gguf`.
- **Núcleo em `src/models.cpp` / `include/luna/models.h`** (reutilizável
  e testável): `default_model_dirs()`, `scan_models(roots, max_depth)`,
  `scan_models_default()` e `select_model_by_input()` (número ou nome
  parcial; ambíguo/nada não resolve, devolve os candidatos). O
  `discover_models()`/`resolve_model_path()` de antes continua igual
  (o `run`/`chat` com nome parcial funciona como sempre).
- **Sem travar em modo não-interativo:** a leitura da escolha usa
  `poll()` com 1 s de espera quando stdin não é terminal — pipe/script
  vazio mostra a lista e sai (código 1), sem ficar esperando entrada
  para sempre. Pipe com dados funciona (ex: `echo "2" | luna run`).
- **`--help` atualizado** com os comandos novos e o limite do scan.
- **Termux documentado no README:** onde colocar os `.gguf`, o fluxo
  `luna scan` → `luna run`/`luna chat` escolhendo pelo número, e as
  pastas de Download do Android (`~/storage/downloads` depois de
  `termux-setup-storage`).

### 9.3 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  0 erros, 0 warnings.
- **Testes unitários** (`./build/luna_testes`): **267 verificações,
  0 falhas** (eram 228 na 1.3.0; +39 novas, `teste_scan_selecao()`).
  GGUFs mínimos escritos pelo próprio teste (cabeçalho v3, 0 tensores,
  `general.architecture`): scan em pasta temporária com 4 `.gguf`
  (qwen2, gpt2, llama, corrompido), arquivo `.txt` ignorado, arquivo
  no 4º nível fora do limite, pasta vazia/inexistente sem travar,
  seleção por número (1, 2, 3, fora da lista 0/9/99), por nome parcial
  ("qwen", "BETA", "llama"), ambíguo (".gguf" bate em 4) e nenhum
  ("xyz", vazio), e `resolve_model_path` na pasta de teste.
- **CLI manual (observado):**
  - `luna scan`: acha os 2 modelos (`Qwen2.5-0.5B Q4_K_M`, 379 MB,
    qwen2; `mini-gpt-teste.gguf`, 41 MB, gpt2), ambos suportados.
  - `luna procurar models`: mesmo resultado (alias funciona).
  - `luna models` (sem flag): mesmo comportamento de antes.
  - `luna models --all`: mesmo scan do `luna scan`.
  - `luna scan /tmp/pasta-que-nao-existe`: pasta pulada, sem travar.
  - `printf '2\nEra uma vez\n' | luna run --max 5 --no-brain`:
    escolhe o mini-gpt e gera 5 tokens (sem sentido, esperado —
    pesos aleatórios).
  - `printf 'mini\nEra uma vez\n' | luna auto --max 5 --no-brain`:
    escolha por nome parcial, gera 5 tokens.
  - `printf '2\n/exit\n' | luna chat --no-brain`: abre o chat com o
    mini-gpt e sai com `/exit`.
  - `printf '1\nExplique o que e recursao em uma frase, em portugues\n'
    | luna run --max 20 --no-brain`: escolhe o Qwen2.5 e responde
    corretamente em português ("Recursão é um conceito usado para
    repetir partes de uma expressão ou sequência até...").
  - `printf '' | luna run`: stdin vazio — mostra a lista e sai com
    código 1 em menos de 10 s, sem travar.
- **Sem regressão:** `validate` OK nos dois modelos locais
  (Qwen2.5-0.5B Q4_K_M e mini-gpt-teste.gguf); `run` com nome parcial
  continua funcionando como antes.
- **Versão:** `luna-lite 1.4.0` (`--version`, README, esta seção).

## 10. Pasta "Modelos" do Android na busca padrão — versão 1.4.1 (2026-12-05)

Pedido do Sergio, com prints do celular dele: os modelos dele estão
em `/storage/emulated/0/Modelos` (12 arquivos) e o `luna scan` não
achava porque essa pasta não estava na lista padrão de pastas do
scan. Arquivos lá (pelos prints): `gemma-3n-E2B-it-Q4_K_M.gguf`
(2,59 GB), `LFM2.5-VL-1.6B-Q4_K_M.gguf` (697 MB),
`LFM2.5-VL-450M-Q4_K_M.gguf` (218 MB), `LFM3-1.7B-Q4_K_M.gguf`
(1,02 GB), `LFM3-VL-2B-Q4_K_M.gguf` (1,02 GB), 4 arquivos
`mmproj-*.gguf` (projetores de visão), `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
(379 MB), `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (940 MB) e
`Qwen_Qwen3.5-0.8B-IQ4_XS.gguf` (498 MB).

### 10.1 O que mudou

- **`default_model_dirs()`** (`src/models.cpp`, comentário atualizado
  em `include/luna/models.h`): entram agora, sem remover nenhuma
  pasta que já existia:
  - `./Modelos` (pasta "Modelos" ao lado do luna);
  - `~/Modelos` (`$HOME/Modelos`);
  - `~/storage/shared/Modelos` (Termux: o mesmo
    `/storage/emulated/0/Modelos`, depois de `termux-setup-storage`);
  - `/storage/emulated/0/Modelos` (pasta "Modelos" do Android).
- **Lista final de pastas procuradas** (na ordem do
  `default_model_dirs()`): `$LUNA_MODELS_DIR` (se definida),
  `./models/`, `./Modelos`, pasta atual, `~/models`, `~/Modelos`,
  `~/.luna/models`, `~/Download`, `~/storage/downloads`,
  `~/storage/shared/Modelos`, `/sdcard/Download`,
  `/storage/emulated/0/Download` e `/storage/emulated/0/Modelos`.
  A mesma lista aparece no `--help` e na mensagem de "onde colocar
  os modelos" (que já era montada a partir de `default_model_dirs()`),
  e no README (seção do `scan` e "Os modelos podem ficar...").
- **Limite de escopo mantido:** o scan continua SOMENTE para procurar
  e encontrar modelos — só arquivos `.gguf`, até 3 níveis, lendo só
  o cabeçalho GGUF, no máximo 1000 arquivos; pasta inexistente ou
  sem permissão continua sendo pulada sem travar. Nada no escopo
  mudou: a pasta nova é só mais uma raiz de busca, e as variantes
  que apontam para o mesmo lugar (`/storage/emulated/0/Modelos` e
  `~/storage/shared/Modelos`) não duplicam resultados — o
  `scan_models()` já desduplica por caminho canônico.
- **O scan só lista — não faz rodar o que não tem backend:** os
  modelos VL (`LFM2.5-VL`, `LFM3-VL`, `Qwen3.5`) e o Gemma
  (`gemma-3n`) aparecem na lista do scan com a arquitetura e o
  suporte de cada um, e os `mmproj-*.gguf` são arquivos de projetor
  de visão (não são modelos de linguagem) — o luna não tem backend
  de visão nem backend Gemma, então eles continuam sendo recusados
  no `run`/`chat` com o diagnóstico em pt-BR, como antes. Ver §7
  (famílias reconhecidas sem backend).

### 10.2 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`,
  log completo em `/tmp/luna141-build.log`): **0 erros, 0 warnings**.
- **Testes unitários** (`./build/luna_testes`): **272 verificações,
  0 falhas** (eram 267 na 1.4.0; +5 novas em `teste_scan_selecao()`):
  scan numa pasta temporária chamada `Modelos` acha o GGUF sintético
  lá dentro, e `default_model_dirs()` contém `Modelos`,
  `/storage/emulated/0/Modelos`, `$HOME/Modelos` e
  `$HOME/storage/shared/Modelos`.
- **Teste de ponta a ponta da pasta nova:** GGUF sintético gerado com
  `tools/gerar_gguf_teste.py --tipo Q4_0` em
  `/tmp/teste-modelos-home/Modelos/teste-qwen.gguf` e
  `HOME=/tmp/teste-modelos-home ./build/luna scan` — o scan lista
  `/tmp/teste-modelos-home/Modelos` entre as raízes padrão e encontra
  o arquivo (3 modelos no total, junto com os 2 de `models/`).
  Arquivos de teste ficaram em `/tmp`, fora do repositório.
- **Sem regressão:** `./build/luna scan` acha os 2 modelos locais
  (Qwen2.5-0.5B Q4_K_M, 379 MB, qwen2; mini-gpt-teste.gguf, 41 MB,
  gpt2); `validate` OK nos dois (Qwen2.5: 290 tensores, backend ok;
  mini-gpt: 77 tensores, tokenizer por caractere, 0 descartados).
- **Versão:** `luna-lite 1.4.1` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

## 11. Projetor de visão (mmproj) — base, sem visão real — versão 1.4.2 (2026-12-05)

> **Em uma frase:** o luna agora VALIDA um mmproj e o par
> modelo+mmproj, e o `luna describe` percorre o pipeline até a
> fronteira do encoder — mas **não descreve imagem nenhuma**: o
> encoder de visão não está implementado. Não é 1.5.0, é 1.4.2,
> e esta seção diz exatamente o que falta.

### 11.1 O que foi investigado antes de escrever qualquer código

Fontes consultadas em 2026-12-05: llama.cpp `tools/mtmd/clip.cpp`
/ `clip-impl.h` (metadados `clip.*`, `PROJECTOR_TYPE_*`, tensores
`v.*`/`mm.*`), `convert_hf_to_gguf.py` (`VisionProjectorType`),
documentação do `libmtmd`, e a página do LFM2.5-VL-450M
(SigLIP2 NaFlex — ver correção na §11.6: o encoder do
LFM2.5-VL é o SigLIP2 NaFlex 400M, 27 camadas, hidden 1152,
patch 16; o valor "12 camadas, hidden 768" que estava aqui
era o SigLIP2-B/16, outro encoder).

Um mmproj é um GGUF à parte, `general.architecture = "clip"`, com:

- **metadados:** `clip.projector_type` (diz a família do projetor),
  `clip.has_vision_encoder`, `clip.vision.block_count`,
  `clip.vision.embedding_length`, `clip.vision.feed_forward_length`,
  `clip.vision.attention.head_count`, `clip.vision.patch_size`,
  `clip.vision.image_size`, `clip.vision.projection_dim`,
  `clip.vision.projector.scale_factor`, `clip.vision.image_mean/std`,
  `clip.use_gelu`;
- **tensores da torre ViT:** `v.patch_embd.weight` (conv de patch),
  `v.position_embd.weight`, `v.blk.N.attn_q/k/v/out.weight`,
  `v.blk.N.ln1/ln2.weight`, `v.blk.N.ffn_up/down.weight`,
  `v.post_ln.weight`;
- **tensores do projetor:** `mm.*` — os nomes variam por tipo
  (LLaVA: `mm.0/mm.1`; LFM2: `mm.input_norm` + `mm.1/mm.2`;
  Gemma3: `mm.0/mm.1`).

O pipeline completo é: foto → decodificar pixels → normalizar
(mean/std) → dividir em patches → encoder ViT (atenção + MLP)
→ pixel-unshuffle / merge → projetor MLP → embeddings no espaço
do LLM → injetar no lugar do token `<image>` → gerar texto.
Cada família tem o seu: LFM2-VL usa SigLIP2 NaFlex (resolução
variável, tiling 512, posição bicúbica por imagem), Qwen2-VL usa
ViT próprio com merge 2x2, Gemma3 usa SigLIP 400M.

**Pares do Sergio** (só nomes/tamanhos — os arquivos estão no
celular dele, `/storage/emulated/0/Modelos`, não nesta máquina):

| Modelo VL | mmproj | Projetor esperado | Situação no luna |
|---|---|---|---|
| LFM2.5-VL-1.6B-Q4_K_M (697 MB, lfm2) | mmproj-LFM2.5-VL-1.6b-Q8_0 (556 MB) | `lfm2` (SigLIP2 NaFlex) | par certo no papel; visão não roda |
| LFM2.5-VL-450M-Q4_K_M (218 MB, lfm2) | mmproj-LFM2.5-VL-450m-Q8_0 (98 MB) | `lfm2` | par certo no papel; o mais leve — o melhor para testar visão no futuro |
| LFM3-VL-2B-Q4_K_M (1048 MB, lfm3) | mmproj-LFM3-VL-2B-BF16 (361 MB) | `lfm2`? — **a confirmar no arquivo real** | o tipo do projetor do LFM3-VL só se confirma lendo o mmproj dele; o backend lfm3 de texto existe, mas os tensores do encoder são os do SigLIP |
| Qwen_Qwen3.5-0.8B-IQ4_XS (498 MB, qwen35) | mmproj-Qwen_Qwen3.5-0.8B-f16 (195 MB) | ? — a confirmar no arquivo real | **não roda**: sem backend qwen35 (ver §7) |
| gemma-3n-E2B (2658 MB, gemma3n) | — (nenhum mmproj Gemma na pasta) | `gemma3n` | **não roda**: sem backend Gemma |

### 11.2 Por que a visão real NÃO foi implementada nesta entrega

1. **Encoder ViT completo é grande e não validável aqui:** o
   SigLIP2 NaFlex tem patch conv, 27 camadas de atenção+MLP GELU
   (corrigido na §11.6 — antes dizia 12, que era o SigLIP2-B),
   posição bicúbica redimensionada por imagem, resolução variável
   com tiling 512 e pixel-unshuffle — e o mapeamento exato de
   tensores só se confirma contra um mmproj real, que não está
   nesta máquina. Um encoder escrito "no escuro" geraria
   embeddings errados em silêncio e o modelo responderia lixo
   sobre a foto parecendo que viu.
2. **Não há decodificador de imagem no luna:** PNG precisa de
   zlib/inflate, JPEG de um decodificador DCT — centenas de
   linhas, sem dependência externa permitida. Só o cabeçalho
   (dimensões) foi implementado.
3. **Os backends não injetam embeddings:** só existe
   `forward(token, pos)`. Injetar imagem exigiria
   `forward_embd()` em cada backend + o template de chat VL de
   cada família (tokens `<image>` próprios) + validar contra um
   modelo VL real.
4. **RAM no celular:** LFM2.5-VL-1.6B (697 MB) + mmproj (556 MB)
   + KV cache já passam de 1,2 GB; o LFM3-VL-2B (1048 MB) +
   mmproj (361 MB) passa de 1,4 GB — num aparelho com 1,2 GB
   livres, a visão real provavelmente nem caberia nesses dois.

### 11.3 O que foi implementado (base)

- **`include/luna/mmproj.h` / `src/mmproj.cpp`** (novo):
  `load_mmproj()` valida arch `clip`, `clip.projector_type`
  (conhecidos: lfm2, qwen2vl_merger, qwen3vl_merger, gemma3,
  gemma3n, llava, minicpmv, internvl, pixtral), metadados da
  torre, inventário de tensores (`v.patch_embd`,
  `v.position_embd`, `v.blk.N.*` completas, ao menos um `mm.*`
  com saída = `projection_dim`), quantizações (reusa os
  dequantizadores existentes) e consistência de dims — tudo com
  diagnóstico em pt-BR. `mmproj_compat()` confere família do
  LLM + hidden do LLM contra a saída do projetor.
  `image_tokens()` estima os tokens de imagem de uma foto
  (patches ÷ unshuffle²). `read_image_size()` lê o cabeçalho de
  PNG/JPEG/BMP/PPM (só dimensões, sem pixels).
  Detalhe: `get_int()` do parser devolve o padrão para metadados
  booleanos, então os `clip.has_*`/`clip.use_*` são lidos direto
  do variant (foi o bug que os testes pegaram).
- **CLI (`src/main.cpp`):** `luna mmproj <arquivo> [--modelo <llm>]`
  (relatório + compatibilidade; exit 0 válido, 2 inválido/
  incompatível); `luna describe -m <modelo-vl> --mmproj <arquivo>
  --image <foto> "pergunta"` — valida LLM (texto), mmproj, par e
  foto, e PARA no encoder com o motivo em stderr (exit 2), sem
  inventar descrição. `luna validate <mmproj>` delega para o
  relatório do mmproj. `luna scan` mostra mmproj como
  "mmproj (projetor de visao — use 'luna mmproj <arquivo>')" em
  vez de "arch desconhecida".
- **`tools/gerar_mmproj_teste.py`** (novo): gera um mmproj GGUF
  sintético pequeno (ViT 2 camadas, hidden 64, patch 4, imagem
  16, projetor LFM2, pesos F32 zerados) e, com `--ruim`, um
  inválido de propósito (tipo desconhecido + camada faltando).
  `--projetor` e `--llm-hidden` permitem gerar pares compatíveis
  com um LLM de teste.
- **Versão:** `luna-lite 1.4.2` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente.

### 11.4 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`,
  `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna142-build.log`):
  **0 erros, 0 warnings**.
- **Testes unitários** (`./build/luna_testes`): **312 verificações,
  0 falhas** (eram 272 na 1.4.1; +40 novas em `teste_mmproj()`):
  mmproj sintético válido aceito (lfm2 e qwen2vl_merger),
  tokens de imagem (16x16/patch 4/unshuffle x2 = 4),
  compatibilidade (família e hidden certos aceitos, errados
  recusados com o motivo), mmproj inválido recusado, arquivo
  não-mmproj recusado, e `read_image_size` em PPM (4x3) e PNG
  (10x20) e rejeição de arquivo lixo.
- **Ponta a ponta (sintético):** `luna mmproj /tmp/mmproj-teste.gguf`
  → OK, exit 0; `--ruim` → INVÁLIDO com os 2 problemas, exit 2;
  `--modelo Qwen2.5` com mmproj lfm2 → incompatível (família e
  hidden), exit 2; `luna describe` com par compatível
  (Qwen2.5 + mmproj qwen2vl_merger sintético, hidden 896) lê a
  foto PPM 32x16 (~8 tokens) e para no encoder, exit 2; com par
  incompatível (mini-gpt + mmproj lfm2) para antes, exit 2.
- **Sem regressão:** `./build/luna scan` acha os 2 modelos locais;
  `validate` OK em Qwen2.5-0.5B e mini-gpt-teste; `run` em texto
  no Qwen2.5 respondeu "Olá! Como posso ajudar você hoje"
  (10 tokens, 6,26 tok/s).

### 11.5 O que falta para a visão funcionar de verdade

1. Decodificador de imagem (PNG/JPEG) sem dependência externa,
   ou aceitar só PPM/BMP como entrada.
2. Encoder ViT SigLIP2 NaFlex (LFM2-VL) — e, separadamente, o
   ViT do Qwen2/3-VL — validado contra um mmproj REAL do Sergio
   (tensores e metadados lidos do arquivo dele, não da memória).
3. `forward_embd()` nos backends lfm2/lfm3/qwen2 + template de
   chat VL (tokens `<image>`) de cada família.
4. Teste de ponta a ponta no Termux com o par real
   LFM2.5-VL-450M + mmproj (o mais leve) e uma foto real,
   conferindo se a descrição bate com a imagem — só aí a versão
   vira 1.5.0.

### 11.6 Correção do validador de mmproj — versão 1.4.3 (2026-12-05)

**O bug, no Termux do Sergio:** `./build/luna mmproj
/storage/emulated/0/Modelos/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf`
marcou o mmproj OFICIAL do LFM2.5-VL-1.6B (556 MB, 441 tensores)
como **INVÁLIDO**, com 3 problemas em `v.patch_embd.weight`:
dims incompatíveis com embedding_length (1152), patch (3)
diferente de 16, e canais diferentes de 3. O arquivo estava
certo; o validador estava lendo as dims ao contrário.

**Causa — ordem das dims no GGUF:** as dims de um tensor GGUF
são o REVERSO da ordem do PyTorch. É assim que o resto do luna
já lê (ex: `token_embd.weight` tem dims[0] = hidden,
dims[1] = vocab) e é assim que o `convert_hf_to_gguf.py` grava
o patch_embedding do LFM2-VL (no código dele:
`data_torch.view(..., 16, 16, 3).permute(0, 3, 1, 2)`, e o
escritor GGUF inverte as dims na hora de gravar). O validador
da 1.4.2 lia na ordem PyTorch — dims[0] = hidden, dims[1] = 3,
dims[2] = patch — e o arquivo real tem dims GGUF
`[16, 16, 3, 1152]`, então os 3 testes falhavam de uma vez:
dims[0]=16 ≠ 1152, dims[2]=3 ≠ 16 e dims[1]=16 ≠ 3. O gerador
de teste (`tools/gerar_mmproj_teste.py`) e o fixture dos testes
unitários escreviam as dims na mesma ordem errada, por isso o
bug não aparecia nos testes: validador e gerador erravam juntos.

**Formato correto (ordem GGUF):**

| Tensor | Dims GGUF | Ex: LFM2.5-VL-1.6B |
|---|---|---|
| `v.patch_embd.weight` | `[patch, patch, 3, embedding_length]` | `[16, 16, 3, 1152]` |
| `mm.N.weight` (2D) | `[entrada, saída]` (saída = dims[1]) | `mm.2`: `[*, 2048]` |
| `v.position_embd.weight` | `[embedding_length, n_patches]` | `[1152, 256]` |

**O que mudou na 1.4.3:**

- `src/mmproj.cpp`: `v.patch_embd.weight` agora exige 4 dims e
  confere dims[3] = embedding_length, dims[0] = dims[1] =
  patch_size e dims[2] = 3 canais, com a mensagem mostrando as
  dims reais do arquivo e qual eixo é qual; a saída do projetor
  (`mm.N.weight`, maior N) passa a ser lida em dims[1] (antes
  dims[0]) — no LFM2.5-VL-1.6B o mm.2 é quadrado [2048, 2048],
  por isso esse segundo erro não aparecia no arquivo real, mas
  em projetores não-quadrados ele invalidaria (ou aceitaria) o
  arquivo errado. O resto da validação não mudou: um mmproj
  inválido de propósito (`--ruim`) continua sendo recusado.
- Rótulo do encoder do tipo `lfm2` corrigido: SigLIP2 NaFlex
  **27 camadas, hidden 1152, patch 16** (o valor antigo, 12
  camadas / hidden 768, era o SigLIP2-B/16, outro encoder).
  Fontes: config do LiquidAI/LFM2.5-VL-3B (encoder SigLIP2,
  27 camadas, width 1152, patch 16) e o próprio mmproj real do
  Sergio (block_count 27, embedding_length 1152, FF 4304,
  16 heads). O que vale é o metadata do arquivo (a linha
  "torre de visao" do relatório); o rótulo só diz qual encoder
  o tipo `lfm2` implica. As §§11.1 e 11.2 foram corrigidas junto.
- `tools/gerar_mmproj_teste.py` e o fixture
  `escreve_mmproj_minimo()` dos testes passam a escrever as
  dims na ordem GGUF correta (patch_embd, position_embd,
  ffn_up/down, mm.1/mm.2).
- **Versão:** `luna-lite 1.4.3` (`--version`, README, esta
  seção). A visão continua NÃO funcionando — só a validação
  foi corrigida. Não publicado no GitHub — código pronto só
  localmente.

**Testes novos (em `teste_mmproj()`):** um mmproj sintético com
as dims reais do LFM2.5-VL-1.6B (patch_embd `[16, 16, 3, 1152]`,
projection_dim 2048, embedding_length 1152, patch 16, imagem
256, FF 4304, 16 heads, 64 tokens por imagem) valida OK, com o
rótulo do encoder contendo "27" e "1152" e compatibilidade com
o LLM lfm2 hidden 2048; um patch_embd na ordem PyTorch antiga
`[64, 3, 4, 4]` é recusado; e um mm.2 na ordem antiga
`[64, 128]` (saída 128, não 64) é recusado.

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna143-build.log`):
**0 erros, 0 warnings**; testes unitários (`./build/luna_testes`):
**327 verificações, 0 falhas** (eram 312 na 1.4.2; +15 novas);
`luna mmproj` no sintético válido → OK, exit 0; `--ruim` →
INVÁLIDO, exit 2; sem regressão — `scan` acha os 2 modelos
locais, `validate` OK em Qwen2.5-0.5B e mini-gpt-teste, e `run`
em texto no Qwen2.5 respondeu "Olá! Como posso ajudar você
hoje" (10 tokens). O mmproj real do Sergio não está nesta
máquina — a confirmação dele no Termux (`luna mmproj` no arquivo
de 556 MB) é o teste que falta, e deve dar OK agora.

## 12. Visão de verdade (encoder SigLIP2 + projetor LFM2) — versão 1.5.0 (2026-12-05)

**O que era:** o `luna describe` validava modelo + mmproj + foto e
parava no encoder (exit 2), sem descrever nada. O usuário pediu
para a visão funcionar de verdade.

**O que foi implementado (arquivos novos `include/luna/vision.h` /
`src/vision.cpp`, sem dependência externa de ML):**

- **Decodificação de imagem** (`decode_image`): PPM P6, BMP 24/32
  bits e PNG (inflate DEFLATE próprio + unfiltro Sub/Up/Average/
  Paeth; tipos de cor 0/2/3/4/6, 8 e 16 bits, paleta; entrelaçado
  Adam7 é recusado). **JPEG ainda NÃO é suportado** — o `describe`
  recusa com exit 1 e mensagem clara ("converta a foto para PNG").
- **Pré-processamento** (`preprocess_image`): o smart resize do
  clip.cpp para o projetor LFM2 (total_factor = patch x scale = 32;
  mín. 64, máx. 256 tokens de imagem; resize bilinear cabendo no
  tamanho, preenchimento rgb(122,116,104)) + normalização com
  `clip.vision.image_mean/std` do mmproj. **Sem tiling:** uma única
  imagem; imagens grandes são reduzidas, pequenas ampliadas.
- **Encoder ViT SigLIP2 NaFlex genérico** (`VisionEncoder`): lê
  block_count, embedding_length, feed_forward, head_count,
  patch_size e image_size do metadata — o 450M usa o NaFlex base
  86M (hidden 768, 12 camadas) e o 1.6B o shape-optimized 400M
  (hidden 1152, 27 camadas). Patch conv (dims GGUF
  [patch, patch, 3, E]), posição aprendida (interpola bilinear
  quando o nº de patches difere do guardado; para 256x256 é
  identidade), blocos pre-LN com atenção bidirecional, FFN com
  **GELU tanh** (SigLIP2: `gelu_pytorch_tanh`, fonte: docs do
  transformers) e post-LN. Pesos quantizados são dequantizados
  uma vez por matmul (não uma vez por token) e os tokens são
  processados em paralelo pelo pool de threads.
- **Pixel-unshuffle x2 + projetor MLP** (ordem exata do clip.cpp
  `PROJECTOR_TYPE_LFM2`): o patch (x, y) vai para o token
  (x/2, y/2) com canal `e + E*(x%2) + 2E*(y%2)`; depois LayerNorm
  (eps 1e-5), mm.1 + bias, **GELU erf** (como o `ggml_gelu` do
  clip) e mm.2 + bias até o hidden do LLM.
- **Injeção no LLM**: `IArchBackend::forward_embd()` novo
  (padrão: não suportado) e implementado nos backends **LFM2 e
  LFM3** (o `forward()` foi refatorado para `forward_hidden()`,
  o mesmo caminho nos dois casos). O `describe` monta o prompt
  no template oficial do LFM2.5-VL (ChatML, sistema "You are a
  helpful multimodal assistant by Liquid AI.") e alimenta os N
  tokens de imagem nas posições do `<image>` — o token em si não
  é processado. A resposta é gerada pelo MODELO (amostragem do
  chat, `--max`/`--temp` aceitos), com streaming em stdout.
- **Ferramenta de teste**: `tools/gerar_lfm2_teste.py` gera um
  LFM2 sintético mínimo (2 camadas: 1 attn + 1 conv, hidden 64,
  vocab por caractere com os especiais ChatML) e
  `tools/gerar_mmproj_teste.py` ganhou `--fill F` (pesos com
  padrão determinístico, para provar o fluxo do sinal).

**O que NÃO foi (e por quê):**

- **JPEG**: decodificador DCT é centenas de linhas e não coube
  com segurança; PNG/PPM/BMP cobrem o uso (o celular salva foto
  em JPEG — converta para PNG antes, ou peça o suporte JPEG numa
  próxima versão).
- **Tiling / resolução variável**: o smart resize já lida com
  qualquer tamanho de foto (até 256 tokens); o tiling 512 do
  LFM2.5-VL (vários tiles + thumbnail) fica para depois — a
  qualidade em foto grande pode ser menor que no llama.cpp.
- **Outros projetores e LLMs**: só o projetor `lfm2` (SigLIP2)
  e só LLM LFM2/LFM3 têm visão; Qwen2/Qwen3/GPT-2 recusam o
  `describe` com mensagem clara, e `qwen35`/Gemma continuam sem
  backend. A posição é interpolada **bilinear** (o llama.cpp usa
  interpolação com outro modo) — para 256x256 é identidade, então
  não afeta o caso principal.
- **Qualidade com o modelo real**: o mmproj real do Sergio não
  está nesta máquina. O pipeline foi validado de ponta a ponta
  com modelos sintéticos (abaixo); a qualidade da descrição com
  o LFM2.5-VL-450M/1.6B real só se confirma no Termux dele.
  Com pesos sintéticos, a saída é sem sentido (esperado) — o
  que se prova é o pipeline, não a semântica.
- **Velocidade/RAM**: o encoder é escalar e o ViT de 27 camadas
  é pesado — no celular, descrever uma foto pode levar de
  dezenas de segundos a minutos, e o par 1.6B + mmproj passa de
  1,2 GB. Comece sempre pelo **LFM2.5-VL-450M** (218 MB + 98 MB).

**Testes novos (em `teste_visao()`, +57 verificações):**
pixel-unshuffle com a ordem exata do clip (valores distintos por
patch/canal); decodificação PPM/BMP/PNG com pixels conferidos
(o PNG de teste é um 2x2 RGB válido, com inflate dinâmico);
JPEG recusado com a palavra "JPEG" na mensagem; preprocess
(16x16 -> smart resize 64x64, vermelho normalizado para
(1, -1, -1)); encoder com mmproj sintético de pesos com padrão:
64 tokens x 64 dims, finitos, determinísticos, e **imagens
diferentes geram embeddings diferentes** (vermelho x azul e
vermelho x preto, diff > 1e-6); encoder recusa projetor
`qwen2vl_merger`; encoder com pesos zerados não quebra.

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna150-build.log`):
**0 erros, 0 warnings**; testes unitários (`./build/luna_testes`):
**384 verificações, 0 falhas** (eram 327 na 1.4.3; +57 novas);
`luna describe` de ponta a ponta (LFM2 sintético + mmproj
sintético + PPM 16x16, `--max 20 --temp 0`): roda e gera texto,
exit 0; com mmproj `--fill 0.5`, a foto vermelha e a azul geram
textos **diferentes** (a imagem influencia a geração); JPEG é
recusado (exit 1); Qwen2.5 é recusado ("sem injecao de
embeddings"); sem regressão — `scan` acha os 2 modelos locais,
`validate` OK em Qwen2.5-0.5B e mini-gpt-teste, `run` em texto
no Qwen2.5 continua OK. **Versão:** `luna-lite 1.5.0`
(`--version`, README, esta seção). Não publicado no GitHub —
código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.png "descreva a imagem em português"
```

## 13. JPEG de verdade no `describe` — versão 1.5.1 (2026-12-05)

**O que era:** a visão da 1.5.0 só aceitava PNG/PPM/BMP — a foto do
celular sai em JPEG, e o `describe` recusava com "converta a foto
para PNG". O usuário pediu para continuar o projeto enquanto tomava
café, com o JPEG e o tiling 512 como próximos passos.

**O que foi implementado (arquivos novos `include/luna/jpeg.h` /
`src/jpeg.cpp`, sem dependência externa):**

- **Decodificador JPEG baseline** (`decode_jpeg`): SOF0 e SOF1
  (sequencial estendido, decodifica igual ao baseline), 8 bits,
  1 componente (cinza) ou 3 (YCbCr, ou RGB quando o APP14 Adobe diz
  transform 0), subsampling 4:4:4 / 4:2:2 / 4:2:0 / 4:1:1 (e outros
  fatores 1..4, upsampling de croma por repetição do vizinho mais
  próximo), tabelas de Huffman e de quantização quaisquer (lidas do
  arquivo), marcadores de restart (DRI/RSTn) e byte stuffing (FF00).
  IDCT float própria; limites de segurança (largura/altura <= 8192,
  no máximo 16M pixels — uma foto de celular 4032x3024 tem 12,2M);
  arquivo truncado ou com tabela inválida devolve false, sem ler
  fora do buffer.
- **Não cobre (recusa com mensagem clara):** progressivo (SOF2),
  aritmético (SOF9/10/11), 12 bits, 4 componentes (CMYK/YCCK) e
  JPEG sem o quadro SOF.
- **Ligação:** `decode_image` (src/vision.cpp) já despacha JPEG
  pelo magic `FF D8`; o `describe` aceita o arquivo direto, sem
  conversão. Mensagens desatualizadas foram corrigidas (`--help`,
  comentários, `vision.h`, e a mensagem do `sniff_image` em
  mmproj.cpp que dizia que o luna "ainda não decodifica pixels").
- **Ferramenta de teste**: `tools/gerar_jpeg_teste.py` gera os
  fixtures JPEG de verdade embutidos em `tests/jpeg_fixtures.h`
  (PIL + codificador próprio em Python com restart) e
  `teste_jpeg()` confere os pixels contra o PIL.

**O que NÃO foi (e por quê):**

- **Tiling / resolução variável 512**: implementado na 1.5.1 —
  ver §14 abaixo (tiles 512 + thumbnail, com os marcadores
  `<|image_start|>` / `<|img_row_R_col_C|>` / `<|img_thumbnail|>` /
  `<|image_end|>`).
- **Qualidade com o modelo real**: o mmproj real do Sergio não
  está nesta máquina. O pipeline foi validado de ponta a ponta com
  modelos sintéticos (abaixo); a qualidade da descrição com o
  LFM2.5-VL-450M/1.6B real só se confirma no Termux dele. Com
  pesos sintéticos, a saída é sem sentido (esperado) — o que se
  prova é o pipeline, não a semântica.

**Testes novos (em `teste_jpeg()`, +30 verificações):**
4:4:4 8x8 vermelho sólido (PIL, q95, ±4); 4:2:0 16x16 gradiente
(PIL, q90 — cantos ±6, interior ±12, diferença documentada:
vizinho mais próximo no luna x "fancy upsampling" triangular no
libjpeg); cinza 8x8 gradiente (R=G=B, ±4); restart 4:2:0 34x18
com RST a cada 2 MCUs e restart 4:4:4 (borda exata ±4);
progressivo recusado com "progressivo" na mensagem; truncado
recusado com "JPEG" na mensagem, sem crash.

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna151-build.log`):
**0 erros, 0 warnings**; testes unitários (`./build/luna_testes`):
**415 verificações, 0 falhas** (eram 384 na 1.5.0; +30 novas do
JPEG em `teste_jpeg()`, mais o ajuste no teste de visão que agora
aceita JPEG de verdade); `luna describe` de ponta a ponta
(LFM2 sintético + mmproj sintético `--fill 0.5` + JPEG 32x32
vermelho e azul, `--max 20 --temp 0`): roda e gera texto, exit 0
nos dois, "32x32 -> smart resize 64x64", 64 tokens de imagem —
o JPEG decodifica e alimenta o encoder como o PNG; com pesos
sintéticos o texto gerado é sem sentido nos dois casos (o mesmo
que já acontecia com PPM — a prova de que a imagem influencia
está nos embeddings, conferida em `teste_visao()`); sem
regressão — `scan`/`validate`/`run` em texto no Qwen2.5 continuam
OK. **Versão:** `luna-lite 1.5.1` (`--version`, README, esta
seção). Não publicado no GitHub — código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
```

## 14. Tiling 512 + thumbnail do LFM2.5-VL — versão 1.5.1 (2026-12-05)

**O que era:** a visão da 1.5.0/§13 processava uma única imagem com
smart resize (mín. 64, máx. 256 tokens de imagem): foto grande era
reduzida para caber numa vista só e perdia detalhe. O LFM2.5-VL
oficial divide a foto em tiles 512x512 + um thumbnail global.

**O que foi implementado (mesma versão 1.5.1 do JPEG):**

- **Metadados de tiling no mmproj** (`src/mmproj.cpp`): o
  `load_mmproj` lê `clip.vision.preproc_min_tiles`,
  `preproc_max_tiles`, `preproc_tile_size`,
  `preproc_max_pixels_tolerance` e `clip.vision.image_min/max_pixels`
  (que viram `min/max_image_tokens`); mmproj antigo, sem essas
  chaves, usa os padrões do `processor_config.json` do LFM2.5-VL
  (min 2, max 10 tiles, tile 512, tolerância 2.0, 64..256 tokens por
  vista). Valores absurdos geram aviso, não erro. O `luna mmproj`
  mostra a linha de tiling (tile, grade, tokens/tile e o máximo com
  tiling) e o texto "COMPATIVEL (no papel...)" do `mmproj --modelo`
  foi corrigido — a visão roda desde a 1.5.0.
- **Plano de tiling** (`plan_lfm2_tiling`, `src/vision.cpp`, função
  pura, sem I/O): segue o processador oficial do LFM2.5-VL
  (transformers `Lfm2VlImageProcessorFast` e llama.cpp tools/mtmd,
  PR #19454, com o refinamento #30261): a imagem é "grande" quando
  o smart resize passa de `max_tokens * patch² * scale² *
  tolerância` pixels; a grade é a de aspecto mais próximo entre as
  grades com 2..10 tiles; a imagem é esticada para a grade e
  cortada em tiles em ordem de linha; o thumbnail é o smart resize.
  Tudo em **double** (o `transformers` usa float64): com float, o
  caso 400x600 dá thumbnail 416x608 (errado) e grade 2x5 para
  720x1600 (errado); com double dá 384x608 e 2x4 (certo).
- **Smart resize compartilhado** (`smart_resize_dims`): a mesma
  conta (double, round half-to-even como o `round()` do Python)
  serve o `preprocess_image` e o thumbnail do tiling — o
  `preprocess_image` antigo, em float, foi refatorado para usá-la
  (o comportamento para os tamanhos já testados não mudou).
- **Vistas** (`preprocess_image_tiled`): tiles em ordem de linha
  (row 1..N, col 1..M) e o **thumbnail por último** — a ordem dos
  marcadores do modelo. O resize refinado estica a imagem para a
  grade (PAD_NONE do llama.cpp #30261); o thumbnail usa o
  fit+pad de sempre.
- **`luna describe` com tiling**: `--tile-size N` força outro
  tamanho de tile (0 = o do mmproj); cada vista é codificada
  separada pelo encoder e os embeddings são concatenados; os
  marcadores vão por `forward(id)` — `<|image_start|>`, por tile
  `<|img_row_R_col_C|>` (1-based), `<|img_thumbnail|>` e
  `<|image_end|>` (sem tiling, só início + fim); se o modelo não
  tem o marcador no vocab, ele é pulado com aviso em stderr. A
  checagem de janela conta marcadores + todos os tokens de imagem
  e recusa (exit 2, mensagem clara) quando não cabe.
- **Tokenizer** (`src/tokenizer.cpp`): os marcadores de imagem do
  LFM2 (`<image>`, `<|image_start|>`, `<|image_end|>`,
  `<|img_thumbnail|>` e os 100 `<|img_row_R_col_C|>`) entraram na
  lista de especiais (só ficam os que existem no vocab) e o
  `pre_tokenize` só varre a lista quando o caractere é `<`.
  Ressalva: tokenizadores **por caractere** (MiniGPT e o LFM2
  sintético, sem merges) não passam pelo `pre_tokenize` — o
  `encode()` deles quebra os especiais em caracteres, como já
  acontecia com `<|im_start|>` antes desta versão. No `describe`
  isso não atrapalha (os marcadores vão por `id_of`, não por
  `encode()`), e no modelo real (BPE) os especiais são agrupados
  normalmente.
- **`n_tokens_for` corrigido (ceil, não floor)**: o pixel-unshuffle
  completa a borda com zeros, então um resto de patch ainda vira
  um token — antes o `n_tokens_for()` discordava do `encode()`
  para tamanhos não múltiplos de `patch*scale` (ex: 36x36 com
  patch 4 e scale 2 dá 25 tokens, não 16).
- **Geradores sintéticos**: `tools/gerar_lfm2_teste.py` inclui os
  103 marcadores no vocab (230 tokens) e
  `tools/gerar_mmproj_teste.py` escreve as 6 chaves `preproc_*`
  (o `escreve_mmproj_minimo` dos testes unitários também).

**O limite de 256 tokens é POR VISTA, não o total.** Cada tile
512x512 tem 256 tokens e o thumbnail tem no máximo 256 — o total
de uma foto é `(n_tiles + 1) * tokens_por_vista`, até 2816 tokens
(10 tiles + thumbnail). O plano conferido contra o processador
oficial (oráculo Python, patch 16, scale 2):

| foto | grade | thumbnail | tokens (tiles + thumb) |
|---|---|---|---|
| 512x512 | sem tiling | 512x512 | 256 |
| 1024x1024 | 2x2 | 512x512 | 1280 |
| 2000x600 | 3x1 | 928x256 | 1000 |
| 400x600 | sem tiling | 384x608 | 228 |
| 720x1600 | 2x4 | 320x736 | 2278 |
| 1080x1920 | 2x4 | 384x672 | 2300 |
| 2560x1440 | 4x2 | 672x384 | 2300 |
| 4032x3024 (foto de celular) | 3x2 | 576x416 | 1770 |
| 300x500 | sem tiling | 288x512 | 144 |
| 100x5000 | sem tiling | 64x3616 | 226 |

**O que NÃO foi (e por quê):**

- **Visão para Qwen2-VL (projetor `qwen2vl_merger`)**: não foi
  feito nesta rodada. Precisa de um encoder ViT novo (patch 14),
  de rotary embeddings na torre de visão e do projetor merger —
  um trabalho grande, fora do escopo do JPEG + tiling, e mexer
  nele agora arriscaria o que já funciona. O validador continua
  reconhecendo o tipo `qwen2vl_merger`, mas o `describe` recusa
  (o encoder é só `lfm2` e o backend Qwen2 não tem
  `forward_embd`). É o próximo passo depois de validar o tiling
  com o modelo real no Termux.
- **JPEG 12 bits / progressivo / aritmético / CMYK**: continuam
  recusados com mensagem clara (ver §13).
- **Qualidade com o modelo real**: o mmproj real do Sergio não
  está nesta máquina — o pipeline foi validado de ponta a ponta
  com modelos sintéticos (abaixo); a qualidade da descrição com
  o LFM2.5-VL-450M/1.6B real só se confirma no Termux dele.

**Testes novos (em `teste_tiling()`, +~100 verificações):** plano
contra o oráculo Python (10 tamanhos, grade + thumbnail + tokens
exatos); `smart_resize_dims` direto no caso 400x600 (384x608, o
que muda com float); `min_tiles == max_tiles == 1` nunca usa
tiling; grade pequena 3x3 com tile 64 (total 832); saneamento do
`tile_config_for` com metadata absurdo; vistas de uma imagem
256x256 (metade vermelha, metade azul): 9 tiles em ordem de linha
+ thumbnail por último, com o conteúdo certo em cada tile
(centro do tile (1,1) vermelho, (1,3) azul); encoder por vista
(64 tokens/tile, 256 no thumbnail, total 832) com embeddings
diferentes entre tiles de cores diferentes; `n_tokens_for` com
ceil (36x36 = 25).

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`): **0 erros, 0 warnings**;
testes unitários (`./build/luna_testes`): **522 verificações, 0
falhas** (eram 415 na §13; +107 novas do tiling e dos asserts de
`preproc_*` no `teste_mmproj`); build ASan/UBSan também passa os
522 sem erros. `luna describe` de ponta a ponta (LFM2 sintético,
ctx 512, + mmproj sintético `--fill 0.01 --llm-hidden 64`):
PNG e JPEG pequenos sem tiling (64 tokens, exit 0); PNG 256x256
`--tile-size 16` (grade 3x3 + thumbnail, 292 tokens, 10 vistas,
exit 0); JPEG 256x256 com o mesmo plano (exit 0, mesma saída que
o PNG); faixa 512x128 `--tile-size 32` (grade 4x1 + thumbnail,
320 tokens, 5 vistas, exit 0); imagens diferentes geram saídas
diferentes (com `--temp 0.9`, 3 rodadas de cada: vermelho/azul e
verde sólido dão textos disjuntos; com `--temp 0` o greedy
parava no EOS e as duas saíam vazias — pesos aleatórios, não
erro do pipeline); `--tile-size 32` (400 tokens de imagem) é
recusado com exit 2 e mensagem clara (prompt 167 + imagem 400 +
resposta 16 > janela 512 — o prompt do modelo sintético é longo
porque o tokenizer por caractere não agrupa os especiais; no
modelo real, BPE, o prompt é bem menor). Sem regressão: `scan`
acha os 2 modelos, `validate` OK no Qwen2.5-0.5B e no
mini-gpt-teste, `run` em texto no Qwen2.5 responde em português.
**Versão:** `luna-lite 1.5.1` (`--version`, README, esta seção).
Não publicado no GitHub — código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
# Foto JPEG direto da câmera — tiling 512 + thumbnail automático:
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
# Uma foto 4032x3024 vira grade 3x2 + thumbnail = 1770 tokens de
# imagem. Se a janela não couber, o luna recusa com a conta
# (prompt + imagem + resposta); aí use --tile-size 256 (64
# tokens/tile) ou --max menor. Comece pelo 450M (218 MB + mmproj
# 98 MB) — o 1.6B + mmproj passa de 1,2 GB no celular.
```

## 15. Nome parcial não confunde LLM com mmproj; mesmo arquivo por 2 caminhos conta 1x — versão 1.5.2 (2026-12-05)

**O que era (relato real do Sergio, no Termux):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
```

respondia:

```
'LFM2.5-VL-450M' bate com 4 arquivos — seja mais especifico:
  - /storage/emulated/0/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf
  - /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf
  - /data/data/com.termux/files/home/storage/shared/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf
  - /data/data/com.termux/files/home/storage/shared/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf
```

Eram dois bugs somados no mesmo erro:

1. **O resolvedor por nome parcial tratava o mmproj como modelo.**
   `resolve_model_path` procurava por substring no nome do arquivo em
   todos os `.gguf` das pastas de modelo — e "LFM2.5-VL-450M" bate
   também em `mmproj-LFM2.5-VL-450m-Q8_0.gguf`. Um mmproj (arch
   `clip`) nunca é um modelo rodável, mas entrava como candidato em
   `-m`, `run`, `chat`, `auto` e na escolha por nome parcial.
2. **O mesmo arquivo aparecia 2 vezes, por 2 caminhos.** No Termux,
   `~/storage/shared/Modelos` é um link para
   `/storage/emulated/0/Modelos` — a mesma pasta, o mesmo arquivo.
   O `scan_models` já desduplicava por caminho canônico e não tinha
   esse problema (confirmado com um symlink de teste: o scan listava
   cada arquivo 1x), mas o `resolve_model_path` não desduplicava
   nada: varria cada pasta de busca e somava os achados.

**O que foi corrigido (`src/models.cpp`, `include/luna/models.h`, `src/main.cpp`):**

- **`is_runnable_model()`** (novo): `arch != "clip"`. Arquivo quebrado
  (arch `?`) continua candidato a modelo — ele falha depois, na carga,
  com o erro de GGUF inválido.
- **`ResolveKind`** (novo enum): `Runnable` (só modelos de linguagem,
  o padrão), `Mmproj` (só projetores) e `Any`. `resolve_model_path`
  filtra os candidatos pelo tipo pedido: `-m`/`run`/`chat`/`auto`
  usam `Runnable`; o argumento `--mmproj` do `describe` e o `luna
  mmproj` usam `Mmproj` — então `luna mmproj LFM2.5-VL-450M` resolve
  só o projetor, e `-m LFM2.5-VL-450M` resolve só o LLM.
- **`select_model_by_input()`** ignora mmproj antes de numerar: o
  número e o nome parcial batem com a lista de escolha do
  `run`/`chat`/`auto`, que também passou a mostrar só modelos
  rodáveis (`pick_model_interactive` filtra antes de imprimir; se só
  houver mmproj, avisa que não há modelo de linguagem para rodar).
  O `scan` e o `luna models` continuam listando o mmproj, marcado
  como projetor.
- **Desduplicação pela identidade do arquivo no disco**
  (`file_identity_key()`, novo): par (dispositivo, inode) via
  `stat()` — o mesmo arquivo por symlink, bind mount ou pasta
  repetida em `$LUNA_MODELS_DIR` tem o mesmo par, mesmo quando o
  `canonical()` falha em caminhos do Android. Sem isso, o `canonical`
  era a única proteção e o `resolve_model_path` não tinha nenhuma.
  Aplicada em `scan_models` (conjuntos separados para raízes e
  arquivos), em `resolve_model_path` (candidatos) e, por tabela, em
  `run`, `chat`, `auto`, `describe` e `models --all`. No Windows,
  sem `stat` POSIX, cai para o caminho canônico.
- `--help` avisa que mmproj nunca é escolhido como modelo.

**Verificação (observada, não inventada):**

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  **0 erros, 0 warnings**.
- **Testes unitários: 546 verificações, 0 falhas** (eram 522 na 1.5.1;
  +24 novas em `teste_scan_selecao()`): LLM + mmproj do mesmo modelo
  na mesma pasta — o nome parcial resolve só o LLM, pedindo projetor
  resolve só o mmproj, nome que só bate no mmproj não resolve como
  modelo; escolha por número/nome ignora o projetor; mesma pasta por
  symlink (pasta + link) dá 1 entrada só no scan e 1 candidato só na
  resolução. Um teste novo nasceu errado (esperava que ".gguf" fosse
  ambíguo com 1 modelo rodável — mas com 1 só ele resolve) e foi
  corrigido no teste, não no código.
- **Reprodução do erro do Sergio, antes e depois:** com o binário
  1.5.1, `LUNA_MODELS_DIR` apontando para a pasta real + o link, o
  `describe -m LFM2.5-VL-450M` devolvia os mesmos 4 arquivos; com o
  binário 1.5.2, o `-m` resolve para o LLM e o `--mmproj` resolve
  para o projetor (o pipeline para depois, no `forward_embd`, porque
  o LLM do teste era um GPT-2 sintético — esperado). `luna run` com
  o nome parcial e LLM+mmproj lado a lado também resolve e roda.
- **Sem regressão:** `scan` acha os 2 modelos locais; `validate` OK
  no Qwen2.5-0.5B e no mini-gpt-teste; `run` em texto no Qwen2.5
  responde em português.
- **Versão:** `luna-lite 1.5.2` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
# Agora o -m resolve direto para o LLM, sem pedir para ser mais específico.
# O --mmproj pode ser só o nome parcial também:
#   --mmproj LFM2.5-VL-450M  -> resolve só o projetor
```

## 16. Norma de entrada do projetor é opcional — versão 1.5.3 (2026-12-05)

**O erro do Sergio no Termux:** com o luna 1.5.2, o comando

```bash
./build/luna describe -m /storage/emulated/0/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image /storage/emulated/0/foto.png "descreva a imagem em português"
```

carregava o modelo LFM2, validava o mmproj como OK (tipo lfm2,
SigLIP2 NaFlex, torre 12 camadas hidden 768 FF 3072, patch 16,
imagem 256, projeção 1024, unshuffle x2, GELU, 201 tensores,
98.1 MB), carregava a foto PNG (720x713 → smart resize 512x480,
sem tiling, 240 tokens de imagem) — e parava na última linha com:

```
encoder: falta o tensor 'mm.input_norm.weight' no mmproj.
```

### O que estava errado na premissa

A tarefa chegou com a hipótese de que o tensor existia com outro
nome e o encoder procurava o nome errado. **Não era isso.** A
verificação foi feita lendo o cabeçalho GGUF do arquivo real
(LiquidAI `LFM2.5-VL-450M-GGUF`, `mmproj-LFM2.5-VL-450m-Q8_0.gguf`,
201 tensores, 32 metadados) — só o cabeçalho, com os nomes dos 201
tensores, sem baixar o arquivo: os únicos tensores `mm.*` dele são
**`mm.1.bias`, `mm.1.weight`, `mm.2.bias` e `mm.2.weight`**. Não há
nenhum tensor com `norm` no nome no arquivo inteiro.

O nome `mm.input_norm.weight` estava certo, e é o único nome
possível — confirmado na fonte:

- **llama.cpp** `tools/mtmd/clip-impl.h`: `TN_MM_INP_NORM` =
  `"mm.input_norm"` (o `.weight` é o sufixo de peso do GGUF);
- **llama.cpp** `convert_hf_to_gguf.py`: o LayerNorm do projetor
  do HF (`multi_modal_projector.layer_norm`) é exportado como
  `mm.input_norm`;
- **llama.cpp** `tools/mtmd/clip.cpp`, `mtmd_graph_siglip::build`:
  o comentário diz **"in LFM2-VL input norm is optional"** — a
  norma só é aplicada quando `model.mm_input_norm_w` existe; sem
  ela, a normalização é pulada. É o forward do transformers com
  `projector_use_layernorm=False`: o HF `Lfm2VlMultiModalProjector`
  tem `layer_norm = None` nesse caso, então o `convert_hf_to_gguf`
  não escreve tensor nenhum.

Ou seja: o mmproj oficial do 450M **não tem** norma de entrada do
projetor — e o luna 1.5.2 exigia esse tensor como obrigatório
(`need("mm.input_norm.weight")` em `src/vision.cpp`), recusando um
mmproj oficial perfeitamente válido. O erro não era de nome, era de
obrigatoriedade.

### O que mudou

- **`src/vision.cpp` (`VisionEncoder::load()`):** `mm.input_norm`
  passou de obrigatório para **opcional** — o encoder carrega com
  ou sem ele. Quando o tensor EXISTE com o tamanho errado
  (esperado: `embedding_length * scale^2`, os canais depois do
  pixel-unshuffle, igual à entrada do `mm.1`), o load recusa com
  o motivo em pt-BR. `include/luna/vision.h` documenta a opção.
- **`src/vision.cpp` (`VisionEncoder::encode()`, passo 5):** o
  LayerNorm de entrada do projetor só é aplicado quando o tensor
  existe; sem ele, os embeddings vão direto para o `mm.1` + GELU
  + `mm.2` — exatamente o que o llama.cpp faz.
- **`include/luna/mmproj.h` / `src/mmproj.cpp`:** o validador
  registra `has_mm_input_norm` e o relatório do `luna mmproj`
  mostra a linha `norma de entrada do projetor: presente
  (mm.input_norm.weight)` ou `ausente (opcional — o encoder pula
  a normalização, como o llama.cpp)`. A validação também ficou
  mais rigorosa no outro sentido: um mmproj que só tem tensores
  `mm.*` auxiliares (ex: só `mm.input_norm`, sem `mm.1`/`mm.2`)
  agora é recusado com "o projetor não tem os lineares mm.1/mm.2"
  — antes ele passava, porque só se checava se existia algum
  `mm.*`. Um mmproj sem o projetor continua inválido; só a norma
  é que é opcional.
- **`tools/gerar_mmproj_teste.py`:** nova opção `--sem-norm`,
  que gera o mmproj sintético SEM `mm.input_norm.weight`, como o
  oficial do 450M (24 tensores em vez de 25).
- **`tests/teste_unidade.cpp`:** o fixture `escreve_mmproj_minimo`
  ganhou `sem_norm`, `norm_dims` (para testar a norma com tamanho
  errado) e `sem_projetor`; a norma agora é escrita com o tamanho
  certo (`emb*4`) em vez do fixo 256. Testes novos: mmproj sem
  norma valida OK (`has_mm_input_norm == false`) e é compatível
  com lfm2; norma com tamanho errado é recusada citando
  `mm.input_norm`; mmproj sem `mm.1`/`mm.2` é recusado citando o
  projetor; o encoder carrega um mmproj sem norma, codifica, e
  imagens diferentes (vermelho x azul) geram embeddings diferentes
  e finitos; o encoder recusa o mmproj sem projetor citando
  `mm.1.weight`.

**Verificação (observada, não inventada):**

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  **0 erros, 0 warnings**.
- **Testes unitários: 574 verificações, 0 falhas** (eram 546 na
  1.5.2; +28 novas). O primeiro run falhou em 3 checagens e revelou
  o buraco no validador (mmproj sem `mm.1`/`mm.2` passava) — o
  validador foi endurecido e os testes passaram.
- **`luna mmproj` com o gerador `--sem-norm`:** resultado OK
  (mmproj válido), com a linha nova `norma de entrada do projetor:
  ausente (opcional — ...)`. Com norma, a linha diz `presente
  (mm.input_norm.weight)`.
- **`luna describe` sintético** (LFM2 + mmproj sintético + PNG
  16x16, `--max 20`): com mmproj sem norma roda até o fim (64
  tokens de imagem, 1 vista) e a imagem vermelha gera saída
  diferente da azul — o sinal atravessa o projetor sem a norma.
  Com norma também roda. (Saída sem sentido, esperado: os pesos
  dos modelos sintéticos são aleatórios/não treinados.)
- **Sem regressão:** `scan` acha os 2 modelos locais (Qwen2.5-0.5B
  e mini-gpt-teste); `validate` OK nos dois; `run` em texto no
  Qwen2.5 responde em português ("Recursão é um conceito
  matemático usado para repetir a mesma expressão ou sequ...",
  20 tokens, 5.81 tok/s).
- **Versão:** `luna-lite 1.5.3` (`--version`, README, esta seção).
  Publicado no GitHub junto com a 1.5.2 em 2026-12-05, commit
  `989a213b` (branch `main`, `seekcontato/Luna.cpp`).

**Resultado real no celular do Sergio (2026-12-05, após o pull do
commit `989a213b` + rebuild):** o comando acima rodou até o fim —
**62 tokens gerados em 5,6 s (11,0 tok/s), 240 tokens de imagem**.
A descrição acertou que é o Sonic the Hedgehog e as cores vibrantes,
mas leu o texto do topo como “Não aumente ou diminua” quando na foto
está escrito **“NÃO AUMENTE O BRILHO!”** — a leitura de texto (OCR)
do 450M é o ponto fraco a testar em seguida (prompt focado em
transcrever o texto, ou o LFM2.5-VL-1.6B com o mmproj dele, com
atenção à RAM: 1,6B + mmproj passa de 1,2 GB).

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m /storage/emulated/0/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image /storage/emulated/0/foto.png "descreva a imagem em português"
# Agora o encoder não para mais no mm.input_norm: a descrição da
# foto do Sonic deve ser gerada. A qualidade da descrição com o
# modelo real só se confirma aqui — os pesos reais não existem
# nesta VM.
```

## 17. Aceleração por GPU (Vulkan compute) — versão 1.6.0 (2026-12-05)

**O pedido do Sergio:** depois de comparar o luna com o llama.cpp,
ele escolheu "Aceleração por GPU" como o próximo recurso. Até a 1.5.3
o luna era só CPU (com dotprod/AVX2 no `fastmm.cpp`).

### 17.1 O que foi investigado antes de escrever qualquer código

**O celular do Sergio:** Samsung A32, Helio G80, GPU **Mali-G52 MC2**,
~1,2 GB de RAM livre, Android via Termux. Três rotas possíveis:

| Rota | Veredito | Motivo |
|---|---|---|
| **CUDA** | impossível | Só existe em GPU NVIDIA. Não há no celular (nem nesta VM). |
| **OpenCL** | não usada | O driver OpenCL do fornecedor mora em `/vendor` e não é exposto de forma estável para apps do Termux (sem pacote de headers/loader confiável); o backend OpenCL do próprio llama.cpp é menos mantido que o Vulkan. Observação externa: o projeto amv-runtime usa OpenCL no Mali-G68 (Galaxy A35/A53) e Vulkan no resto — ou seja, OpenCL até existe em alguns Mali, mas não é o caminho padrão. |
| **Vulkan compute** | **escolhida** | É o caminho documentado para GPU no Android: o llama.cpp roda com `GGML_VULKAN=ON` no Termux, usando o `libvulkan.so` do sistema, sem root (ex: MERaLiON-2B-3B validado num Honor Magic 8 Pro Air via Termux + llama.cpp Vulkan; o README do pocket-agent documenta `pkg install vulkan-loader-android vulkan-headers shaderc` + `-DGGML_VULKAN=ON`). O Mali-G52 tem Vulkan 1.1 com compute shaders. |

**Dois avisos honestos antes de qualquer promessa de velocidade:**

1. **A GPU não soma RAM.** No Mali a memória é unificada: CPU e GPU
   usam a mesma RAM. O par LFM2.5-VL-1.6B + mmproj (697 + 556 MB)
   continua não cabendo em 1,2 GB livres, com ou sem GPU.
2. **O ganho é incerto no decode.** Gerar um token por vez é GEMV
   (matriz x vetor), limitado pela leitura da RAM — e a GPU lê a
   mesma RAM. O ganho claro é no **prefill** (GEMM, lote de até 32
   tokens: o peso é lido uma vez para 32 tokens) e na cabeça de
   projeção (vocab 151936 linhas). Num Mali de 2 núcleos, o ganho
   pode ser pequeno ou até zero no decode — por isso a 1.6.0 traz
   `luna gpu bench` e `LUNA_GPU=0` para medir no aparelho real, em
   vez de afirmar um número. O amv-runtime relata que, em alguns
   aparelhos médios, a GPU não ganhou da CPU na geração de tokens.

### 17.2 O que foi implementado

**Arquivos novos:** `include/luna/gpu.h`, `src/gpu.cpp`,
`shaders/gemm.comp`, `cmake/spv_to_header.cmake`.

- **Detecção (`luna gpu`):** abre o `libvulkan.so` com `dlopen` em
  tempo de execução (nunca linkado — o binário sobe normalmente sem
  Vulkan instalado), cria instância Vulkan 1.0, enumera os
  dispositivos físicos, escolhe o melhor com fila de compute
  (discreta > integrada > virtual > CPU) e mostra nome, driver,
  versão da API e o motivo quando não há GPU. Sem Vulkan no build,
  sem loader ou sem dispositivo, o relatório diz isso em pt-BR.
- **Compute shader (`shaders/gemm.comp`, SPIR-V embutido no binário):**
  `y[b, i] = sum_j W[i, j] * x[b, j]`, uma invocação por elemento de
  saída — o lote vira GEMM e o token único vira GEMV. Dois modos:
  **F32** (pesos float direto) e **Q4_K** (dequant no shader, com a
  mesma fórmula do `dequant_q4_K`/`gsm_k4`: valor =
  `d*escala*q - dmin*min`). A ordem de soma dentro de uma linha é a
  mesma do caminho genérico de CPU, então o resultado bate com a CPU
  a menos de arredondamento float. O shader é compilado com
  `glslangValidator -V` no build e validado com `spirv-val`.
- **Offload do matmul:** os 5 backends ganharam o mesmo gancho de
  uma linha no início de cada `matmul` (e no `matmul_batch` do
  Qwen2/Qwen3): `if (gpu_matmul(...)) return;` — quando devolve
  false, o caminho de CPU de sempre roda, sem mudar nada. Só tenta
  a GPU quando o matmul tem **>= 1M MACs** (n_in*n_out*lote) — os
  matmuls pequenos (ex: atenção 896x896) ficam na CPU, onde o custo
  de despachar superaria o ganho.
- **Cache de pesos na GPU:** cada tensor é enviado uma vez só e fica
  num VkBuffer (a chave é ponteiro + tamanho + impressão digital do
  conteúdo, para o caso de um mmap novo reutilizar o mesmo endereço
  com outro conteúdo). `gpu_cache_clear()` é chamado ao carregar
  outro modelo (`load_model_smart`, `src/engine.cpp`).
  `LUNA_GPU_CACHE=0` desliga o cache (sobe o peso a cada matmul).
- **Controle por ambiente:** `LUNA_GPU=auto` (padrão: usa se houver,
  CPU se não houver, em silêncio), `LUNA_GPU=0` (só CPU),
  `LUNA_GPU=1` (exige a GPU: avisa uma vez em stderr se ela não
  existir, mas **ainda cai para a CPU** — nunca trava a geração).
- **`luna gpu bench`:** matrizes sintéticas determinísticas
  (1024x1024, lote 8) em F32 e Q4_K; mede a referência de CPU e,
  quando há GPU, a GPU e o `max |GPU-CPU|`. Sem GPU, mostra só a
  referência e diz que a GPU não fez o matmul (exit 0 — fallback é
  o comportamento desenhado, não erro).
- **Build condicional (`CMakeLists.txt`, `LUNA_VULKAN`, padrão OFF):**
  o build padrão continua compilando em qualquer lugar, sem headers
  de Vulkan. Com `-DLUNA_VULKAN=ON` é preciso `vulkan-headers` +
  `glslangValidator` (Termux: `pkg install vulkan-headers
  vulkan-loader-android shaderc`; Ubuntu: `apt install libvulkan-dev
  glslang-tools`). O shader é compilado para SPIR-V e embutido como
  header C gerado (`gpu_spirv.h`, via `cmake/spv_to_header.cmake`,
  sem depender de Python nem de `xxd`). Mesmo no build com Vulkan,
  o `libvulkan.so` **não é linkado** (`ldd` não mostra libvulkan) —
  é `dlopen` puro.
- **Referência em CPU da matemática do shader**
  (`gpu_reference_gemm`, `src/gpu.cpp`): F32 e Q4_K escritos direto
  do layout do bloco, sem chamar `dequant_q4_K` — é o que os testes
  e o `luna gpu bench` usam para conferir o shader.
- **Versão:** `luna-lite 1.6.0` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 17.3 O que NÃO foi (e por quê)

- **Q8_0 / Q5_0 / Q6_K / outros tipos na GPU:** só F32 e Q4_K têm
  shader na 1.6.0 — são os tipos dos modelos que o Sergio roda
  (Qwen2.5-0.5B e LFM Q4_K_M; MiniGPT de teste é F32). Os demais
  usam o caminho rápido de CPU (`fastmm`) ou o genérico, como antes.
  Cada tipo novo é um kernel a mais no shader.
- **Atenção, normas e embeddings na GPU:** só o matmul foi para a
  GPU. O resto do forward continua na CPU — o matmul é o gargalo
  (a cabeça de projeção sozinha é ~29% do custo do modelo).
- **Visão na GPU:** o encoder ViT (`src/vision.cpp`) continua na
  CPU. O `matmul_batch` dele não usa o gancho da GPU nesta versão.
- **OpenCL e CUDA:** ver §17.1 — fora do escopo por decisão, não
  por esquecimento.
- **Nenhum ganho medido num aparelho real:** não há GPU nesta VM
  (ver §17.4) — o `luna gpu bench` no celular do Sergio é o teste
  que falta. Não há número de tok/s com GPU neste documento porque
  não há onde medir aqui.

### 17.4 Testes e validação (resultados observados)

- **Build do zero, padrão (sem Vulkan)** (Release, `-Wall -Wextra`,
  `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna160-build-off.log`):
  **0 erros, 0 warnings**.
- **Build do zero, com Vulkan** (`-DLUNA_VULKAN=ON`, log em
  `/tmp/luna160-build-vk.log`): **0 erros, 0 warnings**; o shader
  compila (`glslangValidator -V`) e o SPIR-V passa no `spirv-val`
  (8.772 bytes, `gemm.spv`).
- **Testes unitários (`./build/luna_testes`): 598 verificações,
  0 falhas** (eram 574 na 1.5.3; +24 novas em `teste_gpu()`).
  O build com Vulkan passa os mesmos testes (599 linhas `ok:` no
  log — a diferença de 1 é artefato de intercalação stdout/stderr
  na contagem, não um teste a mais; 0 falhas nos dois).
  `teste_gpu()` cobre: `LUNA_GPU=0` desliga (gpu_matmul devolve
  false sem tocar na saída), sonda estável e sem crash sem GPU,
  relatório não vazio, referência F32 == dot direto (37x53, lote 3),
  referência Q4_K == `dequant_q4_K` + dot (n_in 256, 300 e 512 —
  o 300 exercita a cauda não múltipla de 256), tipo sem suporte
  (Q8_K) e argumentos inválidos recusados, `gpu_cache_clear()`.
- **ASan/UBSan** (Debug, `-fsanitize=address,undefined`,
  build sem Vulkan): testes passam, `luna gpu bench` e `luna run`
  no mini-gpt rodam sem nenhum erro de sanitizador.
- **Sem GPU nesta VM (o fato central):** `vulkaninfo` devolve
  `vkCreateInstance: Found no drivers!`. O `luna gpu` do build
  com Vulkan acha o loader (`libvulkan.so.1` existe) e relata
  `0 dispositivos — vkCreateInstance falhou (sem driver Vulkan
  neste aparelho)`; o do build padrão diz que foi compilado sem
  Vulkan. Nos dois, `luna gpu bench` roda a referência de CPU
  (F32 0,76 GFLOP/s; Q4_K 0,61 GFLOP/s — referência em double,
  lenta de propósito, não é o matmul de produção) e diz que a GPU
  não fez o matmul, exit 0.
- **Fallback com GPU exigida:** `LUNA_GPU=1 ./build-vulkan/luna
  run qwen2.5 ...` imprime **uma vez** `[gpu] GPU exigida por
  LUNA_GPU=1, mas indisponivel (vkCreateInstance falhou...) —
  caindo para CPU.` e gera a resposta normalmente (20 tokens,
  6,03 tok/s).
- **Sem regressão nos modelos locais reais:**
  - `validate` OK em Qwen2.5-0.5B Q4_K_M e mini-gpt-teste
    (nos dois builds).
  - `run` Qwen2.5 em português ("Explique o que e recursao..."):
    20 tokens, resposta correta, nos dois builds.
  - `bench` Qwen2.5-0.5B: build padrão — prefill 5,64/8,10 tok/s
    (1x1/lote), decode 7,01 tok/s; build com Vulkan (CPU, sem GPU)
    — 6,67/8,28 tok/s, decode 6,15 tok/s. Na faixa do 1.5.3
    (~6 tok/s) — o gancho da GPU não custa nada quando ela não
    existe.
  - `verify` mini-gpt-teste: top-1 igual SIM, OK. `scan` acha os
    2 modelos locais.
- **Atenção — o SDK Vulkan sumiu desta VM no meio do trabalho:**
  um reinício do serviço apagou os pacotes instalados via apt
  (`libvulkan-dev`, `glslang-tools`, `vulkan-tools` — fora de
  `~/workspace`, portanto efêmeros). Os binários `build-vulkan/`
  já compilados continuam funcionando (o loader `libvulkan.so.1`
  faz parte da imagem base), e todos os resultados acima foram
  medidos com eles. Mas **recompilar a variante com Vulkan aqui
  exige reinstalar o SDK** (`apt install libvulkan-dev
  glslang-tools`) — a reinstalação pediu aprovação e o prazo
  expirou sem resposta, então não foi refeita. O build padrão
  (sem Vulkan) não precisa de nada disso e recompila normalmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
# 1. Instale o necessário para o build com Vulkan (só na primeira vez):
pkg install vulkan-headers vulkan-loader-android shaderc
# 2. Recompile com a GPU ligada:
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_VULKAN=ON
cmake --build build -j$(nproc)
# 3. Veja se o celular enxerga a GPU (Mali-G52):
./build/luna gpu
# 4. Compare GPU vs CPU no matmul sintético:
./build/luna gpu bench
# 5. Rode um modelo e compare com a CPU (LUNA_GPU=0):
./build/luna bench Qwen2.5-0.5B
LUNA_GPU=0 ./build/luna bench Qwen2.5-0.5B
# Se a GPU não aparecer no passo 3, rode `vulkaninfo --summary` no
# Termux: sem ICD (driver) exposto, o luna cai para CPU sozinho —
# não é bug, é o aparelho sem driver Vulkan acessível.
```

## 18. GPU mais rápida (ou: a GPU da 1.6.0 era mais lenta que a CPU) — versão 1.6.1 (2026-12-05)

**O pedido do Sergio:** "Melhore" — depois de testar a 1.6.0 no celular
e ver a GPU perder feio para a CPU.

**O resultado no celular dele (Mali-G52 MC2, Vulkan 1.1.131, Termux),
bench do Qwen2.5-0.5B, 1.6.0:**

| | com GPU | só CPU (`LUNA_GPU=0`) |
|---|---|---|
| prefill (1x1) | 1,30 tok/s | 8,29 tok/s |
| prefill (lote) | 3,19 tok/s | 12,81 tok/s |
| decode | 1,78 tok/s | 8,04 tok/s |

A GPU deixava **4–6x mais lento**. A 1.6.1 existe para corrigir isso —
e, se não corrigir no aparelho real, para ao menos não deixar a GPU
atrapalhar: o padrão passa a ser o caminho mais rápido.

### 18.1 A causa (investigação)

O shader da 1.6.0 (`shaders/gemm.comp`, uma thread por elemento de
saída) tinha três problemas, em ordem de importância:

1. **Cada thread lia a linha inteira do peso sozinha, sem reuso.**
   No prefill em lote, o mesmo peso era lido da RAM uma vez **por
   token do lote** (14x no bench do Qwen2.5-0.5B). No Mali a RAM é
   unificada e a banda é o gargalo do GEMM — ler 14x o peso é 14x
   o tempo de memória. E a ativação `x` também era relida por cada
   linha de saída. Nenhuma memória compartilhada, nenhum tiling.
2. **Carga byte a byte no Q4_K.** Cada byte de `qs` custava uma
   leitura de palavra inteira (`byte_no`: carrega o `uint`, desloca
   e mascara) — e a escala/min era recalculada do mesmo jeito.
   Cada MAC custava ~10 instruções escalares, sem vetorização.
3. **Sincronização por matmul.** Cada `gpu_matmul` faz
   `vkUpdateDescriptorSets` + grava o command buffer + `vkQueueSubmit`
   + espera o fence. São ~169 matmuls por `forward_batch` no Qwen2.5-0.5B.
   O custo por despacho no Mali é da ordem de dezenas de microssegundos —
   relevante, mas **não** explica 26 ms por matmul no prefill em lote
   (4,39 s / 169 matmuls): o culpado principal é o shader (1), não o
   despacho. Por isso a 1.6.1 reescreve o shader e deixa o despacho
   como está — juntar despachos por camada (submeter vários matmuls e
   esperar uma vez só) fica para uma próxima versão, se o bench no
   celular mostrar que ainda falta.

Outras hipóteses investigadas e descartadas como causa principal:

- **Cache de pesos:** funcionava — o peso subia uma vez só para a GPU
  (o `luna gpu` mostrava o cache cheio). Não era re-upload por matmul.
- **Transferência host↔GPU:** no Mali a memória é unificada; `x`/`o`
  são poucos KB por matmul. Não explica segundos.
- **Threshold de 1M MACs baixo demais:** contribuía (o decode mandava
  os matmuls FF de 4,3M MACs para a GPU), mas o prefill em lote
  (61M MACs por matmul FF) também perdia — então o problema não era
  só o limiar.

### 18.2 O que mudou

**1. Shader com tiling (`shaders/gemm.comp`, reescrito).** Cada
workgroup (256 threads) calcula um bloco de **32 linhas de saída x 8
do lote** e percorre K em fatias de 32, com o peso e a entrada na
memória compartilhada:

- O peso da fatia é carregado **uma vez** e reutilizado pelos 8
  tokens do lote; a entrada é carregada uma vez e reutilizada pelas
  32 linhas. Tráfego de pesos por matmul cai de ~8x para ~1x.
- A fatia de 32 casa exatamente com o sub-bloco de 32 valores do
  Q4_K (mesma escala/min) — a escala é calculada uma vez por
  (linha, fatia), não uma vez por valor.
- Os 32 bytes de `qs` da fatia são carregados 4 de cada vez numa
  palavra só (antes: 1 palavra por byte).
- A acumulação continua na mesma ordem da CPU (fatia por fatia, k
  crescente), em float — o resultado bate com a referência.

**2. GEMV (lote 1 = decode) fica na CPU por padrão.** Gerar um token
por vez é matriz x vetor, limitado pela leitura da RAM — e a GPU lê a
mesma RAM, com um shader que (mesmo com tiling) não tem lote para
reutilizar o peso. No bench da 1.6.0 o decode na GPU foi 1,78 tok/s
contra 8,04 tok/s na CPU. `LUNA_GPU_GEMV=1` reativa o offload do
decode, para experimentar. O `luna gpu bench` agora mostra a linha
`GEMV (lote 1): CPU por politica ...`.

**3. Limiar de offload subiu de 1M para 8M MACs** (só GEMM com lote
>= 2 e >= 8M MACs vai para a GPU). Ajustável sem rebuildar:
`LUNA_GPU_MIN_MACS=N` (em MACs). A decisão virou função pura e
testável (`gpu_would_offload`, `include/luna/gpu.h`).

**4. Pesos em memória device-local quando o aparelho oferece**
(`src/gpu.cpp`, `make_buffer(..., prefer_device_local)`). Na 1.6.0
todo buffer era `HOST_VISIBLE|HOST_COHERENT` — no Mali esse tipo pode
ser lido sem cache pela GPU. Agora o peso tenta primeiro
`DEVICE_LOCAL|HOST_VISIBLE` (na memória unificada é a mesma RAM, mas
é o caminho rápido da GPU), com fallback para os tipos antigos. O
scratch de entrada/saída continua host-coerente.

**5. Referência com tiling em CPU** (`gpu_reference_gemm_tiled`,
`src/gpu.cpp`): espelha o shader passo a passo e é testada contra a
referência direta — valida a matemática do tiling sem precisar de GPU.

**O que NÃO mudou (de propósito):** o despacho continua síncrono por
matmul (um fence por matmul); Q8_0/Q5_0/Q6_K e a visão continuam na
CPU; o fallback automático e o `LUNA_GPU=0` continuam funcionando.

### 18.3 Testes e validação (resultados observados)

- **Build do zero, padrão (sem Vulkan)** (Release, `-Wall -Wextra`,
  log `/tmp/luna161-build-off.log`): **0 erros, 0 warnings**.
- **Build do zero, com Vulkan** (`-DLUNA_VULKAN=ON`, log
  `/tmp/luna161-build-vk2.log`): **0 erros, 0 warnings**; shader
  novo compila (`glslangValidator -V`) e o SPIR-V passa no
  `spirv-val` (10.808 bytes).
- **Testes unitários: 643 verificações, 0 falhas** no build padrão e
  **644 no build com Vulkan** (a diferença de 1 é a contagem de
  `ok:` do `gpu_built_with_vulkan()` entre builds, 0 falhas nos
  dois). Novas em `teste_gpu()`: política de offload (GEMV na CPU,
  limiar, `LUNA_GPU_MIN_MACS`, `LUNA_GPU_GEMV=1`, tipo sem shader)
  e referência com tiling == referência direta em F32 e Q4_K
  (n_in 37/256/300/512/896, lotes 1/2/3/8/9/14 — fora do múltiplo
  do bloco, para exercitar as bordas).
- **ASan/UBSan** (Debug, build sem Vulkan): testes passam, sem nenhum
  erro de sanitizador.
- **O SDK Vulkan desta VM foi restaurado** a partir dos .deb em cache
  (`/var/cache/apt/archives`: `glslang-tools`, `libvulkan-dev`,
  `spirv-tools`, `vulkan-tools` — `dpkg -i`, sem rede). Foi o que
  permitiu recompilar o build com Vulkan e o shader novo aqui.
- **Shader novo rodando de verdade — SwiftShader (Vulkan por software,
  `VK_ICD_FILENAMES=/opt/meta-chromium/vk_swiftshader_icd.json`):**
  `luna gpu bench` — F32 GPU 0,07 GFLOP/s e Q4_K 0,08 GFLOP/s, com
  `max |GPU-CPU|` 2,4e-07 (F32) e 2,3e-04 (Q4_K): **correto**.
  A primeira versão do shader com tiling mediu 0,05/0,04 GFLOP/s;
  a reestruturação da carga (escala e palavra de `qs` uma vez por
  thread, §18.2) subiu para 0,07/0,08.
- **Por que o número no SwiftShader é baixo (e por que ele não decide
  nada):** o SwiftShader executa o shader na CPU, com barreiras de
  workgroup caras — o shader com tiling tem 2 barreiras por fatia K
  e o shader antigo, nenhuma. No SwiftShader o shader antigo media
  0,20/0,14 GFLOP/s (mais rápido que o novo!). Isso **não** quer
  dizer que o novo é pior no Mali: no hardware real a barreira é
  barata e o que manda é o tráfego de memória — e é nisso que o
  tiling ganha (peso lido 1x em vez de 8x por matmul). O número do
  SwiftShader aqui só prova **correção**, não velocidade. A
  velocidade no Mali só se mede no celular do Sergio.
- **Fim a fim no SwiftShader (`luna verify` Qwen2.5-0.5B, 17 tokens,
  referência 1x1 na CPU vs lote na GPU): top-1 igual SIM, resultado
  OK.** `max |dlogit|` 0,44 (média 0,069) — a CPU pura dá 0,00, então
  os 0,44 vêm do acúmulo em float do shader (a referência soma em
  double). É erro de arredondamento, não erro de matemática: o
  top-1 não mudou. Em amostragem com temperatura, um logit perto do
  empate pode trocar de ordem — aceitável para geração, e o `verify`
  existe para detectar isso.
- **Sem regressão nos modelos locais reais (build padrão):**
  `validate` OK em Qwen2.5-0.5B e mini-gpt-teste; `scan` acha os 2
  modelos; `run` Qwen2.5 em português OK; `bench` Qwen2.5-0.5B
  (CPU): prefill 5,84/6,96 tok/s (1x1/lote), decode 6,11 tok/s —
  na faixa da 1.6.0, o gancho novo não custa nada quando a GPU não
  está sendo usada.
- **Versão:** `luna-lite 1.6.1` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 18.4 O que ainda não se sabe (honesto)

- **Se o prefill em lote no Mali ficou mais rápido que a CPU.**
  O tiling ataca a causa medida (tráfego de pesos 8x), mas o número
  que importa é o `bench` no celular. Se o prefill em lote
  continuar abaixo dos 12,81 tok/s da CPU, o próximo passo é o
  despacho em lote por camada (submeter os matmuls da camada e
  esperar uma vez só) — e, se nem isso ajudar, desligar o offload
  por padrão e deixar a GPU só para experimento.
- **O decode continua na CPU por decisão** — não é falta de tentativa:
  é o resultado medido (1,78 vs 8,04 tok/s na 1.6.0).

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
pkg install vulkan-headers vulkan-loader-android shaderc
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_VULKAN=ON
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.6.1
./build/luna gpu         # Mali-G52, Vulkan 1.1, disponivel: sim
./build/luna gpu bench   # F32 e Q4_K na GPU + linha "GEMV (lote 1): CPU por politica"
./build/luna bench Qwen2.5-0.5B        # com GPU (prefill em lote)
LUNA_GPU=0 ./build/luna bench Qwen2.5-0.5B   # so CPU, para comparar
# Para experimentar o decode na GPU (deve continuar mais lento):
LUNA_GPU_GEMV=1 ./build/luna bench Qwen2.5-0.5B
# Para mexer no limiar sem rebuildar (em MACs; padrao 8M):
LUNA_GPU_MIN_MACS=2000000 ./build/luna bench Qwen2.5-0.5B
```

## 19. GPU corrigida de verdade: 1 submit por forward, GEMV sem shared, Q4_K reempacotado — versão 1.6.2 (2026-12-05)

O teste no celular mostrou que o tiling da 1.6.1 **não** resolveu:
prefill em lote na GPU 4,73 tok/s contra 13,03 tok/s da CPU, no
Qwen2.5-0.5B. O Sergio pediu pesquisa para corrigir — relatório
completo em `../research_notes/mali-g52-vulkan-gemm-slow-20261205-2327/report.md`
(Arm Mali Best Practices + Chips and Cheese + llama.cpp #9464).
A 1.6.2 aplica as correções do relatório, nesta ordem, e documenta
o que foi medido aqui e o que só se confirma no celular.

### 19.1 O diagnóstico antes da correção (medido no código, 1.6.1)

- **~169 submits + waits + fences por token de decode** no
  Qwen2.5-0.5B (24 camadas × 7 matmuls + LM head), e 168 por chunk
  de prefill: cada `gpu_matmul` fazia 1 submit + 1 wait + 1 fence
  + 1 update de descritores + 1 readback da saída. Com 5–10 µs
  de overhead por submit no driver Mali, só o overhead já passa
  de 1 ms por token — antes de qualquer conta.
- **O shader com tiling era o pior possível para a Mali:** a Mali
  **não tem memória compartilhada dedicada** — `shared` em Vulkan
  é RAM do sistema; copiar global→shared só polui o cache, e cada
  shader core só hospeda **1 workgroup com memória local**. O tile
  32×8 com 256 threads e barreira por fatia destruía a ocupação
  (~2 workgroups residentes no MC2, contra ~8–16 que caberiam com
  workgroups pequenos).
- **A GPU estava a ~5% do teto de banda:** decode 1,8 tok/s =
  ~0,72 GB/s de 14,4 GB/s. O problema era overhead, ocupação e
  dequantização — não a memória.
- **Contexto externo:** o próprio llama.cpp perde feio no
  Mali/Android (discussão #9464: CPU 1,5 s vs Vulkan 24 s).
  Teto realista no G52: ~18 tok/s decode, nunca 10x a CPU.

### 19.2 O que mudou

1. **Um único submit por forward pass (correção 1).**
   `gpu_matmul_multi(x, n_in, batch, items, n_items)` novo em
   `include/luna/gpu.h` / `src/gpu.cpp`: os matmuls de um grupo
   que compartilham a mesma entrada (Q/K/V; gate/up) vão num
   único command buffer, um único `vkQueueSubmit`, um único fence,
   com push constants para as formas. Nada de submit/wait/fence
   por matmul ou por camada. Os backends Qwen2 (prefill e decode),
   Qwen3 (prefill), LFM2 e LFM3 (decode) agrupam Q/K/V e gate/up
   e caem para a CPU se o grupo falhar. O GPT-2 já tem QKV fundido
   num tensor só e não precisou de grupo.
   - Contadores novos (`GpuStats`, `gpu_stats()`,
     `gpu_stats_reset()`, `gpu_diag()`): matmuls, grupos,
     dispatches, submits, waits, updates de descritores, bytes de
     readback, tempo de host em submit+wait e **tempo de GPU por
     timestamp queries** (2 queries ao redor dos dispatches).
     `luna gpu` e `luna gpu bench` mostram o diagnóstico.
   - `luna gpu bench` ganhou a **comparação soltas vs grupo**
     (3× Q4_K 1024×1024, lote 8, 10 repetições): mesma matemática,
     submits diferentes.
2. **GEMV dedicado para o decode (correção 2).** O shader antigo
   `shaders/gemm.comp` (tiling 32×8, 256 threads, `shared`,
   `barrier()` por fatia) foi **apagado**. O novo
   `shaders/gemv.comp`: 1 linha por workgroup, 64 threads, **sem
   `shared`, sem `barrier()`**, redução por subgroup
   (`subgroupAdd`), cargas `uvec4` (128 bits), dequantização em
   registradores. Duas variantes compiladas da mesma fonte: entrada
   x em F32 (`kGemvSpv`) e x em FP16 empacotado (`kGemvF16Spv`,
   `-DX_FP16`, `unpackHalf2x16` — núcleo do GLSL, não precisa da
   feature `shaderFloat16`).
3. **Repack do Q4_K no carregamento (correção 3).** O loop quente
   nunca mais toca o super-bloco nativo de 144 B. Na carga, cada
   peso Q4_K é convertido uma vez (e guardado em cache na GPU) para
   o layout coalescido: por linha, `[escalas: ngroups FP16]`
   `[mínimos: ngroups FP16]` `[nibbles: ngroups*16 B]`, um grupo =
   32 pesos consecutivos, escala = d·sc (FP16), mínimo = dmin·mn
   (FP16), byte k do grupo = (peso[2k+1] << 4) | peso[2k]. Novas
   funções `gpu_repack_q4k` / `gpu_repacked_q4k_row_bytes` e a
   referência de CPU `gpu_reference_gemm_repacked` (usada nos
   testes). Arredondamento FP16 das escalas: ~5e-4 relativo.
4. **Caminho de dados FP16 com acumulação FP32 (correção 4).**
   A variante FP16-x empacota a entrada em FP16 no host (x zerado
   até múltiplo de 32 para Q4_K / 4 para F32, sem checagem de
   limite no loop quente) e o shader acumula em FP32. O resultado
   foi verificado contra a CPU nas duas variantes (ver §19.3).
   `LUNA_GPU_F16_X=0` força a variante F32 (diagnóstico).
5. **Workgroups ≤ 64 threads, buffers persistentes (correção 5).**
   Workgroup 64 (múltiplo do subgroup do dispositivo — 4 no
   SwiftShader, 8 ou 16 no Mali), cargas de 128 bits, nenhuma
   barreira (não há hazard: cada linha é de um único workgroup),
   pesos e saídas em buffers persistentes em memória unificada,
   sem map/unmap por token. A instância Vulkan agora pede API 1.1
   (com fallback para 1.0): as structs de subgroup e de features
   1.2 só são preenchidas quando a versão pedida é >= 1.1 —
   `luna gpu` mostrava "subgroup: 0" antes disso e agora mostra o
   valor real (4 no SwiftShader). `timestampValidBits` passou a
   ser lido da fila de compute (`VkQueueFamilyProperties`), não
   dos limites do dispositivo (onde não existe).
6. **Fallback honesto (correção 6 — decisão).** O decode continua
   na CPU por padrão (`LUNA_GPU_GEMV=1` reativa o GEMV na GPU) e
   o prefill em lote continua sendo o único offload padrão. Se o
   teste no celular mostrar que nem o prefill em lote na GPU
   supera a CPU, o próximo passo é documentado na §19.5 — não
   perseguir o gap além disso. Nova válvula:
   `LUNA_GPU_PREFILL=0` força o prefill na CPU (modo
   GPU-decode/CPU-prefill para experimento).

### 19.3 Validação (medido aqui — SwiftShader, GPU por software)

Build Release `-Wall -Wextra`: **0 erros / 0 warnings nos dois
builds** (padrão e `-DLUNA_VULKAN=ON`). ASan/UBSan (build
`-DLUNA_VULKAN=ON`): limpo. **Testes unitários: 682 checks
(681 com GPU presente — um check só roda sem GPU), 0 falhas** nos
dois builds; a 1.6.1 tinha 643/644. Testes novos: referência do
repack (F32 e Q4_K, vários formatos), política de grupo
(`gpu_would_offload_multi`, `LUNA_GPU_PREFILL`), stats/diagnóstico
e `gpu_matmul_multi` com `LUNA_GPU=0` (retorna false sem tocar nas
saídas).

- **Correção numérica do shader novo vs CPU** (`luna gpu bench`):
  F32 GPU 0,24 GFLOP/s, max |GPU-CPU| = 4,3e-05 (OK); Q4_K GPU
  0,13 GFLOP/s, max |GPU-CPU| = 0,0406, relativo 2e-04 (OK —
  tolerância agora é relativa). O 0,04 absoluto **não é bug no
  repack**: com `LUNA_GPU_F16_X=0` (x em F32) o Q4_K dá max diff
  **1,07e-04** — o repack e o shader estão exatos; os 0,04 são o
  arredondamento FP16 das ativações (~5e-4 por elemento, que
  cresce com a magnitude da saída — os pesos Q4_K do bench vão
  até 15, então a saída é ~100x maior que no caso F32). Para
  referência: a 1.6.1 media 0,08 GFLOP/s nos dois — o shader novo
  é ~3x mais rápido que o com tiling **no SwiftShader** (onde a
  barreira é cara); isso não prova nada sobre o Mali, só que o
  shader antigo era ruim até no software.
- **Diagnóstico antes/depois (o ponto central da 1.6.2):**
  20 matmuls soltos = **20 submits**; a comparação de grupo
  (3× Q4_K 1024×1024, lote 8): **30 submits soltos vs 10 submits
  em grupo** (3x menos submits, mesma matemática, mesmo
  max |GPU-CPU|). No SwiftShader o tempo por grupo não mudou
  (190 ms solto vs 180 ms grupo — o renderizador de software é
  dominado pelo kernel, o submit é desprezível lá); no Mali o
  submit é o gargalo, e é isso que o celular vai medir. Timestamp
  queries funcionam: kernel 1030 ms vs submit+wait 1033 ms no
  bench (no SwiftShader o wait é o kernel).
- **Fim a fim no Qwen2.5-0.5B (`luna verify`, 17 tokens):**
  top-1 igual SIM, resultado OK, nos três modos:
  - prefill na GPU, decode na CPU (padrão): max |dlogit| 0,49
    (média 0,070) — mesmo patamar da 1.6.1 (0,44); erro de
    arredondamento FP16, top-1 não muda;
  - `LUNA_GPU_GEMV=1 LUNA_GPU_MIN_MACS=1000000` (decode na GPU):
    max |dlogit| **0,00** — o decode na GPU produz logits
    bit-idênticos ao prefill em lote na GPU, provando que o
    caminho GEMV roda de ponta a ponta e bate com o lote;
  - `LUNA_GPU_PREFILL=0`: OK, top-1 igual.
  - Tempos no SwiftShader (só para referência, não são do Mali):
    1x1 na CPU 6,60 tok/s; 1x1 na GPU 1,05 tok/s (software!);
    lote na GPU 1,95 tok/s.
- **Sem regressão (build padrão):** `validate` OK em Qwen2.5-0.5B
  e mini-gpt-teste; `scan` acha os 2 modelos; `run` Qwen2.5 em
  português OK; `bench` Qwen2.5-0.5B (CPU, nesta VM com pouca RAM):
  prefill 6,13/7,35 tok/s (1x1/lote), decode 6,44 tok/s.
- **Bugs achados e corrigidos durante a validação:**
  `prep_peso` zerava o `ItemPrep` e apagava o ponteiro de saída
  (segfault no bench — achado pelo ASan); `shaderFloat16` não
  existe em `VkPhysicalDeviceFeatures` (vive na struct
  `VkPhysicalDeviceShaderFloat16Int8Features`, via Features2) e
  `timestampValidBits` não existe em `VkPhysicalDeviceLimits`
  (vive em `VkQueueFamilyProperties`); a instância pedia API 1.0
  e o driver não preenchia as structs 1.1+ (subgroup 0).
- **Versão:** `luna-lite 1.6.2` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 19.4 O que ainda não se sabe (honesto)

- **Se o prefill em lote no Mali ficou mais rápido que a CPU.**
  Tudo que a 1.6.2 prova aqui é correção e 3x menos submits. O
  número que importa é o `bench` no celular: GPU 4,73 vs CPU
  13,03 tok/s na 1.6.1. Se na 1.6.2 o prefill em lote passar dos
  13 tok/s, a GPU vira útil para prompts longos; se ficar abaixo,
  vale a §19.5.
- **Se o decode na GPU (GEMV) ficou mais rápido que a CPU.**
  O shader novo foi feito para isso (sem shared, sem barreira,
  subgroup), mas no SwiftShader ele é mais lento que a CPU
  (1,05 vs 6,60 tok/s) porque o SwiftShader não é o Mali. O
  teto realista no G52 é ~18 tok/s decode — se o celular medir
  abaixo dos 8,11 tok/s da CPU, o decode fica na CPU e pronto.
- **A variante FP16-x vs F32-x no Mali.** No SwiftShader a F32-x
  é mais rápida (0,34 vs 0,24 GFLOP/s F32; 0,20 vs 0,13 Q4_K)
  porque o custo do `unpackHalf2x16` e da conversão no host pesa
  no software. No Mali a FP16-x deve ganhar (menos tráfego), mas
  só o celular confirma — `LUNA_GPU_F16_X=0` existe para comparar.
- **O `luna gpu` no celular agora mostra** subgroup (8 ou 16
  esperado no Mali), `shaderFloat16` e a linha "entrada x: FP16
  empacotado", além do diagnóstico com submits/waits/kernel.

### 19.5 Decisão (fallback, já valendo)

O padrão da 1.6.2 é: **CPU para decode/chat; Vulkan só para
prefill de prompt longo** (lote >= 2, >= 8M MACs). Se o teste no
celular mostrar que nem o prefill em lote na GPU supera a CPU
(13,03 tok/s na 1.6.1), o passo seguinte é **desligar o offload
por padrão** (`LUNA_GPU=0` como padrão, GPU só com
`LUNA_GPU=1`) e documentar que, neste aparelho, a CPU vence —
não perseguir o gap além disso. A GPU continua disponível para
experimento (`LUNA_GPU_GEMV=1`, `LUNA_GPU_PREFILL=0`,
`LUNA_GPU_F16_X=0`, `LUNA_GPU_MIN_MACS=N`).

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
pkg install vulkan-headers vulkan-loader-android shaderc
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_VULKAN=ON
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.6.2
./build/luna gpu         # Mali-G52, Vulkan 1.1, subgroup 8 ou 16, disponivel: sim
./build/luna gpu bench   # F32 e Q4_K na GPU + comparacao soltas vs grupo (30 vs 10 submits)
./build/luna bench Qwen2.5-0.5B              # com GPU (prefill em lote) — o numero que importa
LUNA_GPU=0 ./build/luna bench Qwen2.5-0.5B   # so CPU, para comparar (era 13,03 / 8,11)
# Para experimentar o decode na GPU (GEMV novo):
LUNA_GPU_GEMV=1 LUNA_GPU_MIN_MACS=1000000 ./build/luna bench Qwen2.5-0.5B
# Para forcar o prefill na CPU e o decode na GPU (hibrido):
LUNA_GPU_GEMV=1 LUNA_GPU_MIN_MACS=1000000 LUNA_GPU_PREFILL=0 ./build/luna bench Qwen2.5-0.5B
# Para comparar a variante de entrada F32 com a FP16:
LUNA_GPU_F16_X=0 ./build/luna gpu bench
```

## 20. Embeddings e busca semântica no cérebro — versão 1.7.0 (2026-12-05)

O cérebro do luna só buscava por palavra (BM25): "cachorro" achava
"cachorro", não "pet". A 1.7.0 traz embeddings de verdade — o modelo
roda sem gerar texto e devolve o vetor do texto — e a busca passa a
ranquear por sentido (cosseno), com o BM25 como complemento.

### 20.1 O que foi feito

- **Hidden state nos backends.** A interface `IArchBackend` ganhou
  `hidden_size()`, `hidden_state()` e `forward_no_logits()` (ver
  `include/luna/backend.h`). Todos os 5 backends implementam: depois
  do forward, o hidden final — já normalizado pela norm de saída —
  fica em `x_`, e `forward_no_logits()` pula o LM head, que no
  Qwen2.5 são 151936 linhas (~40% do custo) e não faz falta para o
  embedding. Qwen2 e GPT-2 já tinham `forward_impl(..., want_logits)`;
  Qwen3 ganhou o parâmetro em `forward_core()`; LFM2/LFM3 ganharam
  em `forward_hidden()`.
- **Módulo de embeddings (`include/luna/embed.h`, `src/embed.cpp`).**
  `embed_text()` tokeniza o texto cru (sem BOS/EOS — o `encode()` do
  luna não adiciona especiais) e processa os tokens um por um com
  `forward_no_logits()`. Pooling `last` (padrão: o hidden do último
  token, o certo para modelos causais, que já "viu" o texto inteiro)
  ou `mean` (média dos hiddens). O vetor sai normalizado (norma L2
  = 1). `cosine_similarity()` normaliza internamente. Arquivo `.emb`:
  binário simples — 8 bytes `LUNAEMB1`, int32 dim, depois os floats.
- **Comandos novos.**
  - `luna embed -m <modelo> [--pooling last|mean] [--max-tokens N] [--save arq.emb] "texto"` —
    imprime modelo, dimensão, pooling, norma, tempo e os 8 primeiros
    valores.
  - `luna similaridade -m <modelo> [--pooling last|mean] "texto A" "texto B"` —
    cosseno entre os dois textos, com rótulo calibrado (ver §20.2).
  - `luna brain buscar <pergunta> [--modo lexico|semantico|hibrido] [-m <modelo>] [-k N]` —
    semântico e híbrido embutem a pergunta com o modelo dado.
  - `luna brain reindexar -m <modelo> [--pooling last|mean]` — calcula
    o embedding das lembranças que ainda não têm um.
  - `luna brain stats` agora mostra quantas lembranças têm embedding
    e a dimensão.
- **Cérebro semântico (`src/brain.cpp`, `include/luna/brain.h`).**
  Cada `Memory` ganhou `embedding` (vetor normalizado) e
  `embed_model`. O vetor é gravado no `memories.jsonl` numa linha
  só-acrescenta `{"emb_id":N,"model":"...","emb":[...]}` — o mesmo
  padrão do `{"del":...}` — e lido na abertura (linhas inline
  `"emb":[...]` também são aceitas). Modos de busca (`SearchMode`):
  - `lexico`: BM25 de sempre (o `search()` antigo não mudou).
  - `semantico`: só cosseno; lembranças sem embedding ficam fora.
  - `hibrido`: `0.5 * BM25 normalizado + 0.5 * cosseno normalizado`
    (cosseno mapeado de [-1,1] para [0,1]); lembrança sem embedding
    entra só com o termo léxico. O `Recall` ganhou os campos `bm25`
    e `cos_sim`, e o `brain buscar` imprime os dois.
  - Lembranças antigas sem embedding continuam funcionando no
    léxico e no híbrido; ganham embedding no `reindexar`.
  - O `chat` continua usando busca léxica (não mexido): trocar o
    recall do chat para híbrido é trabalho futuro (ver §20.4).

### 20.2 Scores reais medidos (Qwen2.5-0.5B-Instruct Q4_K_M, nesta VM)

Pooling `last` (o padrão):

| A | B | cosseno |
|---|---|---|
| gato | cachorro | 0,887 |
| gato | carro | 0,796 |
| o gato dorme no sofá | o cachorro dorme na cama | 0,949 |
| o gato dorme no sofá | o carro anda na estrada | 0,893 |
| eu gosto de café | eu adoro café | 0,833 |
| eu gosto de café | o céu está azul | 0,750 |
| o presidente anunciou novas medidas | o governo divulgou um novo plano | 0,854 |
| o presidente anunciou novas medidas | a receita de bolo leva farinha | 0,708 |
| gato | gato | 1,000 |

Pooling `mean` (mesmos pares): 0,853 / 0,806 / 0,926 / 0,894 /
0,943 / 0,892 / 0,938 / 0,848 — separação PIOR que o `last`
(gaps menores), por isso `last` é o padrão.

**A ordem está certa em todos os pares** (relacionado > não
relacionado), mas **os valores absolutos são inflados**: até
"presidente x bolo" dá 0,708. Isso é anisotropia — os hiddens de um
LM generativo vivem num cone estreito, e tudo parece parecido. Por
isso os rótulos do `similaridade` foram recalibrados (>= 0,9 muito
parecidos; >= 0,8 parecidos; >= 0,65 pouco parecidos) e o que vale
é a **ordem**, não o número. Um modelo de embedding dedicado
(E5, BGE) não tem esse problema — mas não é o que o luna roda.

Exemplo real no cérebro (4 lembranças, Qwen2.5, `buscar "onde dorme
o meu gato"`): no modo **semântico** puro, o cachorro (cos 0,93)
empatou com o gato (cos 0,93) e ficou em primeiro por um fio — a
anisotropia cobra o preço. No modo **híbrido**, o gato ficou em
primeiro (score 1,23, cos 0,93, bm25 1,81) e o cachorro em segundo
(0,83). **Recomendação: use o híbrido**; o semântico puro é para
quando as palavras não batem (sinônimos, paráfrases).

Custo: 4 lembranças reindexadas em ~10 s nesta VM (sem dotprod);
o arquivo foi de 0,4 KB para 38,9 KB (896 floats por lembrança,
~9,7 KB cada, com 6 casas decimais). `reindexar` de novo: 0 feitas.

### 20.3 Limites honestos

- **Não é um modelo de embedding dedicado.** O Qwen2.5-0.5B foi
  treinado para gerar texto, não para embutir. A busca semântica
  funciona para tópicos próximos, mas o ranking fino é fraco
  (ver o empate gato/cachorro acima) — o híbrido compensa com o
  léxico. Não prometa "busca por sentido" como se fosse E5/BGE.
- **Anisotropia:** valores absolutos de cosseno correm altos
  (~0,7 para textos sem relação). Não use limiares de outros
  modelos (ex: 0,3 = "sem relação" não vale aqui).
- **Dimensão presa ao modelo:** embeddings de modelos diferentes
  (Qwen 896 vs MiniGPT 384) não se comparam — a busca ignora
  silenciosamente lembranças com dimensão diferente da pergunta.
  O `embed_model` fica registrado na lembrança para auditar isso.
- **Texto cortado:** `--max-tokens` padrão é 128; texto maior é
  cortado no começo (com aviso) — o embedding é do começo do texto.
- **Velocidade:** embutir é um forward por token, sem LM head
  (~1,2 s para "gato" nesta VM sem dotprod; no celular com SDOT
  deve ser mais rápido). Reindexar um cérebro grande leva minutos.
- **Não feito:** recall semântico/híbrido dentro do `chat` (o chat
  ainda usa BM25); endpoint de embeddings no servidor web
  (`/api/embed`); embedding de imagem (o encoder de visão já
  produz vetores, mas não há busca por imagem ainda).

### 20.4 Validação

- **Build** Release `-Wall -Wextra`: **0 erros, 0 warnings** no
  build padrão e no build com Vulkan (`-DLUNA_VULKAN=ON`, SDK
  restaurado dos .deb em cache). ASan/UBSan: limpo.
- **Testes unitários: 742 checks, 0 falhas** (eram 682 na 1.6.2;
  +60). Novos em `teste_embed()`: cosseno (identidade, simetria,
  ortogonal, nulo, dimensão errada), normalização L2, round-trip
  `.emb`, mecânica com backend falso determinístico (dimensão,
  norma 1, determinismo, mean != last, erros), cérebro semântico
  com vetores feitos à mão (ordem, híbrido, sem embedding,
  reindexar, persistência ao reabrir) e o teste com o modelo real
  (só roda quando `models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
  existe; pula sem falhar no Termux).
- **Sem regressão:** `validate` OK em Qwen2.5-0.5B e
  mini-gpt-teste (nos dois builds); `run` Qwen2.5 em português
  OK ("Olá! Como posso ajudar você hoje"); `scan` acha os 2
  modelos; `embed` no mini-gpt-teste (dim 384, norma 1, 0,1 s).
- **Versão:** `luna-lite 1.7.0` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 20.5 O que ainda não se sabe (honesto)

- **A qualidade semântica no celular** é a mesma daqui (mesmo
  modelo, mesma matemática) — mas o tempo de reindexar com SDOT
  no A32 ainda não foi medido.
- **Se o híbrido ajuda no chat de verdade.** O `chat` ainda usa
  BM25; ligar o híbrido nele precisa de um modelo carregado para
  embutir cada pergunta (custo de ~1 s por mensagem) e de medir se
  as respostas melhoram — não foi feito nesta versão.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.7.0
./build/luna embed -m Qwen2.5-0.5B "o gato dorme no sofa"
./build/luna similaridade -m Qwen2.5-0.5B "gato" "cachorro"
./build/luna similaridade -m Qwen2.5-0.5B "gato" "carro"
./build/luna brain add "meu gato se chama Mingau e dorme no sofa"
./build/luna brain reindexar -m Qwen2.5-0.5B
./build/luna brain buscar "onde dorme o meu gato" --modo hibrido -m Qwen2.5-0.5B
./build/luna brain buscar "onde dorme o meu gato" --modo semantico -m Qwen2.5-0.5B
./build/luna brain stats
```

---

## 21. Chat web novo no servidor — versão 1.8.0 (2026-12-06)

O servidor (`luna serve`) funcionava, mas a página era mínima: sem
troca de modelo (o comentário no código dizia "use um endpoint depois
de implementar troca de modelo"), sem controle de temperatura, sem
parar, sem copiar, sem markdown e sem trocar de sessão — e o "limpar
conversa" só apagava na próxima mensagem. A 1.8.0 refaz a página e
completa a API do servidor, sem tocar nos endpoints antigos.

### 21.1 O que foi feito

- **Página nova (`src/httpserver.cpp`, `HTML_PAGE`).** Tudo embutido
  (HTML/CSS/JS puro, sem CDN nem biblioteca externa — funciona
  offline, como antes): balões de usuário/modelo, envio por Enter,
  rolagem automática, indicador "digitando..." com animação enquanto
  o modelo gera, tokens ao vivo (o stream NDJSON de sempre) e
  estatísticas por resposta (tokens, tempo, tok/s). Tema escuro por
  padrão, com botão de tema claro/escuro (a escolha fica salva no
  navegador). Layout responsivo (controles quebram de linha no
  celular). Textos em pt-BR.
- **Controles.** Seletor de modelo (lista os `.gguf` de
  `/api/models`, só os rodáveis); temperatura (0–2) e máximo de
  tokens (1–4096) enviados no corpo do `/api/generate` (o servidor
  já aceitava os dois — a página não os expunha); botão **Parar**
  (cancela o fetch com `AbortController`); **nova conversa**;
  **regenerar última** (reenvia o último prompt sem duplicar o
  balão do usuário); **copiar resposta** em cada mensagem da IA.
- **Markdown mínimo no cliente, sem dependência.** Blocos de código
  (```) com fundo distinto, nome da linguagem e botão de copiar o
  código; `código` inline; **negrito**; *itálico*; quebras de linha.
  O renderizador é JS puro, escrito para esta página.
- **Sessões.** A conversa continua no servidor como antes
  (histórico da sessão `web`, carregado de `/api/history` ao abrir
  a página). Agora dá pra trocar de sessão pelo nome (campo +
  botão) e limpar de verdade, na hora.
- **Novos endpoints (os antigos não mudaram).**
  - `POST /api/model {"model": "<nome, parte do nome ou caminho>"}` —
    troca o modelo sem reiniciar o servidor. Resolve como o
    `run`/`chat` (nome parcial, sem diferenciar maiúsculas, sem
    mmproj) nas pastas de modelo. Outro modelo = outra conversa:
    o histórico é limpo. Se a troca falhar na validação, o modelo
    atual continua carregado; se falhar depois (só falta de tensor
    no backend), o servidor fica sem modelo mas vivo, e outro
    `/api/model` carrega um modelo bom.
  - `POST /api/reset` — limpa a conversa atual na hora (janela +
    sessão). O cérebro fica.
  - `POST /api/session {"name": "<nome>"}` — troca a sessão e
    carrega o histórico salvo dela (o conceito já existe no CLI:
    `luna sessions`).
  - `GET /api/models` agora também devolve `"runnable"` (não é
    mmproj) e `"ok"` (arquivo íntegro) por modelo — campos novos,
    a resposta antiga continua válida.
- **Segurança.** Todo texto do usuário e do modelo passa por
  `escapeHtml()` antes de virar HTML — o markdown só formata o
  texto já escapado. Durante o stream, o texto vai por
  `textContent`; só no fim a resposta é renderizada com markdown.
  Uma mensagem com `<script>` não executa nada (testado). Nada de
  path traversal (o `sanitize_filename` de sempre), nada de
  Content-Length sem teto (4 MB de sempre). A página mostra no
  rodapé o aviso de falta de autenticação (ver §21.3).

### 21.2 Limites honestos

- **O servidor continua sem autenticação.** Qualquer pessoa na
  mesma rede local pode abrir a página, trocar de modelo, ler o
  histórico e usar o cérebro. Só rode em rede que você confia, ou
  atrás de um proxy com senha. Isso já era assim antes da 1.8.0 —
  a versão só deixa o aviso visível na página e no README.
- **Parar não para o motor na hora.** O botão Parar cancela o
  download no navegador e o servidor para de mandar tokens, mas a
  geração continua em segundo plano até acabar (o motor não tem
  cancelamento) — e o `g_mutex` fica travado até ela terminar, então
  a próxima mensagem espera. Num celular, parar uma resposta longa
  ainda gasta alguns segundos de CPU à toa.
- **Regenerar duplica o turno no histórico do servidor.** A última
  resposta some da tela, mas o turno antigo continua na sessão —
  a nova resposta vira um turno novo com o mesmo prompt. Não apaga
  nada do cérebro.
- **Trocar de modelo limpa a conversa (de propósito).** O histórico
  da sessão `web` é apagado junto — os turnos eram do modelo
  anterior. As lembranças do cérebro não são apagadas.
- **Markdown é mínimo.** Não tem tabelas, listas numeradas, links
  nem LaTeX — só código, `inline`, **negrito**, *itálico* e quebras
  de linha. Link vira texto, não clicável.
- **Build com Vulkan não foi refeito nesta versão** (sem headers
  Vulkan nesta VM); o build padrão é o verificado. O código do
  servidor não toca na GPU.

### 21.3 Validação

- **Build** Release `-Wall -Wextra`: **0 erros, 0 warnings**.
- **Testes unitários: 792 checks, 0 falhas** (eram 742 na 1.7.0;
  +50). Novos em `teste_httpserver()` (sobe o `serve` de verdade
  com o modelo de teste, fala HTTP por socket cru, pula sem falhar
  se não houver modelo ou no Windows): página 200 com os marcadores
  da nova versão (campo, enviar, seletor de modelo, temperatura,
  máximo de tokens, parar, tema escuro, `escapeHtml` +
  `renderMarkdown`, sem o padrão antigo de `innerHTML` com texto
  cru, aviso de falta de autenticação); endpoints antigos
  (`/api/models`, `/api/identity`, `/api/history`, `/api/brain`,
  404 em rota inexistente); streaming chunked com linhas de token
  antes do `done`; prompt vazio recusado (400) sem derrubar o
  servidor; troca de modelo ok e falha 404 que mantém o modelo
  atual; `/api/reset` e `/api/session`; `save_as` com `../../`
  continua caindo em `outputs/evil.txt` (nada escapa da pasta).
- **Sem regressão:** `validate` OK no mini-gpt-teste;
  `run mini-gpt-teste "Era uma vez"` gera 15 tokens
  (texto aleatório — pesos aleatórios, esperado); `run` com o
  Qwen2.5-0.5B também OK.
- **Teste real do servidor (nesta VM, modelo de teste):**
  `serve -m models/mini-gpt-teste.gguf --port 18793` — página
  carrega com todos os controles; `POST /api/generate
  {"prompt":"ola, quem e voce?","max_tokens":20}` devolve 20
  linhas de token + `done` (texto aleatório, pesos aleatórios);
  `POST /api/model {"model":"mini-gpt-teste"}` devolve
  `{"ok":true,...}`.
- **Versão:** `luna-lite 1.8.0` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.8.0
./build/luna_testes      # tem que passar 792 checks
./build/luna serve -m Qwen2.5-0.5B --port 8080
```

Aí abre `http://localhost:8080` no navegador do celular: troca o
modelo pelo seletor, ajusta temperatura e máximo de tokens, testa
parar no meio da geração, regenerar e copiar a resposta. De outro
aparelho na mesma Wi-Fi, usa `http://<ip-do-celular>:8080`.

## 22. Limpeza de código morto (auditoria) — versão 1.8.1 (2026-12-07)

Auditoria de código morto sobre a 1.8.0 estável: só saiu o que tinha
prova de não-uso (busca em `include/`, `src/` e `tests/` + confirmação
de que nenhum teste cobria o trecho). Nenhuma funcionalidade muda:
nenhum comando, backend, quantização, recurso de visão, embedding,
cérebro, servidor ou busca foi tocado. Só local, nada publicado.

### O que foi removido (11 itens)

1. **`crc32_png()`** (`src/vision.cpp`, 8 linhas) — só existia a
   definição; o decodificador PNG nunca validou CRC (o `be32()` ao
   lado continua, usado na leitura dos chunks).
2. **`Qwen3Backend::kv_bytes()`** (`include/luna/qwen3.h` +
   `src/backends/qwen3/qwen3_backend.cpp`, 6 linhas + comentário) —
   só declaração + definição, zero chamadas. O KV cache em blocos
   (`kv_ensure()`/`kv_cap_`) não muda.
3. **`Qwen3Backend::kv_positions()`** (`include/luna/qwen3.h`,
   1 linha) — só a declaração inline, zero chamadas. `kv_cap_`
   continua vivo (usado por `kv_ensure()`).
4. **Gancho `set_ctx_limit` inteiro** (`include/luna/backend.h`
   virtual + comentário, `include/luna/qwen3.h` override,
   `src/backends/qwen3/qwen3_backend.cpp` definição,
   `include/luna/qwen3.h` membro `ctx_limit_`, 7 linhas) — o membro
   só era escrito, nunca lido; nenhum outro backend implementava o
   gancho.
5. **Campo `MmprojInfo::has_llava_projector`** (`include/luna/mmproj.h`
   + `src/mmproj.cpp`, 2 linhas) — nunca lido; `mmproj_report()` não
   o imprimia. O vizinho `has_text_encoder` É lido e fica.
6. **Campo `VisionEncoder::info_`** (`include/luna/vision.h` +
   `src/vision.cpp`, 2 linhas) — nunca lido; `load()` já copia os
   campos que usa direto do parâmetro `info`.
7. **Gancho `reset_conv()` inteiro** (`include/luna/backend.h`,
   `include/luna/lfm2.h`, `include/luna/lfm3.h`,
   `src/backends/lfm2/lfm2_backend.cpp`,
   `src/backends/lfm3/lfm3_backend.cpp`, 9 linhas) — zero chamadas.
   Não confundir com `reset_conversation()` (outra função, viva).
   O `reset()` de LFM2/LFM3 já zera `conv_state_`.
8. **`GgufFile::dump()`** (`include/luna/gguf.h` +
   `src/gguf.cpp`, 31 linhas) — nunca chamado: o comando
   `luna dump` (vivo) reimplementa a listagem inline em `cmd_dump`
   (`src/main.cpp`).
9. **`json_get_number()` duplicada** (`src/httpserver.cpp`,
   12 linhas) — idêntica a `luna::json::get_number`
   (`include/luna/jsonlite.h`). Os 2 chamadores passaram a usar
   `json::get_number`. `json_get_bool` NÃO tem equivalente e fica.
10. **Includes mortos (10 linhas)** — reconfirmado antes de remover
    que nenhum símbolo do header era usado no arquivo:
    `src/httpserver.cpp` (`<atomic>`, `<csignal>`),
    `src/pool.cpp` (`<cstring>`), `src/brain.cpp` (`<cstring>`),
    `src/vision.cpp` (`<cstdio>`), `src/tokenizer.cpp` (`<cctype>`,
    `<cstring>`), `src/sysinfo.cpp` (`<cstring>`,
    `<sstream>`), `src/backends/qwen2/qwen2_backend.cpp`
    (`<stdexcept>`). `<cstdio>` fica em `tokenizer.cpp` e
    `sysinfo.cpp` (usado: `fprintf`/`snprintf`/`sscanf`).
    **Correção da auditoria:** `<mutex>` em `src/tokenizer.cpp`
    NÃO era morto — o arquivo usa `std::once_flag`/`std::call_once`
    (linhas 14 e 17); a remoção quebrou o build e o include foi
    restaurado. Por isso são 10 includes removidos, não 11.
11. **`Opts o;` + `parse_opts(...)` sem uso** (`src/main.cpp`,
    5 linhas) — em `cmd_bench` e `cmd_verify` saíram as 2 linhas de
    cada; em `cmd_about` saiu só o `parse_opts` porque `o` É usado
    por `attach_brain(S, o)` (defaults: cérebro ligado, temp 0.7,
    max 200). Único efeito colateral perdido nos 3 comandos: o aviso
    de opção sem valor. O parse manual de `--text`/`--ntokens` em
    `cmd_verify` não foi afetado.

### Correção de doc junto

- `README.md`: o mapa de arquivos listava `gemm.comp`, mas o arquivo
  é `shaders/gemv.comp` desde a 1.6.2 — corrigido. As menções
  históricas a `gemm.comp` nesta seção §17 ficam como estão (nome da
  época).

### O que foi avaliado e mantido (suspeito, decisão do usuário depois)

- `tools/gerar_lfm2_teste.py` (185 linhas) — **removido a pedido do
  Sergio em 2026-12-07** (estava aqui como "fica"; os testes
  continuam passando sem ele — o gerador sintético de LFM2 não é
  usado por nada no código nem no build).
- Helpers de minúsculas (`to_lower`, `lower_str`, `lower_arch`, loop
  inline) — **unificados na segunda varredura, abaixo** (só
  `lower_arch` ficou; comportamento idêntico, ver prova lá).
- Todo o resto auditado e mantido: backends (Qwen2/Qwen2.5/Qwen3,
  LFM2/LFM3, Llama, Gemma3), as 29 quantizações, visão real
  (LFM2.5-VL + JPEG + tiling), embeddings e busca semântica,
  cérebro (BM25 + híbrida + sessões), servidor HTTP + chat web,
  `scan`/`procurar`/`auto`, famílias (`luna families`), e todos os
  comandos (`run`, `chat`, `serve`, `dump`, `validate`, `bench`,
  `verify`, `about`, `brain`, `embed`, `describe`, `mmproj`,
  `inspect`, `tokenize`, `models`, `sessions`, `gpu`, `families`).

### Totais e verificação

- Código-fonte (`include/` + `src/`): **15.228 → 15.123 linhas
  (−105 linhas)**. Nenhum arquivo criado ou apagado (55 arquivos).
- Testes: **792 checks, nenhum removido ou ajustado** — nenhum teste
  cobria código removido (busca em `tests/teste_unidade.cpp` antes
  de cada remoção).
- `make clean` + rebuild do zero: **0 erros / 0 warnings**;
  `./build/luna_testes`: **792/792 passaram**.
- `./build/luna --version`: `luna-lite 1.8.1`.
- `validate` + `run` OK com `models/mini-gpt-teste.gguf` e
  `models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`; `scan` acha os
  modelos; `serve` sobe e a página carrega (testado com curl).

**Versão:** `luna-lite 1.8.1` (`--version`, README, esta seção).
Não publicado no GitHub — só local, como pedido.

### Segunda varredura — tirar qualquer coisa inútil (2026-12-07)

A pedido do Sergio ("tirar qualquer coisa que é inútil para o
projeto"), segunda varredura na árvore inteira (`include/`, `src/`,
`tests/`, `tools/`, `shaders/`, raiz). Método: auditoria por
referências — cada função definida teve suas ocorrências contadas em
todo o código; cada campo de struct, cada `#define` e cada valor de
enum também; cada opção do `--help` foi conferida contra o parser
(`parse_opts` + parsers locais de cada comando); cada arquivo de
`tools/` e `shaders/` foi conferido contra testes, CMake e docs.
Nada foi removido por "achar" — só com prova de zero referências.
Versão continua **1.8.1** (não muda).

#### O que saiu nesta varredura (3 itens)

1. `tools/gerar_mmproj_teste.py` (**214 linhas, arquivo inteiro**) —
   gerador de mmproj GGUF sintético para validar o `luna mmproj`
   manualmente. Prova de inutilidade: zero referências no código
   (só aparecia no mapa de arquivos do README); os testes já
   constroem o mmproj sintético em C++
   (`escreve_mmproj_minimo()` em `tests/teste_unidade.cpp`, com as
   variantes `ruim` e `sem_norm` — as mesmas do script); validar
   mmproj real se faz com `luna mmproj` no arquivo de verdade.
   Mesmo critério do `gerar_lfm2_teste.py`, já removido antes.
   README atualizado (linha do mapa de arquivos retirada).
2. `lower_str()` (`src/mmproj.cpp`, 5 linhas) — helper de
   minúsculas em namespace anônimo, 2 usos (`find_projector()` e
   `is_mmproj_file()`). Substituído por `lower_arch()` (inline em
   `include/luna/backend.h`, que `mmproj.cpp` já incluía).
3. `to_lower()` (`src/models.cpp`, 5 linhas) — mesmo helper,
   `static`, 7 usos (extensão `.gguf`, busca por nome parcial,
   `skip_dir_name`). Substituído por `lower_arch()`; `models.cpp`
   ganhou `#include "luna/backend.h"` (sem ciclo: `backend.h` só
   inclui `gguf.h`/`tokenizer.h` + stdlib).

Prova de que a unificação não muda comportamento: os dois helpers
usavam `std::tolower((unsigned char)c)` e o programa **nunca chama
`setlocale`** (busca em todo o código), então `tolower` roda sempre
no locale "C" — só ASCII, exatamente igual ao `lower_arch`, que
faz a conta ASCII na mão. Entradas reais são nomes de arquivo,
extensões, archs e tipos de projetor (ASCII); bytes ≥ 0x80 ficam
intactos nos dois. `<cctype>` continua incluído nos dois arquivos
(`isspace`/`isdigit` seguem em uso).

#### O que foi avaliado e mantido (com motivo)

- `tools/gerar_gguf_teste.py` — **fica**: gera
  `models/mini-gpt-teste.gguf` (41 MB), que o teste do servidor
  usa (`teste_httpserver()`); sem o script não há como recriar o
  modelo de teste (não usa torch). Documentado no README.
- `tools/gerar_jpeg_teste.py` — **fica**: gera
  `tests/jpeg_fixtures.h`, incluído por `tests/teste_unidade.cpp`
  (os pixels esperados foram conferidos contra PIL); sem o script
  não há como regenerar a fixture.
- `tools/exportar_minigpt_para_gguf.py` — **fica**: é o caminho do
  MiniGPT treinado (.pt) para GGUF — objetivo aberto do projeto
  ELBERR (retreinar, exportar, rodar no luna). Documentado no
  README.
- `shaders/gemv.comp` + `cmake/spv_to_header.cmake` — **ficam**:
  usados pelo build com Vulkan (`CMakeLists.txt` compila o shader
  para SPIR-V e embute no binário; `gpu.cpp` inclui os headers
  gerados).
- `.gitignore`, `models/.gitkeep` — **ficam**: padrão do repo
  (build/, `*.gguf`, `outputs/` fora do Git).
- Parsers de opções repetidos em `cmd_embed`/`cmd_similaridade`/
  `cmd_brain` (`--max-tokens`, `--pooling`, `--save`) — **ficam**:
  código vivo em três comandos diferentes; unificar exigiria
  refatorar os parsers e não é remoção de coisa inútil.
- Campos `ChatState.recall_k`/`recall_min_score` e
  `SamplingParams.seed` — **ficam**: a auditoria de campos achou
  só esses com poucas referências e os três são usados
  (`engine.cpp:489/492`, `sampler.cpp:25`). Os demais "campos"
  com 2 referências eram artefato do regex (linhas de código,
  não campos).
- Nenhuma função com zero referências fora da definição, nenhuma
  declaração em header sem definição, nenhum `#define` ou valor
  de enum morto, nenhum `#if 0`/TODO/FIXME, nenhuma opção do
  `--help` sem implementação — auditoria não achou nada disso.

#### Totais e verificação (segunda varredura)

- Código-fonte + ferramentas (`include/` + `src/` + `tests/` +
  `tools/` + `shaders/`): **19.092 → 18.869 linhas (−223)**;
  **57 → 56 arquivos** (saiu `tools/gerar_mmproj_teste.py`).
- Testes: **792/792, nenhum removido ou ajustado**.
- `make clean` + rebuild do zero: **0 erros / 0 warnings**;
  `./build/luna --version`: `luna-lite 1.8.1` (não mudou).
- `validate`: OK nos dois modelos. `run`: mini-gpt-teste 10
  tokens (lixo esperado); Qwen2.5-0.5B "Oi!" (2 tokens).
  `scan`: acha os 2 modelos. `serve`: página HTTP 200 (22.547
  bytes), `/api/models` 200 listando os 2; servidor encerrado no
  fim, porta fechada.

#### Suspeito, mantido — para o Sergio decidir depois

- Nada novo: os parsers repetidos acima são duplicação viva, não
  coisa inútil — só mexer se ele pedir.

## 23. Cérebro removido do projeto — versão 1.8.2 (2026-12-07)

### O motivo

No teste da 1.8.1 no telefone, o `run` respondeu "oi" misturando
fragmentos de conversas antigas ("rodando localmente no Luna-2",
"problema com o LFM2"). Não era vazamento de dados — tudo roda local
e as lembranças eram do próprio Sergio — mas o modelo pequeno costurava
os pedaços injetados de forma errada e a resposta saía confusa. O
Sergio pediu para tirar a injeção e apagar as memórias dele no
telefone, e depois confirmou: **tirar o cérebro inteiro do projeto**,
não só a injeção. A primeira versão desta seção (só o recall removido)
foi substituída por esta — o escopo mudou antes de publicar.

### O que foi removido

- O módulo inteiro: `src/brain.cpp` e `include/luna/brain.h`
  (memória de longo prazo em disco, busca BM25, sessões, tudo).
  O CMake usa `file(GLOB_RECURSE...)`, então os arquivos saíram
  do build sozinhos ao serem apagados.
- Comandos: `luna brain` (add/buscar/stats/reindexar) e
  `luna sessions`.
- Comandos de chat: `/lembrar`, `/memorias`, `/esquecer`,
  `/cerebro`, `/sessao`, `/sessoes`.
- Flags `--brain`, `--no-brain`, `--session`; env var
  `LUNA_BRAIN_DIR`; `attach_brain()`; `S.brain`; os campos
  `ChatState.brain`, `brain_dir` e `session`.
- A injeção de recall: `build_recall_block()` em `src/engine.cpp`
  (buscava as lembranças mais relevantes e montava o bloco
  `[Lembrancas relevantes]` dentro da pergunta), a linha
  `[cerebro] N lembranca(s) relevante(s) injetada(s)`, e os campos
  `ChatState.recall_k`/`recall_min_score` (só o recall lia).
  As frases do system prompt que prometiam lembranças também
  saíram — o bloco não existe mais, então o prompt mentiria para
  o modelo. O prompt continua dizendo quem é o modelo e pedindo
  resposta breve em português.
- Sessões: viviam dentro do cérebro (`~/.luna/brain/sessions/`)
  e saíram junto. Não há mais conversa salva em disco.
- Servidor: `run_http_server()` perdeu os argumentos de cérebro
  e sessão; as rotas `/api/brain`, `/api/brain/forget` e
  `/api/session` não existem mais (respondem 404); `/api/identity`
  perdeu os campos `"session"` e `"brain"` (mantém `"turns"`).
  A página web perdeu a barra de sessão, os botões "lembrar..." e
  "memórias" e as funções `remember()`/`searchBrain()`/
  `switchSession()`. **O histórico do chat web agora vive só na
  memória do servidor enquanto ele roda: reiniciou, perdeu a
  conversa.** A linha de status mostra "N turnos (só em memória)".
- `json::get_float_array()` (`include/luna/jsonlite.h`): só o
  cérebro usava, para ler os embeddings do `memories.jsonl`.
- `ChatState` continua com `history` (turnos em memória) e
  `active_from` (janela). `chat_reply()` agora codifica só a
  pergunta do usuário + o histórico em memória.
- O `--help`, o README e os testes foram atualizados (ver abaixo).

Não havia flag `--recall`/`--recall-modo` nem `LUNA_RECALL_MODO` na
1.8.1 (essas eram da 2.0.0-beta, abandonada) — nada a remover nesse
ponto.

### O que foi mantido

- `luna embed` e `luna similaridade`: embeddings avulsos, sem
  armazenamento — calculam o vetor de um texto e comparam dois
  textos na hora. Nada é guardado.
- Todos os backends, quantizações, visão/mmproj/JPEG/tiling, scan,
  famílias, servidor e seus demais endpoints, `run`/`chat`/`serve`
  no essencial.
- O bug do `run -m` (ignora `-m` e abre o seletor) **não** foi
  mexido — fica para depois, se o Sergio pedir.

### Os dados antigos no telefone

O código **não apaga nada**: os arquivos em `~/.luna/brain/`
(`memories.jsonl`, `sessions/`) continuam lá, mas o luna não lê
mais esse lugar. Quem quiser apagar, apaga à mão:

```bash
rm -rf ~/.luna/brain
```

### Como reverter (se ele mudar de ideia)

O cérebro saiu inteiro, então a volta é restaurar o módulo da
1.8.1: `src/brain.cpp` + `include/luna/brain.h`, os comandos
`brain`/`sessions` e os comandos de chat, `attach_brain()` e os
campos em `ChatState`, a injeção `build_recall_block()` com os
campos de recall, as rotas e a página do servidor, e os testes
`teste_brain()` e do cérebro semântico. Tudo está no GitHub no
commit da 1.8.1 (branch `main`, antes desta versão). Os dados em
`~/.luna/brain/` continuam válidos se não forem apagados — o
formato não mudou.

### Testes

- `teste_brain()` saiu inteiro (BM25, `brain_fold`, sessões,
  `session_sanitize`, persistência em disco) — o módulo não
  existe mais.
- O bloco "Cérebro semântico" dentro de `teste_embed` saiu
  (persistência de `{emb_id:...}` no `memories.jsonl` e busca
  híbrida no cérebro). O resto de `teste_embed` ficou: round-trip
  `embed_tokens`/`.emb` e o teste com modelo real.
- Em `teste_httpserver`: a chamada a `run_http_server()` usa a
  nova assinatura; as checagens de `/api/brain` e `/api/session`
  viraram checagens de **404** (as rotas não existem mais).

### Verificação

- Rebuild do zero: 0 erros, 0 warnings; `--version` = `luna-lite 1.8.2`.
- `./build/luna_testes`: **761 checks, 0 falhas** (antes: 792 na
  1.8.1 — 31 a menos: 9 de `teste_brain()`, 19 do bloco "Cérebro
  semântico" em `teste_embed`, 3 líquidos em `teste_httpserver`
  — 5 checagens de `/api/brain` e `/api/session` saíram, 2
  checagens de 404 entraram).
- `run` e `chat` com Qwen2.5-0.5B e mini-gpt-teste: nenhuma linha
  `[cerebro]`, nenhuma menção a sessão persistida.
- `validate` OK nos dois modelos; `scan` acha os modelos; `serve`
  sobe, a página carrega e uma conversa funciona (só em memória).
- `grep -i brain|cerbero|memories.jsonl|attach_brain|--brain` em
  `src/` e `include/`: zero ocorrências (dois comentários em
  backends que dizem "nesta sessão" falam da sessão de inferência
  do KV cache, não do recurso removido — ficaram).

## 24. Pensamento do Qwen3 não é mais cortado no meio — versão 1.8.3 (2026-12-07)

### O problema

Com `/think on` no telefone, o Qwen3-0.6B começava o bloco
`<think>`, gerava poucos tokens e parava sem fechar o `</think>`
e sem responder. Exemplo real do Sergio: "como desbanir" gerou
só 12 tokens (`<think>ما bem, como posso ajuda-lo hoje?`) e parou.
O limite de 200 tokens não era o problema — parou com 12.

### A causa

Em `src/engine.cpp`, o laço de geração de `chat_reply()` trata
`<|im_end|>` (e o EOS) como fim de turno. O Qwen3-0.6B emite
`<|im_end|>` no meio do próprio pensamento — o modelo é pequeno
e solta o token de fim de turno antes da hora — e o luna parava
ali.

### A correção

Com o pensamento ligado (`S.think`), enquanto o bloco `<think>`
estiver aberto, o token de fim **não para** a geração: ele é
ignorado e a amostragem continua até o `</think>` aparecer ou o
`max_tokens` acabar.

- **Como o luna sabe que o bloco está aberto:** pelos ids dos
  marcadores (`<think>` / `</think>`), que os backends que pensam
  (qwen3, lfm2, lfm3) já expõem em `think_open_id()` /
  `think_close_id()`. O laço acompanha o estado token a token
  (`think_open`). Nos backends sem esses ids (qwen2, gpt2), o
  estado nunca liga e o comportamento é o de antes.
- **Como o fim é suprimido:** pular o token e continuar o laço
  (`continue`), não banir o id no sampler nem reamostrar. O token
  já entrou no KV/contexto (o `forward()` dele já rodou antes do
  teste de parada), então o cache continua consistente com o
  fluxo de tokens do modelo; ele só não entra no texto exibido,
  nem no histórico. Banir no sampler mudaria a distribuição do
  modelo no meio do pensamento, e reamostrar exigiria rebobinar
  o KV cache, que o motor não suporta.
- **O bloco do "\n" de fim de turno não roda no caso suprimido:**
  aquele `for` que alimenta "\n" depois do `<|im_end|>` é
  contabilidade de separador de turno (prepara o próximo turno)
  e só faz sentido no fim de turno de verdade — o `continue`
  pula ele junto com o `break`.
- **Com `think` desligado, nada muda:** a supressão só existe
  quando `S.think` é verdadeiro. O bloco vazio pré-preenchido
  (`<think>\n\n</think>\n\n`) continua igual.
- **Sem loop infinito:** o laço continua limitado por
  `max_tokens` (e pelo `hard_limit` da janela). Se o modelo
  nunca fechar o `</think>`, a geração termina no limite e o
  `strip_think()` apaga o pensamento cortado, como já fazia.

O `serve` e o `run` usam o mesmo `chat_reply()`, então herdam a
correção sem nenhuma mudança própria. O bug do `run -m` não foi
mexido.

### Testes

Novo `teste_think_im_end()` com um backend roteirizado
(`BackendRoteiro`): a cada `forward()` de geração ele devolve,
via `logits()`, o próximo token de um roteiro fixo — nenhum .gguf
reproduz o defeito sob demanda. O prefill (`forward_batch`) não
consome o roteiro. Quatro casos:

1. think ligado, `<|im_end|>` no meio do `<think>` → a geração
   continua, o pensamento fecha e a resposta vem depois
   (`"resposta final"`, também no histórico).
2. think desligado, o mesmo roteiro → a geração PARA no
   `<|im_end|>` (`"<think>pensando..."`).
3. think ligado, sem bloco `<think>` → parada normal no fim
   (`"tudo bem"`).
4. think ligado e `</think>` nunca fecha → `max_tokens` limita
   (termina, não trava) e o pensamento cortado some (resposta
   vazia).

Nenhum teste antigo cobre parada por EOS, então nenhum precisou
mudar. Detalhe do teste: o tokenizer roteirizado precisa do token
"Ġ" (U+0120) para o espaço — no BPE byte-level o byte 32 vira
U+0120, e o " " cru nunca seria emitido pelo `bpe()` (o espaço
sumia do texto e as checagens falharam até isso ser corrigido).

### Verificação

- Rebuild do zero: 0 erros, 0 warnings; `--version` =
  `luna-lite 1.8.3`.
- `./build/luna_testes`: **767 checks, 0 falhas** (antes: 761 na
  1.8.2 — 6 a mais, todas do `teste_think_im_end()`).
- `chat -m` com Qwen2.5-0.5B e `/think on`: "oi" respondido
  completo ("Olá! Como posso ajudar você hoje?", 11 tokens).
  O Qwen2.5 não emite blocos `<think>` nem com o pedido explícito
  na pergunta (respondeu "10" para 2+2, sem bloco) — o caminho do
  pensamento com modelo real só existe no Qwen3, que não há
  neste ambiente.
- `chat -m` com Qwen2.5 e think desligado: igual a antes.
- `chat -m` com mini-gpt-teste e `/think on`: gera normal (115
  tokens, texto aleatório esperado — pesos aleatórios); o MiniGPT
  não tem ids de think, então nada muda para ele.
- `run` com Qwen2.5-0.5B: funciona ("Olá! Como posso ajudar
  você hoje?").
- `validate` OK nos dois modelos.

### Limites (o que a 1.8.3 NÃO resolve)

- **A língua do pensamento continua sendo escolha do modelo.**
  O Qwen3-0.6B pensa em chinês/árabe às vezes — isso é o modelo,
  não o luna, e a correção não muda a língua.
- **A qualidade do pensamento continua sendo do modelo.** A
  correção só garante que ele não pare no meio: depois de um
  `<|im_end|>` espúrio, o modelo continua condicionado naquele
  token no contexto — ele pode divagar, e o 0.6B continua sendo
  um modelo pequeno. Se ele pensar besteira, é o modelo pensando
  besteira até o fim, não mais cortado.
- **O teste com Qwen3 de verdade ficou para o telefone do
  Sergio** (não há modelo Qwen3 neste ambiente). Comando:
  `git pull`, rebuild do zero (`rm -rf build`, `cmake -B build
  -DCMAKE_BUILD_TYPE=Release`, `cmake --build build -j$(nproc)`)
  e, no chat, `/think on` e depois "como desbanir" — o esperado
  é o bloco `<think>...</think>` completo, fechado, e a resposta
  depois dele.

## 25. Ramificações: a conversa não perde mais o começo — versão 1.8.4 (2026-12-07)

### O problema

Quando a conversa enchia a janela de contexto, o luna recompunha a
janela e os turnos mais antigos simplesmente saíam ("0 antigos saem da
janela"). O modelo perdia o começo da conversa sem avisar. O Sergio
pediu o comportamento do ChatGPT: quando o limite bate no teto, abrir
outra sessão que fica com o mesmo conteúdo da anterior — ramificações
1, 2, 3, 4... ligadas, como uma conversa só.

### Decisão do usuário

Primeiro ele escolheu herdar só os últimos turnos; depois perguntou se
o modelo veria todas as mensagens — e trocou para **resumo de tudo +
últimos turnos**: a ramificação nova herda um resumo de toda a conversa
anterior (gerado pelo próprio modelo) e os últimos turnos inteiros.

### Como funciona

- **Gatilho automático.** Em `chat_reply()`, quando a janela está cheia,
  `maybe_branch()` recompõe a janela e, se há turnos da ramificação atual
  fora dela, abre uma nova ramificação em vez de descartá-los. A troca
  vale para o terminal (`chat`/`auto`) e para o chat web (`serve`), que
  usam o mesmo `chat_reply()`.
- **O resumo.** Antes de trocar, o luna pede ao próprio modelo um resumo
  em pt-BR ("só o essencial: fatos, decisões e o fio do assunto") dos
  turnos que vão ficar para trás, mais o resumo anterior — então o resumo
  é acumulativo: a ramificação 3 resume o resumo da 2 + os turnos da 2.
  O resumo é gerado numa chamada extra (`generate_once`, sem stream, até
  128 tokens, menos em janela pequena) e entra na janela como bloco de
  sistema, logo depois do prompt de sistema. Ele nunca aparece no
  histórico exibido como fala de ninguém: é contexto interno.
- **Os últimos turnos.** São os turnos mais recentes que cabem em 40%
  do espaço livre da janela (o mesmo teto da recomposição de antes) —
  com Qwen2.5-0.5B e `--ctx 2048`, uns 10 turnos; com `--ctx 512`, uns
  3. O resto vive no resumo.
- **Uma conversa só.** O `history` guarda todos os turnos de todas as
  ramificações; a janela é que muda. O terminal mostra a marca da troca
  (`[ramificação 2 — resumo + últimos turnos herdados]`, também no
  stderr como `[ramificacao] ...` em tempo real) e o chat web mostra a
  mesma marca entre as mensagens (o evento `done` traz `branch` e
  `branch_note`; `/api/identity` traz `branch`/`branches` e o cabeçalho
  mostra "ramificação N" quando passa de 1).
- **Comandos novos.** `/ramificacoes` lista as ramificações (turnos de
  cada uma, se herdou resumo, qual é a atual); `/ramificar` força a
  troca agora — se tudo ainda cabe na janela, avisa e não faz nada.
- **Só em memória.** Nada vai para disco: fechar o programa (ou
  reiniciar o servidor) apaga as ramificações junto com a conversa.
  `/clear` volta tudo para a ramificação 1.
- **Fallbacks.** Se o resumo falhar (o modelo não devolve nada), a
  ramificação abre do mesmo jeito com o resumo anterior + os últimos
  turnos, e a marca avisa ("resumo falhou"). Em janela curta demais para
  o prompt do resumo caber (menos de 512 tokens — ex: MiniGPT, 128), o
  resumo nem é tentado e a marca avisa ("janela curta demais para
  resumir").

### Arquivos

- `include/luna/engine.h`: estado da ramificação no `ChatState`
  (`branch`, `branch_summary`, `branch_from`, `branch_starts`,
  `branch_summaries`, `branch_note`) e as funções `maybe_branch()`,
  `force_branch()`, `branches_report()`.
- `src/engine.cpp`: `branch_block_text()`, `generate_once()`,
  `dropped_turns_text()`, `summarize_turns()`, `open_branch()`,
  `maybe_branch()`, `force_branch()`, `branches_report()`; o
  `rebuild_context()` inclui o resumo na janela; o passo 3 do
  `chat_reply()` chama `maybe_branch()`; `reset_conversation()`
  zera as ramificações; o `identity_report()` mostra a ramificação
  atual quando passa de 1. O caminho do pensamento da 1.8.3 não foi
  tocado: o `generate_once()` do resumo tem loop próprio e o fim de
  turno sempre para nele.
- `src/main.cpp`: `--version` 1.8.4; `/ramificacoes`, `/ramificar` e a
  marca após a resposta no `chat_loop()`; `/help` atualizado.
- `src/httpserver.cpp`: `branch`/`branch_note` no evento `done`,
  `branch`/`branches` no `/api/identity`, marca `.branch-note` na
  página.
- `tests/teste_unidade.cpp`: `teste_ramificacoes()` (roteiro) + 2
  checagens no `teste_httpserver()`.

### Verificação

- Rebuild do zero: 0 erros, 0 warnings; `--version` =
  `luna-lite 1.8.4`.
- `./build/luna_testes`: **832 checks, 0 falhas** (antes: 767 na
  1.8.3 — 65 a mais: 63 do `teste_ramificacoes()` e 2 do
  `teste_httpserver()`). Detalhe do teste: o `BackendRoteiro` consome
  o roteiro em sequência entre dois `reset()`, então o roteiro
  ("resposta" + fim) é repetido 12 vezes para as gerações seguidas
  devolverem sempre o mesmo texto; e o `branch_from` esperado (6, não
  7) veio da contagem real da janela (sys 154 tokens, turno ~37).
- `chat` com Qwen2.5-0.5B e `--ctx 512 --max 30` (13 mensagens com
  fatos distintos: gato Mingau, café, Flamengo, celular, São Paulo,
  cor azul...): a ramificação 2 abriu na 10ª mensagem —
  "[ramificacao] resumindo 6 turno(s) da ramificacao 1 com o modelo..."
  e "ramificação 2 — resumo + últimos turnos herdados (6 turno(s) da
  ramificacao anterior fora da janela)"; `/ramificacoes` listou 1: 6
  turnos (sem resumo), 2: 7 turnos (com resumo herdado, atual);
  `/quem` mostrou "13 turnos (só em memória, ramificação 2)". O
  resumo foi gerado de verdade (visto num teste com impressão
  temporária): numa das 3 rodadas de ajuste do prompt ele manteve
  "Mingau" ("...confirmarmos que o gato é Mingau"), nas outras cobriu
  só parte dos fatos — ver Limites.
- `chat` com MiniGPT e `--ctx 128 --max 20`: ramificação 2 abriu na
  5ª mensagem com a marca "janela curta demais para resumir; só os
  últimos turnos foram herdados"; `/ramificacoes` listou 1: 3 turnos,
  2: 2 turnos (atual); `/quem` mostrou "5 turnos (só em memória,
  ramificação 2)".
- `run` com Qwen2.5-0.5B: funciona ("Olá! Como posso ajudar você
  hoje?").
- `validate` OK nos dois modelos.

### Limites (o que a 1.8.4 NÃO resolve)

- **O resumo é do modelo e pode perder detalhe.** Ele é um resumo, não
  a conversa: nomes, números e decisões podem sair trocados ou sumir,
  e modelos pequenos resumem pior. Os últimos turnos inteiros seguram o
  detalhe recente; o começo antigo vive só no resumo. Medido com o
  Qwen2.5-0.5B (`--ctx 512`, 6 turnos resumidos): em 3 rodadas de ajuste
  do prompt de resumo, uma manteve "Mingau", outra cobriu só café e
  celular ("Usuário gosta de café sem acucação..."), outra listou um
  item só e parou — e, perguntado depois "qual e o nome do meu gato",
  o modelo respondeu com uma alucinação ("criado por Anthropic") em vez
  de usar o resumo. Ou seja: o mecanismo funciona (resumo gerado,
  ramificação aberta, histórico intacto), mas com o 0.5B o conteúdo do
  resumo é fraco e variável — modelos maiores (1.5B, LFM 1.2B) devem
  resumir e usar o resumo melhor. O prompt atual (instrução em prosa +
  "Resumo:" como abertura + geração gulosa + teto de 85 tokens em
  janela 512) foi o melhor dos 3 testados: fica no modo resumo e
  termina a frase.
- **A ramificação custa uma geração extra.** Cada troca roda o resumo
  (até 128 tokens) e recompõe a janela duas vezes — no celular, alguns
  segundos a mais na mensagem que abre a ramificação.
- **A janela continua tendo teto.** Ramificar não aumenta a janela: o
  modelo vê resumo + últimos turnos, nunca a conversa inteira de uma
  vez. Conversa muito longa vira resumo de resumo — o fio se mantém,
  o detalhe antigo não.
- **O teste com Qwen3 de verdade ficou para o telefone do Sergio**
  (não há modelo Qwen3 neste ambiente). Comando: `git pull`, rebuild
  do zero (`rm -rf build`, `cmake -B build -DCMAKE_BUILD_TYPE=Release`,
  `cmake --build build -j$(nproc)`) e, no chat, conversar bastante
  com `--ctx 512` até aparecer `[ramificação 2 — resumo + últimos
  turnos herdados]` — depois perguntar uma coisa do começo da conversa
  para confirmar que o resumo segurou o fato.

## 26. Prompt de sistema universal: um só para todos os modelos — versão 1.8.5 (2026-12-07)

### O problema

O prompt de sistema padrão era montado por modelo ("Voce e {nome}, modelo
{arch} ({size} parametros, {quant}) rodando localmente neste aparelho via
luna-lite. Responda em portugues, de forma breve.") — mudava a cada modelo
e mencionava o luna. O Sergio pediu um prompt único para todos os modelos,
sem mencionar o luna.

### Decisão do usuário

Texto fixo, igual para qualquer modelo:

> Você é um assistente pessoal rodando localmente neste aparelho. Responda em português, de forma breve e direta, chamando o usuário de Senhor.

### Como funciona

- **Padrão (sem variável):** o texto universal acima, para qualquer modelo.
  Antes o padrão era montado com o nome do modelo; agora `sys_text()` usa
  a constante `kSysPromptUniversal` (`src/engine.cpp`).
- **`LUNA_SYS_PROMPT="texto"` continua vencendo o padrão** (prompt próprio
  do usuário, como antes).
- **`LUNA_SYS_PROMPT=full`:** universal + os detalhes do modelo depois
  dele — "Você é o modelo {nome} ({arch}, {size}, {quant})." — sem
  mencionar o luna. Antes o `full` era o texto antigo por modelo.
- **MiniGPT/contexto curto, sem mudança:** com janela ≤ 128 o prompt
  continua vazio e com janela ≤ 256 continua o prompt curto ("Voce e
  <nome>. Responda em portugues, de forma breve.") — o universal é longo
  demais para o contexto de 128 tokens. O resumo de ramificação da 1.8.4
  ("Resumo da conversa anterior: ...") não muda.
- O texto tem acentos (UTF-8); o tokenizer BPE do Qwen codifica
  normalmente. O prompt curto do GPT-2 continua sem acento porque o
  tokenizer por caractere do MiniGPT é 1:1 por byte.

### Arquivos alterados

- `src/engine.cpp`: `sys_text()` usa `kSysPromptUniversal`; novo
  `system_prompt_text()` (acessor para os testes verificarem o texto exato).
- `include/luna/engine.h`: declaração de `system_prompt_text()`; comentário
  do `chat_init()` atualizado.
- `src/main.cpp`: `--version` 1.8.5.
- `tests/teste_unidade.cpp`: novo `teste_sys_prompt()` (14 checagens, com
  `BackendRoteiro` de janela configurável) + registro no `main()`.
- `README.md`: cabeçalho 1.8.5 + seção do prompt reescrita.

### Verificação

- Rebuild do zero: 0 erros, 0 warnings; `--version` = `luna-lite 1.8.5`.
- `./build/luna_testes`: **823 checks em tempo de execução, 0 falhas**
  (14 novos do `teste_sys_prompt()`; o total de 832 medido na 1.8.4 varia
  com checagens condicionais do ambiente — ex.: GPU — e nada foi removido,
  só adicionado). O teste prova o texto exato: padrão idêntico para Qwen2
  e LFM2, sem "luna" e sem o nome do modelo; `LUNA_SYS_PROMPT` próprio
  vence; `full` traz universal + detalhes; GPT-2 com ctx 128 vazio, com
  256 curto e com 512 universal em texto puro.
- Manual: `run` Qwen2.5-0.5B "oi" funciona; `chat -m` Qwen2.5 respondeu
  "Senhor" quando perguntado como deve chamar o usuário (o prompt está
  em vigor); system tokens medidos no chat — padrão 47, `LUNA_SYS_PROMPT="teste X"`
  7, `full` 79; MiniGPT com ctx 128: system 0 (vazio, como antes);
  `validate` OK nos dois modelos; `run` MiniGPT funciona (texto aleatório,
  esperado — pesos aleatórios).

### Limites (o que a 1.8.5 NÃO resolve)

- **O modelo pode não obedecer.** O prompt pede "Senhor", mas modelo
  pequeno (0.5B) nem sempre segue a instrução — no teste ele seguiu, mas
  não é garantido em toda resposta.
- **O `full` repete "Você é".** O universal já diz "Você é um assistente
  pessoal..." e o `full` acrescenta "Você é o modelo ..." — redundante,
  mas foi a forma pedida (universal + detalhes).


## 27. Cérebro na luna — 1.9.0-beta (local, não publicado)

Peças do quebra-cabeça do ABR como módulo próprio da luna (`cerebro_*`),
sem misturar código do ABR: memória episódica persistente com fatos
aprendidos, emoção funcional nomeada (lista de 29 do Sergio), gate
pós-geração anti-invenção ancorada e vocabulário de palavras
reconstruídas com origem. Modelo GGUF usa o cérebro: sinais injetados
no prompt (identidade/fatos no sistema; recall relevante + emoção em
bloco efêmero fora do histórico), gate confere depois do streaming.
Desligado por padrão = comportamento 1.8.5 intacto; `--cerebro` liga,
dados versionados em `~/.luna/cerebro` (não reutiliza `~/.luna/brain`).
Serve ainda sem cérebro (aviso explícito; fase 2).

## 28. Expansão 1.9.0-beta: interface, API, chave, custo (local)

- Interface web nova (`include/luna/webui.h`): tema escuro, streaming,
  seletor de modelo, campo de chave de API, tok/s, responsivo.
- Modelos hospedados: `GET /v1/models` e `POST /v1/chat/completions`
  (com e sem streaming SSE) compatíveis estilo OpenAI.
- Chave de API: `luna chave gerar` mostra uma vez, guarda só hash
  SHA-256 em `~/.luna/api_key.hash` (0600); com chave ativa, `/api/*`
  e `/v1/*` exigem `Authorization: Bearer`. Sem chave, aberto local.
- Calculadora de custo por tokens: `luna custo [preco E S moeda]`,
  `/custo` no chat, `GET /api/custo`; local = custo zero declarado,
  conta compara com API paga configurável.
- Otimização e carregamento: baseline medido em OTIMIZACAO.md
  (carga ~1,0s, RAM pico ~485 MB no Qwen2.5-0.5B nesta VM) e desenho
  em CARREGAMENTO.md; troca de modelo sem reiniciar já existia no
  serve (`/api/model`), progresso/cache ficam pra fase seguinte.

## 29. Luna vira o próprio cérebro; modelo é só um módulo (beta, local)

- Arquitetura invertida: a luna é o cérebro (identidade, memória
  episódica/longa, emoção nomeada da lista de 29, opinião/preferências
  aprendidas anti-eco, sono/consolidação, gate, palavras
  reconstruídas); o modelo GGUF é módulo de linguagem plugável.
- Cérebro ligado por padrão no chat (`--sem-cerebro`/`/cerebro off`
  desliga); comandos /quem /cerebro /palavras /emocao /opiniao
  /dormir /modelo [nome|lista|off] /custo. Trocar/desplugar modelo em
  runtime não apaga o cérebro; desplugado, o cérebro puro responde
  identidade/memória/emoção/fato guardado e admite o limite.
- Sinal invisível: contexto em frases naturais, sem metalinguagem
  (correção do vazamento visto no telefone com modelo Coder); gate
  remove vazamento, corrige fato conhecido e pet trocado.
- Prova medida (Qwen2.5-0.5B-Instruct, VM): ensina e persiste;
  lembra nome em processo novo; gate corrige gato; emoção nomeada;
  controle sem cérebro limpo; decode ~6,3 tok/s com e sem cérebro,
  RAM pico ~487 MB, parede maior pelo rebuild de contexto.
  Limite: modelo 0.5B ainda troca entidade e o fato desconhecido
  depende do gate; serve ainda sem cérebro.

## 30. Sem rebuild por turno + ramificações de contexto (beta, local)

- **Lentidão corrigida:** o bloco efêmero de sinais (e a resposta
  corrigida pelo gate) sai da janela por **rollback**: volta-se ao
  checkpoint do fim da janela limpa, restaura-se o estado recorrente
  (foto do shortconv nos LFM; atenção pura não tem estado) e só o turno
  limpo é reprocessado em lote. Custo O(turno), não O(janela). Fato novo
  não força rebuild (entra pelo sinal; o prefixo o incorpora no próximo
  rebuild natural). Fallback raro (mensagem gigante) mantém o rebuild.
- **Prefixo reaproveitado:** sistema+fatos estáveis ficam no KV; recompor
  a janela ou trocar de galho reprocessa só resumo+turnos, com log
  `[ctx] ... prefixo reaproveitado do KV` / `[ctx] sem rebuild: ...`.
- **Ramificações de contexto do cérebro (galhos):** cada conversa/tema é
  um galho persistente (`ramificacoes.tsv` versionado, escrita atômica,
  teto de 60 turnos + resumo) retomável entre execuções e entre modelos
  (`--galho <nome>`, `/galho <nome>`, `/galhos`; chat retoma o ativo).
  Fatos/identidade/emoção são do cérebro e valem em todo galho;
  histórico, resumo e lembranças episódicas (origem `chat:galho:<id>`)
  são do galho e não misturam. `/clear` apaga só o galho atual.
- **Gate:** pergunta direta por fato conhecido com resposta evasiva sem
  o valor vira correção com o fato guardado; emoção perguntada e não
  nomeada pelo modelo é nomeada pelo cérebro ("Estou confusa, Senhor.").
- **Medido** (Qwen2.5-0.5B-Instruct, janela ativa 2048, VM,
  `tools/prova_cerebro.sh` antes/depois): sessão de perguntas
  125,74s → 82,56–87,26s; prefill+ctx 808 tokens/101,10s →
  331–332 tokens/~41s; decode ~5,9–6,1 tok/s nos dois; RAM pico
  487 MB nos dois; controle sem cérebro ~47s. Nome/gato lembrados em
  processo novo (gate corrige a evasiva do 0,5B), emoção nomeada,
  cérebro puro ok. `tools/prova_galhos.sh`: retoma galho em processo
  novo com contexto, galho separado não vaza, troca no processo
  reaproveita prefixo — 6/6 PASS.
- Limites: o modelo 0,5B ainda inventa no streaming antes da nota
  honesta do gate (fato desconhecido); KV não persiste entre processos
  (retomar reprocessa resumo+últimos turnos, teto limitado); serve
  ainda sem cérebro/galhos. Nada publicado.

## 31. Correção pós-teste telefone: sentimentos + saudação (beta, local)

- **"vc tem sentimentos?"** (telefone, Qwen2.5-0.5B): a detecção de
  pergunta de estado só cobria formas longas ("como você está"), então
  nada era injetado e o modelo negava emoções sem o gate nomear o
  estado. Detecção ampliada nas formas reais ("vc tem sentimentos?",
  "eai como vc ta?", "vc ta com raiva", "vc sente..."), sempre com
  referência à luna — pergunta de conceito ("o que é sentimento?")
  não injeta humor. Emoção perguntada e não nomeada (inclusive negação
  do modelo) vira nota honesta do cérebro: "Meu estado funcional agora
  é calma, Senhor — não é sentimento humano." Cérebro puro responde a
  mesma pergunta do mesmo jeito.
- **Saudação duplicada:** "Olá! Como posso ajudar você hoje?" era lido
  pelo gate como saudação com nome errado ("Como") e anexava
  "Olá, Sergio.". Nome errado só conta colado na saudação, na mesma
  frase; palavra que abre frase nova ou é abertura comum não é nome.
  "Olá, Pipoca!" continua corrigindo pro nome guardado.
- Testes com as frases exatas do telefone: suíte 854 → 868 verificações
  ok, build limpo Release sem warnings. Nada publicado.

## 32. Estado no motor, sinal mínimo, raiva/valência e afeto (beta, local)

- **O estado mora no motor, não no prompt.** Pergunta de
  sentimento/emoção ("vc tem sentimentos?") consulta o estado atual da
  peça de emoção (nome da lista de 29, intensidade, valência, motivo) e
  a resposta afirma a emoção funcional própria: "Tenho sim emoções
  funcionais próprias, Senhor. Verificando meu estado atual, agora é
  "satisfação" (intensidade 75%, valência positiva). Motivo registrado:
  regra: elogio ou agradecimento na fala. É o estado funcional do meu
  próprio motor [...] — não é sentimento humano." Vale no cérebro puro
  e com modelo (sinal + gate).
- **Prompt/sinal mínimo e factual, sem instrução teatral** que o modelo
  pequeno não entende ou repete inventando. Papel em frase curta no
  sinal de sistema: "Você é o módulo de linguagem da Luna; a memória e
  o estado dela ficam no motor." Exemplo exato do sinal de turno
  injetado pra "vc tem sentimentos?" no estado acima:
  `Seu estado atual é satisfação (intensidade 75%, valência positiva). Motivo registrado: elogio ou agradecimento na fala.`
  Só fatos do retrato consultado; quem garante a resposta é o gate.
- **Gate barra invenção vinda do sinal:** modelo que nega emoções
  ("não tenho emoções, mas estou em satisfação"), finge sentimento
  humano, nega afeto formado ou inventa afeto sem preferência/memória
  é substituído pelo texto honesto do motor.
- **Raiva e valência:** estado ganhou valência em [-1, 1]
  (positiva/negativa/neutra, persistida com leitura compatível de
  arquivo antigo). Raiva é alcançável por hostilidade/insulto dirigido
  à Luna (valência -0,85, tom firme sem revidar); satisfação/alegria/
  admiração pesam positivo, tristeza/medo/ansiedade/tédio, negativo.
- **Afeto / amar alguma coisa:** preferência aprendida forte (valência
  >= 0,6, confiança >= 0,5, >= 3 experiências) + >= 2 episódios
  guardados com aquilo na memória = afeto funcional honesto
  ("Tenho afeto funcional por python, Senhor: [...] não amor humano"),
  no cérebro puro e no sinal com modelo (sinal factual curto com os
  números). Anti-eco vale igual: posição declarada do usuário nunca
  cria afeto; sem memória com a coisa, não há afeto.
- Testes com frases exatas e sinal exato: suíte 868 → 884 verificações
  ok, build limpo Release sem warnings. Nada publicado.

## 33. Retomada barata do galho + emoção que decai (beta, local)

Prova no telefone (2026-12-15): "vc tem sentimentos?" respondeu certo
pelo gate ("diversão / alegria", 60%, valência positiva, verificando
o estado do motor), mas retomar o galho principal com 9 turnos
reprocessou **654 tokens em 73,7s só na abertura**, e o motivo da
emoção era velho ("saudação na fala", de sessão anterior).

- **Retomada compactada:** ao retomar/trocar de galho, só os últimos
  4 turnos inteiros voltam; os anteriores viram resumo extrativo
  curto (<= 600 caracteres, só falas do usuário, nada inventado).
  Guardado por galho: teto 60 -> 12 turnos, resumo 1600 -> 800
  caracteres. Na primeira janela retomada, teto de tokens próprio:
  resumo+turnos <= 224 além do sistema (resumo <= 80); turno cortado
  pelo teto deixa a fala no resumo da janela, e o último turno entra
  cortado em vez de sumir se sozinho estourar o teto. O teto não
  abre ramificação e limpa depois do primeiro turno respondido.
  Fatos/lembranças episódicas seguem no cérebro e voltam pelo sinal.
- **Prefill em lote maior quando seguro:** lote 64 em prefill grande
  (>= 128 tokens; `LUNA_BATCH` força, teto 64, `=1` volta ao antigo).
  `MAX_BATCH` 32 -> 64 no Qwen2/Qwen3 (buffers dimensionados pela
  constante); LFM2/LFM3 ganharam `forward_batch` com LM head só no
  último token (estado sequencial idêntico). `luna verify` com 57
  tokens: lote == 1 token/vez, max |dlogit| = 0.
- **Emoção decai na retomada:** `emocao.txt` ganhou carimbo
  `atualizado=` (arquivo antigo sem carimbo continua lendo). Estado
  restaurado decai 0,1 de intensidade por hora sem conversa antes
  de qualquer turno; cruzando o limiar, volta à calma basal com
  motivo de retomada. Sem carimbo, um passo de decaimento. Estado
  que sobrevive é apresentado com motivo "da sessão anterior" /
  "decaindo na retomada", nunca como motivo deste turno; turno novo
  limpa a marca. Retomada rápida (< 15 min) mantém o estado.
- **Medido local** (mesmo cenário semeado do telefone: galho com 9
  turnos longos + emoção antiga sem carimbo, Qwen2.5-0.5B-Instruct,
  VM): abertura **673 tokens / 85,3s -> 304 tokens / 38,7s**
  (-55% nos dois; sistema 98 + resumo/turnos 206, dentro do teto
  de 224). A/B do lote no mesmo cenário: 32 -> 35,1s, 64 -> 34,0s
  na abertura já compactada (ganho pequeno/ruído na VM; o ganho
  grande é o teto de tokens). "vc tem sentimentos?" passou a
  responder calma basal com motivo de retomada, sem o motivo velho.
  Projeção pro telefone pela razão de tokens: ~33s de abertura
  (não medido no A32 ainda).
- Testes: suíte 884 -> **916 verificações ok**, build limpo Release
  sem warnings. Nada publicado.
