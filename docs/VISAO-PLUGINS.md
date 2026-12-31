# Visão por plugins, câmera e tela — Luna.cpp-beta

O Luna enxerga durante o chat/ligação recebendo **sinais visuais**:
frames (print de tela, câmera) que um aplicativo/plugin manda pela
porta local do serve. O frame mais recente entra no próximo turno:
o encoder SigLIP2 + projetor transforma a imagem em embeddings e
eles entram no contexto do modelo, igual ao `luna describe`. A
resposta continua sendo do modelo — e quem se apresenta é o modelo
de texto carregado (Qwen é Qwen rodando no Luna), não o encoder.

## Subir com visão

A rota do projetor é escolhida por `--projetor
auto|mmproj|universal|desligado` (serve e describe; padrão
`auto`), avaliada **antes** do frame: sem rota válida o sinal é
recusado com `503` + motivo — nunca finge que viu.

- **auto** — prefere o **mmproj nativo compatível** com o modelo
  carregado (família + hidden + encoder implementado, hoje
  lfm2/SigLIP2); sem ele, usa o **projetor universal da Luna**
  (`.lproj` treinado/destilado/transplantado) sobre os embeddings
  crus da torre (`encode_cru`).
- **mmproj** — só a rota nativa (modelo VL LFM2/LFM3 + mmproj do
  mesmo modelo).
- **universal** — só `.lproj` + encoder: o encoder pode ser o
  **luna-encoder próprio** (`--encoder-visao <arquivo>`, alias
  `--encoder`) ou um **mmproj portador** da torre SigLIP2
  (`--mmproj`, só o encoder dele é usado). Famílias que recebem o
  projetor universal via `forward_embd`: **qwen2, llama, qwen3,
  lfm2, lfm3**. Sem `.lproj` utilizável, recusa — projetor não
  treinado ou só calibrado em escala nunca entra como visão.
- **desligado** — visão recusada sempre, com o motivo.

```
./build/luna serve -m ~/storage/shared/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf --mmproj ~/storage/shared/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf --port 8090 --host 127.0.0.1
./build/luna serve -m ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --projetor universal --lproj ~/Modelos/qwen2-h896.lproj --mmproj ~/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf --port 8090 --host 127.0.0.1
./build/luna describe -m ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --projetor universal --lproj ~/Modelos/qwen2-h896.lproj --mmproj ~/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf --image foto.jpg "o que tem na foto?"
```

Sem `--mmproj`/`--lproj`, o serve/describe procura `*mmproj*.gguf`
e `*.lproj` nas pastas de modelo (e na pasta do modelo carregado).
**Ambíguo não chuta:** só entra candidato único que valida de
verdade (compatibilidade/amarração conferidas); dois válidos =
recusa pedindo a flag explícita. Arquivo explícito inválido também
recusa nomeando o arquivo, sem fallback silencioso.

**Amarração do `.lproj`:** estado só
treinado/destilado/transplantado; `d_in` = torre × scale²,
`d_out` = hidden do modelo; `encoder_id` =
`siglip2-<hidden-da-torre>x<scale²>` (ex.: `siglip2-768x4`) e
`modelo_id` = `<família>-h<hidden>` (ex.: `qwen2-h896`) ou o nome
do modelo. `.lproj` **descoberto** exige os dois IDs; **explícito**
sem IDs entra rotulado `id-nao-amarrado` na rota; ID presente e
errado recusa nos dois casos.

**Encoder próprio:** `--encoder-visao` aceita o arquivo
luna-encoder quando o suporte está neste build; sem ele, a rota
cai no mmproj portador e a rota sai rotulada
`encoder-proprio-sem-suporte(fallback-portador)` — sem portador,
recusa com o motivo. Nunca finge que leu o arquivo.

A avaliação (decisão + `.lproj` carregado) fica em **cache**
(máx. 8 entradas; chave = modo + modelo/arquivos com
caminho+tamanho+mtime): frame a frame não relê `.lproj` nem
revalida mmproj, e arquivo trocado no disco reavalia.

## Fontes (alternar durante a ligação)

Na página do serve, barra da ligação: seletor **selfie / traseira /
tela**, seletor de **qualidade da imagem** + botão **👁️ Olho**. Liga a
câmera (selfie = frontal, traseira = câmera de trás/foto) ou a
captura de tela e manda um frame JPEG a cada 3 s, com o **maior lado**
limitado pela qualidade escolhida nos dois eixos (retrato incluso;
fonte menor não é ampliada; qualidade 0,7 descendo para 0,55/0,4 e
lado menor se passar do alvo de 512 KiB, nunca acima do teto de
2 MiB). A câmera abre pedindo essa resolução (`ideal`); trocar a
qualidade com o olho aberto vale no próximo frame e a escolha fica
salva no navegador. Um frame recusado não fecha o olho (só 503 sem
modelo VL ou 5 falhas seguidas). Trocar de fonte: fechar o olho,
trocar no seletor, abrir de novo.

Qualidades (maior lado): **512 (leve)**; **768 (ponto doce, padrão)**
— ~234 tokens de imagem; **1024 ⚠️ (pesado)** — penhasco do tiling,
~1770 tokens em 4:3, bem mais lento e pode estourar o contexto (a
página avisa ao selecionar).

Honesto: **captura de tela no navegador Android geralmente não
existe** (`getDisplayMedia` ausente no Chrome Android). A página
avisa. Para ver a tela do jogo no celular, os caminhos são o plugin
de tela abaixo (se o aparelho permitir captura) ou a câmera
traseira apontada para a tela.

## Protocolo do plugin (API local)

Base: `http://127.0.0.1:8090`. Sem chave de API, sinal de visão só
aceita de **127.0.0.1** (mesmo aparelho). Com `LUNA_SERVE_API_KEY`
definida, manda `Authorization: Bearer <chave>` e pode vir da LAN.

### Mandar frame

Binário (JPEG/PNG/PPM/BMP), fonte no header ou na query:

```
curl -X POST http://127.0.0.1:8090/api/visao/sinal?fonte=tela -H "Content-Type: image/jpeg" --data-binary @print.jpg
```

Ou JSON com base64 (data URI aceita):

```json
{"fonte": "tela", "imagem_base64": "..."}
```

`fonte`: `selfie`, `traseira`, `tela` ou nome do plugin
(`[a-z0-9._-]`). Resposta: `{ok, id, fonte, formato, largura,
altura, rota, efetivo, vale_para: "proximo turno do
chat/ligacao"}` — `rota` é a da decisão (ex.:
`visao:siglip2+lfm2(mmproj)`,
`visao:universal(lproj,mmproj-portador)`) e `efetivo` é
`mmproj|universal`. Sem rota pronta: `503 {ok:false, error:
<motivo>, rota, projetor, efetivo}` antes de guardar o frame.

Limites: frame ≤ 2 MiB, lados entre 8 e 4096 px, no máximo ~1
frame/s por fonte (429 se passar; o limite é conferido **antes**
de decodificar a imagem, e frame recusado também consome o
intervalo), no máximo 8 fontes guardadas (a mais velha sai), frame
vale por 120 s e é consumido por **um** turno confiável (frame
velho não vaza para o seguinte). Dimensões são conferidas no
cabeçalho, antes de alocar pixels, e o PNG não expande além do
tamanho declarado (PNG bomba é recusado no teto do inflate).
JPEG progressivo é recusado pelo decoder (mande baseline ou PNG);
baseline com tabela de Huffman otimizada (canvas do navegador,
Android, mozjpeg — símbolos do DHT fora de ordem crescente) é
aceito. Corpo HTTP cortado no meio é recusado como
`400 corpo truncado: recebi X de Y bytes` (não vira "JPEG
corrompido"), corpo acima de 4 MiB é `413` com o motivo, e
`Transfer-Encoding: chunked` / `Expect: 100-continue` são
suportados para plugins.

**Turno confiável:** o frame só entra em turno vindo de 127.0.0.1
(mesmo aparelho) ou autenticado com `LUNA_SERVE_API_KEY`. Turno da
rede local sem chave conversa com o modelo, mas não consome o
frame pendente nem recebe o sinal de memória — e também não
registra nada no cofre de notas.

### Status e limpar

- `GET /api/visao/status` — visão pronta? motivo se não, e os
  campos da rota: `projetor` (modo pedido), `efetivo`
  (`mmproj|universal|desligado`), `mmproj`, `lproj`, `encoder`,
  `encoder_id`, `modelo_id`, `rota`, sinal pendente, limites.
- `POST /api/visao/limpar` — descarta o frame pendente.

No turno, a resposta traz `rota_visual` com a rota que de fato
codificou (ex.: `visao:siglip2+lfm2(mmproj) fonte=tela
tokens_imagem=256`, ou `visao:universal(lproj,mmproj-portador)
...`) ou `nota_visual` quando o sinal foi descartado e por quê.
Na ligação SSE, os mesmos campos vão no evento `done`.

### Plugin de exemplo

```
python3 ferramentas/visao/plugin_tela.py
```

Captura a tela a cada 3 s (termux-screenshot/screencap/scrot/
import/grim, o que existir) e manda como `fonte=tela`.
`--arquivo foto.jpg` manda uma imagem e sai.

## Comandos de jogo (porta preparada, opt-in)

**Desligado por padrão.** Com `--acoes-jogo` no serve, dá para
propor ações — mas nesta rodada **nada executa toque/tecla**: a ação
fica `aguardando_aprovacao`, o usuário aprova/recusa, e aprovada ela
só é **registrada** (`executada: false`, rota
`acao:registrada-nao-executada`). O plugin de exemplo apenas loga as
aprovadas. Executar de verdade é outra rodada, com decisão própria.

- `POST /api/jogo/acao` — `{"tipo":"toque","x":0.5,"y":0.5,"motivo":"pular"}`
  (tipos: `toque`, `arrastar` com `x2,y2`, `tecla`, `esperar`;
  coordenadas são fração da tela, 0..1)
- `GET /api/jogo/acoes` — fila e estados
- `POST /api/jogo/aprovar` — `{"id":"acao_1","aprovar":true}`

## Demonstrações (aprende com os comandos do usuário)

Atrás do **mesmo opt-in** `--acoes-jogo` das ações: sem a flag,
registrar e ler demonstrações devolve 403. Com a flag, registrar o
que o usuário fez vendo a tela, para recuperar padrões depois:

- `POST /api/jogo/demonstracao` —
  `{"fonte":"tela","comando":"pular","acao_tipo":"toque","resultado":"personagem pulou"}`
  (liga automaticamente os metadados do frame visual atual)
- `GET /api/jogo/demonstracoes` — recentes + `padroes` (contagem
  por ação:comando)

`acao_tipo` é lista fechada (`toque|arrastar|tecla|esperar|texto`);
fora dela, 400. Fica em memória local do aparelho
(`~/.luna/demonstracoes.jsonl`, teto de 4 MiB com compactação das
recentes; em memória, no máximo 500), recuperado ao reiniciar o
serve com `--acoes-jogo`. Rótulo honesto: **aprendizado por
demonstração/memória — não é treino do modelo GGUF**; os pesos não
mudam. Os padrões servem para o plugin/IA consultarem o que o
usuário costuma fazer naquela situação.

## Limites honestos

- Rota nativa só com mmproj de encoder implementado (hoje
  lfm2/SigLIP2) compatível com o modelo. Modelo de texto
  (Qwen/Llama) enxerga pela rota universal — e só com `.lproj`
  treinado/destilado/transplantado amarrado a ele; sem isso,
  recusa com o motivo. Qualidade da rota universal depende do
  treino do `.lproj`, não da dimensão casar.
- O turno do chat injeta os embeddings no template do modelo;
  template sem marcador de imagem pode descartar o sinal com
  `nota_visual` (nunca responde cego fingindo que viu).
- Uma imagem por turno (a mais recente). A imagem antiga não volta
  se a janela de contexto recompor — o histórico guarda só a
  anotação em texto de que houve imagem.
- Codificar o frame (encoder) acontece no turno e custa tempo no
  aparelho; frame a cada 3 s não significa enxergar em tempo real
  contínuo — enxerga o frame do momento da pergunta.
- Qualidade do que ele "vê" depende do modelo VL real no aparelho;
  testes na VM provam o encanamento, não a qualidade.
