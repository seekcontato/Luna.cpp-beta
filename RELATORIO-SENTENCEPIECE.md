# Frente SentencePiece — tokenizer SPM (Llama 2/Mistral) no backend `llama`

Data: 2026-12-23 (madrugada). Árvore de trabalho:
`~/workspace/luna-separacao/frentes-motor/sentencepiece/` (cópia de
`trabalho-beta`, sem `build/` e sem `.git`). `trabalho-beta`, o
original e o GitHub **não foram tocados**; nada foi publicado.
Patch integrável: `~/workspace/luna-separacao/frentes-motor/sentencepiece.patch`
(11 arquivos, +890/−84; base = árvore de trabalho de `trabalho-beta`
no momento da cópia — HEAD `390c580` + modificações não commitadas
das frentes anteriores, incluindo o backend llama BPE).

## O que faltava

O backend `llama` já rodava Llama 3/SmolLM2 (tokenizer BPE
`tokenizer.ggml.model='gpt2'`), mas **recusava** Llama 2, Mistral
denso e TinyLlama: eles usam SentencePiece
(`tokenizer.ggml.model='llama'`), que tem outra codificação — peças
com `▁` no lugar do espaço, merges ordenados pelo score de cada
peça e byte fallback `<0xXX>`. Cair no BPE ou no modo por caractere
manglaria o texto, então a recusa era honesta. Esta frente fecha
esse buraco.

## O que foi implementado

- `include/luna/tokenizer.h` + `src/tokenizer.cpp`:
  `Tokenizer::load_spm(tokens, scores, token_types, bos, eos, unk)`.
  - Encode = SentencePiece **BPE por score** (é o tipo do Llama
    2/Mistral; não é o unigram/Viterbi de outros modelos SPM):
    símbolo por codepoint UTF-8, espaço vira `▁`, prefixo dummy
    `▁` no começo, junta repetidamente o par adjacente cuja peça
    existe com o **maior score** (empate: mais à esquerda), com
    fila de prioridade — texto longo não vira O(n²).
  - Especiais (`<s>`, `</s>`, `[INST]`, `[/INST]`, e qualquer
    control/user_defined/unk/unused pelo `token_type`) são
    reconhecidos no texto e viram token único, o mais longo
    primeiro. Byte fallback **não** é especial: `<0x41>` digitado é
    texto.
  - Símbolo sem peça: byte fallback `<0xXX>` (um por byte UTF-8,
    emoji e até byte inválido voltam exatos no decode), senão
    `<unk>`, senão descarta **contando** em `dropped_tokens()`.
  - Decode por peça (contrato do streaming, 1 token por vez):
    `▁mundo` → `" mundo"` com espaço, `<0xXX>` → o byte, especial
    só sai literal sem `skip_special`.
  - Sem `token_type` no GGUF, infere especial/byte pelo nome.
    `scores` com tamanho incompatível = load recusado (sem score
    não há ordem de merge; codificar no chute seria manglar).
  - BPE e modo por caractere intactos (mesmo caminho de antes).
- `src/backends/qwen2/qwen2_backend.cpp` (loader compartilhado
  qwen2/llama): lê `tokenizer.ggml.scores`, `.token_type`,
  `.unknown_token_id` e `.add_bos_token`; SPM não é mais recusado —
  recusa só SPM sem scores compatíveis, sem nenhuma peça `▁`, ou
  `tokenizer.ggml.model` desconhecido (ex. WordPiece), sempre com
  motivo em pt-BR. Template detectado pelo vocab: headers Llama 3 →
  ChatML → **`inst`/`inst-nobos`** (`[INST]`+`[/INST]` com `</s>`
  de EOS; sem `<s>` se `add_bos_token=false`) → base com BOS
  (`llama`/`spm`) → texto puro.
- `src/engine.cpp`: template `[INST]` de verdade — sistema dentro
  da primeira instrução (`<s>[INST] sistema\n\n usuário [/INST]
  resposta</s><s>[INST] …`, como Llama 2-Chat/Mistral foram
  treinados; Mistral nem tem papel system), turnos seguintes abrem
  instrução nova, janela recomposta monta os mesmos marcadores
  (teste prova), resumo de ramificação entra dentro da instrução
  aberta, e `</s>` também para a geração.
- `src/main.cpp`: `validate` reconhece o modo SentencePiece e o
  round-trip desconta o espaço do prefixo dummy; `families`
  atualizado. `README.md`, `llama.h`, `backend.h`, `qwen2.h`:
  comentários/tabela sem o "SPM recusado".
- `tools/gerar_gguf_llama_teste.py`: `--spm` agora gera GGUF
  SentencePiece **válido** (vocab 597: especiais, 256 byte
  fallback, peças `▁` com prefixos intermediários, scores,
  token_type, add_bos/eos); a recusa virou `--spm-sem-scores`.

## Medido (VM, não A32)

- Baseline da cópia antes da mudança: **1782 checks ok**.
- Depois: **1854 checks ok, 0 falhas** (+72), incluindo:
  - `teste_tokenizer_spm()`: dummy prefix, ordem por score provada
    contra ganância/esquerda-primeiro (`"ab"` → `[▁, ab]` porque
    `ab` tem score maior que `▁a`), acentos (`ação` → `[▁a, ção]`),
    especiais exatos (`<s>[INST] olá mundo [/INST]`), especial pelo
    `token_type` fora da lista de nomes, byte fallback de emoji e
    de byte inválido com volta exata, `<unk>` e descarte contado,
    load recusado sem scores, texto de ~8.500 caracteres sem
    descarte e com round-trip exato.
  - GGUF llama sintético SPM no `teste_llama_backend()`: carrega,
    template `inst`, prompt `[INST]` codifica id a id, forward
    contra a referência em double do teste (mesma tolerância das
    variantes BPE), lote == sequencial; `--spm-sem-scores`, MoE,
    YaRN e tensor faltando continuam recusados.
  - `teste_inst_spm_engine()`: sistema dentro do primeiro `[INST]`,
    segundo turno abre `<s>[INST]` novo, janela recomposta do
    histórico com os mesmos marcadores.
- ASan+UBSan (`-fno-sanitize-recover=all`): suíte inteira limpa,
  1854 checks.
- CLI no sintético SPM: `validate` OK (modo SentencePiece, texto
  pt-BR de teste → 21 tokens, 0 descartados, round-trip SIM);
  `tokenize "olá mundo, ação!"` → `▁olá ▁mundo , ▁ação !`;
  `verify` lote == referência (top-1 igual); `run --temp 0` gera
  (lixo esperado: pesos aleatórios sem treino). Sintético BPE
  continua validando igual; as 4 recusas saem com exit 1 e motivo.
- Patch provado: `git apply` numa cópia fresca de `trabalho-beta`
  reproduz a árvore da frente byte a byte. Os arquivos tocados não
  mudaram em `trabalho-beta` durante a frente (conferido por hash).

## Limites honestos / riscos

1. **Nenhum GGUF real Llama 2/Mistral foi testado** — não há um na
   VM. O sintético prova encode/decode/template/load contra vocabs
   montados à mão, não a qualidade num Mistral de verdade.
   Primeiro teste real sugerido (download é decisão do Sergio):
   TinyLlama-1.1B-Chat Q4_K_M (leve, cabe folgado no A32) ou
   Mistral-7B-Instruct Q4_K_M, `validate` → `tokenize` → `run`.
2. **Normalização Unicode do SentencePiece não é feita**: o
   charsmap original (largura total → ASCII etc.) não vem no GGUF;
   o caminho SPM do llama.cpp tem a mesma limitação. Pt-BR em NFC
   (o normal) codifica igual; acento combinante (NFD) cai nas
   peças de byte e o decode devolve os mesmos bytes.
3. **Template `[INST]` é unificado**: sistema dobrado na primeira
   instrução. Não é o `<<SYS>>` oficial do Llama 2-Chat nem o
   template com ferramentas do Mistral v0.3 (`[TOOL_CALLS]` só é
   reconhecido como token especial). `add_eos_token` é lido pelo
   gerador mas o engine não anexa EOS ao prompt (para no EOS da
   geração, como nos outros templates).
4. **Fronteira de chunk**: o engine codifica sistema/usuário/turnos
   em chamadas separadas; cada segmento ganha prefixo dummy como o
   SentencePiece codificaria aquele pedaço sozinho. É a mesma
   aproximação que o BPE já fazia entre chunks — o turno vivo vai
   exato no formato `[INST]`, mas um encode do prompt inteiro de
   uma vez poderia diferir em um `▁` nas junções.
5. **Decode de texto inteiro** codificado do zero mostra um espaço
   a mais no começo (prefixo dummy). É deliberado: tirar o espaço
   quebraria o streaming token a token (toda palavra perderia o
   espaço). O `validate` já desconta isso na comparação.
6. Só o loader compartilhado qwen2/llama aceita SPM. Os backends
   qwen3/lfm2/lfm3/gpt2 continuam assumindo BPE, e famílias sem
   backend (Gemma etc., que também usam SentencePiece) continuam
   sem backend — tokenizer sozinho não destrava arquitetura nova.
   MoE (Mixtral) e YaRN seguem recusados no load.

## Como integrar (quando o Sergio aprovar)

```bash
cd ~/workspace/luna-separacao/trabalho-beta
git apply ~/workspace/luna-separacao/frentes-motor/sentencepiece.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
cmake --build build -j4
./build/luna_testes
python3 tools/gerar_gguf_llama_teste.py --spm --saida /tmp/llama-spm.gguf
./build/luna validate /tmp/llama-spm.gguf
./build/luna tokenize /tmp/llama-spm.gguf "olá mundo"
```

No Termux do Sergio, um comando por bloco, igual ao resto do
projeto. Promoção ao original só com checklist + aprovação dele,
como sempre.
