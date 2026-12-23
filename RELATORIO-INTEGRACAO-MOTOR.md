# Integração das 6 frentes do motor — Luna.cpp-beta (2026-12-23)

Árvore: `~/workspace/luna-separacao/trabalho-beta/`. Frentes isoladas em
`~/workspace/luna-separacao/frentes-motor/{perf-decode,sentencepiece,iq1,kv,serve,grammar}`.
**Nada publicado no GitHub; o original `seekcontato/Luna.cpp` não foi tocado.**
Backup pré-integração da árvore (sem `build/`/`.git`): `/tmp/luna-backup-pre-integracao`.

## Método

Merge 3-way arquivo a arquivo (`git merge-file`: integrado × base × frente),
na ordem iq1 → perf-decode → kv → sentencepiece → grammar → serve.
43 arquivos diferem da base pré-integração. Só 2 conflitos reais, ambos
aditivos e resolvidos mantendo os dois lados:

1. `src/main.cpp` — campos de `Opts` (grammar: `json`/`grammar_file`;
   serve: `pasta_explicita`/`agente`/`host`) unidos; comentário do
   `usage()` mantido.
2. `tests/teste_unidade.cpp` — `teste_kv_cache` e
   `teste_api_openai_e_serve` appendados no mesmo ponto; ambos mantidos
   (fechamento de chave do kv restaurado). Auditoria: 100% das linhas
   novas de teste das 6 frentes estão presentes no arquivo integrado.

Sobreposições que o merge resolveu sozinho: `engine.cpp`/`main.cpp`
(sentencepiece+grammar+serve), `engine.h` (grammar+serve),
`qwen2_backend.cpp` (perf+sentencepiece), `qwen3_backend.cpp` (perf+kv),
`README.md` (iq1+sentencepiece), testes (todas).

## Bug do usage() — resolvido

Preexistente na base: 22 `%s` no texto para 20 argumentos (linhas
families/gpu liam lixo da pilha — UB, `-Wformat`). Grammar e serve
corrigiram cada um na sua cópia; no integrado conferido por contagem:
**22 `%s` = 22 argumentos `p`**, e `luna --help` imprime o uso completo
com as linhas novas (`--json|--grammar`, `serve --host/--agente`).

## O que entrou (detalhe nos relatórios de cada frente, copiados para a árvore)

- **perf-decode** (`RELATORIO-PERF-DECODE.md`): `matvec_fused_q8` — QKV e
  gate/up do decode com 1 quantização + 1 `parallel_for`, bit a bit igual
  ao separado; qwen2/llama, qwen3 (B=1), lfm2, lfm3; `LUNA_NO_FUSE=1` desliga.
- **sentencepiece** (`RELATORIO-SENTENCEPIECE.md`): tokenizer SPM
  (Llama 2/Mistral) no backend `llama`, com scores obrigatórios.
- **iq1** (`RELATORIO-QUANT-IQ1.md`): dequant IQ1_S/IQ1_M (codebooks
  verificados por `tools/verificar_codebooks_iq.py`).
- **kv** (`RELATORIO-KV.md`): `KvCache` compartilhado (f16 padrão,
  blocos sob demanda, persistência/rollback), ligado no qwen3.
- **serve** (`RELATORIO-FRENTE-SERVE.md` + `SERVE-API.md`): API `/v1`
  estilo OpenAI (`api_openai.h/.cpp`), agente por rede só-leitura com
  chave obrigatória, padrão 127.0.0.1.
- **grammar** (`RELATORIO-GRAMMAR.md` + `GRAMMAR.md` + `exemplos-grammar/`):
  GBNF simples + `--json` restringindo o sampling.

## Build e testes (VM, não A32)

- `cmake -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON` + build
  completo: **OK**, sem erro (CMake não precisou mudar — glob de `src/`).
- `./build/luna_testes` (uma execução, sozinha): **2127 checks ok,
  0 falhas, exit 0**, "todos os testes passaram".
- Baseline pré-frentes: 1782. Individuais: perf 1790, sentencepiece 1854,
  iq1 1804, kv 1872, grammar 1872, serve 1896 **com** mini-GPT de teste
  (1847 sem). No integrado rodou **sem** `models/mini-gpt-teste.gguf` e
  sem Qwen2.5-0.5B: `teste_httpserver` legado e embed real foram pulados
  (declarado na saída) — é isso que explica 2127 em vez da soma ingênua
  dos deltas (~2178); nenhum teste das frentes ficou de fora (auditoria
  de linhas acima).

## Limites honestos

- **VM ≠ A32**: nada aqui foi medido no Galaxy A32. Ganho de decode da
  fusão é direção consistente em microbench intercalado na VM saturada,
  inconclusivo ponta-a-ponta; custo da máscara de gramática e do KV f16
  no Helio G80 são estimativa, não medição.
- **Modelo real**: perf foi conferido bit a bit com Qwen2.5-0.5B na
  frente isolada; grammar/serve/sentencepiece/iq1 foram provados com
  GGUF sintético/unitários — formato e protocolo certos ≠ modelo pequeno
  respondendo bem (JSON válido pode estar errado; tool calling do 0.5B
  não medido). KV ligado só no qwen3 nesta fatia.
- Serve: stream bufferizado, 1 geração por vez, sem TLS/cancelamento.
  Gramática: só CLI (sem `response_format` no serve ainda), sem lazy
  grammar.
- Publicação/promoção: decisão do Sergio, após checklist no A32.
  Esta integração ficou só na árvore local `trabalho-beta`.
