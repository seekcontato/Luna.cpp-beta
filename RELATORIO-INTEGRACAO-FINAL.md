# Integração final das 12 frentes — Luna.cpp-beta (local, NÃO publicado)

Data: 23/12/2026 (manhã). Árvore: `trabalho-beta/` (snapshot da beta
publicada `dc28439e`, HEAD git local `390c580` com árvore suja, como
esperado — nenhum checkout/reset/clean foi feito). **Nada foi
publicado, o repo original `seekcontato/Luna.cpp` não foi tocado e
nenhum trabalho foi apagado** (backup pré-integração em
`../backup-integracao-final/`). Servidor de teste esquecido na porta
18099: não havia nenhum rodando no início; o servidor de verificação
desta integração foi encerrado ao fim.

## O que entrou (por prioridade)

### 1. Segurança ALTA — rotas legadas e sandbox
- `/api/*` legadas (models/identity/history/generate/model/reset/save)
  **sem CORS `*`** em nenhuma resposta (inclusive stream chunked e
  OPTIONS). Com chave configurada (`LUNA_SERVE_API_KEY`) **ou** agente
  ligado: `auth_ok` + Host permitido obrigatórios — save/model/reset/
  generate/history nunca respondem sem chave nesse modo. A página web
  guarda a chave no navegador e pede uma vez no 401.
- Sem chave (uso local): escrita exige `Content-Type: application/json`
  (força preflight, que sem CORS falha — mata o simple-request
  `text/plain` que gravava arquivo) e `Origin`, quando presente, tem
  que ser a mesma origem com host IP/localhost (mata CSRF e DNS
  rebinding sem quebrar a página por IP na rede local).
- Parser JSON da API: teto de **65.536 nós** + teto de 4.096 membros
  por objeto (a amplificação de 300 mil chaves/4,6 s morre cedo).
- Agente: hardlink recusado em `ler` e `buscar` (patch do fuzz);
  denylist ampliada: `api_key`, `apikey`, `chave`, `auth` (como
  componente, sem bloquear `author.txt`), `cookie`, `bearer`,
  `privad*`, `.p12`, `.pfx`, `credencia*`, `passwd` — além do que já
  existia. Nome sensível não lê, não lista, não busca.
- `erro_pasta_agente` recusa `/etc`, `/proc`, `/sys`, `/dev` (e
  subpastas), ancestral da home (`/home` etc.), home inteira e pasta
  oculta/sensível (`~/.ssh`).

### 2. Fuzz — os 4 patches aplicados
Whisper SIGFPE (`n_*_head=0`) e `vocab.reserve` sem teto; GGUF overflow
de `n_bytes`/truncamento de `dims[0]`/bool cru; grammar teto de 128
parênteses; agente hardlink+denylist. Repros conferidos no binário
integrado: todos recusados com motivo, sem crash.

### 3. Whisper — `whisper-melhorias.patch` aplicado
`no_speech` antes de gerar texto + portão de energia (silêncio não
vira `[MÚSICA DE FUNDO]`), `--idioma auto` de verdade, `--beam N`,
temperature fallback, métricas no JSON. Conferido com o modelo real
na VM: silêncio de 3 s → texto vazio; fala pt com `--idioma auto` →
`pt` 0,999, frase exata. Suíte de transcrição **64/64**.

### 4. TTS — fonemizador + chunking
`fonemas_piper.{cpp,h}` substituídos pelos de `tts-qualidade/depois/`
(recall medido pela frente: 65,0% → 73,3%; "Sergio" com e aberto),
`trechos_fala.{h,cpp}` novos e laço de trechos em
`SintetizadorNeural::sintetizar` com pausa entre frases e
`pos_processar_fala` uma vez no áudio inteiro. O ramo onnxruntime foi
conferido com compilação syntax-only (build da VM é sem a flag);
síntese neural ponta a ponta com chunking **não** foi executada aqui.

### 5. Perf — `quantize-neon.patch` aplicado
`quantize_q8` NEON bit-idêntico ao escalar, só sob `__aarch64__`;
x86/VM intacto. Ganho no A32 **não medido** (NEON não executou aqui).

### 6. Agente — parser tolerante (sem roteador)
Nome puro `listar`/`hora`/`notas`, tag sem `<`
(`ferramenta:listar:</ferramenta>`), tag sem fechar, espaços na tag,
forma curta case-insensitive (`Ler:nota.txt`), `ler "nota.txt"` sem
dois-pontos dentro da tag, nome validado contra a lista conhecida
(inventado = "não achou"), argumento limpo (aspas/`./`). Guarda
anti-falso-positivo: `hora de dormir` continua conversa. **Roteador
determinístico NÃO entrou** — exige bateria held-out e decisão do
Sergio (a frente mediu 76/76 na bateria que ela mesma escreveu: teto
otimista, não desempenho real).

### 7. Pipeline
`--dir` (e pasta do manifesto/saída) criado no início, inclusive no
caminho de erro; `--stub` não contamina mais o áudio quando a resposta
veio de modelo real/manual (formante em vez de tons); entrada avisa na
hora JPEG progressivo/WebP/corrompido em pt-BR com a saída ("converta
pra PNG ou JPEG baseline") e, na rota real de visão, para antes de
carregar o modelo; manifesto registra `modelo` por etapa e o
`fnv1a64` da imagem de entrada.

### 8. Docs
`docs/GUIA-TERMUX.md` e `docs/CHECKLIST.md` copiados pra árvore;
`--help` do `transcrever` corrigido (dizia "SEM backend STT" com o
Whisper real) + comentários velhos equivalentes.

### 9. Tempo real — ferramenta experimental rotulada
`ferramentas/tempo-real/` com `coordenador.py`, `testes.py` (10/10 na
VM), `COMANDOS-A32.md` e README declarando: **não é tempo real
fluido**, mock declarado, microfone real não ligado, estimativa de
~5–15 s até o 1º áudio no A32 sem medição no aparelho.

## O que ficou fora e por quê
- **KV persistente**: não ligado (decisão do Sergio pendente, opção
  A/B na proposta da frente `kv-persistencia`).
- **Roteador determinístico do agente**: fora até bateria held-out +
  decisão do Sergio.
- **Bench vs llama.cpp**: nenhum número inventado; a frente
  `bench-llama` tem o roteiro, o número que vale é o do A32.
- **Publicação**: nada subiu; a rodada espera o sim do Sergio.
- Itens menores das frentes não integrados: `--tts-neural` no
  pipeline, normalização de pico do TTS externo, exemplos novos no
  prompt do agente e lista de arquivos no contexto (propostas da
  frente de confiabilidade, ganho não medido), tetos de
  `ler_wav`/`reamostrar` (achado baixo do fuzz, sem repro de OOM).

## Build e testes (VM, suítes uma por vez)
Build Release com testes, sem onnxruntime: **ok**.
- `luna_testes` (unidade): **2273 checks ok, todos passaram** (com o
  mini-GGUF de teste gerado localmente p/ exercitar o HTTP; sem ele
  são 2215 e o teste HTTP é pulado — antes da integração eram 2181).
  Inclui testes novos de parser tolerante, denylist, hardlink, pasta
  do agente, CSRF/CORS.
- `luna_testes_transcricao`: **64/64**.
- `luna_testes_tts`: **42/42**. `luna_testes_tts_backend`: **65/65**
  (62 de antes + 3 de chunking; a frase de prova do "Sergio" foi
  atualizada pro IPA novo medido).
- `luna_testes_pipeline`: **16/16**.
- `ferramentas/tempo-real/testes.py`: **10/10**.
- Verificação manual do serve com chave (porta 18099, encerrado
  depois): history/save sem chave → **401**; com chave → 200; Host
  `evil.example` → **403**; sem header CORS; arquivo `pwned.txt` não
  gravado.
- Nenhum item precisou ser revertido: patches aplicaram limpos
  (whisper-melhorias com offset de linhas após o patch do fuzz, sem
  conflito).

## Limites honestos
- **VM ≠ A32**: nada aqui foi medido no Galaxy A32/Termux (Clang,
  NEON, tempos, RAM). O quantize NEON e o chunking neural são os
  dois caminhos que só o aparelho confirma.
- Build da VM sem onnxruntime: Piper neural com chunking compilou
  (syntax-only) mas não sintetizou nesta integração.
- Visão real do pipeline continua sem prova (sem LFM+mmproj na VM).
- Sem chave configurada, o serve continua confiando na rede local
  (cliente sem `Origin`, ex. curl, passa): a proteção é contra
  site malicioso no navegador, não contra quem já está na rede.
  Com agente ou exposição maior: chave obrigatória, como já era.

## Decisões pendentes pro Sergio
1. **Publicar esta rodada no Luna.cpp-beta?** (nada subiu ainda)
2. **KV persistente**: opção A ou B da proposta, ou continuar sem.
3. **Roteador do agente**: montar bateria held-out e decidir, ou
   seguir só com parser tolerante + modelo.
4. **Versão**: 1.9.0 (salto de capacidade, com nota de que não é o
   cérebro 1.9.0-beta antigo) ou 1.8.6 conservador — hoje o beta
   ainda anuncia 1.8.5, igual à estável.
5. Testar no A32 (checklist em `docs/CHECKLIST.md`): build Clang,
   suítes, Whisper no silêncio/voz dele, Piper com texto longo,
   bench de decode antes/depois do quantize NEON.
