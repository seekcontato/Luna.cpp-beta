# Frente KV cache — F16 / persistência / rollback (fatia segura)

Cópia isolada de `trabalho-beta` em `frentes-motor/kv/`. **Nada publicado,
original e árvore principal intocados** (diff confere: só os arquivos abaixo).
Base: desenho já existente em `frentes/kv-f16/DESENHO.md` (fase 1).

## O que foi implementado

1. **`include/luna/kv_cache.h` (novo)** — componente compartilhado `KvCache`,
   extraído do Qwen3Backend: blocos de 128 posições sob demanda, f16 padrão /
   f32 com `LUNA_KV_F16=0`, layout idêntico ao anterior
   `[bloco][camada][K|V][slot][kv_dim]`, mesma conversão escalar de `gguf.h`.
   - `init()` valida dims/overflow/teto de bytes (2 GiB padrão) e recusa com
     motivo — generaliza a guarda que só o gpt2 tinha.
   - Parse explícito do env: **só `"0"` desliga** (o `atoi()==0` antigo fazia
     `LUNA_KV_F16=abc` desligar sem querer).
   - `store`/`load_head` com checagem de limites; leitura fora do alocado
     devolve zeros + `false`, nunca lixo.
   - **Rollback**: `rollback_to(pos)` volta a marca d'água sem zerar nem
     liberar blocos (prefixo reutilizável, sufixo sobrescrito — atenção
     causal). `release()` libera de verdade (pressão de memória).
   - **Snapshot em memória**: `snapshot()`/`restore()` voltam a um estado
     mesmo depois de sobrescrever posições.
   - **Persistência**: formato `LKV1` (magic/versão/endian/dims/modo/n_pos +
     impressão digital do modelo fornecida por quem chama + payload só das
     posições válidas + CRC32). `deserialize` recusa — **sem tocar no cache** —
     magic/versão/endian errados, dims ou modo f16 diferentes, fingerprint
     diferente, tamanho exato errado ou CRC quebrado. `save_file` grava via
     temporário + rename; `load_file` tem teto de leitura.
2. **Migração do qwen3** (`qwen3.h`, `qwen3_backend.cpp`): troca mecânica pro
   componente; `reset()` vira `rollback_to(0)`. Mesmo layout/conversão →
   nenhum número do qwen3 muda. Os outros 4 backends (qwen2/gpt2/lfm2/lfm3,
   f32 alocação cheia) **não** foram migrados — fases próprias do desenho,
   cada uma medida (qwen2 exige agrupar atenção por cabeça de KV antes).
3. **Testes** (`tests/teste_unidade.cpp::teste_kv_cache`, ~77 CHECA novos):
   parse do env, init inválido/overflow/teto, f32 exato, fronteira de bloco
   127/128/129, isolamento camada/K×V/cabeça, f16 (metade dos bytes, erro
   máx. medido 0,00275 em valores até ~13, subnormal sobrevive), rollback
   (prefixo intacto, sufixo novo, inválido recusado, persistência só do
   válido), snapshot/restore após sobrescrita, roundtrip bit a bit em outra
   instância, recusas (CRC/truncado/dims/modo/fingerprint) com destino
   intacto, arquivo corrompido recusado, `release()` + reuso.
4. **`tools/bench_kv_cache.cpp`** — medição reproduzível (dims tipo
   Qwen3-0.6B: 28 camadas, kv_dim 1024, ctx 2048).

## Medição (VM compartilhada e disputada por outras frentes — NÃO é número do A32)

Suíte inteira: **1872 ok, 0 falhas** (`./build/luna_testes`, exit 0).

| Medida (serial, 1 thread) | f16 | f32 |
|---|---|---|
| Alocado no teto (2048 pos) | **224 MiB** | 448 MiB |
| Conversa de 300 tokens (cap 384) | **42 MiB** | 84 MiB |
| Store 1 token (28 camadas K+V) | 0,100 ms | 0,004 ms |
| Leitura decode ctx 128 (só KV) | ~17–94 ms* | ~1,8 ms |
| Leitura decode ctx 2048 (só KV) | ~595–610 ms | ~30–116 ms* |
| Serialize teto | ~2,9 s (234.881.069 B) | ~5,1 s (469.762.093 B) |
| Restore teto | ~2,4 s | ~5,3 s |
| Rollback (marca) | ~0,05 ms c/ 1 store/camada p/ repor | ~0,003 ms idem |

\* variação entre duas rodadas = contenção da VM; tratar como ordem de
grandeza. Leitura honesta: neste padrão serial cabeça-a-cabeça a conversão
f16→f32 escalar custa bem mais que o memcpy f32 — é o risco que o DESENHO
já apontava (§2.2/§3). Isso **não é regressão desta fatia**: o qwen3 já
rodava f16 por padrão com exatamente este código; a fatia só extraiu. No
decode real a atenção é paralela e o matmul domina, mas o ganho de f16 é
**RAM** (metade), não velocidade garantida — conversão vetorizada NEON
(fcvtn) é a frente que atacaria isso, se o A32 mostrar gargalo.
Serialize/restore de segundos no teto = CRC32 escalar + cópia de centenas
de MiB; é caminho frio (persistência), e em conversa curta escala linear
(300 tokens ≈ 1/7 do teto).

## Limites honestos / o que NÃO foi feito

- **Persistência não está ligada no engine.** Hoje a conversa vive só em
  memória ("nada persiste entre reinícios", httpserver/engine). Ligar
  save/load de KV em disco muda essa promessa de privacidade — decisão do
  Sergio, não desta fatia. A mecânica está pronta e testada no componente.
- Rollback/snapshot idem: mecânica pronta, nenhum chamador novo no engine
  (só o `reset()` do qwen3 usando `rollback_to(0)`, comportamento igual).
  Ramificações continuam recompondo a janela por reprocessamento.
- Snapshot/persistência só são válidos **entre forwards** (todas as camadas
  escritas até a marca); documentado no header.
- Formato assume little-endian (x86/ARM do A32 ok); marcador de endian
  recusa arquivo de outra ordem em vez de ler lixo.
- Sem modelo real nesta frente: equivalência do qwen3 é por construção
  (mesmo layout/conversão) + suíte verde, não por greedy f16×f32 num GGUF.
  Isso continua exigido antes de migrar qwen2/gpt2/lfm (DESENHO §5).
- Ajuda do `main.cpp` continua anunciando `LUNA_KV_F16` como global,
  mas só o qwen3 lê — verdade só depois das próximas fases.

## Próximos passos sugeridos (ordem do DESENHO)

1. qwen2 + agrupamento GQA por cabeça de KV (maior impacto no A32; 48→24 MiB
   no teto, ~4,5 MiB em conversa de 300 tokens com sob demanda).
2. gpt2 (MHA, simples). 3. lfm2 (+`n_attn`/`kv_idx`, reset sem zerar).
4. lfm3. Cada fase: suíte verde + greedy f16×f32 + bench no A32.
5. Decisão do Sergio: ligar persistência de KV/conversa em disco ou manter
   só em memória?
