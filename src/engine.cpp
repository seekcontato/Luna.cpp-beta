#include <map>
#include "luna/engine.h"
#include "luna/gpu.h"
#include "luna/sysinfo.h"
#include "luna/quant.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace luna {

// ===========================================================================
// Identidade
// ===========================================================================
ModelIdentity make_identity(GgufFile& g, const IArchBackend& b, const std::string& path) {
    ModelIdentity id;
    id.file = std::filesystem::path(path).stem().string();
    id.arch = g.arch();
    id.name = g.get_str("general.name", "");
    if (id.name.empty()) id.name = id.file;

    std::array<uint64_t, 64> by_type{};
    uint64_t total = 0;
    for (auto& t : g.tensors()) {
        total += t.n_elements;
        if ((int)t.type < 64) by_type[(int)t.type] += t.n_elements;
    }
    // Alguns GGUF guardam a matriz de embeddings duas vezes (token_embd e output)
    // mesmo quando ela é compartilhada. Se os bytes forem idênticos, conta uma vez.
    {
        const TensorInfo *te = nullptr, *ow = nullptr;
        for (auto& t : g.tensors()) {
            if (t.name == "token_embd.weight") te = &t;
            else if (t.name == "output.weight") ow = &t;
        }
        if (te && ow && te->type == ow->type && te->n_elements == ow->n_elements && te->data && ow->data) {
            size_t rb = ggml_row_bytes(te->type, (int)te->n_elements);
            if (std::memcmp(te->data, ow->data, std::min<size_t>(rb, 1u << 20)) == 0) {
                total -= ow->n_elements;
                if ((int)ow->type < 64) by_type[(int)ow->type] -= ow->n_elements;
            }
        }
    }
    id.params = (double)total;
    id.size_label = g.get_str("general.size_label", "");
    int best = 0;
    for (int i = 1; i < 64; ++i) if (by_type[i] > by_type[best]) best = i;
    id.quant = ggml_type_name((GgmlType)best);

    id.ctx_train = (int)g.get_int(g.arch() + ".context_length", 0);
    id.ctx_max = b.max_seq_len();
    id.vocab = b.vocab_size();
    return id;
}

static std::string params_str(double p) {
    char buf[32];
    if (p >= 1e9) std::snprintf(buf, sizeof(buf), "%.1fB", p / 1e9);
    else          std::snprintf(buf, sizeof(buf), "%.0fM", p / 1e6);
    return buf;
}

int context_budget(const ChatState& S) {
    int mx = S.backend ? S.backend->max_seq_len() : 512;
    int b = S.ctx_budget > 0 ? S.ctx_budget : 2048;
    int r = std::min(b, mx);
    // Antes: std::max(64, std::min(b, mx)) — com um modelo de ctx 32
    // (ou 128, como o MiniGPT, com --ctx pequeno) o orçamento voltava
    // MAIOR que o limite do modelo e o forward escrevia fora do KV cache.
    if (mx < 16) return mx;
    return std::max(16, r);
}

std::string identity_report(const ChatState& S) {
    const ModelIdentity& d = S.identity;
    char buf[512];
    std::string o;
    auto line = [&](const char* k, const std::string& v) {
        std::snprintf(buf, sizeof(buf), "  %-12s: %s\n", k, v.c_str());
        o += buf;
    };
    line("nome", d.name);
    line("arquivo", d.file);
    line("arquitetura", d.arch);
    line("parametros", d.size_label.empty() ? "~" + params_str(d.params)
                                            : d.size_label + " (rotulo do arquivo; " + params_str(d.params) + " de valores guardados)");
    line("quantizacao", d.quant);
    std::string ctx = "janela ativa " + std::to_string(S.backend ? context_budget(S) : 0) + " tokens (limite do KV cache: " + std::to_string(d.ctx_max) + ")";
    if (d.ctx_train > 0) ctx += "; treinado p/ " + std::to_string(d.ctx_train);
    line("contexto", ctx);
    line("vocabulario", std::to_string(d.vocab) + " tokens");
    std::string conv = std::to_string(S.history.size()) + " turnos (só em memória";
    if (S.branch > 1) conv += ", ramificação " + std::to_string(S.branch);
    conv += ")";
    line("conversa", conv);
    return o;
}

bool load_model_smart(ChatState& S, const std::string& path, bool verbose) {
    S.model_path = path;
    S.prefixo_valido = false;  // outro modelo = outro KV/tokenizer

    // Outro modelo = outros pesos na GPU: limpa o cache de pesos da GPU
    // (1.6.0). Sem isso, um tensor novo no mesmo endereço de mmap poderia
    // reutilizar um buffer de GPU com o conteúdo do modelo antigo.
    gpu_cache_clear();

    {   // RAM antes de mapear o arquivo
        std::error_code ec;
        uint64_t file_mb = (uint64_t)std::filesystem::file_size(path, ec) / (1024 * 1024);
        if (!ec) {
            MemInfo mem = get_mem_info();
            if (mem.ok) {
                char fbuf[32], abuf[32], tbuf[32];
                format_mb_cstr(file_mb, fbuf, sizeof(fbuf));
                format_mb_cstr(mem.available_mb, abuf, sizeof(abuf));
                format_mb_cstr(mem.total_mb, tbuf, sizeof(tbuf));
                if (verbose) std::fprintf(stderr, "[mem] modelo: %s | RAM livre: %s de %s\n", fbuf, abuf, tbuf);
                if (file_mb + 300 > mem.available_mb)
                    std::fprintf(stderr, "[mem] AVISO: modelo (%s) e RAM livre (%s) estao apertados -- "
                                         "pode ficar lento (swap) ou falhar ao carregar.\n", fbuf, abuf);
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    if (verbose) std::fprintf(stderr, "Carregando %s...\n", path.c_str());

    if (!S.gguf.load(path)) {
        std::fprintf(stderr, "falha ao carregar '%s' (arquivo corrompido ou nao e GGUF valido)\n", path.c_str());
        return false;
    }
    {
        // Formato sem dequantização: o matmul devolveria zeros e o modelo
        // "rodaria" gerando lixo sem avisar. Tipos reconhecidos mas sem
        // suporte (IQ com grade, variantes de GPU, removidos) são
        // recusados aqui com o motivo em pt-BR.
        std::map<uint32_t, int> bad;
        for (const auto& t : S.gguf.tensors())
            if (!get_dequant(t.type)) bad[(uint32_t)t.type]++;
        if (!bad.empty()) {
            std::fprintf(stderr, "este modelo usa formato(s) de quantizacao sem suporte no luna:\n");
            for (auto& kv : bad) {
                GgmlType t = (GgmlType)kv.first;
                std::fprintf(stderr, "  %s em %d tensor(es)", ggml_type_name(t), kv.second);
                const char* motivo = ggml_type_unsupported_reason(t);
                if (motivo) std::fprintf(stderr, " -- %s", motivo);
                std::fprintf(stderr, "\n");
            }
            std::fprintf(stderr, "suportados: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K "
                                 "Q1_0 Q2_0 IQ4_NL IQ4_XS TQ1_0 TQ2_0 MXFP4 NVFP4 F8_E4M3 I8 I16 I32 I64 F64. "
                                 "Baixe esse modelo em Q4_K_M ou Q8_0.\n");
            return false;
        }
    }
    S.backend = create_backend(S.gguf.arch());
    if (!S.backend) {
        std::string msg = arch_support_message(S.gguf.arch());
        std::fprintf(stderr, "arquitetura '%s' nao suportada neste build\n",
                     S.gguf.arch().c_str());
        if (!msg.empty()) std::fprintf(stderr, "%s\n", msg.c_str());
        return false;
    }
    if (!S.backend->load(S.gguf)) {
        std::fprintf(stderr, "backend '%s' falhou ao carregar os pesos\n", S.gguf.arch().c_str());
        return false;
    }
    S.identity = make_identity(S.gguf, *S.backend, path);
    if (S.backend->vocab_size() <= 0 || S.backend->max_seq_len() <= 0 || !S.backend->logits()) {
        std::fprintf(stderr, "backend '%s' carregou, mas com vocab/contexto invalido (vocab=%d ctx=%d)\n",
                     S.gguf.arch().c_str(), S.backend->vocab_size(), S.backend->max_seq_len());
        return false;
    }
    if (verbose) {
        double tl = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "modelo pronto em %.1fs: %s (%s, ~%s, %s)\n", tl,
                     S.identity.name.c_str(), S.identity.arch.c_str(),
                     params_str(S.identity.params).c_str(), S.identity.quant.c_str());
    }
    return true;
}

// ===========================================================================
// Prompt
// ===========================================================================

// Tamanho do lote de prefill: quantos tokens são processados de uma vez.
// 1 = comportamento antigo (um token por vez). Padrão: 32; prefill
// grande (>= 128 tokens, ex.: retomada de galho / janela recomposta)
// usa 64 quando o backend aguenta (MAX_BATCH dos backends em lote é
// 64, buffers dimensionados por ele) — cada peso é lido da RAM uma
// vez por lote, então lote maior amortiza a leitura onde ela domina.
// LUNA_BATCH força um valor (teto 64); LUNA_BATCH=1 volta ao antigo.
static int prefill_batch(int total = 0) {
    static int forcado = -2;  // -2 = sem LUNA_BATCH; senão o valor pedido
    if (forcado == -2) {
        const char* e = std::getenv("LUNA_BATCH");
        forcado = (e && *e) ? std::atoi(e) : -1;
        if (forcado > 64) forcado = 64;   // = MAX_BATCH dos backends
        if (forcado == 0) forcado = 1;
    }
    if (forcado > 0) return forcado;
    return total >= 128 ? 64 : 32;
}

// Processa tokens[start..end) em lotes. Com lote > 1, os pesos do modelo são
// lidos da RAM uma vez por lote em vez de uma vez por token.
static void prefill(ChatState& S, const std::vector<int32_t>& toks, int start, int end) {
    // Sem este teto, rebuild_context com prompt de sistema maior que a
    // janela mandava forward() para posições além do KV cache (o backend
    // ignorava uma a uma, enchendo o stderr de avisos, e a geração saía
    // com logits velhos — 0 tokens gerados).
    const int limite = S.backend ? S.backend->max_seq_len() : 0;
    if (end > limite) end = limite;
    if (start >= end) return;
    const int batch = prefill_batch(end - start);
    int pos = start;
    if (batch <= 1) {
        for (int i = start; i < end; ++i) S.backend->forward(toks[i], pos++);
        return;
    }
    for (int i = start; i < end; i += batch) {
        const int n = std::min(batch, end - i);
        S.backend->forward_batch(toks.data() + i, n, pos);
        pos += n;
    }
}

// O prompt de sistema é reprocessado a CADA início de conversa — logo, cada
// token dele é latência. O padrão é UM SÓ para todos os modelos (1.8.5): não
// menciona o luna nem o nome do modelo. LUNA_SYS_PROMPT=full traz o universal
// + os detalhes do modelo, e LUNA_SYS_PROMPT="texto" usa um prompt próprio.
static const char* kSysPromptUniversal =
    "Você é um assistente pessoal rodando localmente neste aparelho. "
    "Responda em português, de forma breve e direta, chamando o usuário de Senhor.";

static bool is_gpt2_model(const ChatState& S) {
    return arch_family(S.identity.arch) == "gpt2";
}

static std::string sys_text(const ChatState& S) {
    const ModelIdentity& d = S.identity;
    const char* custom = std::getenv("LUNA_SYS_PROMPT");
    const std::string sz = d.size_label.empty() ? "~" + params_str(d.params) : d.size_label;
    std::string body;
    if (custom && *custom) {
        if (std::strcmp(custom, "full") == 0) {
            body = std::string(kSysPromptUniversal) + " Você é o modelo " + d.name +
                   " (" + d.arch + ", " + sz + ", " + d.quant + ").";
        } else {
            body = custom;
        }
    } else {
        body = kSysPromptUniversal;
    }
    if (S.cerebro_estado) body += " " + cerebro::sinal_sistema(*S.cerebro_estado);
    // GPT-2 (ex: MiniGPT) não tem tokens <|im_start|>/<|im_end|>: eles
    // virariam pedaços de BPE / seriam descartados e comeriam o contexto
    // curto (128 tokens) à toa. Usa texto puro, que o tokenizer por
    // caractere codifica 1:1.
    // Contexto curto (<= 256): o prompt de sistema completo tem ~180
    // caracteres — num tokenizer por caractere isso já é mais que a
    // janela inteira. Usa a versão curta (~40 tokens) e deixa espaço
    // para a pergunta e para a resposta.
    if (is_gpt2_model(S) && context_budget(S) <= 128) return "";
    if (is_gpt2_model(S) && context_budget(S) <= 256)
        return "Voce e " + d.name + ". Responda em portugues, de forma breve.\n\n";
    if (is_gpt2_model(S)) return body + "\n\n";
    std::string t = S.backend->chat_template();
    std::string pre = (t == "lfm2" || t == "lfm3") ? "<|startoftext|>" : "";
    return pre + "<|im_start|>system\n" + body + "<|im_end|>\n";
}

// Texto do prompt de sistema (ver sys_text) — exposto para os testes.
std::string system_prompt_text(const ChatState& S) { return sys_text(S); }

// Qwen3 "pensa" por padrão. Desligar = abrir a resposta com um bloco <think> vazio,
// que é o que o template oficial faz com enable_thinking=false.
static bool empty_think_needed(const ChatState& S) {
    return !S.think && arch_family(S.identity.arch) == "qwen3";
}

static std::string user_chunk_for(const ChatState& S, const std::string& user_msg) {
    if (is_gpt2_model(S)) return user_msg;
    std::string c = "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
    if (empty_think_needed(S)) c += "<think>\n\n</think>\n\n";
    return c;
}

static std::string turn_text(const ChatState& S, const Turn& t) {
    if (is_gpt2_model(S)) return t.user + "\n" + t.assistant + "\n";
    return user_chunk_for(S, t.user) + t.assistant + "<|im_end|>\n";
}

// Texto do resumo herdado que entra na janela (como bloco de sistema,
// logo depois do prompt de sistema). Vazio quando não há resumo.
// É contexto interno: nunca aparece no histórico exibido.
static std::string branch_block_text(const ChatState& S,
                                     const std::string& resumo) {
    if (resumo.empty()) return "";
    if (is_gpt2_model(S)) return "[Resumo da conversa anterior: " + resumo + "]\n";
    return "<|im_start|>system\nResumo da conversa anterior: " + resumo + "\n<|im_end|>\n";
}
static std::string branch_block_text(const ChatState& S) {
    return branch_block_text(S, S.branch_summary);
}

// Tira o raciocínio (<think>...</think>) do que vai pro histórico.
static std::string strip_think(const std::string& s) {
    std::string o = s;
    for (;;) {
        size_t a = o.find("<think>");
        if (a == std::string::npos) break;
        size_t b = o.find("</think>", a);
        if (b == std::string::npos) { o.erase(a); break; }   // pensamento cortado no limite de tokens
        o.erase(a, b + 8 - a);
    }
    size_t i = 0;
    while (i < o.size() && (o[i] == '\n' || o[i] == ' ')) ++i;
    return o.substr(i);
}

// Quantos bytes do começo de `s` formam UTF-8 completo (o resto é um caractere cortado).
static size_t utf8_complete_prefix(const std::string& s) {
    size_t n = s.size(), i = n;
    for (int back = 0; i > 0 && back < 4; ++back) {
        --i;
        unsigned char c = (unsigned char)s[i];
        if ((c & 0xC0) != 0x80) {
            size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            return (n - i >= need) ? n : i;
        }
    }
    return n;
}

// Versão segura pra LOG: um token pode ser só um pedaço de um emoji (o modelo
// emite os 4 bytes do emoji em tokens separados). Imprimir esse byte cru faz o
// terminal mostrar "" — o texto que vai pro usuário continua correto
// (a saída de verdade espera o caractere ficar completo), mas o log fica
// feio. Aqui os bytes incompletos viram '?'.
static std::string utf8_safe(const std::string& s) {
    std::string o;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        int len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        bool ok = len > 0 && i + (size_t)len <= s.size();
        if (ok)
            for (int k = 1; k < len; ++k)
                if (((unsigned char)s[i + k] & 0xC0) != 0x80) { ok = false; break; }
        if (ok) { o.append(s, i, len); i += (size_t)len; }
        else    { o += '?'; ++i; }
    }
    return o;
}

// ===========================================================================
// Utilitários de texto
// ===========================================================================
static std::string utf8_cut(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t n = max_bytes;
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) --n;
    return s.substr(0, n);
}

// ===========================================================================
// Janela de contexto
// ===========================================================================
static int reserve_for(const ChatState& S, int budget) {
    // Antes: budget/3 + 16 — com budget 128 e max_tokens 200, a reserva
    // era 58 tokens, mais da metade da janela, e sobrava quase nada
    // para o prompt do sistema + a pergunta.
    return std::min(S.max_tokens, budget / 4) + 8;
}

// Reconstrói a janela: system + turnos recentes que cabem (no máximo 40%
// do espaço livre, pra não recompor a cada mensagem), deixando `incoming`
// tokens de folga pra mensagem que vai entrar. O resto sai da janela e é
// esquecido (não há mais memória de longo prazo).
static void rebuild_context(ChatState& S, int incoming, bool verbose) {
    const Tokenizer& tok = S.backend->tokenizer();
    int budget = context_budget(S);
    S.ctx_rebuilds++;

    auto sys_ids = tok.encode(sys_text(S));
    int reserve = reserve_for(S, budget);
    if ((int)sys_ids.size() > budget - reserve) {
        std::fprintf(stderr, "[ctx] aviso: prompt do sistema tem %zu tokens e a janela so tem %d — cortado para caber\n",
                     sys_ids.size(), budget);
        sys_ids.resize(std::max(0, budget - reserve));
    }
    S.sys_tokens = (int)sys_ids.size();
    // O resumo herdado entra na janela junto com o sistema e conta no
    // espaço livre antes dos turnos (se não couber, é cortado — nunca
    // pode estourar a janela nem comer o espaço da resposta).
    auto sum_ids = tok.encode(branch_block_text(S));
    int free_space = budget - S.sys_tokens - reserve;
    // Retomada de galho: teto próprio e bem menor sobre resumo+turnos.
    // A abertura não pode custar a conversa inteira de novo (telefone:
    // 654 tokens / 73,7s antes do primeiro turno). Meta: resumo+turnos
    // <= 224 tokens além do sistema — a conversa continua pelos
    // últimos turnos + resumo curto, e fato/lembrança voltam pelo
    // sinal do cérebro quando a fala pede.
    const bool retomada = S.galho_retomada_pendente;
    constexpr int kRetomadaTokens = 224;   // resumo + turnos, sem o sistema
    constexpr int kRetomadaResumo = 80;    // teto do resumo dentro disso
    if (retomada && (int)sum_ids.size() > kRetomadaResumo)
        sum_ids.resize(kRetomadaResumo);
    if ((int)sum_ids.size() > free_space) sum_ids.resize(std::max(0, free_space));
    free_space -= (int)sum_ids.size();
    int keep_budget = std::max(0, std::min(free_space - incoming, free_space * 2 / 5));
    std::size_t max_turnos = S.history.size();
    if (retomada) {
        // Reserva o espaço do resumo mesmo se ele ainda vai nascer
        // das falas dos turnos cortados pelo teto (abaixo).
        keep_budget = std::min(keep_budget,
                               kRetomadaTokens - kRetomadaResumo);
        max_turnos = cerebro::Ramificacoes::kTurnosRetomada;
    }

    std::vector<std::vector<int32_t>> kept;
    int used = 0;
    size_t from = S.history.size();
    for (size_t i = S.history.size(); i-- > 0;) {
        if (kept.size() >= max_turnos) break;
        auto ids = tok.encode(turn_text(S, S.history[i]));
        if (used + (int)ids.size() > keep_budget) break;
        used += (int)ids.size();
        kept.push_back(std::move(ids));
        from = i;
    }
    if (kept.empty() && retomada && !S.history.empty() && keep_budget >= 32) {
        // Último turno sozinho maior que o teto: entra cortado (fala
        // dele inteira + começo da resposta) em vez de sumir — é o
        // turno que ancora a continuação da conversa.
        auto ids = tok.encode(turn_text(S, S.history.back()));
        ids.resize((std::size_t)keep_budget);
        kept.push_back(std::move(ids));
        from = S.history.size() - 1;
    }
    std::reverse(kept.begin(), kept.end());
    S.active_from = from;
    if (retomada && from > S.branch_from) {
        // Turno cortado pelo teto não some da janela sem deixar
        // rastro: a fala dele entra no resumo curto desta janela
        // (cauda = falas mais recentes primeiro no corte).
        std::vector<std::pair<std::string, std::string>> cortados;
        for (std::size_t i = S.branch_from; i < from; ++i)
            cortados.emplace_back(S.history[i].user, S.history[i].assistant);
        const std::string resumo_janela =
            cerebro::Ramificacoes::resumo_extrativo(
                cortados, S.branch_summary,
                cerebro::Ramificacoes::kResumoRetomada);
        sum_ids = tok.encode(branch_block_text(S, resumo_janela));
        if ((int)sum_ids.size() > kRetomadaResumo)
            sum_ids.resize(kRetomadaResumo);
    }

    S.tokens_seen = sys_ids;
    S.tokens_seen.insert(S.tokens_seen.end(), sum_ids.begin(), sum_ids.end());
    for (auto& k : kept) S.tokens_seen.insert(S.tokens_seen.end(), k.begin(), k.end());

    // Prefixo estável (sistema + fatos do cérebro) já está no KV nas
    // mesmas posições? Então não reprocessa: restaura o estado recorrente
    // do fim do prefixo e prefill só do resumo/turnos em diante. É o que
    // torna trocar de galho (ou recompor a janela) barato: o prefixo é o
    // mesmo em todos os galhos enquanto os fatos não mudam.
    const bool reaproveita = S.prefixo_valido && S.prefixo_modelo == S.model_path &&
                             S.prefixo_ids == sys_ids && !sys_ids.empty();
    const int inicio_prefill = reaproveita ? (int)sys_ids.size() : 0;
    if (reaproveita) {
        S.backend->restaurar_estado(S.prefixo_estado);
        S.ctx_prefixo_reaproveitado += (long long)sys_ids.size();
    } else {
        S.backend->reset();
    }
    if (verbose && !S.history.empty())
        std::fprintf(stderr, "[ctx] recompondo janela: %zu tokens a reprocessar (%zu turnos recentes; %zu antigos saem da janela)%s%s\n",
                     S.tokens_seen.size() - (size_t)inicio_prefill,
                     S.history.size() - from, from,
                     retomada ? " -- retomada do galho com teto (resumo curto + ultimos turnos)" : "",
                     reaproveita ? " -- prefixo reaproveitado do KV" : "");

    const int a_processar = (int)S.tokens_seen.size() - inicio_prefill;
    const bool slow = a_processar > 48;
    if (slow) std::fprintf(stderr, "[ctx] lendo %d tokens de contexto (prompt do sistema + conversa)...\n", a_processar);
    auto tp = std::chrono::steady_clock::now();
    if (!reaproveita) {
        prefill(S, S.tokens_seen, 0, (int)sys_ids.size());
        S.prefixo_ids = sys_ids;
        S.prefixo_estado = S.backend->snapshot_estado();
        S.prefixo_modelo = S.model_path;
        S.prefixo_valido = true;
    }
    prefill(S, S.tokens_seen, std::max(inicio_prefill, (int)sys_ids.size()),
            (int)S.tokens_seen.size());
    S.cached_pos = (int)S.tokens_seen.size();
    S.initialized = true;
    if (slow) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        std::fprintf(stderr, "[ctx] contexto pronto em %.1fs (%.1f tok/s, lote %d)\n",
                     dt, dt > 0 ? a_processar / dt : 0, prefill_batch(a_processar));
    }
}

void chat_init(ChatState& S, bool verbose) {
    if (S.initialized) return;
    rebuild_context(S, 0, verbose);
    if (verbose) std::fprintf(stderr, "[inf] contexto pronto: %d tokens (system: %d)\n", S.cached_pos, S.sys_tokens);
}

void reset_conversation(ChatState& S) {
    S.history.clear();
    S.active_from = 0;
    S.tokens_seen.clear();
    S.cached_pos = 0;
    S.initialized = false;
    // Ramificações voltam para a 1 (o resumo herdado some junto).
    S.branch = 1;
    S.branch_summary.clear();
    S.branch_from = 0;
    S.branch_starts = {0};
    S.branch_summaries = {""};
    S.branch_note.clear();
    S.cerebro_rebuild_pendente = false;
    S.galho_retomada_pendente = false;
    S.cerebro_gate_nota.clear();
    S.prefixo_valido = false;
    if (S.backend) S.backend->reset();
}

// ===========================================================================
// Ramificações (1.8.4)
// ===========================================================================

// Gera texto com o modelo a partir de um prompt pronto (ids), sem tocar
// no histórico nem na janela da conversa. Só para o resumo da troca de
// ramificação: sem stream, sem estatísticas, para no fim de turno ou no
// teto de tokens. Devolve "" se não gerar nada útil.
// (Loop próprio, menor que o de chat_reply, de propósito: o caminho do
// pensamento da 1.8.3 não é tocado — aqui o fim de turno sempre para.)
static std::string generate_once(ChatState& S, const std::vector<int32_t>& prompt_ids, int max_tokens) {
    const Tokenizer& tok = S.backend->tokenizer();
    const int hard_limit = std::min(context_budget(S), S.backend->max_seq_len()) - 2;
    if ((int)prompt_ids.size() >= hard_limit || max_tokens < 1) return "";
    S.prefixo_valido = false;  // resumo usa o KV inteiro; prefixo se perde
    S.backend->reset();
    prefill(S, prompt_ids, 0, (int)prompt_ids.size());
    int pos = (int)prompt_ids.size();

    // Resumo é fato, não criação: gera guloso (temperatura 0) para o
    // resumo sair o mais determinístico e enxuto possível, e devolve a
    // temperatura original depois.
    const float temp_guardada = S.sampling.temperature;
    S.sampling.temperature = 0.f;
    Sampler sampler(S.sampling);
    S.sampling.temperature = temp_guardada;
    sampler.set_special_ids(tok.bos_id(), tok.eos_id());
    std::vector<float> logits(S.backend->vocab_size());
    std::string out;
    const int32_t eos_id = tok.eos_id();
    const int32_t im_end_id = tok.id_of("<|im_end|>");
    for (int s = 0; s < max_tokens && pos < hard_limit; ++s) {
        std::memcpy(logits.data(), S.backend->logits(), logits.size() * sizeof(float));
        int32_t nx = sampler.sample(logits, S.backend->vocab_size(), prompt_ids);
        const std::string& ts = tok.token_str(nx);
        bool is_stop = (nx == eos_id || nx == im_end_id) ||
            ts == "<|endoftext|>" || ts == "<|im_end|>" || ts == "<|eot_id|>" ||
            ts == "<|startoftext|>" || ts == "<start_of_turn>" || ts == "<end_of_turn>";
        if (is_stop) break;
        S.backend->forward(nx, pos);
        ++pos;
        out += tok.decode({nx}, false);
    }
    // O resumo não pode vazar marcadores especiais pro contexto (o
    // tokenizer os trataria como tokens de controle): troca < > por ( ).
    for (char& c : out) if (c == '<') c = '('; else if (c == '>') c = ')';
    if (S.think) out = strip_think(out);
    size_t a = out.find_first_not_of(" \n\r\t");
    if (a == std::string::npos) return "";
    size_t b = out.find_last_not_of(" \n\r\t");
    return out.substr(a, b - a + 1);
}

// Texto dos turnos history[from..to) para o prompt do resumo, em ordem.
// Se não couber no teto de tokens, ficam os turnos MAIS RECENTES (os mais
// antigos caem fora — o resumo anterior já cobre o começo da conversa).
static std::string dropped_turns_text(const ChatState& S, size_t from, size_t to, int token_cap) {
    const Tokenizer& tok = S.backend->tokenizer();
    std::string out;
    for (size_t i = to; i-- > from;) {
        std::string t = "usuário: " + S.history[i].user + "\nassistente: " + S.history[i].assistant + "\n";
        if ((int)tok.encode(t + out).size() > token_cap) break;
        out = t + out;
    }
    return out;
}

// Resume os turnos history[from..to) (mais o resumo anterior, se houver)
// com o próprio modelo. "" = falhou ou não dá pra resumir nesta janela.
static std::string summarize_turns(ChatState& S, size_t from, size_t to, bool verbose) {
    const int budget = context_budget(S);
    // Janela curta demais (ex: MiniGPT, 128 tokens): o prompt do resumo
    // nem cabe — nem tenta; a ramificação herda só os últimos turnos.
    if (budget < 512) return "";
    const Tokenizer& tok = S.backend->tokenizer();
    const int reserve = reserve_for(S, budget);
    // Resumo curto, mas com espaço para terminar a frase: 64 tokens
    // cortavam o resumo no meio ("...o assistência seria:"). Em janela
    // grande, até 160; em janela pequena, 64 no mínimo.
    const int summary_max = std::min(160, std::max(64, budget / 6));
    const int prompt_cap = budget - reserve - summary_max;
    if (prompt_cap < 64) return "";

    std::string instrucao =
        "Resuma a conversa abaixo em poucas frases curtas, em português. "
        "Escreva só fatos e decisões (quem, o quê, nomes, números). "
        "Não faça perguntas, não responda à conversa, não invente nada.\n\n";
    if (!S.branch_summary.empty())
        instrucao += "Resumo anterior: " + S.branch_summary + "\n\n";

    // O corpo encolhe (metade a cada tentativa) até o prompt caber.
    int body_cap = std::max(0, prompt_cap - (int)tok.encode(instrucao).size() - 64);
    for (int tent = 0; tent < 4; ++tent) {
        std::string corpo = dropped_turns_text(S, from, to, body_cap);
        // "Resumo:" já abre a resposta do assistente: ancora o modelo no
        // modo resumo em vez de deixar ele responder à conversa como se
        // fosse mais um turno (o 0.5B começava com "Gostei da ideia...").
        auto prompt_ids = tok.encode(user_chunk_for(S, instrucao + corpo) + "Resumo:");
        if ((int)prompt_ids.size() <= prompt_cap) {
            if (verbose)
                std::fprintf(stderr, "[ramificacao] resumindo %zu turno(s) da ramificacao %d com o modelo...\n",
                             to - from, S.branch);
            return generate_once(S, prompt_ids, summary_max);
        }
        body_cap /= 2;
    }
    return "";
}

// Abre uma nova ramificação: resume os turnos history[branch_from..keep_from)
// (mais o resumo anterior) e faz a nova ramificação começar em keep_from.
// Se não houver nada para resumir, não faz nada. Devolve true se abriu.
static bool open_branch(ChatState& S, size_t keep_from, bool verbose) {
    if (keep_from <= S.branch_from) return false;
    size_t dropped = keep_from - S.branch_from;
    std::string novo_resumo = summarize_turns(S, S.branch_from, keep_from, verbose);
    bool resumo_ok = !novo_resumo.empty();
    // Quando o resumo novo falha, o resumo anterior continua valendo: a
    // ramificação nova herda ele + os últimos turnos (os turnos resumidos
    // sem sucesso se perdem do mesmo jeito que se perdiam antes da 1.8.4).
    if (resumo_ok) S.branch_summary = novo_resumo;
    S.branch_starts.push_back(keep_from);
    S.branch_summaries.push_back(S.branch_summary);
    S.branch = (int)S.branch_starts.size();
    S.branch_from = keep_from;
    if (resumo_ok)
        S.branch_note = "ramificação " + std::to_string(S.branch) + " — resumo + últimos turnos herdados";
    else if (context_budget(S) < 512)
        S.branch_note = "ramificação " + std::to_string(S.branch) + " — janela curta demais para resumir; só os últimos turnos foram herdados";
    else
        S.branch_note = "ramificação " + std::to_string(S.branch) + " — resumo falhou; só os últimos turnos foram herdados";
    if (verbose)
        std::fprintf(stderr, "[ramificacao] %s (%zu turno(s) da ramificacao anterior fora da janela)\n",
                     S.branch_note.c_str(), dropped);
    return true;
}

bool maybe_branch(ChatState& S, int incoming, bool verbose) {
    rebuild_context(S, incoming, verbose);
    // Na retomada, turnos fora da janela é o teto barato agindo, não
    // janela cheia: não abrir ramificação (nem gastar geração
    // resumindo) por causa dele.
    if (S.galho_retomada_pendente) return false;
    if (S.active_from > S.branch_from) {
        open_branch(S, S.active_from, verbose);
        rebuild_context(S, incoming, verbose);
        return true;
    }
    return false;
}

bool force_branch(ChatState& S, bool verbose) {
    if (S.history.empty()) return false;
    return maybe_branch(S, 0, verbose);
}

std::string branches_report(const ChatState& S) {
    std::string o;
    for (size_t i = 0; i < S.branch_starts.size(); ++i) {
        size_t ini = S.branch_starts[i];
        size_t fim = (i + 1 < S.branch_starts.size()) ? S.branch_starts[i + 1] : S.history.size();
        char buf[160];
        std::snprintf(buf, sizeof(buf), "ramificação %zu: %zu turno(s)%s%s\n", i + 1, fim - ini,
                      S.branch_summaries[i].empty() ? " (sem resumo herdado)" : " (com resumo herdado)",
                      i + 1 == S.branch_starts.size() ? "  <- atual" : "");
        o += buf;
    }
    return o;
}

// ===========================================================================
// Geração
// ===========================================================================
std::string chat_reply(ChatState& S, const std::string& user_msg_in,
                        bool stream_stdout, bool live_stats,
                        const TokenCallback& on_token) {
    S.branch_note.clear();   // só vale se ESTE turno trocar de ramificação
    S.cerebro_gate_nota.clear();
    if (S.cerebro_rebuild_pendente) { S.initialized = false; S.cerebro_rebuild_pendente = false; }
    chat_init(S, live_stats);
    const Tokenizer& tok = S.backend->tokenizer();
    const int budget = context_budget(S);
    const int reserve = reserve_for(S, budget);
    const int max_in = std::max(16, budget - S.sys_tokens - reserve);

    // 1) só a pergunta do usuário (sem injeção de lembranças: o recall
    // automático foi removido na 1.8.2 junto com o cérebro inteiro —
    // a resposta usa só a pergunta e o histórico em memória).
    std::string user_msg = user_msg_in;
    std::string cerebro_contexto;
    bool tem_sinal = false;
    if (S.cerebro_estado && context_budget(S) >= 512) {
        std::string sinal = cerebro::sinal_turno(*S.cerebro_estado, user_msg_in, cerebro_contexto);
        if (!sinal.empty()) {
            user_msg = sinal + "\n" + user_msg_in;  // sinal invisivel: frases naturais, sem rotulo
            tem_sinal = true;  // bloco efemero: sai da janela via rollback, sem rebuild
        }
    }
    auto encode_user = [&](const std::string& msg) {
        return tok.encode(user_chunk_for(S, msg));
    };
    auto user_ids = encode_user(user_msg);

    // 2) mensagem grande demais pra janela: encurta
    const int cap = max_in;
    bool msg_encurtada = false;
    while ((int)user_ids.size() > cap && user_msg.size() > 32) {
        msg_encurtada = true;
        user_msg = utf8_cut(user_msg, user_msg.size() * 8 / 10) + " [...]";
        user_ids = encode_user(user_msg);
        if (live_stats) std::fprintf(stderr, "[ctx] mensagem maior que a janela -- encurtada pra caber\n");
    }

    // 3) janela cheia: nova ramificação (resumo + últimos turnos
    // herdados) em vez de descartar os turnos antigos.
    if ((int)S.tokens_seen.size() + (int)user_ids.size() + reserve > budget)
        maybe_branch(S, (int)user_ids.size(), live_stats);

    // Checkpoint do fim da janela limpa: se o turno tiver bloco efêmero
    // (sinal) ou o gate corrigir a resposta, volta-se até aqui e só o
    // turno limpo é reprocessado — a janela inteira NÃO é reconstruída.
    const int checkpoint_pos = (int)S.tokens_seen.size();
    const std::vector<float> checkpoint_estado =
        S.cerebro_estado ? S.backend->snapshot_estado() : std::vector<float>{};
    S.tokens_seen.insert(S.tokens_seen.end(), user_ids.begin(), user_ids.end());
    const int new_tok = (int)S.tokens_seen.size() - S.cached_pos;

    auto t0 = std::chrono::steady_clock::now();
    prefill(S, S.tokens_seen, S.cached_pos, (int)S.tokens_seen.size());
    S.cached_pos = (int)S.tokens_seen.size();
    int pos = S.cached_pos;
    if (live_stats) {
        double t_pref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[inf] prefill %d tok em %.2fs (%.1f tok/s) | janela %d/%d\n",
                     new_tok, t_pref, t_pref > 0 ? new_tok / t_pref : 0, pos, budget);
    }

    Sampler sampler(S.sampling);
    sampler.set_special_ids(tok.bos_id(), tok.eos_id());
    std::vector<float> logits(S.backend->vocab_size());
    std::string out;
    const int32_t eos_id = tok.eos_id();
    const int32_t im_end_id = tok.id_of("<|im_end|>");
    // Ids dos marcadores de pensamento (<think>...</think>). Os
    // backends que pensam (qwen3, lfm2, lfm3) já expõem os ids; nos
    // outros, -1 (o modelo nunca abre um bloco, e nada muda).
    const int32_t think_open_id = S.backend->think_open_id();
    const int32_t think_close_id = S.backend->think_close_id();
    bool think_open = false;  // true entre <think> e </think>
    const int hard_limit = std::min(budget, S.backend->max_seq_len()) - 2;

    auto t1 = std::chrono::steady_clock::now();
    auto t_prev = t1;
    int gen = 0;
    std::string pending;   // bytes de um caractere UTF-8 ainda incompleto (emoji/acento partido entre tokens)
    for (int s = 0; s < S.max_tokens && pos < hard_limit; ++s) {
        std::memcpy(logits.data(), S.backend->logits(), logits.size() * sizeof(float));
        int32_t nx = sampler.sample(logits, S.backend->vocab_size(), S.tokens_seen);

        S.tokens_seen.push_back(nx);
        S.backend->forward(nx, pos);
        ++pos;
        S.cached_pos = pos;

        const std::string& ts = tok.token_str(nx);
        bool is_stop = (nx == eos_id || nx == im_end_id) ||
            ts == "<|endoftext|>" || ts == "<|im_end|>" || ts == "<|eot_id|>" ||
            ts == "<|startoftext|>" || ts == "<start_of_turn>" || ts == "<end_of_turn>";
        if (is_stop && S.think && think_open) {
            // Qwen3 (principalmente o 0.6B) às vezes emite <|im_end|>
            // no meio do próprio pensamento: não é fim de turno.
            // Ignora o token e continua gerando até o </think>
            // fechar ou o max_tokens acabar. O token já entrou no
            // KV/contexto (o forward acima já rodou), mas NÃO entra
            // no texto exibido, nem no histórico: o `continue`
            // pula o decode/emit abaixo. O bloco do "\n" de fim de
            // turno (que alimenta o próximo turno) também não roda
            // aqui — só roda no fim de turno de verdade.
            continue;
        }
        if (is_stop) {
            if (ts == "<|im_end|>" && pos < hard_limit && !is_gpt2_model(S)) {
                for (int32_t nid : tok.encode("\n")) {
                    if (pos >= hard_limit) break;
                    S.tokens_seen.push_back(nid);
                    S.backend->forward(nid, pos);
                    ++pos;
                    S.cached_pos = pos;
                }
            }
            break;
        }

        // Acompanha o bloco de pensamento pelos ids dos marcadores
        // (<think> e </think> são tokens únicos no vocab do Qwen3;
        // quando o backend não expõe os ids, think_open nunca liga
        // e o comportamento é o de antes).
        if (nx == think_open_id) think_open = true;
        else if (nx == think_close_id) think_open = false;

        std::string piece = tok.decode({nx}, false);
        out += piece;
        ++gen;
        pending += piece;
        size_t cut = utf8_complete_prefix(pending);
        std::string emit = pending.substr(0, cut);
        pending.erase(0, cut);

        auto now = std::chrono::steady_clock::now();
        double dt_ms = std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;

        if (stream_stdout && !emit.empty()) { std::fputs(emit.c_str(), stdout); std::fflush(stdout); }
        if (on_token) on_token(emit, gen, dt_ms);

        // Linha de depuracao POR TOKEN (tempo, media): so com LUNA_TRACE=1.
        // Ligada por padrao ela vai pro stderr no meio do texto da resposta
        // e deixa o chat ilegivel no terminal.
        static const bool trace_tokens = [] {
            const char* e = std::getenv("LUNA_TRACE");
            return e && std::atoi(e) > 0;
        }();
        if (live_stats && trace_tokens) {
            double avg = std::chrono::duration<double>(now - t1).count();
            std::string disp;
            const std::string safe = utf8_safe(piece);
            for (char c : safe) {
                if (c == '\n') disp += "\\n";
                else if (c == '\t') disp += "\\t";
                else if ((unsigned char)c < 0x20) continue;
                else disp += c;
            }
            std::string shown = "\"" + disp + "\"";
            std::fprintf(stderr, "  [%3d] %-18s %6.0fms   (media ate aqui: %.1f tok/s)\n",
                         gen, shown.c_str(), dt_ms, avg > 0 ? gen / avg : 0);
        }
    }
    if (!pending.empty() && stream_stdout) { std::fputs(pending.c_str(), stdout); std::fflush(stdout); }
    if (live_stats) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        if (stream_stdout) { std::fputc('\n', stdout); std::fflush(stdout); }  // resumo em linha propria
        std::fprintf(stderr, "[inf] %d tokens em %.2fs = %.2f tok/s\n", gen, el, el > 0 ? gen / el : 0);
    }
    if (S.think) out = strip_think(out);

    // 4) cérebro: gate pós-geração + aprendizado (streaming já saiu;
    // nota honesta é anexada e o histórico guarda a versão honesta).
    std::string honesta = out;
    if (S.cerebro_estado && !out.empty()) {
        bool fatos_mudaram = false;
        std::string nota = cerebro::pos_turno(*S.cerebro_estado, user_msg_in, out,
                                              cerebro_contexto, S.cerebro_origem,
                                              honesta, fatos_mudaram);
        if (!nota.empty()) {
            S.cerebro_gate_nota = nota;
            if (stream_stdout) { std::printf("\n%s\n", nota.c_str()); std::fflush(stdout); }
            out += "\n" + nota;
        }
        // fatos_mudaram NÃO força rebuild: o fato novo já está no turno
        // guardado e entra pelo sinal quando relevante; o prefixo de
        // sistema o incorpora no próximo rebuild natural/troca de galho.
        (void)fatos_mudaram;
    }
    // Rollback do bloco efêmero / da resposta corrigida: a janela volta
    // ao checkpoint e só o turno limpo (fala original + resposta honesta)
    // é reprocessado em lote. Custo O(turno), não O(janela) — era o
    // rebuild a cada turno que deixava a sessão ~3x mais lenta.
    if (S.cerebro_estado && (tem_sinal || honesta != out)) {
        std::vector<int32_t> limpo;
        if (!out.empty() && !msg_encurtada)
            limpo = tok.encode(turn_text(S, Turn{user_msg_in, honesta}));
        if (msg_encurtada ||
            checkpoint_pos + (int)limpo.size() + reserve > budget) {
            // Fallback raro (mensagem gigante/janela no limite): caminho
            // antigo, rebuild no próximo turno.
            S.cerebro_rebuild_pendente = true;
        } else {
            const int reaproveitados = checkpoint_pos;
            S.tokens_seen.resize((size_t)checkpoint_pos);
            S.tokens_seen.insert(S.tokens_seen.end(), limpo.begin(), limpo.end());
            S.backend->restaurar_estado(checkpoint_estado);
            prefill(S, S.tokens_seen, checkpoint_pos, (int)S.tokens_seen.size());
            S.cached_pos = (int)S.tokens_seen.size();
            S.ctx_rollbacks++;
            if (live_stats)
                std::fprintf(stderr, "[ctx] sem rebuild: %d tokens de janela reaproveitados, %zu do turno limpo reprocessados\n",
                             reaproveitados, limpo.size());
        }
    }
    S.custo.registrar(S.identity.name, (long long)user_ids.size(), gen);
    // 5) guarda o turno no histórico (só em memória).
    if (!out.empty()) {
        Turn turn{user_msg_in, honesta};
        S.history.push_back(turn);
    }
    galho_salvar(S);  // galho persistente: sai e retoma com o contexto
    S.galho_retomada_pendente = false;  // teto vale só pra 1ª janela retomada
    return out;
}

// ---- ramificações de contexto (galhos persistentes do cérebro) ----
// O galho é a conversa: resumo + últimos turnos guardados no cérebro,
// retomáveis entre execuções e entre modelos (o módulo troca, o galho
// fica). Fatos/identidade/emoção são do cérebro e valem em todo galho;
// histórico/resumo/lembranças episódicas são do galho e não misturam.
static void galho_aplicar(ChatState& S, const cerebro::Galho& g_bruto) {
    // Retomada compactada: últimos turnos inteiros + resumo extrativo
    // curto dos anteriores. Sem isso, abrir o chat reprocessava a
    // conversa inteira (telefone: 9 turnos, 654 tokens, 73,7s).
    const cerebro::Galho g =
        cerebro::Ramificacoes::compactar_retomada(g_bruto);
    S.galho_id = g.id;
    S.galho_nome = g.nome;
    if (S.cerebro_estado) S.cerebro_estado->galho_id = g.id;
    S.cerebro_origem = "chat:galho:" + g.id;
    S.history.clear();
    for (auto& t : g.turnos) S.history.push_back(Turn{t.first, t.second});
    S.active_from = 0;
    S.branch = 1;
    S.branch_summary = g.resumo;
    S.branch_from = 0;
    S.branch_starts = {0};
    S.branch_summaries = {g.resumo};
    S.branch_note.clear();
    S.galho_retomada_pendente = !g.turnos.empty() || !g.resumo.empty();
    S.tokens_seen.clear();
    S.cached_pos = 0;
    S.initialized = false;  // janela recomposta (prefixo reaproveitado se der)
}

void galho_salvar(ChatState& S) {
    if (!S.cerebro_estado || !S.galho_retomar || S.galho_id.empty()) return;
    cerebro::Galho g;
    g.id = S.galho_id;
    g.nome = S.galho_nome.empty() ? S.galho_id : S.galho_nome;
    g.resumo = S.branch_summary;
    for (size_t i = S.branch_from; i < S.history.size(); ++i)
        g.turnos.emplace_back(S.history[i].user, S.history[i].assistant);
    if (const cerebro::Galho* antigo = S.cerebro_estado->ramificacoes.obter(g.id)) {
        g.criada = antigo->criada;
        // Turnos anteriores ao branch_from já viraram resumo; se a janela
        // ainda não ramificou nesta sessão, o resumo guardado continua.
        if (g.resumo.empty()) g.resumo = antigo->resumo;
    }
    S.cerebro_estado->ramificacoes.salvar_galho(g, /*tornar_ativo=*/true);
}

void galho_recarregar(ChatState& S) {
    if (!S.cerebro_estado || S.galho_id.empty()) return;
    if (const cerebro::Galho* g = S.cerebro_estado->ramificacoes.obter(S.galho_id))
        galho_aplicar(S, *g);
}

void galho_limpar(ChatState& S) {
    S.history.clear();
    S.branch_summary.clear();
    S.branch_from = 0;
    S.branch_starts = {0};
    S.branch_summaries = {""};
    S.branch = 1;
    S.active_from = 0;
    S.galho_retomada_pendente = false;
    galho_salvar(S);
}

bool galho_trocar(ChatState& S, const std::string& nome, bool verbose, std::string& msg) {
    if (!S.cerebro_estado) {
        msg = "cerebro desligado -- galhos de contexto sao do cerebro. /cerebro on liga.\n";
        return false;
    }
    galho_salvar(S);  // o galho atual fica guardado antes de trocar
    bool novo = false;
    cerebro::Galho g = S.cerebro_estado->ramificacoes.criar_ou_retomar(
        nome.empty() ? "principal" : nome, novo);
    galho_aplicar(S, g);
    S.cerebro_estado->ramificacoes.salvar_galho(g, /*tornar_ativo=*/true);
    if (S.backend) chat_init(S, verbose);
    msg = std::string(novo ? "galho novo: " : "galho retomado: ") + g.nome +
          " [" + g.id + "] — " + std::to_string(g.turnos.size()) + " turno(s)" +
          (g.resumo.empty() ? "" : " + resumo") +
          ". O contexto deste galho nao mistura com os outros.\n";
    return true;
}

std::string galhos_report(const ChatState& S) {
    if (!S.cerebro_estado) return "cerebro desligado -- sem galhos de contexto.\n";
    return S.cerebro_estado->ramificacoes.relatorio(S.galho_id) +
           "uso: /galho <nome> cria/retoma, /galho principal volta ao principal\n";
}

bool cerebro_preparar(ChatState& S, bool verbose) {
    if (!S.cerebro) return false;
    if (S.cerebro_estado) return true;
    auto ig = std::make_unique<cerebro::Integracao>();
    if (!cerebro::abrir(*ig, cerebro::dir_padrao(S.cerebro_dir), verbose)) {
        S.cerebro = false;
        return false;
    }
    S.cerebro_estado = std::move(ig);
    S.initialized = false;
    if (S.galho_retomar) {
        // Retoma o galho pedido (--galho) ou o último ativo: a conversa
        // continua com o contexto do que já foi dito, em processo novo.
        std::string nome = S.galho_nome_opt;
        if (nome.empty()) {
            const std::string ativo = S.cerebro_estado->ramificacoes.ativo_id();
            if (const cerebro::Galho* g = S.cerebro_estado->ramificacoes.obter(ativo))
                nome = g->nome;
        }
        bool novo = false;
        cerebro::Galho g = S.cerebro_estado->ramificacoes.criar_ou_retomar(
            nome.empty() ? "principal" : nome, novo);
        galho_aplicar(S, g);
        S.cerebro_estado->ramificacoes.salvar_galho(g, /*tornar_ativo=*/true);
        if (verbose && (!g.turnos.empty() || !g.resumo.empty()))
            std::fprintf(stderr, "[cerebro] galho '%s' retomado: %zu turno(s) guardado(s), janela com os ultimos %zu + resumo curto (teto de retomada)\n",
                         g.nome.c_str(), g.turnos.size(),
                         S.history.size());
    }
    return true;
}
void cerebro_desligar(ChatState& S) {
    galho_salvar(S);
    S.cerebro = false;
    S.cerebro_estado.reset();
    S.cerebro_rebuild_pendente = false;
    S.initialized = false;
}

bool save_text_to_file(const std::string& path, const std::string& text) {
    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << text;
    return (bool)f;
}

}
