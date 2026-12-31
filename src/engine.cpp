#include <map>
#include "luna/engine.h"
#include "luna/template_visual.h"
#include "luna/identidade_modelo.h"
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
    if (id.ctx_train <= 0)
        id.ctx_train = (int)g.get_int(arch_family(g.arch()) + ".context_length", 0);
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
// 1 = comportamento antigo (um token por vez). 32 = padrão, teto 128
// (LUNA_BATCH; fonte única em backend.h, a mesma que dimensiona os
// buffers dos backends — engine e backend nunca discordam do teto).
static int prefill_batch() { return prefill_batch_cap(); }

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
    const int batch = prefill_batch();
    int pos = start;
    // Só os logits do ÚLTIMO token do prefill são lidos (pra amostrar o
    // primeiro token da resposta). Nos demais, forward_no_logits pula o
    // LM head — no LFM2/LFM3, que não têm prefill em lote, isso era o
    // matmul mais caro de cada token do prompt, calculado e descartado.
    if (batch <= 1) {
        for (int i = start; i + 1 < end; ++i) S.backend->forward_no_logits(toks[i], pos++);
        S.backend->forward(toks[end - 1], pos);
        return;
    }
    for (int i = start; i < end; i += batch) {
        const int n = std::min(batch, end - i);
        S.backend->forward_batch(toks.data() + i, n, pos, i + n == end);
        pos += n;
    }
}

// O prompt de sistema é reprocessado a CADA início de conversa — logo, cada
// token dele é latência. O padrão é curto e fixa os papéis sem trocar a
// identidade de ninguém: Luna é o motor/projeto; quem responde é o modelo
// carregado, pelo próprio nome dos metadados (Qwen é Qwen, LFM é LFM),
// rodando no Luna. Quem fala é pessoa humana, nunca IA/assistente — foi a
// inversão vista no aparelho ("Sou o Rafael" respondido como se a pessoa
// fosse o assistente). LUNA_SYS_PROMPT=full acrescenta arquitetura/
// tamanho/quantização, e LUNA_SYS_PROMPT="texto" usa um prompt próprio.
static std::string sys_prompt_padrao(const ModelIdentity& d) {
    std::string clausula = clausula_identidade_modelo(d.name, d.file);
    clausula[0] = 'V';  // "você" -> "Você" (o 'v' é ASCII, 1 byte)
    return clausula +
           " (motor/projeto, não seu nome). "
           "Quem fala é pessoa humana, nunca IA/assistente. "
           "Nome dito agora vence o guardado. "
           "Português, breve e direto.";
}

static bool is_gpt2_model(const ChatState& S) {
    return arch_family(S.identity.arch) == "gpt2";
}

// Template de conversa do backend (chat_template()): "chatml" (qwen2/
// qwen3/lfm2/lfm3), "llama3" (headers do Llama 3 Instruct), "inst"/
// "inst-nobos" ([INST] do Llama 2-Chat/Mistral-Instruct, SentencePiece),
// "llama" (modelo base com <|begin_of_text|>), "spm" (base SentencePiece
// com <s>) e "plain" (texto puro). Sem backend (testes), cai no ChatML
// historico.
static std::string chat_tmpl(const ChatState& S) {
    return S.backend ? S.backend->chat_template() : std::string("chatml");
}
static bool is_inst_model(const ChatState& S) {
    const std::string t = chat_tmpl(S);
    return t == "inst" || t == "inst-nobos";
}
static bool is_plain_model(const ChatState& S) {
    const std::string t = chat_tmpl(S);
    return is_gpt2_model(S) || t == "llama" || t == "spm" || t == "plain";
}

static std::string sys_text(const ChatState& S) {
    const ModelIdentity& d = S.identity;
    const char* custom = std::getenv("LUNA_SYS_PROMPT");
    const std::string sz = d.size_label.empty() ? "~" + params_str(d.params) : d.size_label;
    std::string body;
    if (custom && *custom) {
        if (std::strcmp(custom, "full") == 0) {
            body = sys_prompt_padrao(d);
            std::string detalhes;
            for (const std::string& campo :
                 {campo_modelo_para_prompt(d.arch),
                  campo_modelo_para_prompt(sz),
                  campo_modelo_para_prompt(d.quant)}) {
                if (campo.empty()) continue;
                if (!detalhes.empty()) detalhes += ", ";
                detalhes += campo;
            }
            if (!detalhes.empty())
                body += " Detalhes do modelo: " + detalhes + ".";
        } else {
            body = custom;
        }
    } else {
        body = sys_prompt_padrao(d);
    }
    // GPT-2 (ex: MiniGPT) não tem tokens <|im_start|>/<|im_end|>: eles
    // virariam pedaços de BPE / seriam descartados e comeriam o contexto
    // curto (128 tokens) à toa. Usa texto puro, que o tokenizer por
    // caractere codifica 1:1.
    // Contexto curto (<= 256): o prompt de sistema completo tem ~180
    // caracteres — num tokenizer por caractere isso já é mais que a
    // janela inteira. Usa a versão curta (~40 tokens) e deixa espaço
    // para a pergunta e para a resposta.
    if (is_gpt2_model(S) && context_budget(S) <= 128) return "";
    if (is_gpt2_model(S) && context_budget(S) <= 256) {
        const std::string nome = nome_modelo_para_prompt(d.name, d.file);
        return "Voce e " +
               (nome.empty() ? std::string("um assistente de IA") : nome) +
               ", rodando no Luna (motor, nao seu nome). "
               "Quem fala e pessoa humana. "
               "Responda em portugues, de forma breve.\n\n";
    }
    if (is_gpt2_model(S)) return body + "\n\n";
    std::string t = chat_tmpl(S);
    // Llama 3 Instruct: BOS + header de sistema, fechado com <|eot_id|>
    // (o fim de turno dele; o loop de geracao ja para nesse token).
    if (t == "llama3")
        return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" +
               body + "<|eot_id|>";
    // Llama 2-Chat/Mistral-Instruct: o sistema entra DENTRO da
    // primeira instrucao (e assim que os dois foram treinados; o
    // Mistral nem tem papel system). O sys_text deixa o [INST]
    // aberto e o primeiro user_chunk fecha com [/INST]; os turnos
    // seguintes abrem <s>[INST] de novo (ver user_chunk_for).
    if (t == "inst") return "<s>[INST] " + body + "\n\n";
    if (t == "inst-nobos") return "[INST] " + body + "\n\n";
    // Llama base: BOS + texto puro. Sem BOS o modelo base comeca fora
    // da distribuicao; com ChatML, os marcadores virariam BPE solto.
    if (t == "llama") return "<|begin_of_text|>" + body + "\n\n";
    if (t == "spm") return "<s>" + body + "\n\n";
    if (t == "plain") return body + "\n\n";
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
    if (is_plain_model(S)) return user_msg;
    if (is_inst_model(S)) {
        // Primeiro turno: o [INST] ja esta aberto pelo sys_text (com
        // o sistema dentro). Turnos seguintes: a resposta anterior
        // terminou em </s> (o eos entrou no contexto) e abre uma
        // instrucao nova. O resumo de ramificacao chama isto com
        // historico nao vazio, entao o prompt dele tambem sai como
        // instrucao nova, fechada — e o que se quer.
        if (S.history.empty()) return user_msg + " [/INST]";
        return std::string(chat_tmpl(S) == "inst" ? "<s>[INST] " : "[INST] ") +
               user_msg + " [/INST]";
    }
    if (chat_tmpl(S) == "llama3")
        return "<|start_header_id|>user<|end_header_id|>\n\n" + user_msg +
               "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    std::string c = "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
    if (empty_think_needed(S)) c += "<think>\n\n</think>\n\n";
    return c;
}

// abre_inst: no template [INST], o primeiro turno da janela entra no
// [INST] que o sys_text deixou aberto; os seguintes abrem <s>[INST]
// depois do </s> anterior, igual ao turno vivo (user_chunk_for).
static std::string turn_text(const ChatState& S, const Turn& t,
                             bool abre_inst = false) {
    if (is_plain_model(S)) return t.user + "\n" + t.assistant + "\n";
    if (is_inst_model(S)) {
        std::string abre = abre_inst
            ? (chat_tmpl(S) == "inst" ? "<s>[INST] " : "[INST] ") : "";
        // A resposta guardada ja traz o espaco da primeira peca
        // (" resposta"); nao duplicar o espaco depois do [/INST].
        std::string sep = (!t.assistant.empty() &&
                           (t.assistant[0] == ' ' || t.assistant[0] == '\n'))
                              ? "" : " ";
        return abre + t.user + " [/INST]" + sep + t.assistant + "</s>";
    }
    if (chat_tmpl(S) == "llama3")
        return user_chunk_for(S, t.user) + t.assistant + "<|eot_id|>";
    return user_chunk_for(S, t.user) + t.assistant + "<|im_end|>\n";
}

// Texto do resumo herdado que entra na janela (como bloco de sistema,
// logo depois do prompt de sistema). Vazio quando não há resumo.
// É contexto interno: nunca aparece no histórico exibido.
static std::string branch_block_text(const ChatState& S) {
    if (S.branch_summary.empty()) return "";
    if (is_plain_model(S)) return "[Resumo da conversa anterior: " + S.branch_summary + "]\n";
    if (is_inst_model(S))
        // Dentro do [INST] que o sys_text deixou aberto, antes dos
        // turnos herdados: sistema + resumo + usuario numa instrucao
        // so, como o modelo espera.
        return "[Resumo da conversa anterior: " + S.branch_summary + "]\n";
    if (chat_tmpl(S) == "llama3")
        return "<|start_header_id|>system<|end_header_id|>\n\nResumo da conversa anterior: " +
               S.branch_summary + "<|eot_id|>";
    return "<|im_start|>system\nResumo da conversa anterior: " + S.branch_summary + "\n<|im_end|>\n";
}

// Bloco do sinal de memoria do app (notas locais) como SYSTEM, antes
// do turno do usuario. Antes o sinal entrava DENTRO do turno user,
// antes da pergunta: o texto do sinal fala com o assistente na 2a
// pessoa ("Voce sabe so o nome dele... Use so estes fatos... foram
// entregues a voce agora") e o usuario em 3a pessoa — dentro do
// turno user, um modelo pequeno (0.5B) le isso como fala do usuario
// e confunde os papeis (ex: "Sou o rafael" com nome guardado
// "marina" virou o usuario tratado como assistente de IA). Como
// system, a instrucao vem de quem manda e o turno user guarda so as
// palavras do usuario. Template sem papel system utilizavel no meio
// da conversa ([INST]/plain): devolve "" e o chamador mantem o
// prefixo antigo dentro da instrucao/texto (limite honesto).
static std::string sinal_sistema_texto(const ChatState& S,
                                       const std::string& sinal) {
    if (sinal.empty() || is_plain_model(S) || is_inst_model(S)) return "";
    if (chat_tmpl(S) == "llama3")
        return "<|start_header_id|>system<|end_header_id|>\n\n" + sinal +
               "<|eot_id|>";
    return "<|im_start|>system\n" + sinal + "<|im_end|>\n";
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
    S.backend->reset();
    // Janela recomposta nao contem sinal de memoria (historico guarda
    // so a pergunta original): o proximo sinal entra de novo.
    S.memoria_sinal_no_kv.clear();

    auto sys_ids = tok.encode(sys_text(S));
    int reserve = reserve_for(S, budget);
    // `incoming` (pergunta + imagem do turno) tem espaco RESERVADO:
    // nem o prompt de sistema nem o resumo herdado podem comer os
    // tokens da imagem. Antes o resumo podia ocupar todo o espaco
    // livre e a imagem (ex: 234 tokens) era descartada por "nao
    // caber" mesmo depois de ramificar.
    const int sys_cap = std::max(0, budget - reserve - incoming);
    if ((int)sys_ids.size() > sys_cap) {
        std::fprintf(stderr, "[ctx] aviso: prompt do sistema tem %zu tokens e a janela so tem %d — cortado para caber\n",
                     sys_ids.size(), budget);
        sys_ids.resize(sys_cap);
    }
    S.sys_tokens = (int)sys_ids.size();
    // O resumo herdado entra na janela junto com o sistema e conta no
    // espaço livre antes dos turnos (se não couber, é cortado — nunca
    // pode estourar a janela nem comer o espaço da resposta nem o
    // espaco reservado pro turno que vai entrar, imagem incluida).
    auto sum_ids = tok.encode(branch_block_text(S));
    int free_space = budget - S.sys_tokens - reserve;
    const int sum_cap = std::max(0, free_space - incoming);
    if ((int)sum_ids.size() > sum_cap) sum_ids.resize(sum_cap);
    free_space -= (int)sum_ids.size();
    int keep_budget = std::max(0, std::min(free_space - incoming, free_space * 2 / 5));

    std::vector<size_t> kept_idx;
    int used = 0;
    size_t from = S.history.size();
    for (size_t i = S.history.size(); i-- > 0;) {
        // Conta com a abertura [INST] (forma maior) para o orcamento
        // nao estourar quando a janela for montada de verdade.
        auto ids = tok.encode(turn_text(S, S.history[i], true));
        if (used + (int)ids.size() > keep_budget) break;
        used += (int)ids.size();
        kept_idx.push_back(i);
        from = i;
    }
    std::reverse(kept_idx.begin(), kept_idx.end());
    std::vector<std::vector<int32_t>> kept;
    for (size_t k = 0; k < kept_idx.size(); ++k)
        kept.push_back(tok.encode(
            turn_text(S, S.history[kept_idx[k]], k > 0)));
    S.active_from = from;

    S.tokens_seen = sys_ids;
    S.tokens_seen.insert(S.tokens_seen.end(), sum_ids.begin(), sum_ids.end());
    for (auto& k : kept) S.tokens_seen.insert(S.tokens_seen.end(), k.begin(), k.end());

    if (verbose && !S.history.empty())
        std::fprintf(stderr, "[ctx] recompondo janela: %zu tokens a reprocessar (%zu turnos recentes; %zu antigos saem da janela) -- pode demorar\n",
                     S.tokens_seen.size(), S.history.size() - from, from);

    const bool slow = S.tokens_seen.size() > 48;
    if (slow) std::fprintf(stderr, "[ctx] lendo %zu tokens de contexto (prompt do sistema + conversa)...\n", S.tokens_seen.size());
    auto tp = std::chrono::steady_clock::now();
    prefill(S, S.tokens_seen, 0, (int)S.tokens_seen.size());
    S.cached_pos = (int)S.tokens_seen.size();
    S.initialized = true;
    if (slow) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        std::fprintf(stderr, "[ctx] contexto pronto em %.1fs (%.1f tok/s, lote %d)\n",
                     dt, dt > 0 ? S.cached_pos / dt : 0, prefill_batch());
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
    S.visual_pendente.limpar();
    S.visual_rota.clear();
    S.visual_nota.clear();
    S.visual_falha_pendente.clear();
    S.memoria_sinal.clear();
    S.memoria_rota.clear();
    S.memoria_sinal_no_kv.clear();
    if (S.backend) S.backend->reset();
}

bool desfazer_ultimo_turno(ChatState& S,
                           const std::string& pergunta_esperada) {
    if (S.history.empty() ||
        S.history.back().user != pergunta_esperada)
        return false;
    S.history.pop_back();
    // Se o turno desfeito abria a ramificacao atual, volta p/ a
    // anterior (senao branch_from apontaria alem do historico).
    while (S.branch_starts.size() > 1 &&
           S.branch_starts.back() > S.history.size()) {
        S.branch_starts.pop_back();
        if (!S.branch_summaries.empty()) S.branch_summaries.pop_back();
    }
    S.branch = (int)S.branch_starts.size();
    S.branch_from = S.branch_starts.empty() ? 0 : S.branch_starts.back();
    S.branch_summary = S.branch_summaries.empty()
                           ? "" : S.branch_summaries.back();
    // KV contem a resposta desfeita: recompoe no proximo turno a
    // partir do historico (sem ela). O sinal de memoria tambem sai
    // do KV e entra de novo no turno regenerado.
    S.initialized = false;
    S.tokens_seen.clear();
    S.cached_pos = 0;
    S.memoria_sinal_no_kv.clear();
    return true;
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
            ts == "</s>" ||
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
// Token especial pelo texto cru do vocab: <|...|>, <think>, <eos> etc.
// Sob gramática, especial nunca entra no texto da resposta (só EOS/
// <|im_end|> como parada, e só com a gramática completa). Um token comum
// tipo "<div>" NÃO é especial aqui — só os marcadores conhecidos.
static bool grammar_token_especial(const std::string& ts, int32_t id,
                                   int32_t bos, int32_t eos) {
    if (id == bos || id == eos) return true;
    if (ts.size() >= 4 && ts.rfind("<|", 0) == 0 &&
        ts.compare(ts.size() - 2, 2, "|>") == 0) return true;
    static const char* kEspeciais[] = {
        "<think>", "</think>", "<start_of_turn>", "<end_of_turn>",
        "<bos>", "<eos>", "<pad>", "<unk>", "<s>", "</s>", "<image>",
    };
    for (const char* e : kEspeciais) if (ts == e) return true;
    return false;
}

// Recusa honesta de visao: houve imagem neste turno mas ela NAO
// entrou no modelo (sem VL/mmproj, encoder falhou, nao coube nem
// depois de ramificar...). NUNCA gerar texto cego: o modelo pequeno
// responderia "vejo..." inventando. O aplicativo responde ele mesmo,
// rotulado em visual_nota, emite pelo mesmo caminho de stream/TTS,
// anota no historico que a imagem nao entrou e marca a janela p/
// recompor (o turno nao passou pelo KV). Texto do app, nao do modelo.
static std::string recusa_visual(ChatState& S, const std::string& user_msg_in,
                                 const std::string& nota, bool stream_stdout,
                                 const TokenCallback& on_token) {
    S.visual_rota.clear();
    S.visual_nota = nota;
    std::string texto =
        "Não consegui ver a imagem neste turno (" + nota +
        "). Não vou responder como se tivesse visto; tente de novo "
        "ou pergunte sem a imagem.";
    if (stream_stdout) { std::fputs(texto.c_str(), stdout); std::fflush(stdout); }
    if (on_token) on_token(texto, 1, 0.0);
    S.history.push_back(
        Turn{"[imagem NAO entrou no modelo: " + nota + "] " + user_msg_in,
             texto});
    S.memoria_sinal.clear();  // sinal era deste turno; nao vaza pro proximo
    S.memoria_rota.clear();
    S.initialized = false;  // KV nao contem este turno: recompoe depois
    S.tokens_seen.clear();
    S.cached_pos = 0;
    S.memoria_sinal_no_kv.clear();
    return texto;
}

std::string chat_reply(ChatState& S, const std::string& user_msg_in,
                        bool stream_stdout, bool live_stats,
                        const TokenCallback& on_token,
                        const std::atomic<bool>* cancelar) {
    S.branch_note.clear();   // só vale se ESTE turno trocar de ramificação
    S.grammar_note.clear();
    S.visual_rota.clear();
    S.visual_nota.clear();
    // Frame que nem codificou (serve registrou a falha): recusa
    // honesta ja, sem gerar texto cego fingindo que viu.
    if (!S.visual_falha_pendente.empty() && !S.visual_pendente.ativo) {
        std::string falha = S.visual_falha_pendente;
        S.visual_falha_pendente.clear();
        return recusa_visual(S, user_msg_in, falha, stream_stdout, on_token);
    }
    S.visual_falha_pendente.clear();
    // memoria_rota so vale se ESTE turno injetou sinal (abaixo).
    chat_init(S, live_stats);
    const Tokenizer& tok = S.backend->tokenizer();

    // Gramática restritiva (se ligada): compila ANTES de consumir o
    // turno — gramática inválida devolve "" com o motivo em
    // grammar_note, sem mexer no histórico/janela.
    const bool usa_grammar = S.json_mode || !S.grammar_text.empty();
    Grammar grammar;
    if (usa_grammar) {
        std::string erro;
        bool ok = S.json_mode
            ? Grammar::compilar(Grammar::texto_json(), grammar, erro)
            : Grammar::compilar(S.grammar_text, grammar, erro);
        if (!ok) {
            S.grammar_note = "gramatica invalida: " + erro;
            return "";
        }
        // Peças decodificadas do vocab inteiro, uma vez por modelo:
        // a máscara precisa do texto de cada token candidato.
        const int vocab = S.backend->vocab_size();
        if (S.grammar_vocab != vocab) {
            S.grammar_pieces.assign(vocab, "");
            S.grammar_special.assign(vocab, 0);
            for (int id = 0; id < vocab; ++id) {
                const std::string& ts = tok.token_str(id);
                bool esp = grammar_token_especial(ts, id, tok.bos_id(),
                                                  tok.eos_id());
                S.grammar_special[id] = esp ? 1 : 0;
                S.grammar_pieces[id] = esp ? ts : tok.decode({id}, false);
            }
            S.grammar_index = IndiceVocab::construir(S.grammar_pieces);
            S.grammar_vocab = vocab;
        }
    }
    const int budget = context_budget(S);
    const int reserve = reserve_for(S, budget);
    const int max_in = std::max(16, budget - S.sys_tokens - reserve);

    // 1) só a pergunta do usuário (sem injeção de lembranças: o recall
    // automático foi removido na 1.8.2 junto com o cérebro inteiro —
    // a resposta usa só a pergunta e o histórico em memória).
    std::string user_msg = user_msg_in;
    // 1b) memoria do aplicativo (notas locais tipo Obsidian): o sinal
    // entra como bloco SYSTEM antes do turno, nunca dentro do turno
    // user (o texto do sinal instrui o assistente na 2a pessoa e
    // fala do usuario na 3a — dentro do user, modelo pequeno confunde
    // os papeis; ver sinal_sistema_texto). O turno user guarda so as
    // palavras do usuario, e o historico tambem: numa recomposicao
    // de janela o sinal antigo nao volta (limite honesto, igual a
    // imagem), mas o sinal DESTE turno entra de novo (no_kv limpo no
    // rebuild). Template sem system no meio ([INST]/plain): fallback
    // antigo, sinal prefixado na instrucao/texto. Consome o sinal.
    std::string sinal = S.memoria_sinal;
    std::string bloco_sinal = sinal_sistema_texto(S, sinal);
    const bool sinal_no_user = !sinal.empty() && bloco_sinal.empty();
    if (!sinal.empty()) {
        if (S.memoria_rota.empty()) S.memoria_rota = "memoria:app-notas";
        S.memoria_sinal.clear();
        if (sinal_no_user) user_msg = sinal + "\n\n" + user_msg_in;
    } else {
        S.memoria_rota.clear();
    }
    auto encode_user = [&](const std::string& msg, bool com_bloco) {
        return tok.encode((com_bloco ? bloco_sinal : std::string()) +
                          user_chunk_for(S, msg));
    };
    auto user_ids = encode_user(user_msg, true);

    // 2) mensagem grande demais pra janela: encurta a PERGUNTA (o
    // bloco system do sinal nao e cortado; no fallback [INST]/plain
    // o corte continua sendo no fim do texto combinado, como antes).
    // Com imagem pendente, os tokens dela (embeddings + marcadores)
    // ficam RESERVADOS antes do corte: a pergunta nao pode encher a
    // janela e empurrar a imagem pra fora (era um caminho do
    // descarte "imagem de 234 tokens nao cabe").
    const int reserva_imagem =
        (S.visual_pendente.ativo && S.visual_pendente.n_tokens() > 0)
            ? S.visual_pendente.n_tokens() +
                  (int)S.visual_pendente.view_tokens.size() + 4
            : 0;
    const int cap = std::max(16, max_in - reserva_imagem);
    while ((int)user_ids.size() > cap && user_msg.size() > 32) {
        user_msg = utf8_cut(user_msg, user_msg.size() * 8 / 10) + " [...]";
        user_ids = encode_user(user_msg, true);
        if (live_stats) std::fprintf(stderr, "[ctx] mensagem maior que a janela -- encurtada pra caber\n");
    }

    // 2b) sinal visual pendente (plugin/camera): embeddings de imagem
    // entram DENTRO do turno do usuario, antes da pergunta, no
    // template visual DA FAMILIA do modelo (template_visual.h):
    // Qwen ChatML <|vision_start|>/<|vision_end|>, LFM oficial
    // <|image_start|>...+tiles+<|image_end|> (mesmo formato do
    // `luna describe`), Llama 3 <|image|>, [INST]/plain crus
    // rotulados. Familia/template desconhecido, marcador exigido
    // fora do vocab, backend sem forward_embd ou janela sem espaco
    // (mesmo depois de ramificar): RECUSA honesta do aplicativo —
    // nunca gera texto cego fingindo que viu, nem injeta cru em
    // silencio rotulando como formato oficial. O sinal vale p/ UM
    // turno: consumido ou recusado, limpa.
    SinalVisualPendente vis = std::move(S.visual_pendente);
    S.visual_pendente.limpar();
    struct ItemVisual { int32_t id; const float* emb; };
    std::vector<ItemVisual> feed_visual;
    std::vector<int32_t> pre_ids, pos_ids;
    bool usa_visual = false;
    TemplateVisual tmpl_vis = resolver_template_visual(
        S.identity.arch, chat_tmpl(S), S.history.empty());
    if (vis.ativo && vis.n_tokens() <= 0)
        S.visual_nota = "sinal visual vazio: encoder nao gerou tokens de imagem";
    if (vis.ativo && vis.n_tokens() > 0) {
        int hidden_modelo = 0;
        if (const TensorInfo* te = S.gguf.tensor("token_embd.weight"))
            hidden_modelo = (int)te->dims[0];
        if (!S.backend->supports_forward_embd())
            S.visual_nota = "sinal visual descartado: backend '" +
                S.identity.arch + "' nao injeta embeddings de imagem "
                "(sem forward_embd)";
        else if (!tmpl_vis.ok)
            S.visual_nota = tmpl_vis.motivo_recusa;
        else if (hidden_modelo > 0 && vis.hidden != hidden_modelo)
            S.visual_nota = "sinal visual descartado: embeddings com " +
                std::to_string(vis.hidden) + " dims, modelo espera " +
                std::to_string(hidden_modelo) + " (mmproj de outro modelo?)";
        else {
            pre_ids = tok.encode(bloco_sinal + tmpl_vis.pre);
            pos_ids = tok.encode(
                tmpl_vis.pos(user_msg, empty_think_needed(S)));
            std::string marcador_faltando;
            auto marcador = [&](const std::string& nome) {
                if (nome.empty() || !marcador_faltando.empty()) return;
                int32_t id = tok.id_of(nome);
                if (id < 0) marcador_faltando = nome;
                else feed_visual.push_back({id, nullptr});
            };
            marcador(tmpl_vis.marcador_inicio);
            size_t off = 0;
            for (size_t vi = 0; vi < vis.view_tokens.size(); ++vi) {
                if (vis.tiled && tmpl_vis.marcadores_por_vista)
                    marcador(tmpl_vis.marcador_vista(
                        vi < vis.view_thumb.size() && vis.view_thumb[vi],
                        vi < vis.view_row.size() ? vis.view_row[vi] : 1,
                        vi < vis.view_col.size() ? vis.view_col[vi] : 1));
                for (int t = 0; t < vis.view_tokens[vi]; ++t)
                    feed_visual.push_back(
                        {-1, &vis.emb[(off + (size_t)t) * (size_t)vis.hidden]});
                off += (size_t)vis.view_tokens[vi];
            }
            marcador(tmpl_vis.marcador_fim);
            if (!marcador_faltando.empty()) {
                S.visual_nota =
                    "sinal visual descartado: marcador '" +
                    marcador_faltando + "' do template " + tmpl_vis.nome +
                    " nao existe no vocab deste modelo; nao injeto cru "
                    "fingindo o formato oficial";
                feed_visual.clear();
            } else {
                usa_visual = true;
            }
        }
    }
    int custo_visual = usa_visual
        ? (int)pre_ids.size() + (int)feed_visual.size() + (int)pos_ids.size()
        : (int)user_ids.size();
    auto custo_atual = [&]() {
        return usa_visual
            ? (int)pre_ids.size() + (int)feed_visual.size() +
                  (int)pos_ids.size()
            : (int)user_ids.size();
    };

    // Reserva da resposta neste turno: com imagem, ver a imagem vale
    // mais que resposta longa — a reserva encolhe p/ no maximo
    // 96+8 tokens antes de qualquer descarte (a geracao para no
    // limite da janela de qualquer jeito; a nota avisa o corte).
    const int reserve_turno = usa_visual ? std::min(reserve, 104) : reserve;

    // 2c) sinal identico ao que ja esta no KV vivo: nao repete o
    // bloco system (repetir a cada turno enchia a janela e empilhava
    // instrucao velha atras da nova). So vale sem recomposicao: se a
    // janela esta cheia, o rebuild apaga o sinal do KV e o bloco
    // DESTE turno tem que entrar.
    const bool janela_cheia =
        (int)S.tokens_seen.size() + custo_visual + reserve_turno > budget;
    if (!janela_cheia && !bloco_sinal.empty() &&
        sinal == S.memoria_sinal_no_kv) {
        bloco_sinal.clear();
        user_ids = encode_user(user_msg, false);
        if (usa_visual) pre_ids = tok.encode(tmpl_vis.pre);
        custo_visual = custo_atual();
    }

    // 3) janela cheia: nova ramificação (resumo + últimos turnos
    // herdados) em vez de descartar os turnos antigos — e, com
    // imagem, ramificar ANTES de pensar em descartar a imagem: o
    // rebuild reserva `custo_visual` (sistema/resumo/turnos herdados
    // encolhem, a imagem nao).
    if (janela_cheia)
        maybe_branch(S, custo_visual, live_stats);
    if (usa_visual &&
        (int)S.tokens_seen.size() + custo_visual + reserve_turno > budget &&
        S.branch_from < S.history.size()) {
        // Ainda nao coube: ramificacao mais funda — TODOS os turnos
        // da ramificacao atual viram resumo (capado pela reserva da
        // imagem no rebuild), nenhum turno herdado verbatim.
        open_branch(S, S.history.size(), live_stats);
        rebuild_context(S, custo_visual, live_stats);
    }
    // Sinal deste turno fica registrado como presente no KV (o
    // rebuild acima, se houve, limpou o registro antes disto).
    if (!sinal.empty() && !sinal_no_user)
        S.memoria_sinal_no_kv = sinal;
    if (usa_visual &&
        (int)S.tokens_seen.size() + custo_visual + reserve_turno > budget) {
        // Nem ramificando coube (imagem grande + janela curta de
        // verdade): recusa honesta, sem estourar o KV e sem gerar
        // texto cego fingindo que viu.
        return recusa_visual(
            S, user_msg_in,
            "imagem (" + std::to_string(vis.n_tokens()) +
                " tokens) nao cabe na janela de contexto atual (" +
                std::to_string(budget) +
                " tokens), mesmo depois de ramificar a conversa",
            stream_stdout, on_token);
    }
    if (vis.ativo && !usa_visual) {
        // Backend/template/dimensao recusaram a injecao (nota ja
        // montada acima): mesmo caminho, recusa sem fingir visao.
        return recusa_visual(S, user_msg_in, S.visual_nota,
                             stream_stdout, on_token);
    }
    if (usa_visual && reserve_turno < reserve)
        S.visual_nota =
            "janela apertada com a imagem: reserva da resposta "
            "encolheu p/ a imagem caber; a resposta pode cortar";

    auto t0 = std::chrono::steady_clock::now();
    int new_tok = 0;
    if (usa_visual) {
        // Prefill em 3 partes: abertura do turno, imagem (marcadores +
        // forward_embd) e pergunta. tokens_seen guarda -1 nas posicoes
        // de imagem (sampler ignora id negativo; a contagem de janela
        // continua certa). Historico guarda so texto: se a janela
        // recompor depois, a imagem antiga nao volta (limite honesto).
        auto alimenta = [&](const std::vector<int32_t>& ids, bool ultimo) {
            for (size_t i = 0; i < ids.size(); ++i) {
                S.tokens_seen.push_back(ids[i]);
                if (ultimo && i + 1 == ids.size())
                    S.backend->forward(ids[i], S.cached_pos);
                else
                    S.backend->forward_no_logits(ids[i], S.cached_pos);
                ++S.cached_pos;
                ++new_tok;
            }
        };
        alimenta(pre_ids, false);
        for (auto& it : feed_visual) {
            S.tokens_seen.push_back(it.id);
            if (it.emb) S.backend->forward_embd(it.emb, S.cached_pos);
            else S.backend->forward_no_logits(it.id, S.cached_pos);
            ++S.cached_pos;
            ++new_tok;
        }
        alimenta(pos_ids, true);
        S.visual_rota = vis.rota.empty()
            ? "visao:siglip2+lfm2(mmproj)" : vis.rota;
        if (!vis.fonte.empty()) S.visual_rota += " fonte=" + vis.fonte;
        S.visual_rota += " template=" + tmpl_vis.rotulo();
        S.visual_rota += " tokens_imagem=" + std::to_string(vis.n_tokens());
    } else {
        S.tokens_seen.insert(S.tokens_seen.end(), user_ids.begin(), user_ids.end());
        new_tok = (int)S.tokens_seen.size() - S.cached_pos;
        prefill(S, S.tokens_seen, S.cached_pos, (int)S.tokens_seen.size());
        S.cached_pos = (int)S.tokens_seen.size();
    }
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
    bool cancelado = false;
    for (int s = 0; s < S.max_tokens && pos < hard_limit; ++s) {
        if (cancelar && cancelar->load()) { cancelado = true; break; }
        std::memcpy(logits.data(), S.backend->logits(), logits.size() * sizeof(float));
        if (usa_grammar) {
            // Máscara ANTES do sampler (penalidades/temperatura/top-k
            // só veem token que a gramática aceita). EOS/<|im_end|> só
            // liberam com a gramática completa.
            std::vector<int32_t> stops;
            if (eos_id >= 0) stops.push_back(eos_id);
            if (im_end_id >= 0 && im_end_id != eos_id)
                stops.push_back(im_end_id);
            int liberados = grammar.mascarar(logits, S.grammar_pieces,
                                             S.grammar_special, stops,
                                             &S.grammar_index);
            if (liberados == 0) {
                // Beco sem saída: nenhum token do vocab continua o
                // formato. Para e avisa — amostrar do -inf inventaria
                // texto fora da gramática fingindo garantia.
                S.grammar_note =
                    "gramatica sem token possivel neste ponto (vocab nao "
                    "tem peca que continue o formato); resposta parcial";
                break;
            }
        }
        int32_t nx = sampler.sample(logits, S.backend->vocab_size(), S.tokens_seen);

        const std::string& ts = tok.token_str(nx);
        bool is_stop = (nx == eos_id || nx == im_end_id) ||
            ts == "<|endoftext|>" || ts == "<|im_end|>" || ts == "<|eot_id|>" ||
            ts == "</s>" ||
            ts == "<|startoftext|>" || ts == "<start_of_turn>" || ts == "<end_of_turn>";
        if (usa_grammar && !is_stop &&
            !grammar.avancar(S.grammar_pieces[nx])) {
            // A máscara garantiu que cabia; se não avançou, é bug ou
            // peça divergente — para sem encaminhar o token.
            S.grammar_note =
                "gramatica recusou token liberado pela mascara (bug); "
                "resposta parcial";
            break;
        }

        S.tokens_seen.push_back(nx);
        S.backend->forward(nx, pos);
        ++pos;
        S.cached_pos = pos;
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
    if (usa_grammar && S.grammar_note.empty() && !grammar.completo())
        S.grammar_note =
            "resposta cortada antes de completar a gramatica "
            "(max_tokens/janela); o texto parcial pode ser invalido";
    if (usa_grammar && grammar.estourou_limite() &&
        S.grammar_note.find("limite") == std::string::npos)
        S.grammar_note +=
            (S.grammar_note.empty() ? "" : "; ") +
            std::string("gramatica bateu no limite interno de pilhas "
                        "(recursao a esquerda?); garantia incompleta");
    if (!pending.empty() && stream_stdout) { std::fputs(pending.c_str(), stdout); std::fflush(stdout); }
    if (live_stats) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        if (stream_stdout) { std::fputc('\n', stdout); std::fflush(stdout); }  // resumo em linha propria
        std::fprintf(stderr, "[inf] %d tokens em %.2fs = %.2f tok/s\n", gen, el, el > 0 ? gen / el : 0);
    }
    if (S.think) out = strip_think(out);

    // 4) guarda o turno no histórico (só em memória). Cancelado no meio
    // (barge-in): o parcial que ja foi falado entra no historico, mas a
    // janela recompoe no proximo turno — sem <|im_end|> o KV esta aberto.
    if (!out.empty()) {
        // Com imagem no turno, o historico (so texto) anota que houve
        // imagem: numa recomposicao de janela o modelo sabe que viu
        // algo, sem fingir que os embeddings voltaram.
        std::string user_hist = S.visual_rota.empty()
            ? user_msg_in
            : "[imagem enviada ao modelo: " + S.visual_rota + "] " + user_msg_in;
        Turn turn{user_hist, out};
        S.history.push_back(turn);
    }
    if (cancelado || (cancelar && cancelar->load())) S.initialized = false;
    return out;
}

// ---- geracao stateless: ver engine.h ----
static std::string bloco_mensagem(const ChatState& S, const std::string& role,
                                  const std::string& content, bool abrir_assistente) {
    std::string r = (role == "developer") ? "system" : role;
    if (is_plain_model(S)) {
        if (r == "system") return content + "\n\n";
        if (r == "user") return content + "\n";
        if (r == "assistant") return content + "\n";
        return "[resultado de ferramenta]\n" + content + "\n";  // tool
    }
    if (chat_tmpl(S) == "llama3") {
        std::string papel = (r == "tool") ? "user" : r;
        std::string corpo = (r == "tool")
            ? "<tool_response>\n" + content + "\n</tool_response>" : content;
        std::string o = "<|start_header_id|>" + papel + "<|end_header_id|>\n\n" +
                        corpo + "<|eot_id|>";
        if (abrir_assistente) o += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return o;
    }
    // ChatML (qwen/lfm e padrao): resultado de tool volta como turno user
    // delimitado — formato que a familia Qwen viu no treino.
    std::string papel = (r == "tool") ? "user" : r;
    std::string corpo = (r == "tool")
        ? "<tool_response>\n" + content + "\n</tool_response>" : content;
    std::string o = "<|im_start|>" + papel + "\n" + corpo + "<|im_end|>\n";
    if (abrir_assistente) {
        o += "<|im_start|>assistant\n";
        if (empty_think_needed(S)) o += "<think>\n\n</think>\n\n";
    }
    return o;
}

StatelessResult generate_stateless(ChatState& S,
                                   const std::vector<PromptMessage>& messages,
                                   const SamplingParams& sampling,
                                   int max_tokens,
                                   const std::vector<std::string>& stop_seqs) {
    StatelessResult res;
    if (!S.backend) { res.erro = "nenhum modelo carregado"; return res; }
    bool tem_system = false;
    for (auto& m : messages) if (m.role == "system" || m.role == "developer") tem_system = true;
    std::string prompt;
    if (!tem_system) prompt += sys_text(S);
    else if (chat_tmpl(S) == "lfm2" || chat_tmpl(S) == "lfm3") prompt += "<|startoftext|>";
    for (size_t i = 0; i < messages.size(); ++i)
        prompt += bloco_mensagem(S, messages[i].role, messages[i].content,
                                 i + 1 == messages.size());
    if (messages.empty() || (messages.back().role != "user" &&
                             messages.back().role != "tool" &&
                             messages.back().role != "system" &&
                             messages.back().role != "developer")) {
        // Ultima mensagem assistant: abre um turno novo p/ continuar.
        if (is_plain_model(S)) {}
        else if (chat_tmpl(S) == "llama3")
            prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        else {
            prompt += "<|im_start|>assistant\n";
            if (empty_think_needed(S)) prompt += "<think>\n\n</think>\n\n";
        }
    }
    const Tokenizer& tok = S.backend->tokenizer();
    auto prompt_ids = tok.encode(prompt);
    const int budget = context_budget(S);
    const int hard_limit = std::min(budget, S.backend->max_seq_len()) - 2;
    res.prompt_tokens = (int)prompt_ids.size();
    if ((int)prompt_ids.size() >= hard_limit) {
        res.erro = "contexto estourado: prompt tem " + std::to_string(prompt_ids.size()) +
                   " tokens e a janela util e " + std::to_string(hard_limit) +
                   " (nada foi truncado em silencio)";
        return res;
    }
    if (max_tokens < 1) max_tokens = 1;
    S.backend->reset();
    prefill(S, prompt_ids, 0, (int)prompt_ids.size());
    int pos = (int)prompt_ids.size();

    Sampler sampler(sampling);
    sampler.set_special_ids(tok.bos_id(), tok.eos_id());
    std::vector<float> logits(S.backend->vocab_size());
    std::vector<int32_t> historico_ids = prompt_ids;
    const int32_t eos_id = tok.eos_id();
    const int32_t im_end_id = tok.id_of("<|im_end|>");
    const int32_t think_open_id = S.backend->think_open_id();
    const int32_t think_close_id = S.backend->think_close_id();
    bool think_open = false;
    std::string out;
    int gen = 0;
    res.finish_reason = "length";
    for (int passo = 0; passo < max_tokens && pos < hard_limit; ++passo) {
        std::memcpy(logits.data(), S.backend->logits(), logits.size() * sizeof(float));
        int32_t nx = sampler.sample(logits, S.backend->vocab_size(), historico_ids);
        historico_ids.push_back(nx);
        S.backend->forward(nx, pos);
        ++pos;
        const std::string& ts = tok.token_str(nx);
        bool is_stop = (nx == eos_id || nx == im_end_id) ||
            ts == "<|endoftext|>" || ts == "<|im_end|>" || ts == "<|eot_id|>" ||
            ts == "<|startoftext|>" || ts == "<start_of_turn>" || ts == "<end_of_turn>";
        if (is_stop && S.think && think_open) continue;  // fim dentro do <think> nao e fim
        if (is_stop) { res.finish_reason = "stop"; break; }
        if (nx == think_open_id) think_open = true;
        else if (nx == think_close_id) think_open = false;
        out += tok.decode({nx}, false);
        ++gen;
        bool cortou = false;
        for (auto& seq : stop_seqs) {
            if (!seq.empty() && out.size() >= seq.size() &&
                out.compare(out.size() - seq.size(), seq.size(), seq) == 0) {
                out.resize(out.size() - seq.size());  // stop nao entra na saida
                cortou = true;
                break;
            }
        }
        if (cortou) { res.finish_reason = "stop"; break; }
    }
    if (S.think) out = strip_think(out);
    // KV foi reusado: janela da conversa recompoe no proximo turno;
    // historico e ramificacoes NAO foram tocados.
    S.initialized = false;
    S.cached_pos = 0;
    S.tokens_seen.clear();
    res.ok = true;
    res.text = out;
    res.completion_tokens = gen;
    return res;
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
