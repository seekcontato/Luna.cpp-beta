#pragma once
#include "luna/gguf.h"
#include "luna/tokenizer.h"
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace luna {

// Teto do lote de prefill (tokens processados de uma vez), fonte unica
// pra engine e backends com lote de verdade (qwen2/llama, qwen3): antes
// cada um parseava LUNA_BATCH por conta e todos travavam em 32, entao
// prompt longo relia os pesos a cada 32 tokens mesmo com RAM sobrando.
// Agora o teto e 128, mas o PADRAO continua 32: os buffers de lote sao
// dimensionados por este valor no load, entao so quem pede
// LUNA_BATCH=64/128 paga a RAM extra dos buffers (medido no relatorio
// da frente performance: ~2,7 MiB a cada +32 tokens no Qwen2.5-0.5B).
// LUNA_BATCH=1 volta ao modo antigo (1 token por vez). Valor fora da
// faixa e preso em [1,128]; lixo nao numerico vira 0 no atoi e cai em 1
// (comportamento historico dos tres parses antigos).
inline int prefill_batch_cap_parse(const char* e) {
    int v = (e && *e) ? std::atoi(e) : 32;
    if (v < 1) v = 1;
    if (v > 128) v = 128;
    return v;
}
inline int prefill_batch_cap() {
    static int cached = -1;
    if (cached < 0) cached = prefill_batch_cap_parse(std::getenv("LUNA_BATCH"));
    return cached;
}

class IArchBackend {
public:
    virtual ~IArchBackend() = default;

    virtual bool load(GgufFile& g) = 0;
    virtual void forward(int32_t token, int pos) = 0;

    // Alimenta um vetor de embedding já pronto (ex: de imagem) em vez
    // do embedding de um token. É assim que os embeddings de imagem do
    // encoder de visão entram no LLM: cada token de imagem ocupa uma
    // posição da sequência com o seu vetor de hidden. Padrão: não
    // suportado (não faz nada) — backends que implementam devolvem
    // true em supports_forward_embd(). Ver include/luna/vision.h.
    virtual void forward_embd(const float* emb, int pos) { (void)emb; (void)pos; }
    virtual bool supports_forward_embd() const { return false; }

    // Processa n tokens de uma vez, começando na posição start_pos.
    //
    // Backends com prefill em lote de verdade (qwen2/qwen3/gpt2) sobrescrevem
    // isto: os pesos são lidos da RAM uma vez por lote em vez de uma vez por
    // token. O padrão (lfm2/lfm3, que não têm lote) é um token por vez, mas
    // SEM o LM head nos tokens intermediários: durante o prefill ninguém lê
    // os logits deles — só os do último token importam pra amostrar o
    // próximo. O LM head é o matmul mais caro (vocab × hidden; no LFM2.5
    // são 65536 linhas), então calculá-lo em cada token do prompt era pagar
    // a parte mais cara do forward pra jogar fora. forward_no_logits()
    // mantém KV cache e estado do conv idênticos; só pula a projeção final.
    // want_logits=false: nem o último token calcula o LM head (chunk
    // intermediário de um prefill maior — os logits seriam descartados).
    virtual void forward_batch(const int32_t* tokens, int n, int start_pos,
                               bool want_logits = true) {
        int p = start_pos;
        for (int i = 0; i + 1 < n; ++i) forward_no_logits(tokens[i], p++);
        if (n > 0) {
            if (want_logits) forward(tokens[n - 1], p);
            else             forward_no_logits(tokens[n - 1], p);
        }
    }

    virtual void reset() = 0;

    // ---- Embeddings (1.7.0): hidden state do último token processado ----
    // Depois de forward()/forward_no_logits(), o vetor hidden final (já
    // normalizado pela norm de saída) fica disponível aqui — é o que o
    // comando `luna embed` usa, sem precisar do LM head. Padrão: sem
    // suporte (hidden_size 0, hidden_state nulo).
    virtual int hidden_size() const { return 0; }
    virtual const float* hidden_state() const { return nullptr; }

    // Processa um token sem calcular o LM head (logits): o hidden final
    // fica em hidden_state(). Pular o LM head importa — no Qwen2.5 são
    // 151936 linhas, ~40% do custo do forward. Padrão: forward normal
    // (backends sem a otimização continuam funcionando, só mais lentos).
    virtual void forward_no_logits(int32_t token, int pos) { forward(token, pos); }

    virtual const float* logits() const = 0;
    virtual int   vocab_size() const = 0;
    virtual int   max_seq_len() const = 0;
    virtual const Tokenizer& tokenizer() const = 0;

    virtual std::string chat_template() const = 0;
    virtual bool supports_thinking() const { return false; }
    virtual int32_t think_open_id()  const { return -1; }
    virtual int32_t think_close_id() const { return -1; }
    virtual std::string model_name() const = 0;
};

// -----------------------------------------------------------------------------
// Suporte por família de modelos locais.
//
// Regra central deste arquivo (a única fonte de verdade sobre "qual arch
// roda com qual backend"):
//   - Uma família é um prefixo + número principal: "lfm1", "lfm2",
//     "qwen2", "qwen3", "gpt2", ...
//   - Qualquer sub-versão da mesma linha — "lfm1.2", "lfm2.5", "qwen2.5",
//     "qwen3.1", "lfm3.1", "gpt2.0" — com separador ('.', '_' ou '-')
//     seguido só de dígitos cai na mesma família. É assim que um modelo
//     local .gguf é aceito sem precisar do nome exato: o luna lê
//     general.architecture do arquivo e resolve a família aqui.
//   - Sufixo com letras NÃO casa ("qwen2moe", "qwen2vl", "lfm2-bidir"):
//     são arquiteturas diferentes, com outros tensores.
//   - Dígitos colados NÃO casam ("qwen35" não é "qwen3 versão 5": é o
//     Qwen3.5, de camadas híbridas).
//
// E a regra de honestidade, que é o ponto desta tabela: uma família só é
// mapeada para um backend existente quando o layout de tensores é
// comprovadamente o mesmo. Quando não é — LFM1 não é LFM2, Qwen1 não é
// Qwen2 — a família é registrada como RECONHECIDA MAS SEM BACKEND, com o
// motivo em português, em vez de cair silenciosamente num backend errado
// e gerar lixo ou crash. Ver os motivos em cada entrada abaixo:
//
//   - lfm1: geração anterior da Liquid AI. O LFM2 é explicitamente uma
//     arquitetura NOVA (híbrido: shortconv com gates + GQA) e o LFM1-7B
//     foi usado só como teacher na destilação do LFM2. Não há arch
//     "lfm1" no llama.cpp. Rodar com o backend lfm2 seria errado.
//   - qwen (Qwen 1.x/1.5, arch "qwen"): MHA em vez de GQA, bias nas
//     projeções, LogN + dynamic NTK em vez de YaRN, sem sliding window.
//     O backend qwen2 espera GQA/YaRN.
//   - qwen35, qwen2moe/qwen3moe/lfm2moe, qwen2vl/qwen3vl, llama4,
//     gemma, phi, gptj/gptneox, mistral3, deepseek, mamba: arquiteturas
//     próprias (MoE, visão, SSM, etc.), cada uma com tensores próprios.
//   - llama (Llama 2/3, Mistral denso...): TEM backend — mesmo desenho
//     do qwen2 (RMSNorm/GQA/SwiGLU), mas RoPE intercalado (NORM) pelo
//     layout permutado dos pesos Q/K no GGUF, sem bias, template de
//     headers do Llama 3, [INST] do Llama 2/Mistral (SentencePiece
//     com scores + byte fallback). MoE e YaRN sao recusados no load
//     com o motivo (ver include/luna/llama.h).
//
// Para adicionar suporte de verdade a uma família reconhecida, porte um
// backend próprio (ver README, "Adicionar uma arquitetura nova") e troque
// o `backend` dela de nullptr para o nome do backend, nesta tabela —
// nada mais precisa mudar: factory, validate, inspect, models e run
// passam a aceitá-la automaticamente.
// -----------------------------------------------------------------------------

struct FamilyDef {
    const char* match;    // como a arch aparece no GGUF ("qwen2", "qwen1", "llama3", ...)
    const char* family;   // família canônica ("qwen2", "qwen", "llama", ...)
    const char* backend;  // backend registrado em factory.cpp, ou nullptr (sem backend)
    const char* note;     // motivo, em pt-BR, quando não há backend (nullptr quando há)
};

inline std::string lower_arch(std::string s) {
    for (auto& c : s) c = (char)((c >= 'A' && c <= 'Z') ? c + 32 : c);
    return s;
}

// Tabela ordenada por tamanho do `match` (maior primeiro), para o prefixo
// mais longo ganhar: "qwen2moe" antes de "qwen2", "gemma3n" antes de
// "gemma3", "llama3" antes de "llama", "qwen1" antes de "qwen".
inline const FamilyDef* family_defs(size_t& n_out) {
    static const FamilyDef kDefs[] = {
        // ---- com backend (suportadas) ----
        {"qwen2",  "qwen2",  "qwen2", nullptr},
        {"qwen3",  "qwen3",  "qwen3", nullptr},
        {"lfm2",   "lfm2",   "lfm2",  nullptr},
        {"lfm3",   "lfm3",   "lfm3",  nullptr},
        {"gpt2",   "gpt2",   "gpt2",  nullptr},
        {"llama3", "llama",  "llama", nullptr},
        {"llama2", "llama",  "llama", nullptr},
        {"llama",  "llama",  "llama", nullptr},
        // ---- reconhecidas, sem backend ----
        {"qwen2moe", "qwen2moe", nullptr, "MoE: tem tensores de especialistas, nao e um Qwen2 denso."},
        {"qwen3moe", "qwen3moe", nullptr, "MoE: tem tensores de especialistas, nao e um Qwen3 denso."},
        {"lfm2moe",  "lfm2moe",  nullptr, "MoE: tem tensores de especialistas, nao e um LFM2 denso."},
        {"qwen2vl",  "qwen2vl",  nullptr, "vision-language: precisa de projector/mmproj, alem do LLM."},
        {"qwen3vl",  "qwen3vl",  nullptr, "vision-language: precisa de projector/mmproj, alem do LLM."},
        {"lfm2-bidir", "lfm2-bidir", nullptr, "LFM2 bidirecional (embedding): nao e causal, nao gera texto."},
        {"gemma3n",  "gemma3n",  nullptr, "Gemma 3n: arquitetura propria do Google, sem backend neste build."},
        {"qwen35",   "qwen35",   nullptr, "Qwen3.5: camadas hibridas, outra arquitetura — nao e 'qwen3 versao 5'."},
        {"deepseek2", "deepseek2", nullptr, "DeepSeek-V2: MLA/MoE, arquitetura propria, sem backend neste build."},
        {"deepseek", "deepseek", nullptr, "DeepSeek: MLA/MoE, arquitetura propria, sem backend neste build."},
        {"gemma3",   "gemma3",   nullptr, "Gemma 3: arquitetura propria do Google, sem backend neste build."},
        {"gemma2",   "gemma2",   nullptr, "Gemma 2: arquitetura propria do Google, sem backend neste build."},
        {"gemma",    "gemma",    nullptr, "Gemma 1: arquitetura propria do Google, sem backend neste build."},
        {"llama4",   "llama4",   nullptr, "Llama 4: arquitetura propria da Meta, sem backend neste build."},
        {"mistral3", "mistral3", nullptr, "Mistral 3: arquitetura propria, sem backend neste build."},
        {"gptneox",  "gptneox",  nullptr, "GPT-NeoX: parecido com GPT-2, mas com RoPE e layout diferente — nao cabe no backend gpt2."},
        {"mamba2",   "mamba2",   nullptr, "Mamba 2: SSM, sem atencao — precisa de outro motor."},
        {"mamba",    "mamba",    nullptr, "Mamba: SSM, sem atencao — precisa de outro motor."},
        {"qwen1",    "qwen",     nullptr, "Qwen 1.x/1.5: MHA em vez de GQA, bias nas projecoes, LogN + dynamic NTK em vez de YaRN, sem sliding window. O backend qwen2 espera GQA/YaRN."},
        {"qwen",     "qwen",     nullptr, "Qwen 1.x/1.5 (arch 'qwen'): MHA em vez de GQA, bias nas projecoes, LogN + dynamic NTK em vez de YaRN, sem sliding window. O backend qwen2 espera GQA/YaRN."},
        {"lfm1",     "lfm1",     nullptr, "LFM 1.x: geracao anterior da Liquid AI, arquitetura diferente do LFM2. O LFM2 e uma arquitetura nova (hibrido: shortconv com gates + GQA) e o LFM1-7B foi usado so como teacher na destilacao do LFM2. Nao ha arch 'lfm1' no llama.cpp."},
        {"phi3",     "phi3",     nullptr, "Phi 3: arquitetura propria da Microsoft, sem backend neste build."},
        {"phi2",     "phi2",     nullptr, "Phi 2: arquitetura propria da Microsoft, sem backend neste build."},
        {"gptj",     "gptj",     nullptr, "GPT-J: parecido com GPT-2, mas com RoPE e layout diferente — nao cabe no backend gpt2."},
    };
    n_out = sizeof(kDefs) / sizeof(kDefs[0]);
    return kDefs;
}

inline const FamilyDef* find_family_def(const std::string& arch) {
    std::string a = lower_arch(arch);
    if (a.empty()) return nullptr;
    size_t n = 0;
    const FamilyDef* defs = family_defs(n);
    // 1) casamento exato ("lfm1", "qwen35", "qwen2moe", ...)
    for (size_t i = 0; i < n; ++i)
        if (a == defs[i].match) return &defs[i];
    // 2) sub-versão: prefixo + separador + só dígitos/separadores
    //    ("lfm1.2", "lfm2.5", "qwen2.5", "qwen3.1", "gpt2.0", ...)
    for (size_t i = 0; i < n; ++i) {
        const std::string m = defs[i].match;
        if (a.size() <= m.size() || a.compare(0, m.size(), m) != 0) continue;
        char first = a[m.size()];
        if (first != '.' && first != '_' && first != '-') continue;
        bool ok = false;
        for (size_t j = m.size() + 1; j < a.size(); ++j) {
            char c = a[j];
            if (c >= '0' && c <= '9') ok = true;
            else if (c == '.' || c == '_' || c == '-') continue;
            else { ok = false; break; }
        }
        if (ok) return &defs[i];
    }
    return nullptr;
}

// Família canônica de uma arch ("qwen2.5" -> "qwen2", "lfm1.2" -> "lfm1",
// "qwen35" -> "qwen35"). Para arch desconhecida, mantém o comportamento
// antigo: a parte antes do primeiro '.'.
inline std::string arch_family(const std::string& arch) {
    if (const FamilyDef* d = find_family_def(arch)) return d->family;
    std::string a = lower_arch(arch);
    auto dot = a.find('.');
    return dot == std::string::npos ? a : a.substr(0, dot);
}

enum class ArchSupport { Supported, RecognizedNoBackend, Unknown };

inline ArchSupport arch_support(const std::string& arch) {
    const FamilyDef* d = find_family_def(arch);
    if (!d) return ArchSupport::Unknown;
    return d->backend ? ArchSupport::Supported : ArchSupport::RecognizedNoBackend;
}

// Motivo, em pt-BR, quando a família é reconhecida mas não tem backend.
// Vazio quando há backend ou a arch é desconhecida.
inline std::string family_note(const std::string& arch) {
    const FamilyDef* d = find_family_def(arch);
    return (d && !d->backend && d->note) ? std::string(d->note) : std::string();
}

// Mensagem pronta, em pt-BR, para mostrar quando um modelo local não roda.
// Vazia quando a arch é suportada.
inline std::string arch_support_message(const std::string& arch) {
    switch (arch_support(arch)) {
        case ArchSupport::Supported: return std::string();
        case ArchSupport::RecognizedNoBackend: {
            std::string fam = arch_family(arch);
            return "familia '" + fam + "' reconhecida (arch '" + arch +
                   "'), mas sem backend implementado neste build: " +
                   family_note(arch) +
                   " Para suportar, e preciso portar um backend '" + fam +
                   "' (ver README, 'Adicionar uma arquitetura nova').";
        }
        case ArchSupport::Unknown:
            return "arquitetura '" + arch +
                   "' desconhecida neste build. Familias com backend: qwen2, qwen3, "
                   "lfm2, lfm3, gpt2, llama. Rode 'luna families' para ver a lista completa.";
    }
    return std::string();
}

// Listas para o comando `luna families` (famílias canônicas, sem repetir).
inline std::vector<std::string> supported_family_names() {
    std::vector<std::string> out;
    size_t n = 0;
    const FamilyDef* defs = family_defs(n);
    for (size_t i = 0; i < n; ++i) {
        if (!defs[i].backend) continue;
        std::string f = defs[i].family;
        bool seen = false;
        for (auto& x : out) if (x == f) seen = true;
        if (!seen) out.push_back(f);
    }
    return out;
}

inline std::vector<std::string> recognized_family_names() {
    std::vector<std::string> out;
    size_t n = 0;
    const FamilyDef* defs = family_defs(n);
    for (size_t i = 0; i < n; ++i) {
        if (defs[i].backend) continue;
        std::string f = defs[i].family;
        bool seen = false;
        for (auto& x : out) if (x == f) seen = true;
        if (!seen) out.push_back(f);
    }
    return out;
}

// Factory
using BackendFactory = std::unique_ptr<IArchBackend>(*)();
void register_backend(const std::string& arch, BackendFactory f);
std::unique_ptr<IArchBackend> create_backend(const std::string& arch);
bool is_arch_supported(const std::string& arch);

// Força link (static lib pode descartar TUs não referenciados)
void force_link_backends();

}
