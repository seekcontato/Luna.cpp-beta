#include "luna/backend.h"
#include "luna/qwen2.h"
#include "luna/qwen3.h"
#include "luna/lfm2.h"
#include "luna/lfm3.h"
#include "luna/gpt2.h"
#include "luna/llama.h"
#include <unordered_map>

namespace luna {

static std::unordered_map<std::string, BackendFactory>& registry() {
    static std::unordered_map<std::string, BackendFactory> r;
    return r;
}

void register_backend(const std::string& arch, BackendFactory f) {
    registry()[arch] = f;
}

std::unique_ptr<IArchBackend> create_backend(const std::string& arch) {
    // A tabela de famílias é a fonte de verdade: uma família reconhecida
    // sem backend (ex: lfm1) nunca devolve um backend de outra família.
    const FamilyDef* def = find_family_def(arch);
    if (def && !def->backend) return nullptr;
    if (def && def->backend) {
        auto it = registry().find(def->backend);
        if (it != registry().end()) return it->second();
        return nullptr;
    }

    auto it = registry().find(arch);
    if (it != registry().end()) return it->second();

    // Fallback por família: "lfm2.1" cai no backend "lfm2", "qwen2.5" cai
    // em "qwen2", etc. — cobre versões de ponto sem registrar cada uma.
    it = registry().find(arch_family(arch));
    if (it != registry().end()) return it->second();

    return nullptr;
}

bool is_arch_supported(const std::string& arch) {
    // Suportada = família com backend na tabela E backend registrado.
    // "lfm1" é reconhecida, mas não suportada: não cai aqui.
    const FamilyDef* def = find_family_def(arch);
    if (!def || !def->backend) return false;
    return registry().count(def->backend) > 0;
}

static bool reg_qwen2 = [] {
    register_backend("qwen2", []() -> std::unique_ptr<IArchBackend> {
        return std::make_unique<Qwen2Backend>();
    });
    return true;
}();

static bool reg_qwen3 = [] {
    register_backend("qwen3", []() -> std::unique_ptr<IArchBackend> {
        return std::make_unique<Qwen3Backend>();
    });
    return true;
}();

static bool reg_lfm2 = [] {
    register_backend("lfm2", []() -> std::unique_ptr<IArchBackend> {
        return std::make_unique<Lfm2Backend>();
    });
    return true;
}();

static bool reg_lfm3 = [] {
    register_backend("lfm3", []() -> std::unique_ptr<IArchBackend> {
        return std::make_unique<Lfm3Backend>();
    });
    return true;
}();

static bool reg_gpt2 = [] {
    register_backend("gpt2", []() -> std::unique_ptr<IArchBackend> {
        return std::make_unique<Gpt2Backend>();
    });
    return true;
}();

static bool reg_llama = [] {
    register_backend("llama", []() -> std::unique_ptr<IArchBackend> {
        return std::make_unique<LlamaBackend>();
    });
    return true;
}();

// Força o linker a não descartar os .o dos backends (eles só se registram
// via efeito colateral de inicialização estática, nunca são chamados
// diretamente) — chame isso uma vez no main() antes de usar create_backend.
void force_link_backends() {
    (void)reg_qwen2;
    (void)reg_qwen3;
    (void)reg_lfm2;
    (void)reg_lfm3;
    (void)reg_gpt2;
    (void)reg_llama;
}

}
