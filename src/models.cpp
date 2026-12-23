#include "luna/models.h"
#include "luna/gguf.h"
#include "luna/backend.h"
#include "luna/transcricao.h"
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace fs = std::filesystem;

namespace luna {

static std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool is_gguf_file(const fs::path& p) {
    return lower_arch(p.extension().string()) == ".gguf";
}

// Identidade de um arquivo (ou pasta) no disco: o mesmo arquivo
// alcançado por dois caminhos (symlink, bind mount, pasta repetida em
// $LUNA_MODELS_DIR) tem o mesmo par (dispositivo, inode). Comparar só
// o caminho escrito não basta: no Termux, ~/storage/shared/Modelos é
// um link para /storage/emulated/0/Modelos, e o `canonical()` pode
// falhar em alguns caminhos do Android — o par (dev, inode) não
// depende de resolver o caminho. No Windows, sem stat POSIX, cai
// para o caminho canônico.
static std::string file_identity_key(const fs::path& p) {
#ifndef _WIN32
    struct stat st {};
    if (::stat(p.c_str(), &st) == 0) {
        return "dev=" + std::to_string((unsigned long long)st.st_dev) +
               ":ino=" + std::to_string((unsigned long long)st.st_ino);
    }
#endif
    std::error_code ec;
    fs::path c = fs::canonical(p, ec);
    if (!ec) return "canon=" + c.string();
    return "abs=" + fs::weakly_canonical(fs::absolute(p, ec)).string();
}

bool is_stt_model(const ModelEntry& m) {
    auto s = stt::stt_support(m.arch);
    return s == stt::SttSupport::Supported ||
           s == stt::SttSupport::RecognizedNoBackend;
}

bool is_runnable_model(const ModelEntry& m) {
    // arch "clip" = projetor de visão (mmproj), não modelo de linguagem.
    // arch de STT (whisper etc.) também não: ouve áudio, não gera texto
    // — oferecê-lo em run/chat só renderia erro de carga confuso.
    // Arquivo quebrado (arch "?") continua candidato: ele falha depois,
    // na carga, com o erro de GGUF inválido.
    return m.arch != "clip" && !is_stt_model(m);
}

static ModelEntry entry_from_path(const fs::path& p) {
    ModelEntry m;
    m.path = p.string();
    m.filename = p.filename().string();
    std::error_code szec;
    m.size_mb = (uint64_t)fs::file_size(p, szec) / (1024 * 1024);

    // Leitura rápida só pra pegar a arquitetura — GgufFile usa mmap,
    // então isso não copia o arquivo inteiro pra memória, só lê os
    // metadados do início do arquivo.
    GgufFile g;
    if (g.load(m.path)) { m.arch = g.arch(); m.load_ok = true; }
    else { m.arch = "?"; m.load_ok = false; }
    return m;
}

std::vector<ModelEntry> discover_models(const std::string& dir) {
    std::vector<ModelEntry> out;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return out;

    for (auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        auto p = entry.path();
        if (!is_gguf_file(p)) continue;
        out.push_back(entry_from_path(p));
    }

    std::sort(out.begin(), out.end(), [](const ModelEntry& a, const ModelEntry& b) {
        return a.filename < b.filename;
    });
    return out;
}

bool resolve_model_path(const std::string& query,
                         const std::vector<std::string>& search_dirs,
                         std::string& out_path,
                         std::vector<ModelEntry>& candidates,
                         ResolveKind kind) {
    candidates.clear();

    // 1) caminho direto que já existe — usa sem procurar em nada
    std::error_code ec;
    if (fs::exists(query, ec) && fs::is_regular_file(query, ec)) {
        out_path = query;
        return true;
    }

    // 2) procura por substring (case-insensitive) do nome do arquivo em
    //    cada diretório de busca, só com o tipo pedido e sem repetir o
    //    mesmo arquivo físico alcançado por dois caminhos.
    auto aceita = [&](const ModelEntry& m) {
        switch (kind) {
            case ResolveKind::Any:      return true;
            case ResolveKind::Runnable: return is_runnable_model(m);
            case ResolveKind::Mmproj:   return m.arch == "clip";
            case ResolveKind::Stt:      return is_stt_model(m);
        }
        return false;
    };
    std::string q = lower_arch(query);
    std::set<std::string> vistos;  // identidade (dev+inode): mesma pasta por dois nomes não duplica
    for (auto& dir : search_dirs) {
        for (auto& m : discover_models(dir)) {
            if (!aceita(m)) continue;
            if (lower_arch(m.filename).find(q) == std::string::npos) continue;
            if (!vistos.insert(file_identity_key(fs::path(m.path))).second) continue;
            candidates.push_back(m);
        }
    }

    if (candidates.size() == 1) {
        out_path = candidates[0].path;
        return true;
    }
    return false; // 0 ou >1 — chamador decide o que mostrar
}

// ---------------------------------------------------------------------------
// Busca de modelos (scan)
// ---------------------------------------------------------------------------

static std::string home_dir() {
    const char* h = std::getenv("HOME");
    if (h && *h) return h;
    h = std::getenv("USERPROFILE");  // Windows
    if (h && *h) return h;
    return "";
}

static void add_unique(std::vector<std::string>& out, const std::string& dir) {
    if (dir.empty()) return;
    for (auto& d : out) if (d == dir) return;
    out.push_back(dir);
}

std::vector<std::string> default_model_dirs() {
    std::vector<std::string> dirs;
    // Variável de ambiente primeiro: o usuário manda onde estão os modelos.
    // Aceita vários caminhos separados por ':' (PATH do Unix).
    if (const char* env = std::getenv("LUNA_MODELS_DIR")) {
        std::string s = env;
        size_t pos = 0;
        while (pos <= s.size()) {
            size_t sep = s.find(':', pos);
            add_unique(dirs, trim(s.substr(pos, sep == std::string::npos ? sep : sep - pos)));
            if (sep == std::string::npos) break;
            pos = sep + 1;
        }
    }
    add_unique(dirs, "models");
    add_unique(dirs, "Modelos");  // pasta "Modelos" do Android (ex: /storage/emulated/0/Modelos)
    add_unique(dirs, ".");
    std::string home = home_dir();
    if (!home.empty()) {
        add_unique(dirs, home + "/models");
        add_unique(dirs, home + "/Modelos");
        add_unique(dirs, home + "/.luna/models");
        add_unique(dirs, home + "/Download");
        add_unique(dirs, home + "/storage/downloads");  // Termux: storage compartilhado
        add_unique(dirs, home + "/storage/shared/Modelos");  // Termux: /storage/emulated/0/Modelos
    }
    add_unique(dirs, "/sdcard/Download");
    add_unique(dirs, "/storage/emulated/0/Download");
    add_unique(dirs, "/storage/emulated/0/Modelos");  // pasta "Modelos" do Android
    return dirs;
}

// Pastas que claramente não guardam modelos: entrar nelas só faria o
// scan varrer o celular/PC inteiro à toa (e travar no Termux).
static bool skip_dir_name(const std::string& name) {
    static const char* skip[] = {
        ".git", ".cache", ".Trash", "node_modules", "__pycache__",
        "Android", "DCIM", "Pictures", "Music", "Movies", "Alarms",
        "Ringtones", "Notifications", "Podcasts",
    };
    std::string low = lower_arch(name);
    for (auto* s : skip) if (low == s) return true;
    // Pastas ocultas (começam com '.') também não guardam modelos —
    // a raiz em si (ex: ~/.luna/models) já é passada explicitamente,
    // então pular as subpastas ocultas não perde nada.
    if (!name.empty() && name[0] == '.') return true;
    return false;
}

std::vector<ModelEntry> scan_models(const std::vector<std::string>& roots, int max_depth) {
    std::vector<ModelEntry> out;
    if (max_depth < 0) max_depth = 0;
    const size_t kMaxFiles = 1000;
    // Desduplicação pela identidade do arquivo no disco (dev+inode),
    // não só pelo caminho escrito: a mesma pasta por dois nomes
    // (ex: /storage/emulated/0/Modelos e ~/storage/shared/Modelos no
    // Termux) não duplica nem a raiz nem os arquivos. Conjuntos
    // separados para raízes e arquivos: uma raiz e um arquivo nunca
    // têm a mesma identidade, mas misturar os dois escondia o motivo.
    std::set<std::string> seen_roots;  // diretório-raiz já varrido
    std::set<std::string> seen_files;  // arquivo .gguf já listado

    for (auto& root : roots) {
        std::error_code ec;
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        if (!seen_roots.insert(file_identity_key(fs::path(root))).second) continue;  // raiz já varrida por outro nome

        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        fs::recursive_directory_iterator end;
        for (; it != end; it.increment(ec)) {
            if (ec) break;
            if (out.size() >= kMaxFiles) break;
            const fs::path& p = it->path();
            std::error_code sec;
            if (it->is_directory(sec)) {
                if (it.depth() > max_depth) { it.disable_recursion_pending(); continue; }
                if (skip_dir_name(p.filename().string())) it.disable_recursion_pending();
                continue;
            }
            if (it.depth() > max_depth) continue;
            if (!it->is_regular_file(sec)) continue;
            if (!is_gguf_file(p)) continue;
            // Mesmo arquivo alcançado por dois caminhos (link, bind mount).
            if (!seen_files.insert(file_identity_key(p)).second) continue;
            out.push_back(entry_from_path(p));
        }
    }

    std::sort(out.begin(), out.end(), [](const ModelEntry& a, const ModelEntry& b) {
        if (a.filename != b.filename) return a.filename < b.filename;
        return a.path < b.path;
    });
    return out;
}

std::vector<ModelEntry> scan_models_default() {
    return scan_models(default_model_dirs(), 3);
}

bool select_model_by_input(const std::vector<ModelEntry>& models,
                           const std::string& input,
                           std::string& out_path,
                           std::vector<ModelEntry>& candidates) {
    candidates.clear();
    // mmproj nunca é escolha de modelo: filtra antes de numerar, para
    // o número e o nome parcial baterem com a lista de escolha que o
    // run/chat/auto mostra (o scan continua listando o mmproj).
    std::vector<ModelEntry> runnable;
    for (auto& m : models) if (is_runnable_model(m)) runnable.push_back(m);
    const std::vector<ModelEntry>& lista = runnable;  // daqui pra frente, só modelos rodáveis
    std::string s = trim(input);
    if (s.empty() || lista.empty()) return false;

    // Número: posição na lista (1 = primeiro).
    bool all_digits = true;
    for (char c : s) if (!std::isdigit((unsigned char)c)) all_digits = false;
    if (all_digits) {
        long n = std::strtol(s.c_str(), nullptr, 10);
        if (n >= 1 && n <= (long)lista.size()) {
            out_path = lista[(size_t)n - 1].path;
            return true;
        }
        return false;  // fora da lista: não adivinha
    }

    // Nome parcial (sem diferenciar maiúsculas/minúsculas).
    std::string q = lower_arch(s);
    for (auto& m : lista) {
        if (lower_arch(m.filename).find(q) != std::string::npos ||
            lower_arch(m.path).find(q) != std::string::npos)
            candidates.push_back(m);
    }
    if (candidates.size() == 1) {
        out_path = candidates[0].path;
        return true;
    }
    return false;  // 0 ou >1 — chamador mostra as opções
}

}
