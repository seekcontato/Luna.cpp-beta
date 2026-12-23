#include "luna/gguf.h"
#include "luna/gpu.h"
#include "luna/mmproj.h"
#include "luna/vision.h"
#include "luna/quant.h"
#include "luna/backend.h"
#include "luna/engine.h"
#include "luna/models.h"
#include "luna/sysinfo.h"
#include "luna/httpserver.h"
#include "luna/embed.h"
#include "luna/pool.h"
#include "luna/apikey.h"
// Pecas novas do cerebro (frentes paralelas opiniao/sono/puro): a
// interface detecta o header em tempo de compilacao e liga o que ja
// existe; o que ainda nao existe vira declaracao honesta no comando,
// nunca fingimento. Ponto exato de ligacao de cada peca: ver os
// comentarios em opiniao_texto()/dormir_texto()/resposta_sem_modelo().
#if __has_include("luna/cerebro_opiniao.h")
#include "luna/cerebro_opiniao.h"
#define LUNA_CEREBRO_TEM_OPINIAO 1
#endif
#if __has_include("luna/cerebro_sono.h")
#include "luna/cerebro_sono.h"
#define LUNA_CEREBRO_TEM_SONO 1
#endif
#if __has_include("luna/cerebro_puro.h")
#include "luna/cerebro_puro.h"
#define LUNA_CEREBRO_TEM_PURO 1
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <filesystem>
#ifndef _WIN32
#include <unistd.h>
#include <poll.h>
#endif

using namespace luna;

static const std::vector<std::string> DEFAULT_MODEL_DIRS = {"models", "."};

static void usage(const char* p) {
    std::fprintf(stderr,
        "luna-lite\n"
        "Uso:\n"
        "  %s run     [modelo|nome-parcial] [\"pergunta\"] [--max N] [--temp F] [--out arquivo.txt]\n"
        "             sem modelo: lista os .gguf achados e deixa voce escolher pelo numero\n"
        "  %s auto    [-m <modelo>] [--max N] [--temp F]  (escolhe o modelo e pergunta o que voce quer)\n"
        "  %s chat    [-m <modelo|nome-parcial>] [--ctx N] [--temp F] [--max N]\n"
        "             sem -m: lista os .gguf achados e deixa voce escolher pelo numero\n"
        "  %s scan    [pasta...]           (procura .gguf nas pastas de modelo)\n"
        "  %s procurar [pasta...]          (mesmo que 'scan')\n"
        "  %s serve   [-m <modelo>] [--port N] [--dir <pasta-de-modelos>]\n"
        "  %s bench   <modelo>             (mede tok/s; use com LUNA_THREADS=N pra achar o melhor N)\n"
        "  %s verify  <modelo> [--text T]  (confere: caminho em lote == caminho antigo?)\n"
        "  %s about   <modelo>             (quem e o modelo: nome, parametros, quantizacao, contexto)\n"
        "  %s embed   -m <modelo> [--pooling last|mean] [--max-tokens N] [--save arq.emb] \"texto\"\n"
        "             (embedding do texto: vetor normalizado, sem gerar texto)\n"
        "  %s similaridade -m <modelo> [--pooling last|mean] \"texto A\" \"texto B\"\n"
        "             (cosseno entre os embeddings dos dois textos)\n"
        "  %s models  [pasta] [--all|--scan] (lista .gguf; --all procura em todas as pastas de modelo)\n"
        "  %s inspect <modelo>\n"
        "  %s dump    <modelo> [filtro]\n"
        "  %s tokenize <modelo> \"texto\"\n"
        "  %s validate <modelo>           (diagnostico: GGUF, backend, tokenizer em portugues)\n"
        "  %s mmproj <arquivo> [--modelo <llm>]  (valida um projetor de visao .gguf)\n"
        "  %s describe -m <modelo-vl> --mmproj <arquivo> --image <foto> \"pergunta\" [--max N] [--temp F] [--tile-size N]\n"
        "             (visao: descreve a foto de verdade — PNG/JPEG/PPM/BMP (JPEG baseline).\n"
        "              Fotos grandes usam tiling 512 + thumbnail (ate 10 tiles + 256 tokens/vista).\n"
        "              So funciona com LLM LFM2/LFM3 + projetor lfm2 — ver MELHORIAS.md §13)\n"
        "  %s families                    (quais familias de modelos locais sao suportadas)\n"
        "  %s cerebro [palavras|emocao|opiniao [tema]|dormir]  (estado do cerebro, sem carregar modelo)\n"
        "  %s gpu [bench]                 (GPU Vulkan: dispositivo e disponibilidade;\n"
        "             'gpu bench' compara GPU vs CPU num matmul sintetico — ver MELHORIAS.md §17)\n"
        "\n"
        "O scan procura SOMENTE arquivos .gguf, nas pastas de modelo:\n"
        "  ./models/, ./Modelos, pasta atual, ~/models, ~/Modelos, ~/.luna/models, ~/Download,\n"
        "  ~/storage/downloads, ~/storage/shared/Modelos, /sdcard/Download,\n"
        "  /storage/emulated/0/Download, /storage/emulated/0/Modelos\n"
        "  e $LUNA_MODELS_DIR (se definida) — ate 3 niveis de pasta pra dentro.\n"
        "Ele le so o cabecalho do GGUF (nome, tamanho, arquitetura, suporte);\n"
        "nao le outros tipos de arquivo nem varre o sistema inteiro.\n"
        "\n"
        "Opcoes (run/chat/serve):\n"
        "  --ctx N        janela de contexto em tokens (padrao 2048, limitada pelo modelo)\n"
        "  --think        Qwen3: deixa o modelo pensar antes de responder (mais lento; padrao: desligado)\n"
        "  --cerebro      liga o cerebro (memoria/emocao/gate em ~/.luna/cerebro)\n"
        "  --galho NOME   ramificacao de contexto do cerebro p/ criar/retomar no chat\n"
        "                 padrao: LIGADO no chat/auto-chat, desligado em run/serve\n"
        "  --sem-cerebro  desliga o cerebro mesmo no chat (ultima flag vence)\n"
        "  --cerebro-dir D  diretorio do cerebro (ou $LUNA_CEREBRO_DIR)\n"
        "\n"
        "<modelo> pode ser um caminho completo OU um pedaco do nome do arquivo\n"
        "(ex: \"qwen2.5-0.5b\") -- procura em ./models/ e na pasta atual.\n"
        "Arquivos mmproj (projetores de visao) nunca sao escolhidos como modelo —\n"
        "mesmo que o nome bata neles; valide com 'luna mmproj <arquivo>'.\n"
        "Dica: LUNA_THREADS=N ajusta quantos nucleos usar (padrao: 4 em ARM, ate 8 em PC).\n"
        "      LUNA_BATCH=N tokens por lote no prefill (padrao 32; 1 = modo antigo).\n"
        "      LUNA_KV_F16=0 guarda o KV cache em f32 em vez de f16.\n"
        "      LUNA_SYS_PROMPT=full | \"texto\" troca o prompt de sistema.\n"
        "      LUNA_GPU=auto | 0 | 1 liga/desliga/exige a GPU Vulkan (padrao: auto;\n"
        "      sem GPU, cai para a CPU em silencio). LUNA_GPU_CACHE=0 desliga o\n"
        "      cache de pesos da GPU (sobe o peso a cada matmul — mais lento).\n"
        "      LUNA_GPU_MIN_MACS=N muda o limiar de offload (padrao 8M MACs);\n"
        "      LUNA_GPU_GEMV=1 reativa o offload do decode (lote 1).\n",
        p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p);
}

static bool resolve_or_report(const std::string& query, std::string& out_path) {
    std::vector<ModelEntry> candidates;
    if (resolve_model_path(query, DEFAULT_MODEL_DIRS, out_path, candidates)) return true;

    if (candidates.empty()) {
        std::fprintf(stderr, "nao achei nenhum modelo batendo com '%s' em ./models/ ou na pasta atual.\n", query.c_str());
        std::fprintf(stderr, "rode 'luna models' pra ver o que tem disponivel, ou passe o caminho completo.\n");
    } else {
        std::fprintf(stderr, "'%s' bate com %zu modelos -- seja mais especifico:\n", query.c_str(), candidates.size());
        for (auto& c : candidates) std::fprintf(stderr, "  - %s\n", c.filename.c_str());
    }
    return false;
}

static bool stdin_is_tty() {
#ifdef _WIN32
    return _isatty(_fileno(stdin)) != 0;
#else
    return ::isatty(STDIN_FILENO) != 0;
#endif
}

// Lê uma linha da entrada sem travar para sempre quando não há
// terminal: num pipe/script sem dados, espera no máximo 1 s e
// desiste (o chamador mostra a lista e sai) em vez de ficar parado
// esperando entrada que nunca vai chegar. No terminal, espera o
// usuário normalmente.
static bool stdin_read_line(std::string& out) {
    if (!stdin_is_tty()) {
#ifndef _WIN32
        struct pollfd pfd{};
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        int r = ::poll(&pfd, 1, 1000);
        if (r <= 0) return false;  // sem dados (ou erro): não espera
#endif
    }
    return (bool)std::getline(std::cin, out);
}

static std::string model_status(const ModelEntry& m) {
    if (!m.load_ok) return "invalido (nao e GGUF valido)";
    if (m.arch == "clip")
        return "mmproj (projetor de visao — use 'luna mmproj <arquivo>')";
    if (is_arch_supported(m.arch)) return "sim";
    if (arch_support(m.arch) == ArchSupport::RecognizedNoBackend)
        return "nao (fam. " + arch_family(m.arch) + ", sem backend)";
    return "nao (arch desconhecida)";
}

static void print_model_list(const std::vector<ModelEntry>& models) {
    MemInfo mem = get_mem_info();
    std::printf("%-4s %-45s %8s  %-10s %s\n", "n", "arquivo", "tamanho", "arch", "suportado");
    for (size_t i = 0; i < models.size(); ++i) {
        auto& m = models[i];
        bool fits = !mem.ok || (m.size_mb + 300 <= mem.available_mb);
        std::printf("%-4zu %-45s %6llu MB  %-10s %s%s\n",
            i + 1, m.filename.c_str(), (unsigned long long)m.size_mb, m.arch.c_str(),
            model_status(m).c_str(),
            (m.load_ok && fits) ? "" : (m.load_ok ? "  [AVISO: maior que a RAM livre]" : ""));
        if (m.path.find('/') != std::string::npos)
            std::printf("     %s\n", m.path.c_str());
    }
}

static void print_where_to_put() {
    std::fprintf(stderr,
        "nenhum modelo .gguf encontrado.\n"
        "Coloque um arquivo .gguf numa destas pastas e rode de novo:\n");
    for (auto& d : default_model_dirs())
        std::fprintf(stderr, "  - %s\n", d.c_str());
    std::fprintf(stderr,
        "Ou passe o caminho completo do arquivo, ou defina LUNA_MODELS_DIR\n"
        "com a pasta onde estao os seus modelos.\n");
}

// Escolha interativa de modelo: mostra a lista numerada e lê o número
// (ou o nome parcial) do usuário. Com 1 modelo só, escolhe ele direto.
// Devolve false quando não há modelo, o usuário cancelou (Enter vazio)
// ou a entrada não é um terminal sem dados (pipe/script vazio).
// A lista de escolha só tem modelos rodáveis: mmproj (projetores de
// visão) aparecem no `scan`, mas nunca aqui — senão o número que o
// usuário vê não bateria com o número que resolve.
static bool pick_model_interactive(const std::vector<ModelEntry>& models, std::string& out_path) {
    std::vector<ModelEntry> runnable;
    for (auto& m : models) if (is_runnable_model(m)) runnable.push_back(m);
    if (runnable.empty()) {
        if (!models.empty()) {
            std::fprintf(stderr, "so encontrei projetores de visao (mmproj) — nenhum modelo de linguagem para rodar.\n");
            std::fprintf(stderr, "use 'luna mmproj <arquivo>' para validar um projetor, ou coloque um modelo .gguf numa pasta de modelo.\n");
        } else print_where_to_put();
        return false;
    }
    // Daqui pra frente, `lista` é a lista de escolha: só modelos rodáveis.
    const std::vector<ModelEntry>& lista = runnable;
    if (lista.size() == 1) {
        std::printf("[auto] so tem um modelo: '%s' (%s)\n", lista[0].filename.c_str(), lista[0].path.c_str());
        out_path = lista[0].path;
        return true;
    }
    std::printf("Modelos encontrados (%zu):\n", lista.size());
    print_model_list(lista);
    for (int tentativa = 0; tentativa < 3; ++tentativa) {
        std::printf("escolha o numero (ou o nome parcial, Enter cancela): ");
        std::fflush(stdout);
        std::string line;
        if (!stdin_read_line(line)) {
            if (!stdin_is_tty())
                std::fprintf(stderr, "entrada nao interativa: passe o numero ou o nome do modelo como argumento.\n");
            else
                std::fprintf(stderr, "cancelado.\n");
            return false;
        }
        // Enter vazio = cancela.
        bool vazio = true;
        for (char c : line) if (!std::isspace((unsigned char)c)) vazio = false;
        if (vazio) { std::fprintf(stderr, "cancelado.\n"); return false; }

        std::vector<ModelEntry> cands;
        if (select_model_by_input(lista, line, out_path, cands)) {
            std::printf("[auto] modelo escolhido: '%s'\n", out_path.c_str());
            return true;
        }
        if (cands.empty())
            std::fprintf(stderr, "nada bate com '%s' — tente de novo.\n", line.c_str());
        else {
            std::fprintf(stderr, "'%s' bate com %zu modelos — seja mais especifico:\n", line.c_str(), cands.size());
            for (auto& c : cands) std::fprintf(stderr, "  - %s\n", c.filename.c_str());
        }
    }
    std::fprintf(stderr, "muitas tentativas — cancelado.\n");
    return false;
}

// Pergunta uma linha ao usuário (ex: a pergunta do `run` sem prompt).
// Devolve false se não há terminal com dados / EOF / linha vazia.
static bool ask_line(const char* prompt, std::string& out) {
    std::printf("%s", prompt);
    std::fflush(stdout);
    if (!stdin_read_line(out)) return false;
    bool vazio = true;
    for (char c : out) if (!std::isspace((unsigned char)c)) vazio = false;
    return !vazio;
}

static int cmd_inspect(const char* model_arg) {
    std::string path;
    if (!resolve_or_report(model_arg, path)) return 1;

    GgufFile g;
    if (!g.load(path)) { std::fprintf(stderr, "falha ao carregar GGUF\n"); return 1; }
    std::printf("arquivo     : %s\n", path.c_str());
    std::printf("arquitetura : %s\n", g.arch().c_str());
    std::printf("familia     : %s\n", arch_family(g.arch()).c_str());
    std::printf("tamanho     : %.1f MB\n", g.file_size()/(1024.0*1024.0));
    std::printf("tensores    : %zu\n\n", g.tensors().size());
    int cnt[64] = {0};
    size_t bytes[64] = {0};
    for (auto& t : g.tensors()) {
        if ((int)t.type >= 64) continue;
        cnt[(int)t.type]++;
        bytes[(int)t.type] += ggml_row_bytes(t.type, (int)t.n_elements);
    }
    for (int i = 0; i < 64; ++i) {
        if (!cnt[i]) continue;
        std::printf("  %-5s : %-4d  (%.1f MB)\n",
            ggml_type_name((GgmlType)i), cnt[i], bytes[i]/(1024.0*1024.0));
    }
    std::printf("\nsuportado   : %s\n", is_arch_supported(g.arch()) ? "sim" : "nao");
    if (!is_arch_supported(g.arch())) {
        std::string msg = arch_support_message(g.arch());
        if (!msg.empty()) std::printf("%s\n", msg.c_str());
    }

    MemInfo mem = get_mem_info();
    if (mem.ok) {
        char abuf[32], tbuf[32];
        format_mb_cstr(mem.available_mb, abuf, sizeof(abuf));
        format_mb_cstr(mem.total_mb, tbuf, sizeof(tbuf));
        std::printf("RAM livre   : %s de %s\n", abuf, tbuf);
    }
    return 0;
}

static std::string gguf_value_to_string(const GgufValue& v) {
    char buf[64];
    if (auto* s  = std::get_if<GgufString>(&v)) return "\"" + s->value + "\"";
    if (auto* b  = std::get_if<bool>(&v))       return *b ? "true" : "false";
    if (auto* f32 = std::get_if<float>(&v))     { std::snprintf(buf, sizeof(buf), "%g", *f32); return buf; }
    if (auto* f64 = std::get_if<double>(&v))    { std::snprintf(buf, sizeof(buf), "%g", *f64); return buf; }
    if (auto* u8  = std::get_if<uint8_t>(&v))   return std::to_string((unsigned)*u8);
    if (auto* i8  = std::get_if<int8_t>(&v))    return std::to_string((int)*i8);
    if (auto* u16 = std::get_if<uint16_t>(&v))  return std::to_string(*u16);
    if (auto* i16 = std::get_if<int16_t>(&v))   return std::to_string(*i16);
    if (auto* u32 = std::get_if<uint32_t>(&v))  return std::to_string(*u32);
    if (auto* i32 = std::get_if<int32_t>(&v))   return std::to_string(*i32);
    if (auto* u64 = std::get_if<uint64_t>(&v))  return std::to_string((unsigned long long)*u64);
    if (auto* i64 = std::get_if<int64_t>(&v))   return std::to_string((long long)*i64);
    if (auto* arr = std::get_if<std::shared_ptr<GgufArray>>(&v)) {
        size_t n = (*arr)->items.size();
        std::string out = "[array, " + std::to_string(n) + " itens";
        size_t show = n < 3 ? n : 3;
        if (show > 0) {
            out += ": ";
            for (size_t i = 0; i < show; ++i) {
                if (i) out += ", ";
                out += gguf_value_to_string((*arr)->items[i]);
            }
            if (n > show) out += ", ...";
        }
        out += "]";
        return out;
    }
    return "?";
}

static int cmd_dump(const char* model_arg, const char* filter) {
    std::string path;
    if (!resolve_or_report(model_arg, path)) return 1;

    GgufFile g;
    if (!g.load(path)) { std::fprintf(stderr, "falha ao carregar GGUF\n"); return 1; }

    std::printf("=== METADATA (%zu chaves) ===\n", g.metadata().size());
    std::vector<std::string> keys;
    for (auto& kv : g.metadata()) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (auto& k : keys) {
        if (filter && k.find(filter) == std::string::npos) continue;
        std::printf("  %-55s = %s\n", k.c_str(), gguf_value_to_string(g.metadata().at(k)).c_str());
    }

    std::printf("\n=== TENSORES (%zu) ===\n", g.tensors().size());
    for (auto& t : g.tensors()) {
        if (filter && t.name.find(filter) == std::string::npos) continue;
        std::printf("  %-45s type=%-6s dims=[", t.name.c_str(), ggml_type_name(t.type));
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            if (d) std::printf(",");
            std::printf("%llu", (unsigned long long)t.dims[d]);
        }
        std::printf("]\n");
    }
    return 0;
}

static int cmd_tokenize(const char* model_arg, const char* text) {
    std::string path;
    if (!resolve_or_report(model_arg, path)) return 1;

    GgufFile g;
    if (!g.load(path)) return 1;
    auto backend = create_backend(g.arch());
    if (!backend) {
        std::string msg = arch_support_message(g.arch());
        std::fprintf(stderr, "arquitetura '%s' nao suportada\n", g.arch().c_str());
        if (!msg.empty()) std::fprintf(stderr, "%s\n", msg.c_str());
        return 1;
    }
    if (!backend->load(g)) return 1;

    auto& tok = backend->tokenizer();
    auto ids = tok.encode(text);
    std::printf("tokens: %zu\n", ids.size());
    for (size_t i = 0; i < ids.size() && i < 20; ++i)
        std::printf("  [%zu] id=%d  '%s'\n", i, ids[i], tok.token_str(ids[i]).c_str());
    std::printf("decode: '%s'\n", tok.decode(ids, false).c_str());
    return 0;
}

// ---------- scan / procurar: acha .gguf nas pastas de modelo ----------
// Limite de escopo (pedido do Sergio): o scan procura SOMENTE arquivos
// .gguf, nas pastas de modelo combinadas (default_model_dirs) e nas
// pastas passadas como argumento, até 3 níveis pra dentro, lendo só o
// cabeçalho do GGUF. Não lê outros tipos de arquivo, não varre o
// sistema de arquivos inteiro e não acessa diretórios do Android fora
// dessa lista. Pasta inexistente ou sem permissão é pulada em silêncio.
static int cmd_scan(int argc, char** argv) {
    std::vector<std::string> roots = default_model_dirs();
    std::vector<std::string> extras;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        extras.push_back(a);
    }
    for (auto& e : extras) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(e, ec)) {
            // Passaram um arquivo: procura na pasta dele.
            auto parent = std::filesystem::path(e).parent_path().string();
            if (!parent.empty()) roots.push_back(parent);
        } else {
            roots.push_back(e);
        }
    }
    std::printf("procurando .gguf em:\n");
    for (auto& d : roots) {
        std::error_code ec;
        if (std::filesystem::is_directory(d, ec)) std::printf("  - %s\n", d.c_str());
    }
    auto models = scan_models(roots, 3);
    if (models.empty()) {
        std::printf("nenhum .gguf encontrado.\n");
        print_where_to_put();
        return 0;
    }
    std::printf("\n%d modelo(s) encontrado(s):\n", (int)models.size());
    print_model_list(models);
    return 0;
}

static int cmd_models(int argc, char** argv) {
    bool scan_all = false;
    std::string dir;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--all" || a == "--scan") scan_all = true;
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else if (dir.empty()) dir = a;
    }
    if (scan_all) {
        // Mesmo scan do `luna scan`, mais a pasta passada (se houver).
        std::vector<std::string> roots = default_model_dirs();
        if (!dir.empty()) roots.push_back(dir);
        auto models = scan_models(roots, 3);
        if (models.empty()) {
            std::printf("nenhum .gguf encontrado.\n");
            print_where_to_put();
            return 0;
        }
        print_model_list(models);
        return 0;
    }
    if (dir.empty()) dir = "models";
    auto models = discover_models(dir);
    if (models.empty()) {
        std::printf("nenhum .gguf encontrado em '%s'\n", dir.c_str());
        std::printf("dica: 'luna scan' procura em todas as pastas de modelo.\n");
        return 0;
    }
    print_model_list(models);
    return 0;
}

// ---------- families: quais familias de modelos locais sao suportadas ----------
static int cmd_families() {
    std::printf("Familias com backend (rodam neste build):\n");
    auto suportadas = supported_family_names();
    for (auto& f : suportadas) {
        std::printf("  %-8s  sub-versoes 1.x/2.x/... com separador . _ - e so digitos\n", f.c_str());
        if (f == "qwen2")  std::printf("           ex: qwen2, qwen2.5, qwen2.5.1, qwen2_5\n");
        if (f == "qwen3")  std::printf("           ex: qwen3, qwen3.1, qwen3.2\n");
        if (f == "lfm2")   std::printf("           ex: lfm2, lfm2.1, lfm2.5\n");
        if (f == "lfm3")   std::printf("           ex: lfm3, lfm3.1\n");
        if (f == "gpt2")   std::printf("           ex: gpt2, gpt2.0 (inclui o MiniGPT, por caractere)\n");
    }
    std::printf("\nFamilias reconhecidas, SEM backend (o luna identifica, mas nao roda):\n");
    size_t n = 0;
    const FamilyDef* defs = family_defs(n);
    std::vector<std::string> ja;
    for (size_t i = 0; i < n; ++i) {
        if (defs[i].backend) continue;
        std::string fam = defs[i].family;
        bool seen = false;
        for (auto& x : ja) if (x == fam) seen = true;
        if (seen) continue;
        ja.push_back(fam);
        std::printf("  %-10s %s\n", fam.c_str(), defs[i].note ? defs[i].note : "");
    }
    std::printf("\nNao casam de proposito: sufixo com letras (qwen2moe, qwen2vl) e digitos\n"
                "colados (qwen35 = Qwen3.5, outra arquitetura). Rode 'luna validate <modelo>'\n"
                "para ver o diagnostico de um .gguf local antes de tentar rodar.\n");
    return 0;
}

// ===========================================================================
// Opções comuns
// ===========================================================================
struct Opts {
    std::string model;
    std::string out;
    std::string models_dir = "models";
    bool  think = false;
    bool  cerebro = false;
    bool  cerebro_definido = false;  // --cerebro/--sem-cerebro foi passado?
    std::string cerebro_dir;
    std::string galho;
    int   ctx = 0;
    float temp = 0.7f;
    int   max_tokens = 200;
    int   port = 8080;
};

static void parse_opts(int argc, char** argv, int start, Opts& o) {
    for (int i = start; i < argc; ++i) {
        std::string a = argv[i];
        // Opção sem valor (ex: "--temp" no fim) antes virava 0 em silêncio
        // (--temp 0 = guloso, --max 0 = sem limite prático). Agora avisa.
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "opcao '%s' sem valor -- ignorada\n", a.c_str()); return ""; }
            return argv[++i];
        };
        if      (a == "-m")         o.model = next();
        else if (a == "--temp")     { const char* v = next(); if (*v) { o.temp = (float)std::atof(v); if (o.temp < 0.f) o.temp = 0.f; if (o.temp > 2.f) o.temp = 2.f; } }
        else if (a == "--max")      { const char* v = next(); if (*v) { o.max_tokens = std::atoi(v); if (o.max_tokens < 1) o.max_tokens = 1; if (o.max_tokens > 4096) o.max_tokens = 4096; } }
        else if (a == "--out")      o.out = next();
        else if (a == "--port")     { const char* v = next(); if (*v) { o.port = std::atoi(v); if (o.port < 1) o.port = 8080; if (o.port > 65535) o.port = 65535; } }
        else if (a == "--dir")      o.models_dir = next();
        else if (a == "--ctx")      { const char* v = next(); if (*v) { o.ctx = std::atoi(v); if (o.ctx < 0) o.ctx = 0; if (o.ctx > 32768) o.ctx = 32768; } }
        else if (a == "--think")    o.think = true;
        else if (a == "--cerebro")     { o.cerebro = true;  o.cerebro_definido = true; }
        else if (a == "--sem-cerebro") { o.cerebro = false; o.cerebro_definido = true; }
        else if (a == "--cerebro-dir") o.cerebro_dir = next();
        else if (a == "--galho")       o.galho = next();
        else if (a == "--help" || a == "-h") { /* tratado no main */ }
    }
}

static void apply_opts(ChatState& S, const Opts& o) {
    S.ctx_budget = o.ctx;
    S.think = o.think;
    S.cerebro = o.cerebro;
    S.cerebro_dir = o.cerebro_dir;
    S.galho_nome_opt = o.galho;
    S.sampling.temperature = o.temp;
    S.sampling.repeat_penalty = 1.25f;
    S.max_tokens = o.max_tokens;
}

static std::string one_line(std::string t, size_t n) {
    for (auto& c : t) if (c == '\n' || c == '\r') c = ' ';
    if (t.size() > n) { t.resize(n); while (!t.empty() && ((unsigned char)t.back() & 0xC0) == 0x80) t.pop_back(); t += "..."; }
    return t;
}

static int chat_loop(ChatState& S);

// ---------- run ----------
// Carrega o modelo e responde uma pergunta só (usado por `run` e `auto`).
static int run_with_model(const std::string& path, Opts& o, const std::string& prompt) {
    ChatState S;
    apply_opts(S, o);
    bool to_stdout = o.out.empty();
    if (!load_model_smart(S, path, /*verbose=*/!to_stdout)) return 1;
    S.cerebro_origem = "run";
    S.galho_retomar = false;  // pergunta avulsa nao retoma nem grava galho
    cerebro_preparar(S, true);
    chat_init(S, false);

    std::string text = chat_reply(S, prompt, to_stdout, /*live_stats=*/true);
    if (to_stdout) std::printf("\n");

    if (!o.out.empty()) {
        if (save_text_to_file(o.out, text))
            std::fprintf(stderr, "[ok] resposta salva em '%s' (%zu bytes)\n", o.out.c_str(), text.size());
        else { std::fprintf(stderr, "[erro] nao consegui escrever em '%s'\n", o.out.c_str()); return 1; }
    }
    return 0;
}

static int cmd_run(int argc, char** argv) {
    Opts o;
    std::string path;
    std::string prompt;

    if (argc < 3 || argv[2][0] == '-') {
        // `luna run` sem modelo (ou só com opções): procura os modelos
        // e deixa escolher.
        parse_opts(argc, argv, 2, o);
        auto models = scan_models_default();
        if (!pick_model_interactive(models, path)) return 1;
        if (!ask_line("pergunta: ", prompt)) {
            std::fprintf(stderr, "sem pergunta — cancelado.\n");
            return 1;
        }
        return run_with_model(path, o, prompt);
    }

    std::string model_arg = argv[2];
    if (argc < 4) {
        // `luna run <modelo>` sem pergunta: pergunta na hora.
        parse_opts(argc, argv, 3, o);
        if (!resolve_or_report(model_arg, path)) return 1;
        if (!ask_line("pergunta: ", prompt)) {
            std::fprintf(stderr, "sem pergunta — cancelado.\n");
            return 1;
        }
        return run_with_model(path, o, prompt);
    }

    prompt = argv[3];
    parse_opts(argc, argv, 4, o);
    if (!resolve_or_report(model_arg, path)) return 1;
    return run_with_model(path, o, prompt);
}

static void banner_chat(const ChatState& S);

// ---------- auto ----------
// Escolhe o modelo (lista numerada) e pergunta o que voce quer: com
// pergunta digitada, responde uma vez (como `run`); com Enter vazio,
// abre o chat com o modelo escolhido.
static int cmd_auto(int argc, char** argv) {
    Opts o;
    parse_opts(argc, argv, 2, o);
    std::string path;
    if (!o.model.empty()) {
        if (!resolve_or_report(o.model, path)) return 1;
    } else {
        auto models = scan_models_default();
        if (!pick_model_interactive(models, path)) return 1;
    }
    std::string prompt;
    if (!ask_line("o que voce quer perguntar? (Enter vazio = abrir o chat): ", prompt)) {
        std::fprintf(stderr, "sem pergunta — cancelado.\n");
        return 1;
    }
    if (!prompt.empty()) return run_with_model(path, o, prompt);

    // Enter vazio: chat com o modelo escolhido.
    if (!o.cerebro_definido) o.cerebro = true;  // padrao no chat: ligado
    ChatState S;
    apply_opts(S, o);
    if (!load_model_smart(S, path, true)) return 1;
    cerebro_preparar(S, true);
    chat_init(S, true);
    banner_chat(S);
    return chat_loop(S);
}

// ===========================================================================
// Interface do cérebro no chat (frente interface/comandos)
// ---------------------------------------------------------------------------
// Cérebro LIGADO POR PADRÃO no chat (e no auto que abre chat): é no chat
// que memória/identidade/emoção/gate fazem sentido — o modelo usa o
// cérebro, e sem ele o chat seria só o modelo cru. `run` (pergunta única,
// scriptável) e `serve` continuam desligados por padrão, para não gravar
// memória de pergunta avulsa nem mudar o comportamento de script/API.
// Quem não quer: --sem-cerebro na linha de comando (última flag vence) ou
// /cerebro off dentro do chat. Se o diretório do cérebro não abrir,
// cerebro_preparar() desliga sozinho e o chat segue sem ele (nunca trava).
// Custo honesto: o bloco efêmero do cérebro sai da janela por rollback
// (só o turno limpo é reprocessado) e o prefixo de sistema é reaproveitado
// entre galhos — sem rebuild a cada turno. /custo e /cerebro mostram o
// estado, e desligar é um comando.
// ===========================================================================

// resolve_any é definido mais abaixo (perto do mmproj/describe); a troca
// de modelo em runtime (/modelo) precisa dele aqui.
static bool resolve_any(const std::string& query, std::string& out_path,
                        ResolveKind kind);

static std::string aparar(const std::string& t) {
    size_t a = t.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = t.find_last_not_of(" \t\r\n");
    return t.substr(a, b - a + 1);
}

// Argumento depois do comando: arg_de("/opiniao gatos", "/opiniao") = "gatos".
static std::string arg_de(const std::string& line, const std::string& cmd) {
    if (line.size() <= cmd.size()) return "";
    return aparar(line.substr(cmd.size()));
}

static bool eh_comando(const std::string& line, const std::string& cmd) {
    return line == cmd ||
           (line.size() > cmd.size() && line.compare(0, cmd.size(), cmd) == 0 &&
            line[cmd.size()] == ' ');
}

static const char* kComandosChat =
    "Comandos: /quem /cerebro [on|off] /galho [nome] /galhos /palavras /emocao "
    "/opiniao [tema] /dormir /modelo [nome|lista|off] /custo /think on|off /clear "
    "/temp F /max N /save arq /ramificacoes /ramificar /exit /help\n";

static std::string ajuda_chat() {
    return
        "/quem              quem está plugado: modelo + cérebro (ou modelo desplugado)\n"
        "/cerebro           status completo do cérebro (memória, emoção, gate, peças)\n"
        "/cerebro on|off    liga/desliga o cérebro nesta sessão (padrão no chat: ligado;\n"
        "                   --sem-cerebro desliga desde o início)\n"
        "/palavras          palavras reconstruídas que o cérebro aprendeu das respostas\n"
        "/emocao            estado emocional funcional atual (nome, intensidade, motivo)\n"
        "/emocao lista      os 29 sentimentos da lista que nomeiam os estados\n"
        "/opiniao           preferências/opiniões aprendidas da experiência dela\n"
        "/opiniao <tema>    opinião dela sobre o tema (honesta se ainda não tiver)\n"
        "/dormir            consolidação: grava memória/emoção/vocabulário agora\n"
        "/modelo            modelo plugado agora (o cérebro continua sem modelo)\n"
        "/modelo <nome>     pluga/troca o modelo em runtime (nome parcial ou caminho;\n"
        "                   a conversa em memória recomeça, o cérebro não perde nada)\n"
        "/modelo lista      modelos .gguf achados nas pastas de modelo\n"
        "/modelo off        despluga o modelo (cérebro puro responde o que sabe)\n"
        "/custo             calculadora de custo por tokens (local = zero; compara c/ API)\n"
        "/custo preco E S   define preço de referência por mil tokens (entrada/saída)\n"
        "/think on|off      Qwen3: pensamento antes da resposta\n"
        "/galhos            ramificações de contexto do cérebro (galhos por conversa/tema)\n"
        "/galho <nome>      cria/retoma um galho: contexto próprio, não mistura c/ outros\n"
        "/clear             apaga a conversa do galho atual (não apaga fatos do cérebro)\n"
        "/ramificacoes      lista as ramificações da conversa\n"
        "/ramificar         força a troca de ramificação agora\n"
        "/temp F /max N /save arq.txt /exit\n";
}

// --- /emocao ----------------------------------------------------------------
static std::string emocao_texto(const cerebro::Integracao& ig, bool lista) {
    if (lista) {
        std::string o = "os 29 sentimentos que nomeiam os estados funcionais:\n";
        const auto& l = cerebro::Emocao::lista29();
        for (size_t i = 0; i < l.size(); ++i)
            o += "  " + std::to_string(i + 1) + ". " + l[i] + "\n";
        o += "(adoracao, desejo sexual, inveja, nojo/repulsa e romance sao so\n"
             " vocabulario reconhecido: nunca viram estado dela.)\n";
        return o;
    }
    auto est = ig.emocao.atual();
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%.2f", est.intensidade);
    std::string o = "emocao funcional: " + est.nome + " (intensidade " + buf + ")\n";
    if (!est.motivo.empty()) o += "motivo: " + est.motivo + "\n";
    o += ig.emocao.sinais() + "\n";
    o += "(estado funcional nomeado por regra transparente, para modular o tom;\n"
         " nao e sentimento humano. /emocao lista mostra os 29 nomes.)\n";
    return o;
}

// --- /opiniao ---------------------------------------------------------------
// Ligação real quando o header existe: abre a peça no MESMO diretório do
// cérebro e lê o arquivo de preferências. O que ainda NÃO está ligado aqui
// (é da integração/coordenador, fora desta frente): registrar sinais no
// pos_turno (detectar_e_registrar) e injetar sinal_para_prompt no turno —
// sem isso, /opiniao mostra o que estiver gravado e declara o limite.
static std::string opiniao_texto(const cerebro::Integracao& ig,
                                 const std::string& tema) {
#ifdef LUNA_CEREBRO_TEM_OPINIAO
    cerebro::OpiniaoAprendida op;
    if (!op.abrir(ig.dir))
        return "opiniao: nao consegui abrir as preferencias em '" + ig.dir + "'\n";
    std::string o;
    if (!tema.empty()) {
        auto r = op.opiniao(tema);
        o += r.texto + "\n";
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "  tema '%s': valencia %.2f, confianca %.2f, %d experiencia(s)%s\n",
                      r.tema.c_str(), r.valencia, r.confianca, r.experiencias,
                      r.tem ? "" : " (ainda sem opiniao formada)");
        o += buf;
    } else {
        o += op.relatorio();
        if (o.empty() || o.back() != '\n') o += "\n";
        o += "uso: /opiniao <tema> pergunta a opiniao dela sobre um tema.\n";
    }
    o += "(opiniao = posicao aprendida da experiencia dela, anti-eco: a sua\n"
         " posicao declarada nunca vira a dela. Registro de sinais por turno\n"
         " ainda nao esta ligado na integracao -- leitura ligada, escrita nao.)\n";
    return o;
#else
    (void)ig; (void)tema;
    return "opiniao: a peca de opiniao/preferencias ainda nao esta neste build\n"
           "(header luna/cerebro_opiniao.h ausente). Quando ela entrar, este\n"
           "comando le as preferencias aprendidas do diretorio do cerebro.\n";
#endif
}

// --- /dormir ----------------------------------------------------------------
// Consolidação que já é real hoje: grava atomicamente memória, emoção e
// vocabulário (cada peça já escreve via temporário+rename) e declara os
// números. O sono profundo (resumo/poda/reorganização) é a peça
// cerebro_sono da frente paralela; quando o header existir, o ponto de
// ligação é aqui: chamar a consolidação dela ANTES deste relatório e
// somar o resumo dela ao texto (a API dela ainda não é conhecida aqui,
// por isso nada é chamado às cegas).
static std::string dormir_texto(cerebro::Integracao& ig) {
    std::string consolidacao;
#ifdef LUNA_CEREBRO_TEM_SONO
    {
        cerebro::Sono sono;
        if (sono.abrir(ig.dir)) {
            auto r = sono.consolidar(ig.memoria);
            consolidacao = r.relatorio();
            if (consolidacao.empty() || consolidacao.back() != '\n') consolidacao += "\n";
            consolidacao += sono.relatorio();
            if (consolidacao.empty() || consolidacao.back() != '\n') consolidacao += "\n";
        } else {
            consolidacao = "sono: nao consegui abrir o livro do sono em '" + ig.dir +
                           "' -- so a gravacao abaixo.\n";
        }
    }
#endif
    bool ok_mem = ig.memoria.salvar();
    bool ok_emo = ig.emocao.salvar();
    bool ok_voc = ig.vocab_ok && ig.vocabulario.salvar();
#ifdef LUNA_CEREBRO_TEM_OPINIAO
    cerebro::OpiniaoAprendida op;
    bool ok_opi = op.abrir(ig.dir) && op.salvar();
#else
    bool ok_opi = false;
#endif
    auto est = ig.emocao.atual();
    std::string o = "dormir: consolidacao feita agora.\n" + consolidacao;
    o += "  memoria:    " + std::string(ok_mem ? "gravada" : "FALHOU") + " (" +
         std::to_string(ig.memoria.total_episodios()) + " episodio(s), " +
         std::to_string(ig.memoria.fatos().size()) + " fato(s))\n";
    o += "  emocao:     " + std::string(ok_emo ? "gravada" : "FALHOU") + " (" +
         est.nome + ")\n";
    o += "  vocabulario:" + std::string(ok_voc ? " gravado" : " nao gravado") +
         " (" + std::to_string(ig.vocabulario.total()) + " palavra(s) reconstruidas)\n";
#ifdef LUNA_CEREBRO_TEM_OPINIAO
    o += "  preferencias:" + std::string(ok_opi ? " gravadas" : " nao gravadas") + "\n";
#endif
    o += "  diretorio:  " + ig.dir + "\n";
#ifdef LUNA_CEREBRO_TEM_SONO
    o += "(repetido/confirmado/tema recorrente viram fato de longo prazo; o\n"
         " esquecimento e logico -- a memoria ainda nao apaga episodio fisico.)\n";
#else
    o += "(sono profundo -- resumir/podar/reorganizar episodios -- e a peca\n"
         " cerebro_sono, ainda nao neste build; isto foi so a gravacao segura\n"
         " de tudo que o cerebro ja tinha em memoria.)\n";
#endif
    return o;
}

// --- /cerebro (status completo) ---------------------------------------------
static std::string cerebro_status_texto(const ChatState& S) {
    if (!S.cerebro_estado) {
        return "cerebro: DESLIGADO nesta sessao.\n"
               "  diretorio que seria usado: " +
               cerebro::dir_padrao(S.cerebro_dir) + "\n"
               "  ligue com /cerebro on (ou rode o chat sem --sem-cerebro:\n"
               "  no chat o padrao e ligado). Sem cerebro, o modelo responde\n"
               "  so com a conversa em memoria, sem lembrar de sessoes passadas.\n";
    }
    const cerebro::Integracao& ig = *S.cerebro_estado;
    std::string o = cerebro::relatorio(ig);
    o += "origem dos turnos: " + S.cerebro_origem + "\n";
    o += "modelo plugado: " +
         (S.backend ? S.identity.name + " (" + S.identity.arch + ")"
                    : std::string("nenhum (desplugado; cerebro segue sozinho)")) +
         "\n";
    o += "pecas: memoria+identidade [ligada]  emocao [ligada]  "
         "gate+vocabulario [ligada]\n";
#ifdef LUNA_CEREBRO_TEM_OPINIAO
    o += "       opiniao/preferencias [leitura ligada via /opiniao; "
         "registro por turno pendente na integracao]\n";
#else
    o += "       opiniao/preferencias [ainda nao neste build]\n";
#endif
#ifdef LUNA_CEREBRO_TEM_SONO
    o += "       sono/consolidacao [ligada via /dormir]\n";
#else
    o += "       sono/consolidacao [/dormir grava tudo; sono profundo pendente]\n";
#endif
#ifdef LUNA_CEREBRO_TEM_PURO
    o += "       cerebro puro sem modelo [ligada: /modelo off e ele responde "
         "o que sabe, honesto no resto]\n";
#else
    o += "       cerebro puro sem modelo [ainda nao neste build]\n";
#endif
    o += "comandos: /palavras /emocao /opiniao [tema] /dormir /cerebro off\n";
    return o;
}

// --- /quem ------------------------------------------------------------------
static std::string quem_texto(const ChatState& S) {
    std::string o;
    if (S.backend) {
        o += "modelo plugado:\n" + identity_report(S);
    } else {
        o += "modelo: NENHUM plugado (desplugado com /modelo off).\n"
             "  plugue com /modelo <nome> (ou /modelo lista).\n";
    }
    if (S.cerebro_estado) {
        auto est = S.cerebro_estado->emocao.atual();
        o += "cerebro: LIGADO (" + S.cerebro_estado->dir + "), " +
             std::to_string(S.cerebro_estado->memoria.total_episodios()) +
             " episodio(s), " +
             std::to_string(S.cerebro_estado->memoria.fatos().size()) +
             " fato(s), emocao funcional " + est.nome +
             ", galho '" + (S.galho_nome.empty() ? std::string("principal") : S.galho_nome) +
             "' (" + std::to_string(S.history.size()) + " turno(s) de contexto)"
             " -- status completo em /cerebro\n";
    } else {
        o += "cerebro: desligado nesta sessao (/cerebro on liga)\n";
    }
    return o;
}

// --- /modelo ----------------------------------------------------------------
// Plugar/desplugar/trocar em runtime É permitido pela engine:
// load_model_smart() substitui gguf+backend no mesmo ChatState (é o mesmo
// caminho do POST /api/model do serve). Limites honestos:
//  - a conversa em memória recomeça (reset_conversation, como no serve);
//    o cérebro (disco) não perde nada — é ele quem atravessa a troca.
//  - se o novo modelo falhar ao carregar, o anterior JÁ foi descarregado
//    (load_model_smart substitui no lugar): fica desplugado, cérebro
//    intacto, e /modelo <nome> pluga de novo. Declarado na hora.
//  - desplugado, não há geração de texto: gerar sem modelo é a peça
//    cerebro_puro (frente paralela), ainda não ligada aqui.
static void modelo_desplugar(ChatState& S) {
    galho_salvar(S);
    reset_conversation(S);
    galho_recarregar(S);  // contexto do galho fica, mesmo sem modelo
    S.backend.reset();
    S.identity = ModelIdentity{};
    S.model_path.clear();
    S.initialized = false;
}

static std::string modelo_trocar(ChatState& S, const std::string& query) {
    std::string path;
    if (!resolve_any(query, path, ResolveKind::Runnable))
        return "modelo: nao troquei nada (o atual continua plugado).\n";
    if (path == S.model_path && S.backend)
        return "modelo: '" + S.identity.name + "' ja esta plugado.\n";
    std::string anterior = S.backend ? S.identity.name : "(nenhum)";
    if (!load_model_smart(S, path, true)) {
        // Mesmo tratamento do serve: estado limpo, sem backend meio-carregado.
        S.backend.reset();
        S.identity = ModelIdentity{};
        S.model_path.clear();
        S.tokens_seen.clear();
        S.cached_pos = 0;
        S.initialized = false;
        return "modelo: FALHOU ao carregar '" + path + "' -- o anterior (" +
               anterior + ") foi descarregado no caminho e agora nao ha\n"
               "modelo plugado. O cerebro nao perdeu nada. Plugue com\n"
               "/modelo <nome> (ou /modelo lista).\n";
    }
    galho_salvar(S);
    reset_conversation(S);   // janela/KV são do modelo antigo
    galho_recarregar(S);     // galho de contexto atravessa a troca
    chat_init(S, true);
    return "modelo trocado: " + anterior + " -> " + S.identity.name + " (" +
           S.identity.arch + ", " + S.identity.quant + ")\n" +
           (S.cerebro_estado
                ? "o cerebro e o galho de contexto atravessaram a troca.\n"
                : "cerebro desligado: a conversa recomecou do zero.\n");
}

// Sem modelo plugado, quem responde é o cérebro puro (se ligado):
// identidade/fatos/emoção do que ele realmente sabe, "não sei" honesto
// no resto — e o turno fica registrado na memória pela própria peça.
static std::string resposta_sem_modelo(ChatState& S, const std::string& line) {
#ifdef LUNA_CEREBRO_TEM_PURO
    if (S.cerebro_estado)
        return cerebro::responder_ou_honesto(*S.cerebro_estado, line) + "\n";
    return "sem modelo plugado e cerebro desligado: nao sobrou quem responda.\n"
           "/cerebro on liga o cerebro puro; /modelo <nome> pluga um modelo.\n";
#else
    (void)line;
    if (S.cerebro_estado)
        return "sem modelo plugado: o cerebro guarda memoria/emocao/palavras\n"
               "(/cerebro, /palavras, /emocao, /dormir funcionam), mas responder\n"
               "sem modelo e a peca cerebro_puro, ainda nao neste build.\n"
               "Plugue um modelo com /modelo <nome> (ou /modelo lista).\n";
    return "sem modelo plugado e cerebro desligado: nao sobrou quem responda.\n"
           "/cerebro on ou /modelo <nome>.\n";
#endif
}

static void banner_chat(const ChatState& S) {
    std::printf("\n=== Luna Chat ===\n%s", quem_texto(S).c_str());
    if (S.cerebro_estado)
        std::printf("[cerebro] ligado (padrao no chat); /cerebro off desliga, "
                    "--sem-cerebro ja comeca desligado.\n");
    else
        std::printf("[cerebro] desligado; /cerebro on liga.\n");
    std::printf("%s\n", kComandosChat);
}

// ---------- loop do chat (compartilhado por `chat` e `auto`) ----------
static int chat_loop(ChatState& S) {
    std::string last_reply;
    while (true) {
        std::printf("\033[36mvoce > \033[0m");
        std::fflush(stdout);

        std::string line;
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;

        if (line == "/exit" || line == "/quit") break;
        if (line == "/help" || line == "/ajuda") {
            std::printf("%s\n", ajuda_chat().c_str());
            continue;
        }
        if (eh_comando(line, "/think")) {
            std::string v = arg_de(line, "/think");
            if ((v == "on" || v == "off") && S.backend) {
                S.think = (v == "on");
                S.prefixo_valido = false;
                S.backend->reset();
                S.initialized = false;      // refaz a janela no novo formato
                chat_init(S, true);
            }
            std::printf("pensamento (<think>): %s%s\n\n", S.think ? "ligado" : "desligado",
                        S.backend ? "" : " (sem modelo plugado)");
            continue;
        }
        if (line == "/quem") { std::printf("%s\n", quem_texto(S).c_str()); continue; }
        if (eh_comando(line, "/cerebro") || eh_comando(line, "/cérebro")) {
            std::string v = arg_de(line, eh_comando(line, "/cerebro") ? "/cerebro" : "/cérebro");
            if (v == "on" || v == "ligar") {
                S.cerebro = true;
                cerebro_preparar(S, true);
                if (S.backend) { S.initialized = false; chat_init(S, true); }
            } else if (v == "off" || v == "desligar") {
                cerebro_desligar(S);
                if (S.backend) chat_init(S, true);
            } else if (!v.empty() && v != "status") {
                std::printf("uso: /cerebro [on|off]   (sem argumento: status completo)\n\n");
                continue;
            }
            std::printf("%s\n", cerebro_status_texto(S).c_str());
            continue;
        }
        if (line == "/galhos") { std::printf("%s\n", galhos_report(S).c_str()); continue; }
        if (eh_comando(line, "/galho")) {
            std::string nome = arg_de(line, "/galho");
            if (nome.empty()) { std::printf("%s\n", galhos_report(S).c_str()); continue; }
            std::string msg;
            galho_trocar(S, nome, true, msg);
            std::printf("%s\n", msg.c_str());
            last_reply.clear();
            continue;
        }
        if (line == "/palavras") {
            if (S.cerebro_estado) std::printf("%s\n", cerebro::palavras(*S.cerebro_estado).c_str());
            else std::printf("cerebro desligado -- sem palavras reconstruidas. /cerebro on liga.\n\n");
            continue;
        }
        if (eh_comando(line, "/emocao") || eh_comando(line, "/emoção")) {
            if (!S.cerebro_estado) {
                std::printf("cerebro desligado -- sem estado emocional. /cerebro on liga.\n\n");
                continue;
            }
            std::string v = arg_de(line, eh_comando(line, "/emocao") ? "/emocao" : "/emoção");
            std::printf("%s\n", emocao_texto(*S.cerebro_estado, v == "lista").c_str());
            continue;
        }
        if (eh_comando(line, "/opiniao") || eh_comando(line, "/opinião")) {
            if (!S.cerebro_estado) {
                std::printf("cerebro desligado -- sem opinioes aprendidas. /cerebro on liga.\n\n");
                continue;
            }
            std::string tema = arg_de(line, eh_comando(line, "/opiniao") ? "/opiniao" : "/opinião");
            std::printf("%s\n", opiniao_texto(*S.cerebro_estado, tema).c_str());
            continue;
        }
        if (line == "/dormir") {
            if (!S.cerebro_estado) {
                std::printf("cerebro desligado -- nada para consolidar. /cerebro on liga.\n\n");
                continue;
            }
            std::printf("%s\n", dormir_texto(*S.cerebro_estado).c_str());
            continue;
        }
        if (eh_comando(line, "/modelo")) {
            std::string v = arg_de(line, "/modelo");
            if (v.empty()) {
                std::printf("%s", quem_texto(S).c_str());
                std::printf("uso: /modelo <nome> pluga/troca, /modelo lista, /modelo off despluga\n\n");
            } else if (v == "lista") {
                auto models = scan_models_default();
                std::vector<ModelEntry> rodaveis;
                for (auto& m : models) if (is_runnable_model(m)) rodaveis.push_back(m);
                if (rodaveis.empty()) std::printf("nenhum modelo .gguf rodavel achado nas pastas de modelo.\n\n");
                else { print_model_list(rodaveis); std::printf("plugue com /modelo <nome-parcial>\n\n"); }
            } else if (v == "off" || v == "desplugar" || v == "nenhum") {
                if (!S.backend) std::printf("ja nao ha modelo plugado.\n\n");
                else {
                    std::string nome = S.identity.name;
                    modelo_desplugar(S);
                    last_reply.clear();
                    std::printf("modelo desplugado: %s\n%s\n", nome.c_str(),
                                S.cerebro_estado
                                    ? "o cerebro puro assume: responde o que sabe, honesto no resto. /modelo <nome> pluga de novo."
                                    : "cerebro desligado: nao sobrou nada em memoria. /modelo <nome> pluga de novo.");
                }
            } else {
                std::printf("%s\n", modelo_trocar(S, v).c_str());
                last_reply.clear();
            }
            continue;
        }
        if (eh_comando(line, "/custo")) {
            std::string v = arg_de(line, "/custo");
            if (v.rfind("preco ", 0) == 0 || v.rfind("preço ", 0) == 0) {
                // /custo preco <entrada/mil> <saida/mil> [moeda]
                std::string resto = aparar(v.substr(v.find(' ') + 1));
                char* fim1 = nullptr;
                double e = std::strtod(resto.c_str(), &fim1);
                double sd = fim1 ? std::strtod(fim1, nullptr) : 0;
                if (fim1 && fim1 != resto.c_str()) {
                    PrecoTokens pr = S.custo.preco();
                    pr.entrada_por_mil = e;
                    pr.saida_por_mil = sd;
                    S.custo.definir_preco(pr);
                    std::printf(S.custo.salvar_config("")
                                    ? "preco de referencia salvo.\n"
                                    : "preco definido nesta sessao (nao consegui salvar).\n");
                } else {
                    std::printf("uso: /custo preco 0.50 1.50   (por mil tokens, entrada e saida)\n\n");
                    continue;
                }
            } else if (!v.empty()) {
                std::printf("uso: /custo   ou   /custo preco <entrada/mil> <saida/mil>\n\n");
                continue;
            }
            std::printf("%s\n", S.custo.relatorio().c_str());
            continue;
        }
        if (line == "/ramificacoes") { std::printf("%s\n", branches_report(S).c_str()); continue; }
        if (line == "/ramificar") {
            if (!S.backend) std::printf("sem modelo plugado -- nada para ramificar\n\n");
            else if (force_branch(S, true)) std::printf("[%s]\n\n", S.branch_note.c_str());
            else std::printf("a conversa ainda cabe na janela — nada para ramificar\n\n");
            continue;
        }
        if (line == "/clear") {
            reset_conversation(S);
            galho_limpar(S);  // apaga turnos/resumo DESTE galho (fatos ficam)
            if (S.backend) chat_init(S, true);
            std::printf("conversa do galho '%s' apagada (fatos do cerebro nao foram apagados)\n\n",
                        S.galho_nome.empty() ? "principal" : S.galho_nome.c_str());
            continue;
        }
        if (eh_comando(line, "/temp")) {
            std::string arg = arg_de(line, "/temp");
            char* endp = nullptr;
            float v = (float)std::strtod(arg.c_str(), &endp);
            if (endp != arg.c_str() && v >= 0.f) {
                S.sampling.temperature = v;
                std::printf("temp: %.2f%s\n\n", v, v == 0.f ? " (guloso)" : "");
            } else {
                std::printf("uso: /temp 0.7   (0 = guloso, sem aleatoriedade)\n\n");
            }
            continue;
        }
        if (eh_comando(line, "/max")) {
            int v = std::atoi(arg_de(line, "/max").c_str());
            if (v > 0) { S.max_tokens = v; std::printf("max: %d\n\n", v); }
            else std::printf("uso: /max 200\n\n");
            continue;
        }
        if (eh_comando(line, "/save")) {
            std::string fname = arg_de(line, "/save");
            if (fname.empty()) fname = "resposta.txt";
            if (last_reply.empty()) { std::printf("nada pra salvar ainda\n\n"); continue; }
            std::printf(save_text_to_file(fname, last_reply) ? "salvo em '%s'\n\n" : "nao consegui escrever em '%s'\n\n", fname.c_str());
            continue;
        }
        if (!line.empty() && line[0] == '/') {
            std::printf("comando desconhecido: %s\n%s\n", line.c_str(), kComandosChat);
            continue;
        }
        if (!S.backend) {
            std::printf("\033[32mluna > \033[0m%s\n",
                        resposta_sem_modelo(S, line).c_str());
            continue;
        }

        std::printf("\033[32mluna > \033[0m");
        std::fflush(stdout);
        last_reply = chat_reply(S, line, /*stream_stdout=*/true, /*live_stats=*/true);
        if (!S.branch_note.empty()) std::printf("[%s]\n", S.branch_note.c_str());
        std::printf("\n\n");
    }

    std::printf("\ntchau!\n");
    return 0;
}


// ---------- chat ----------
static int cmd_chat(int argc, char** argv) {
    Opts o;
    parse_opts(argc, argv, 2, o);

    std::string path;
    if (o.model.empty()) {
        // `luna chat` sem -m: procura os modelos e deixa escolher.
        auto models = scan_models_default();
        if (!pick_model_interactive(models, path)) return 1;
    } else if (!resolve_or_report(o.model, path)) return 1;

    if (!o.cerebro_definido) o.cerebro = true;  // padrao no chat: ligado
    ChatState S;
    apply_opts(S, o);
    if (!load_model_smart(S, path, true)) return 1;
    cerebro_preparar(S, true);
    chat_init(S, true);
    banner_chat(S);
    return chat_loop(S);
}

// ---------- gpu: sonda Vulkan + comparativo GPU vs CPU (1.6.2) ----------
static int cmd_gpu(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[2]) == "bench") {
        std::printf("%s", gpu_report().c_str());
        // Matrizes sintéticas determinísticas (LCG): F32 e Q4_K, 1024x1024, lote 8.
        const int NI = 1024, NO = 1024, B = 8;
        auto rnd = [](uint32_t& s) {
            s = s * 1664525u + 1013904223u;
            return (float)((s >> 8) & 0xFFFF) / 65535.0f - 0.5f;
        };
        uint32_t s = 12345;
        std::vector<float> x((size_t)B * NI), wf((size_t)NO * NI);
        for (auto& v : x) v = rnd(s);
        for (auto& v : wf) v = rnd(s) * 0.02f;
        // Q4_K com d=1, dmin=0, escalas=1: o valor dequantizado é o nibble (0..15).
        const size_t bpr = ggml_row_bytes(GgmlType::Q4_K, NI);
        std::vector<uint8_t> wq((size_t)NO * bpr, 0);
        for (int i = 0; i < NO; ++i) {
            uint8_t* row = wq.data() + (size_t)i * bpr;
            for (int k = 0; k < NI / 256; ++k) {
                uint8_t* blk = row + (size_t)k * 144;
                blk[0] = 0x00; blk[1] = 0x3C;  // d = 1.0 (fp16)
                blk[2] = 0x00; blk[3] = 0x00;  // dmin = 0.0
                for (int j = 0; j < 12; ++j) blk[4 + j] = 1;  // escalas = 1
                for (int j = 0; j < 128; ++j)
                    blk[16 + j] = (uint8_t)(((i + k * 7 + j) & 0xF) | (((i + j) & 0xF) << 4));
            }
        }
        auto roda = [&](const char* nome, GgmlType ty, const void* w, bool na_gpu) {
            std::vector<float> ref((size_t)B * NO), got((size_t)B * NO, -12345.f);
            if (!gpu_reference_gemm(ref.data(), x.data(), w, ty, NI, NO, B)) {
                std::printf("%s: referencia sem suporte\n", nome);
                return;
            }
            TensorInfo t;
            t.name = "bench";
            t.type = ty;
            t.n_dims = 2;
            t.dims[0] = (uint64_t)NI;
            t.dims[1] = (uint64_t)NO;
            t.data = w;
            t.n_bytes = (ty == GgmlType::F32) ? (size_t)NO * NI * 4 : (size_t)NO * bpr;
            const int R = 10;
            double macs = (double)NI * NO * B;
            // CPU de referência (a mesma matemática do shader, em double).
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < R; ++r) gpu_reference_gemm(ref.data(), x.data(), w, ty, NI, NO, B);
            double dt_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / R;
            auto t1 = std::chrono::steady_clock::now();
            bool fez = false;
            for (int r = 0; r < R; ++r) fez = gpu_matmul(got.data(), x.data(), t, NI, NO, B);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / R;
            std::printf("%s: CPU de referencia %.2f GFLOP/s\n", nome,
                        dt_ref > 0 ? macs / dt_ref / 1e9 : 0);
            if (!fez) {
                std::printf("%s: GPU nao fez o matmul (sem GPU, tipo sem suporte ou pequeno) — fallback para CPU\n", nome);
                return;
            }
            double maxd = 0.0, maxa = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                maxd = std::max(maxd, (double)std::fabs((double)ref[i] - (double)got[i]));
                maxa = std::max(maxa, (double)std::fabs((double)ref[i]));
            }
            // Tolerância RELATIVA: com x em FP16 o arredondamento é
            // ~5e-4 por elemento e o erro absoluto cresce com |saída|.
            const double tol = 5e-3 * (1.0 + maxa);
            std::printf("%s: GPU %.2f GFLOP/s | max |GPU-CPU| = %.6g (rel %.2g, tol %.2g) %s\n", nome,
                        dt > 0 ? macs / dt / 1e9 : 0, maxd, maxd / (1.0 + maxa), tol,
                        maxd < tol ? "(OK)" : "(DIVERGENTE — investigue antes de confiar)");
            (void)na_gpu;
        };
        roda("F32 ", GgmlType::F32, wf.data(), true);
        roda("Q4_K", GgmlType::Q4_K, wq.data(), true);
        // Diagnóstico de overhead (1.6.2): submits/waits/kernel vs host.
        std::printf("%s", gpu_diag().c_str());
        // Grupo multi (1.6.2): 3 matmuls com a mesma entrada — 3
        // chamadas soltas (3 submits) vs 1 grupo (1 submit). Mede o
        // antes/depois do batching de submits no próprio comando.
        {
            TensorInfo t1, t2, t3;
            for (TensorInfo* t : {&t1, &t2, &t3}) {
                t->name = "bench-multi";
                t->type = GgmlType::Q4_K;
                t->n_dims = 2;
                t->dims[0] = (uint64_t)NI;
                t->dims[1] = (uint64_t)NO;
                t->data = wq.data();
                t->n_bytes = (size_t)NO * bpr;
            }
            std::vector<float> g1((size_t)B * NO, -12345.f), g2((size_t)B * NO, -12345.f),
                g3((size_t)B * NO, -12345.f);
            std::vector<float> m1((size_t)B * NO, -12345.f), m2((size_t)B * NO, -12345.f),
                m3((size_t)B * NO, -12345.f);
            std::vector<float> ref((size_t)B * NO);
            gpu_reference_gemm(ref.data(), x.data(), wq.data(), GgmlType::Q4_K, NI, NO, B);
            const int R = 10;
            gpu_stats_reset();
            auto t0 = std::chrono::steady_clock::now();
            bool f1 = false;
            for (int r = 0; r < R; ++r) {
                f1 = gpu_matmul(g1.data(), x.data(), t1, NI, NO, B);
                f1 = gpu_matmul(g2.data(), x.data(), t2, NI, NO, B) && f1;
                f1 = gpu_matmul(g3.data(), x.data(), t3, NI, NO, B) && f1;
            }
            double dt1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / R;
            GpuStats s1 = gpu_stats();
            gpu_stats_reset();
            auto tm0 = std::chrono::steady_clock::now();
            bool f2 = false;
            GpuMatmulItem it[3] = {{m1.data(), &t1, NO}, {m2.data(), &t2, NO}, {m3.data(), &t3, NO}};
            for (int r = 0; r < R; ++r) f2 = gpu_matmul_multi(x.data(), NI, B, it, 3);
            double dt2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count() / R;
            GpuStats s2 = gpu_stats();
            if (!f1 || !f2) {
                std::printf("grupo multi: GPU nao fez os matmuls (sem GPU ou politica) — comparacao indisponivel\n");
            } else {
                double d1 = 0, d2 = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    d1 = std::max(d1, (double)std::fabs((double)ref[i] - (double)g1[i]));
                    d2 = std::max(d2, (double)std::fabs((double)ref[i] - (double)m1[i]));
                }
                std::printf("grupo multi (3x Q4_K 1024x1024 lote 8):\n");
                std::printf("  soltas: %.2f ms/matmul-grupo, %llu submits, max |GPU-CPU| = %.6g\n",
                            dt1 * 1000, (unsigned long long)s1.submits, d1);
                std::printf("  grupo : %.2f ms/matmul-grupo, %llu submits, max |GPU-CPU| = %.6g\n",
                            dt2 * 1000, (unsigned long long)s2.submits, d2);
            }
            std::printf("%s", gpu_diag().c_str());
        }
        // GEMV (lote 1 = decode) fica na CPU por política na 1.6.2:
        // mostra o que a decisão faz neste aparelho.
        {
            TensorInfo t1;
            t1.name = "gemv";
            t1.type = GgmlType::Q4_K;
            t1.n_dims = 2;
            t1.dims[0] = (uint64_t)NI;
            t1.dims[1] = (uint64_t)NO;
            t1.data = wq.data();
            t1.n_bytes = (size_t)NO * bpr;
            std::vector<float> o1((size_t)NO, -12345.f);
            bool fez1 = gpu_matmul(o1.data(), x.data(), t1, NI, NO, 1);
            std::printf("GEMV (lote 1): %s\n",
                        fez1 ? "GPU fez o matmul (LUNA_GPU_GEMV=1)"
                             : "CPU por politica (GEMV na GPU perdeu para a CPU no Mali-G52; LUNA_GPU_GEMV=1 reativa)");
        }
        return 0;
    }
    if (argc >= 3) { usage(argv[0]); return 1; }
    std::printf("%s", gpu_report().c_str());
    return 0;
}

// ---------- bench: velocidade real deste aparelho ----------
static int cmd_bench(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }
    std::string path;
    if (!resolve_or_report(argv[2], path)) return 1;
    ChatState S;
    if (!load_model_smart(S, path, false)) return 1;

    auto ids = S.backend->tokenizer().encode("Explique em uma frase o que e recursao em programacao.");
    const int N = (int)ids.size();

    // A) caminho antigo: um token por vez
    S.backend->reset();
    int pos = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t t : ids) S.backend->forward(t, pos++);
    double pre1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // B) caminho novo: em lote
    S.backend->reset();
    auto t1 = std::chrono::steady_clock::now();
    S.backend->forward_batch(ids.data(), N, 0);
    double pre2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    const int D = 16;
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < D; ++i) {
        const float* lg = S.backend->logits();
        int best = 0;
        for (int v = 1; v < S.backend->vocab_size(); ++v) if (lg[v] > lg[best]) best = v;
        S.backend->forward(best, pos++);
    }
    double dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();

    std::printf("threads=%d  prefill(1x1) %.2f tok/s  prefill(lote) %.2f tok/s  decode %.2f tok/s  (%s)\n",
                global_pool().size(),
                pre1 > 0 ? N / pre1 : 0, pre2 > 0 ? N / pre2 : 0,
                dec > 0 ? D / dec : 0, S.identity.name.c_str());
    std::printf("  prefill: %.2fs (1x1) -> %.2fs (lote)  = %.1fx mais rapido\n",
                pre1, pre2, pre2 > 0 ? pre1 / pre2 : 0);
    return 0;
}

// ---------- verify: o caminho em lote dá o mesmo resultado do caminho antigo? ----------
static int cmd_verify(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }
    std::string path;
    if (!resolve_or_report(argv[2], path)) return 1;

    std::string text = "Responda em portugues: o que e recursao em programacao?";
    int ntok = 0;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--text" && i + 1 < argc) text = argv[++i];
        else if (a == "--ntokens" && i + 1 < argc) ntok = std::atoi(argv[++i]);
    }

    ChatState S;
    if (!load_model_smart(S, path, false)) return 1;

    const auto& tok = S.backend->tokenizer();
    auto ids = tok.encode(text);
    if (ntok > 0 && ntok < (int)ids.size()) ids.resize(ntok);
    if (ids.empty()) { std::fprintf(stderr, "prompt vazio\n"); return 1; }

    const int V = S.backend->vocab_size();

    // A) um token por vez (caminho de referência)
    S.backend->reset();
    int pos = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t t : ids) S.backend->forward(t, pos++);
    double ta = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float> a(S.backend->logits(), S.backend->logits() + V);

    // B) em lote
    S.backend->reset();
    auto t1 = std::chrono::steady_clock::now();
    S.backend->forward_batch(ids.data(), (int)ids.size(), 0);
    double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::vector<float> b(S.backend->logits(), S.backend->logits() + V);

    double maxd = 0.0, sumd = 0.0;
    int ia = 0, ib = 0;
    for (int i = 0; i < V; ++i) {
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > maxd) maxd = d;
        sumd += d;
        if (a[i] > a[ia]) ia = i;
        if (b[i] > b[ib]) ib = i;
    }

    std::printf("=== verify: referencia (1 token/vez) vs lote ===\n");
    std::printf("tokens       : %zu\n", ids.size());
    std::printf("tempo 1x1    : %.2fs (%.2f tok/s)\n", ta, ta > 0 ? ids.size() / ta : 0);
    std::printf("tempo lote   : %.2fs (%.2f tok/s)\n", tb, tb > 0 ? ids.size() / tb : 0);
    std::printf("max |dlogit| : %.6g   (media %.6g)\n", maxd, sumd / V);
    std::printf("top-1 ref    : id=%d '%s'\n", ia, tok.token_str(ia).c_str());
    std::printf("top-1 lote  : id=%d '%s'\n", ib, tok.token_str(ib).c_str());
    std::printf("top-1 igual  : %s\n", ia == ib ? "SIM" : "NAO");

    bool ok = (ia == ib);
    std::printf("resultado    : %s\n", ok ? "OK" : "DIVERGENTE");
    return ok ? 0 : 2;
}

// ---------- mmproj / describe: visão de verdade (1.5.0) ----------
// resolve_or_report só procura em ./models/ e na pasta atual; um mmproj
// mora em geral na pasta "Modelos" do Android, então aqui a busca usa
// todas as pastas de modelo (default_model_dirs). O `kind` diz o que a
// busca pode devolver: por padrão só modelos rodáveis — um mmproj nunca
// resolve como LLM, mesmo que o nome bata nele ("LFM2.5-VL-450M" bate
// no LLM e no mmproj do mesmo modelo); para o argumento --mmproj, o
// chamador passa ResolveKind::Mmproj e só o projetor resolve.
static bool resolve_any(const std::string& query, std::string& out_path,
                        ResolveKind kind = ResolveKind::Runnable) {
    std::error_code ec;
    if (std::filesystem::exists(query, ec) && std::filesystem::is_regular_file(query, ec)) {
        out_path = query;
        return true;
    }
    std::vector<ModelEntry> cands;
    if (resolve_model_path(query, default_model_dirs(), out_path, cands, kind)) return true;
    if (cands.empty())
        std::fprintf(stderr, "nao achei '%s' em nenhuma pasta de modelo.\n", query.c_str());
    else {
        std::fprintf(stderr, "'%s' bate com %zu arquivos — seja mais especifico:\n", query.c_str(), cands.size());
        for (auto& c : cands) std::fprintf(stderr, "  - %s\n", c.path.c_str());
    }
    std::fprintf(stderr, "dica: passe o caminho completo do .gguf.\n");
    return false;
}

static int cmd_mmproj(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }
    std::string path, modelo;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--modelo" && i + 1 < argc) modelo = argv[++i];
        else if (a.rfind("--modelo=", 0) == 0) modelo = a.substr(10);
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else if (path.empty()) path = a;
    }
    if (path.empty()) { usage(argv[0]); return 1; }
    std::string real;
    if (!resolve_any(path, real, ResolveKind::Mmproj)) return 1;

    MmprojInfo info;
    std::string err;
    if (!load_mmproj(real, info, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("%s", mmproj_report(info).c_str());
    if (!modelo.empty()) {
        std::string mpath;
        if (!resolve_any(modelo, mpath)) return 1;
        GgufFile g;
        if (!g.load(mpath)) { std::fprintf(stderr, "nao consegui carregar o LLM '%s'\n", mpath.c_str()); return 1; }
        int hidden = 0;
        if (const TensorInfo* te = g.tensor("token_embd.weight")) hidden = (int)te->dims[0];
        std::string comp = mmproj_compat(info, g.arch(), hidden);
        std::printf("par com '%s' (%s, hidden %d): %s\n",
                    mpath.c_str(), g.arch().c_str(), hidden,
                    comp.empty() ? "COMPATIVEL (visao roda com 'luna describe', ver MELHORIAS.md §13)" : comp.c_str());
        return (info.valid && comp.empty()) ? 0 : 2;
    }
    return info.valid ? 0 : 2;
}

// Pipeline de visão (1.5.0/1.5.1): valida o modelo VL, o mmproj, o par e a
// foto; decodifica a foto (PNG/JPEG/PPM/BMP), roda o encoder
// SigLIP2 + projetor LFM2 e injeta os embeddings de imagem no LLM com
// forward_embd(), no lugar do token <image> do template oficial do
// LFM2.5-VL. A resposta é gerada pelo MODELO, não pelo luna — com pesos
// sintéticos/zerados ela sai sem sentido, mas o pipeline roda; com o
// modelo real do Sergio, a qualidade depende dos pesos reais (o mmproj
// real dele não está nesta máquina, então a qualidade real só se testa
// no Termux dele).
static int cmd_describe(int argc, char** argv) {
    std::string modelo, mmproj, imagem, pergunta;
    int max_tokens = 0;
    int tile_size = 0;  // 0 = o do mmproj (512 no LFM2.5-VL real)
    float temp = -1.f;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&](const char* nome) -> std::string {
            if (a == nome && i + 1 < argc) return argv[++i];
            if (a.rfind(std::string(nome) + "=", 0) == 0) return a.substr(std::strlen(nome) + 1);
            return "";
        };
        if (a == "-m" || a == "--modelo") { if (i + 1 < argc) modelo = argv[++i]; continue; }
        std::string v;
        if (!(v = val("--mmproj")).empty()) { mmproj = v; continue; }
        if (!(v = val("--image")).empty()) { imagem = v; continue; }
        if (!(v = val("--max")).empty()) { max_tokens = std::atoi(v.c_str()); continue; }
        if (!(v = val("--temp")).empty()) { temp = (float)std::atof(v.c_str()); continue; }
        if (!(v = val("--tile-size")).empty()) { tile_size = std::atoi(v.c_str()); continue; }
        if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        if (pergunta.empty() && a[0] != '-') pergunta = a;
    }
    if (modelo.empty() || mmproj.empty() || imagem.empty()) {
        std::fprintf(stderr, "uso: luna describe -m <modelo-vl> --mmproj <arquivo> --image <foto> \"pergunta\" [--max N] [--temp F] [--tile-size N]\n");
        return 1;
    }
    if (pergunta.empty()) pergunta = "descreva a imagem em portugues";

    // 1) LLM.
    std::string mpath;
    if (!resolve_any(modelo, mpath)) return 1;
    ChatState S;
    Opts o;
    apply_opts(S, o);
    if (!load_model_smart(S, mpath, false)) return 1;
    if (!S.backend->supports_forward_embd()) {
        std::fprintf(stderr, "visao: o backend '%s' nao tem injecao de embeddings (forward_embd) — "
                             "a visao so funciona com LFM2 e LFM3 neste build.\n",
                     S.gguf.arch().c_str());
        return 2;
    }
    if (temp >= 0.f) S.sampling.temperature = temp;
    if (max_tokens > 0) S.max_tokens = max_tokens;
    int hidden = 0;
    if (const TensorInfo* te = S.gguf.tensor("token_embd.weight")) hidden = (int)te->dims[0];

    // 2) mmproj + par.
    std::string ppath;
    if (!resolve_any(mmproj, ppath, ResolveKind::Mmproj)) return 1;
    MmprojInfo info;
    std::string err;
    if (!load_mmproj(ppath, info, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("%s", mmproj_report(info).c_str());
    if (!info.valid) return 2;
    std::string comp = mmproj_compat(info, S.gguf.arch(), hidden);
    if (!comp.empty()) {
        std::fprintf(stderr, "par modelo+mmproj: %s\n", comp.c_str());
        return 2;
    }

    // 3) Foto: decodifica os pixels (PNG/JPEG/PPM/BMP — JPEG baseline, 1.5.1)
    // e pré-processa em vistas (tiles + thumbnail, 1.5.1).
    ImagePixels px;
    if (!decode_image(imagem, px, err)) {
        std::fprintf(stderr, "imagem: %s\n", err.c_str());
        return 1;
    }
    TileConfig tcfg = tile_config_for(info);
    if (tile_size > 0) tcfg.tile_size = tile_size;
    int patch_v = info.vision.patch_size > 0 ? info.vision.patch_size : 16;
    int scale_v = info.vision.scale_factor > 1 ? info.vision.scale_factor : 1;
    TilePlan plan = plan_lfm2_tiling(px.w, px.h, patch_v, scale_v, tcfg);
    std::vector<ImageView> views;
    if (!preprocess_image_tiled(px, info, tcfg, views, err)) {
        std::fprintf(stderr, "imagem: %s\n", err.c_str());
        return 1;
    }
    if (plan.tiled)
        std::printf("imagem: %s, %dx%d -> tiling %dx%d (grade %dx%d) + thumbnail %dx%d = %d tokens de imagem\n",
                    imagem.c_str(), px.w, px.h, plan.refined_w, plan.refined_h,
                    plan.grid_cols, plan.grid_rows, plan.overview_w, plan.overview_h,
                    plan.total_tokens);
    else
        std::printf("imagem: %s, %dx%d -> smart resize %dx%d (sem tiling) = %d tokens de imagem\n",
                    imagem.c_str(), px.w, px.h, plan.overview_w, plan.overview_h,
                    plan.overview_tokens);

    // 4) Encoder + projetor -> embeddings do LLM (uma codificação por vista).
    GgufFile gm;
    if (!gm.load(ppath)) { std::fprintf(stderr, "nao consegui recarregar o mmproj '%s'\n", ppath.c_str()); return 1; }
    VisionEncoder enc;
    if (!enc.load(gm, info, err)) {
        std::fprintf(stderr, "encoder: %s\n", err.c_str());
        return 2;
    }
    std::vector<float> img_emb;
    std::vector<int> view_tokens;
    for (size_t vi = 0; vi < views.size(); ++vi) {
        std::vector<float> toks;
        if (!enc.encode(views[vi].norm, views[vi].w, views[vi].h, toks, err)) {
            std::fprintf(stderr, "encoder: %s\n", err.c_str());
            return 2;
        }
        int nt = (int)(toks.size() / (size_t)hidden);
        int esperado = enc.n_tokens_for(views[vi].w, views[vi].h);
        if (nt != esperado)
            std::fprintf(stderr, "[visao] aviso: vista %zu (%dx%d) gerou %d tokens, esperava %d — continuo com o que o encoder gerou.\n",
                         vi, views[vi].w, views[vi].h, nt, esperado);
        view_tokens.push_back(nt);
        img_emb.insert(img_emb.end(), toks.begin(), toks.end());
    }
    int n_img = (int)(img_emb.size() / (size_t)hidden);
    if (n_img != plan.total_tokens)
        std::fprintf(stderr, "[visao] aviso: o encoder gerou %d tokens de imagem, o plano previa %d — continuo com o que o encoder gerou.\n",
                     n_img, plan.total_tokens);
    std::printf("visao: %d tokens de imagem em %zu vista(s), %d dims cada (encoder %s)\n",
                n_img, views.size(), hidden, info.encoder.c_str());

    // 5) Prompt no template oficial do LFM2.5-VL (ChatML) com os
    // marcadores de tiling (_build_image_tokens do transformers):
    //   <|image_start|> [por tile: <|img_row_R_col_C|> + N embeddings]
    //   [<|img_thumbnail|> + M embeddings] <|image_end|>
    // Imagem sem tiling: só <|image_start|> + embeddings + <|image_end|>.
    // Os marcadores vão por forward(id) quando existem no vocab; se o
    // modelo não tem o marcador, ele é pulado com aviso (o mmproj
    // sintético de teste tem todos; o LFM2.5-VL real também).
    const Tokenizer& tok = S.backend->tokenizer();
    std::string sys = "<|startoftext|><|im_start|>system\n"
                      "You are a helpful multimodal assistant by Liquid AI.<|im_end|>\n";
    std::string user_pre = "<|im_start|>user\n";
    std::string user_pos = pergunta + "<|im_end|>\n<|im_start|>assistant\n";
    auto ids_pre = tok.encode(sys + user_pre);
    auto ids_pos = tok.encode(user_pos);
    struct FeedItem { int32_t id; const float* emb; };
    std::vector<FeedItem> img_feed;
    auto add_marker = [&](const std::string& name) {
        int32_t id = tok.id_of(name);
        if (id < 0) {
            std::fprintf(stderr, "[visao] aviso: marcador '%s' nao existe no vocab do modelo — pulando.\n", name.c_str());
            return;
        }
        img_feed.push_back({id, nullptr});
    };
    add_marker("<|image_start|>");
    {
        size_t off = 0;
        for (size_t vi = 0; vi < views.size(); ++vi) {
            if (plan.tiled) {
                if (views[vi].thumbnail) {
                    add_marker("<|img_thumbnail|>");
                } else {
                    char buf[40];
                    std::snprintf(buf, sizeof(buf), "<|img_row_%d_col_%d|>", views[vi].row, views[vi].col);
                    add_marker(buf);
                }
            }
            for (int t = 0; t < view_tokens[vi]; ++t)
                img_feed.push_back({-1, &img_emb[(off + (size_t)t) * (size_t)hidden]});
            off += (size_t)view_tokens[vi];
        }
    }
    add_marker("<|image_end|>");
    int total = (int)ids_pre.size() + (int)img_feed.size() + (int)ids_pos.size();
    int limite = S.backend->max_seq_len();
    if (total + S.max_tokens > limite) {
        std::fprintf(stderr, "visao: prompt (%d) + imagem (%d) + resposta (%d) nao cabem na janela do modelo (%d tokens).\n",
                     (int)ids_pre.size() + (int)ids_pos.size(), n_img, S.max_tokens, limite);
        return 2;
    }
    S.backend->reset();
    int pos = 0;
    for (int32_t id : ids_pre) S.backend->forward(id, pos++);
    for (auto& it : img_feed) {
        if (it.emb) S.backend->forward_embd(it.emb, pos++);
        else S.backend->forward(it.id, pos++);
    }
    for (int32_t id : ids_pos) S.backend->forward(id, pos++);

    // 6) Geração (mesma amostragem do chat, com streaming).
    Sampler sampler(S.sampling);
    sampler.set_special_ids(tok.bos_id(), tok.eos_id());
    std::vector<float> logits(S.backend->vocab_size());
    std::vector<int32_t> seen(ids_pre);
    seen.insert(seen.end(), ids_pos.begin(), ids_pos.end());
    const int32_t eos_id = tok.eos_id();
    const int32_t im_end_id = tok.id_of("<|im_end|>");
    std::string out;
    auto t0 = std::chrono::steady_clock::now();
    int gen = 0;
    for (int s = 0; s < S.max_tokens && pos < limite - 2; ++s) {
        std::memcpy(logits.data(), S.backend->logits(), logits.size() * sizeof(float));
        int32_t nx = sampler.sample(logits, S.backend->vocab_size(), seen);
        seen.push_back(nx);
        const std::string& ts = tok.token_str(nx);
        if (nx == eos_id || nx == im_end_id || ts == "<|im_end|>" ||
            ts == "<|endoftext|>" || ts == "<|eot_id|>")
            break;
        S.backend->forward(nx, pos);
        ++pos;
        std::string piece = tok.decode({nx}, false);
        out += piece;
        ++gen;
        std::fputs(piece.c_str(), stdout);
        std::fflush(stdout);
    }
    std::fputc('\n', stdout);
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[visao] %d tokens gerados em %.1fs (%.1f tok/s), %d tokens de imagem\n",
                 gen, el, el > 0 ? gen / el : 0, n_img);
    return 0;
}

// ---------- validate: diagnóstico completo de um .gguf ----------
// Não gera texto: só verifica se o arquivo carrega, se a arquitetura é
// suportada, se os tensores essenciais existem, se o tokenizer codifica
// e decodifica português com acentos sem perder caracteres, e se o
// backend aceita o modelo. É o comando para usar antes de culpar o
// modelo quando algo não roda.
static int cmd_validate(const char* model_arg) {
    std::string path;
    if (!resolve_or_report(model_arg, path)) return 1;
    int problemas = 0;
    auto problema = [&](const std::string& msg) {
        ++problemas;
        std::printf("[problema] %s\n", msg.c_str());
    };

    GgufFile g;
    if (!g.load(path)) { std::printf("GGUF: FALHOU ao carregar (corrompido ou nao e GGUF)\n"); return 1; }
    // mmproj: não é modelo de linguagem — o diagnóstico é o do projetor.
    if (is_mmproj_file(g)) {
        MmprojInfo info;
        std::string err;
        if (!load_mmproj(g, path, info, err)) {
            std::printf("%s\n", err.c_str());
            return 1;
        }
        std::printf("%s", mmproj_report(info).c_str());
        return info.valid ? 0 : 2;
    }
    std::printf("GGUF: ok (%s, %.1f MB, %zu tensores, %zu metadados)\n",
                g.arch().c_str(), g.file_size()/(1024.0*1024.0), g.tensors().size(), g.metadata().size());
    if (g.arch().empty()) { problema("sem general.architecture no metadata"); }
    std::printf("familia       : %s\n", arch_family(g.arch()).c_str());
    std::printf("arquitetura suportada: %s\n", is_arch_supported(g.arch()) ? "sim" : "NAO");
    if (!is_arch_supported(g.arch())) {
        std::string msg = arch_support_message(g.arch());
        if (!msg.empty()) std::printf("%s\n", msg.c_str());
    }

    auto backend = create_backend(g.arch());
    if (!backend) { std::printf("backend: nenhum para '%s'\n", g.arch().c_str()); return 1; }
    if (!backend->load(g)) { std::printf("backend: FALHOU ao carregar os pesos (veja o erro acima)\n"); return 1; }
    std::printf("backend: ok (%s, vocab=%d, ctx max=%d)\n",
                backend->model_name().c_str(), backend->vocab_size(), backend->max_seq_len());

    // Tokenizer com português acentuado — o ponto que travou a exportação
    // do MiniGPT no Colab. Perder caractere aqui é perder texto na prática.
    const auto& tok = backend->tokenizer();
    const std::string texto = "Era uma vez um robozinho chamado Elber, com acentos: ação, coração, não, você, lá.";
    tok.reset_dropped();
    auto ids = tok.encode(texto);
    std::string volta = tok.decode(ids, false);
    std::printf("tokenizer: modo %s, vocab=%d, texto de teste -> %zu tokens, %d descartado(s)\n",
                tok.char_mode() ? "por caractere" : "BPE", tok.vocab_size(), ids.size(), tok.dropped_tokens());
    std::printf("tokenizer: decode == original? %s\n", volta == texto ? "SIM" : "NAO");
    if (volta != texto) {
        problema("round-trip do tokenizer perdeu caracteres");
        std::printf("  original: '%s'\n  volta   : '%s'\n", texto.c_str(), volta.c_str());
    }
    if (tok.dropped_tokens() > 0) problema("tokenizer descartou caracteres do texto de teste");

    // Quantização: todos os tensores precisam ter dequantizador.
    int sem_suporte = 0;
    for (auto& t : g.tensors()) if (!get_dequant(t.type)) ++sem_suporte;
    std::printf("quantizacao: %s (%d tensor(es) sem suporte)\n", sem_suporte ? "COM PROBLEMA" : "ok", sem_suporte);
    if (sem_suporte) problema("ha tensores em formato sem suporte");

    std::printf("resultado: %s\n", problemas == 0 ? "OK" : "COM PROBLEMAS (veja acima)");
    return problemas == 0 ? 0 : 2;
}

// ---------- about: o modelo se identifica ----------
static int cmd_about(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }
    Opts o;
    std::string path;
    if (!resolve_or_report(argv[2], path)) return 1;
    ChatState S;
    apply_opts(S, o);
    if (!load_model_smart(S, path, false)) return 1;
    std::printf("%s", identity_report(S).c_str());
    return 0;
}

// ---------- embeddings (1.7.0) ----------
// Carrega o modelo e devolve o backend pronto para embutir. O ChatState
// fica vivo no chamador (o backend aponta para o GGUF dele).
static bool load_for_embed(const std::string& path, ChatState& S) {
    Opts o;
    apply_opts(S, o);
    if (!load_model_smart(S, path, false)) return false;
    if (!S.backend || S.backend->hidden_size() <= 0) {
        std::fprintf(stderr, "este modelo nao expoe hidden state (sem suporte a embeddings)\n");
        return false;
    }
    return true;
}

static void print_embedding(const Embedding& e, const std::string& text, double secs) {
    std::printf("modelo    : %s\n", e.model.c_str());
    std::printf("texto     : %s\n", one_line(text, 100).c_str());
    std::printf("dimensao  : %d\n", e.dim);
    std::printf("pooling   : %s\n", e.pooling.c_str());
    double n = 0;
    for (float x : e.vec) n += (double)x * x;
    std::printf("norma L2  : %.4f\n", std::sqrt(n));
    std::printf("tempo     : %.1fs\n", secs);
    std::printf("primeiros : [");
    for (int i = 0; i < std::min(e.dim, 8); ++i)
        std::printf("%s%.4f", i ? ", " : "", e.vec[(size_t)i]);
    std::printf(e.dim > 8 ? ", ...]\n" : "]\n");
}

static int cmd_embed(int argc, char** argv) {
    std::string model, pooling = "last", save;
    int max_tokens = 128;
    std::string text;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "opcao '%s' sem valor -- ignorada\n", a.c_str()); return ""; }
            return argv[++i];
        };
        if      (a == "-m")            model = next();
        else if (a == "--pooling")     pooling = next();
        else if (a == "--max-tokens")  { const char* v = next(); if (*v) max_tokens = std::atoi(v); }
        else if (a == "--save")        save = next();
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else { if (!text.empty()) text += ' '; text += a; }
    }
    if (model.empty() || text.empty()) { usage(argv[0]); return 1; }
    if (pooling != "last" && pooling != "mean") {
        std::fprintf(stderr, "pooling '%s' desconhecido (use 'last' ou 'mean')\n", pooling.c_str());
        return 1;
    }
    std::string path;
    if (!resolve_or_report(model, path)) return 1;
    ChatState S;
    if (!load_for_embed(path, S)) return 1;
    auto t0 = std::chrono::steady_clock::now();
    Embedding e;
    std::string err;
    if (!embed_text(*S.backend, text, max_tokens, pooling, e, &err)) {
        std::fprintf(stderr, "embed falhou: %s\n", err.c_str());
        return 1;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    print_embedding(e, text, secs);
    if (!save.empty()) {
        if (save_embedding(save, e)) std::printf("salvo em  : %s\n", save.c_str());
        else { std::fprintf(stderr, "nao consegui salvar '%s'\n", save.c_str()); return 1; }
    }
    return 0;
}

static int cmd_similaridade(int argc, char** argv) {
    std::string model, pooling = "last";
    int max_tokens = 128;
    std::vector<std::string> texts;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "opcao '%s' sem valor -- ignorada\n", a.c_str()); return ""; }
            return argv[++i];
        };
        if      (a == "-m")            model = next();
        else if (a == "--pooling")     pooling = next();
        else if (a == "--max-tokens")  { const char* v = next(); if (*v) max_tokens = std::atoi(v); }
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else texts.push_back(a);
    }
    if (model.empty() || texts.size() != 2) {
        std::fprintf(stderr, "uso: luna similaridade -m <modelo> \"texto A\" \"texto B\"\n");
        return 1;
    }
    if (pooling != "last" && pooling != "mean") {
        std::fprintf(stderr, "pooling '%s' desconhecido (use 'last' ou 'mean')\n", pooling.c_str());
        return 1;
    }
    std::string path;
    if (!resolve_or_report(model, path)) return 1;
    ChatState S;
    if (!load_for_embed(path, S)) return 1;
    Embedding ea, eb;
    std::string err;
    if (!embed_text(*S.backend, texts[0], max_tokens, pooling, ea, &err) ||
        !embed_text(*S.backend, texts[1], max_tokens, pooling, eb, &err)) {
        std::fprintf(stderr, "embed falhou: %s\n", err.c_str());
        return 1;
    }
    float cos = cosine_similarity(ea.vec, eb.vec);
    std::printf("modelo    : %s (dim %d, pooling %s)\n", ea.model.c_str(), ea.dim, pooling.c_str());
    std::printf("A         : %s\n", one_line(texts[0], 100).c_str());
    std::printf("B         : %s\n", one_line(texts[1], 100).c_str());
    // Rótulos calibrados para embedding de LM generativo (1.7.0): os
    // vetores são anisotrópicos — até textos sem relação dão ~0,7 no
    // Qwen2.5-0.5B. O que vale é a ORDEM (relacionado > não relacionado),
    // não o valor absoluto. Ver MELHORIAS.md §20.
    std::printf("cosseno   : %.3f  (%s)\n", cos,
                cos >= 0.9f ? "muito parecidos" :
                cos >= 0.8f ? "parecidos" :
                cos >= 0.65f ? "pouco parecidos" : "sem relacao");
    return 0;
}

// ---------- serve ----------
static int cmd_serve(int argc, char** argv) {
    Opts o;
    parse_opts(argc, argv, 2, o);

    std::string path;
    if (!o.model.empty()) {
        if (!resolve_or_report(o.model, path)) return 1;
    } else {
        auto found = discover_models(o.models_dir);
        if (!found.empty()) {
            path = found[0].path;
            std::fprintf(stderr, "[auto] nenhum -m passado, usando '%s'\n", found[0].filename.c_str());
        } else {
            std::fprintf(stderr, "nenhum -m passado e nao achei nenhum .gguf em '%s'\n", o.models_dir.c_str());
            return 1;
        }
    }
    if (o.cerebro) std::fprintf(stderr, "[cerebro] aviso: serve ainda nao usa o cerebro (fase 2) -- servindo sem ele\n");
    return run_http_server(o.port, path, o.models_dir, o.ctx);
}

static int cmd_chave(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[2]) == "gerar") {
        std::string chave = apikey_gerar_e_salvar("");
        if (chave.empty()) { std::printf("nao consegui gerar a chave\n"); return 1; }
        std::printf("chave de API (mostrada uma unica vez, guarde agora):\n%s\n", chave.c_str());
        std::printf("uso: Authorization: Bearer %s\n", apikey_mascara(chave).c_str());
        return 0;
    }
    std::printf(apikey_existe("") ? "chave de API: ativa (hash em ~/.luna/api_key.hash)\n"
                                   : "chave de API: nenhuma. Gere com: luna chave gerar\n");
    return 0;
}
static int cmd_custo(int argc, char** argv) {
    CalculadoraCusto c;
    c.carregar_config("");
    if (argc >= 5 && std::string(argv[2]) == "preco") {
        PrecoTokens pr; pr.entrada_por_mil = std::atof(argv[3]); pr.saida_por_mil = std::atof(argv[4]);
        if (argc >= 6) pr.moeda = argv[5];
        c.definir_preco(pr);
        if (!c.salvar_config("")) { std::printf("nao consegui salvar o preco\n"); return 1; }
        std::printf("preco salvo.\n");
    }
    std::printf("%s", c.relatorio().c_str());
    std::printf("uso na conversa: comando /custo no chat, GET /api/custo no serve.\n");
    return 0;
}
static int cmd_cerebro(int argc, char** argv) {
    Opts o; parse_opts(argc, argv, 2, o);
    std::string dir = cerebro::dir_padrao(o.cerebro_dir);
    cerebro::Integracao ig;
    // somente leitura na pratica: abrir cria dir/arquivos versionados se faltarem
    if (!cerebro::abrir(ig, dir, false)) { std::printf("cerebro: nao consegui abrir '%s'\n", dir.c_str()); return 1; }
    std::string sub = argc >= 3 ? argv[2] : "";
    if (sub == "palavras") std::printf("%s\n", cerebro::palavras(ig).c_str());
    else if (sub == "emocao") std::printf("%s", emocao_texto(ig, argc >= 4 && std::string(argv[3]) == "lista").c_str());
    else if (sub == "opiniao") {
        std::string tema;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--cerebro-dir") { ++i; continue; }  // valor da opcao, nao tema
            if (a.rfind("--", 0) == 0) continue;
            if (!tema.empty()) tema += ' ';
            tema += a;
        }
        std::printf("%s", opiniao_texto(ig, tema).c_str());
    }
    else if (sub == "dormir") std::printf("%s", dormir_texto(ig).c_str());
    else std::printf("%s", cerebro::relatorio(ig).c_str());
    return 0;
}

int main(int argc, char** argv) {
    force_link_backends();

    if (argc < 2) { usage(argv[0]); return 1; }
    std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") { usage(argv[0]); return 0; }
    if (cmd == "--version" || cmd == "version") { std::printf("luna-lite 1.9.0-beta (C++20, sem dependencias de ML)\n"); return 0; }
    if (cmd == "embed")                 return cmd_embed(argc, argv);
    if (cmd == "similaridade")          return cmd_similaridade(argc, argv);
    if (cmd == "gpu")                   return cmd_gpu(argc, argv);
    if (cmd == "families")              return cmd_families();
    if (cmd == "mmproj" && argc >= 3)   return cmd_mmproj(argc, argv);
    if (cmd == "describe")              return cmd_describe(argc, argv);
    if (cmd == "scan" || cmd == "procurar") return cmd_scan(argc, argv);
    if (cmd == "auto")                  return cmd_auto(argc, argv);
    if (cmd == "validate" && argc >= 3) return cmd_validate(argv[2]);
    if (cmd == "run")                   return cmd_run(argc, argv);
    if (cmd == "chat")                  return cmd_chat(argc, argv);
    if (cmd == "cerebro")               return cmd_cerebro(argc, argv);
    if (cmd == "chave")                 return cmd_chave(argc, argv);
    if (cmd == "custo")                 return cmd_custo(argc, argv);
    if (cmd == "serve")                 return cmd_serve(argc, argv);
    if (cmd == "about")                 return cmd_about(argc, argv);
    if (cmd == "bench")                 return cmd_bench(argc, argv);
    if (cmd == "verify")                return cmd_verify(argc, argv);
    if (cmd == "models")                return cmd_models(argc, argv);
    if (cmd == "inspect" && argc >= 3)  return cmd_inspect(argv[2]);
    if (cmd == "dump" && argc >= 3)     return cmd_dump(argv[2], argc >= 4 ? argv[3] : nullptr);
    if (cmd == "tokenize" && argc >= 4) return cmd_tokenize(argv[2], argv[3]);
    usage(argv[0]);
    return 1;
}
