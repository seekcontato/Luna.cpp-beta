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
#include "luna/agente.h"
#include "luna/transcricao.h"
#include "luna/tts.h"
#include "luna/pipeline.h"
#include "luna/audio.h"
#include "luna/memoria_notas.h"
#include "luna/visao_sinal.h"
#include "luna/encoder_visual.h"  // extrair_encoder_visual (comando encoder)
#include "luna/identidade_modelo.h"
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
#include <fstream>
#include <sstream>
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
        "  %s run     [modelo|nome-parcial] [\"pergunta\"] [--max N] [--temp F] [--out arquivo.txt] [--json|--grammar arq.gbnf]\n"
        "             sem modelo: lista os .gguf achados e deixa voce escolher pelo numero\n"
        "  %s auto    [-m <modelo>] [--max N] [--temp F] [--json|--grammar arq.gbnf]  (escolhe o modelo e pergunta o que voce quer)\n"
        "  %s chat    [-m <modelo|nome-parcial>] [--ctx N] [--temp F] [--max N] [--json|--grammar arq.gbnf]\n"
        "  %s agente  -m <modelo> [--pasta <dir>] [--decisao-grammar] [--rota-regra] \"tarefa\"  (agente local: listar/ler/buscar/hora/notas; lembrar/esquecer so com [s/N]; --decisao-grammar forca chamada valida ou RESPONDER; --rota-regra liga o roteador deterministico rotulado, opt-in)\n"
        "  %s ferramenta listar|ler|buscar|hora|notas|lembrar|esquecer [arg] [--pasta <dir>]  (testa a ferramenta sem modelo)\n"
        "             sem -m: lista os .gguf achados e deixa voce escolher pelo numero\n"
        "  %s scan    [pasta...]           (procura .gguf nas pastas de modelo)\n"
        "  %s procurar [pasta...]          (mesmo que 'scan')\n"
        "  %s serve   [-m <modelo>] [--port N] [--dir <pasta-de-modelos>] [--host IP] [--mmproj <projetor-vl>] [--projetor auto|mmproj|universal|desligado] [--lproj <projetor.lproj>] [--encoder-visao <luna-encoder>] [--sem-memoria|--memoria <pasta>]\n"
        "  %s memoria listar|perfil|buscar <termo>|ver <nota.md>|apagar <nota.md> [--memoria <pasta>]  (notas locais tipo Obsidian; app guarda, modelo nao salva)\n"
        "             [--agente --pasta <dir-dedicada>] [--whisper ggml.bin] [--modelo-tts voz.onnx]\n"
        "             (API /v1 estilo OpenAI sempre; agente por rede SO LEITURA, exige\n"
        "             LUNA_SERVE_API_KEY, padrao 127.0.0.1; voz no navegador: microfone\n"
        "             transcreve e resposta fala, Whisper/Piper procurados em ~/Modelos)\n"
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
        "  %s encoder extrair <mmproj.gguf> <saida.gguf> [--forcar]  (extrai a torre visual\n"
        "             do mmproj para um luna-encoder proprio da Luna; 'luna encoder --help' explica)\n"
        "  %s describe -m <modelo> [--mmproj <arquivo>] [--projetor auto|mmproj|universal|desligado] [--lproj <projetor.lproj>] [--encoder-visao <luna-encoder>] --image <foto> \"pergunta\" [--max N] [--temp F] [--tile-size N]\n"
        "             (visao: descreve a foto de verdade — PNG/JPEG/PPM/BMP (JPEG baseline).\n"
        "              Rota auto: mmproj nativo compativel, senao projetor universal da Luna\n"
        "              (.lproj treinado + encode_cru) p/ qwen2/llama/qwen3/lfm2/lfm3.\n"
        "              Rota universal: --projetor universal --lproj <treinado.lproj>\n"
        "              --encoder-visao <luna-encoder> (ou --mmproj portador da torre).\n"
        "              Fotos grandes usam tiling 512 + thumbnail (ate 10 tiles + 256 tokens/vista).\n"
        "              Sem rota valida recusa com o motivo — ver docs/VISAO-PLUGINS.md)\n"
        "  %s families                    (quais familias de modelos locais sao suportadas)\n"
        "  %s audio info|mel <arquivo.wav> [--alvo 16000] [--mels 80] [--fft 400] [--hop 160]\n"
        "             [--linhas N] [--out arq.bin]  (audio: WAV PCM16 mono/estereo + log-mel;\n"
        "             ainda SEM modelo de audio — so mede e despeja as features)\n"
        "  %s transcrever -m <modelo-stt|nome-parcial> <audio.wav> [--idioma pt] [--json]\n"
        "             (transcricao Whisper ggml real, ex: ggml-base-q5_1.bin; silencio\n"
        "              nao vira legenda, --idioma auto detecta, --beam N qualidade;\n"
        "              outras familias STT sao recusadas com o motivo)\n"
        "  %s falar \"texto\" [saida.wav] [--voz masculina|feminina] [--velocidade F] [--fonemas]\n"
        "             (TTS formante pt-BR proprio, sem modelo: voz robotica, WAV 22050 Hz)\n"
        "  %s pipeline --imagem <foto> \"pergunta\" [--modelo-vl <gguf> --mmproj <arq>] [--stub]\n"
        "             (imagem -> descricao -> resposta -> audio WAV, cada etapa rotulada;\n"
        "              audio padrao: TTS formante interno; --stub usa tons, nao e voz)\n"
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
        "  --json         resposta forcada a ser JSON valido (gramatica restritiva no sampling)\n"
        "  --grammar arq  resposta forcada a casar com a gramatica GBNF simples do arquivo\n"
        "\n"
        "<modelo> pode ser um caminho completo OU um pedaco do nome do arquivo\n"
        "(ex: \"qwen2.5-0.5b\") -- procura em ./models/ e na pasta atual.\n"
        "Arquivos mmproj (projetores de visao) e de transcricao (whisper etc.)\n"
        "nunca sao escolhidos como modelo de linguagem — mesmo que o nome bata\n"
        "neles; valide com 'luna mmproj <arquivo>' / 'luna transcrever --inspecionar'.\n"
        "Dica: LUNA_THREADS=N ajusta quantos nucleos usar (padrao: 4 em ARM, ate 8 em PC).\n"
        "      LUNA_BATCH=N tokens por lote no prefill (padrao 32, teto 128;\n"
        "      1 = modo antigo; lote maior usa mais RAM de buffers).\n"
        "      LUNA_KV_F16=0 guarda o KV cache em f32 em vez de f16\n"
        "      (qwen2/llama/qwen3; f16 = metade da RAM do cache).\n"
        "      LUNA_SYS_PROMPT=full | \"texto\" troca o prompt de sistema.\n"
        "      LUNA_GPU=auto | 0 | 1 liga/desliga/exige a GPU Vulkan (padrao: auto;\n"
        "      sem GPU, cai para a CPU em silencio). LUNA_GPU_CACHE=0 desliga o\n"
        "      cache de pesos da GPU (sobe o peso a cada matmul — mais lento).\n"
        "      LUNA_GPU_MIN_MACS=N muda o limiar de offload (padrao 8M MACs);\n"
        "      LUNA_GPU_GEMV=1 reativa o offload do decode (lote 1).\n",
        // 28 "%s" no texto acima (27 + encoder extrair; comentario dizia 26) (23 + transcrever/falar/pipeline da
        // integracao de audio; audio da frente A tinha levado 22 -> 23).
        // Contagem manual: linha nova com %s exige +1 argumento aqui,
        // senao le lixo da pilha (ja aconteceu com families/gpu).
        p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p);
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
    if (is_stt_model(m))
        return "transcricao (STT — use 'luna transcrever -m <nome> <audio.wav>'; "
               "backend Whisper le .bin ggml legado; GGUF de terceiro recusado)";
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
            std::fprintf(stderr, "so encontrei projetores de visao (mmproj) e/ou modelos de transcricao (STT) — nenhum modelo de linguagem para rodar.\n");
            std::fprintf(stderr, "use 'luna mmproj <arquivo>' / 'luna transcrever -m <nome> <audio.wav>', ou coloque um modelo .gguf numa pasta de modelo.\n");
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
        if (f == "llama")  std::printf("           ex: llama (Llama 3/SmolLM2 BPE; Llama 2/Mistral SentencePiece; MoE/YaRN recusados no load)\n");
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
    std::printf("\nTranscricao de audio (STT, 'luna transcrever'):\n");
    for (auto& f : stt::stt_recognized_families()) {
        bool sup = stt::stt_support(f) == stt::SttSupport::Supported;
        std::printf("  %-12s %s\n", f.c_str(),
                    sup ? "COM backend (ggml legado .bin do whisper.cpp)"
                        : "sem backend (recusa honesta com o motivo)");
    }
    std::printf("Audio sem modelo: 'luna audio info|mel' (WAV + log-mel) e\n"
                "'luna falar' (TTS formante pt-BR, voz robotica).\n");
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
    int   ctx = 0;
    float temp = 0.5f;
    int   max_tokens = 200;
    int   port = 8080;
    std::string pasta = ".";
    bool  json = false;
    std::string grammar_file;
    bool  pasta_explicita = false;
    bool  agente = false;
    bool  rota_regra = false;      // agente: roteador deterministico (opt-in)
    bool  decisao_grammar = false; // agente: grammar GBNF no passo de decisao
    std::string host;
    std::string modelo_whisper;   // serve: voz navegador (transcrever)
    std::string modelo_tts;       // serve: voz navegador (falar/Piper)
    std::string modelo_mmproj;    // serve: visao plugin/camera (mmproj do VL)
    std::string projetor = "auto";  // serve/describe: rota do projetor visual
    std::string modelo_lproj;     // serve/describe: .lproj explicito
    std::string modelo_encoder;   // serve/describe: luna-encoder explicito
    bool acoes_jogo = false;      // serve: comandos de jogo opt-in (so registra)
    bool memoria = true;          // serve/chat: notas locais (app guarda)
    std::string memoria_dir;      // --memoria <pasta> (vazio = ~/.luna/memoria)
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
        else if (a == "--pasta")    { o.pasta = next(); o.pasta_explicita = true; }
        else if (a == "--agente")   o.agente = true;
        else if (a == "--rota-regra") o.rota_regra = true;
        else if (a == "--decisao-grammar") o.decisao_grammar = true;
        else if (a == "--host")     o.host = next();
        else if (a == "--whisper")  o.modelo_whisper = next();
        else if (a == "--modelo-tts" || a == "--tts") o.modelo_tts = next();
        else if (a == "--mmproj")   o.modelo_mmproj = next();
        else if (a == "--projetor") o.projetor = next();
        else if (a.rfind("--projetor=", 0) == 0) o.projetor = a.substr(11);
        else if (a == "--lproj")    o.modelo_lproj = next();
        else if (a.rfind("--lproj=", 0) == 0) o.modelo_lproj = a.substr(8);
        else if (a == "--encoder-visao" || a == "--encoder")
            o.modelo_encoder = next();
        else if (a.rfind("--encoder-visao=", 0) == 0)
            o.modelo_encoder = a.substr(16);
        else if (a.rfind("--encoder=", 0) == 0)
            o.modelo_encoder = a.substr(10);
        else if (a == "--acoes-jogo") o.acoes_jogo = true;
        else if (a == "--sem-memoria") o.memoria = false;
        else if (a == "--memoria") { o.memoria = true; o.memoria_dir = next(); }
        else if (a == "--ctx")      { const char* v = next(); if (*v) { o.ctx = std::atoi(v); if (o.ctx < 0) o.ctx = 0; if (o.ctx > 32768) o.ctx = 32768; } }
        else if (a == "--think")    o.think = true;
        else if (a == "--json")     o.json = true;
        else if (a == "--grammar")  o.grammar_file = next();
        else if (a == "--help" || a == "-h") { /* tratado no main */ }
    }
}

// Devolve false (com o motivo no stderr) se --json/--grammar estiverem
// errados — valida ANTES de carregar o modelo, pra não gastar o load.
static bool apply_opts(ChatState& S, const Opts& o) {
    S.ctx_budget = o.ctx;
    S.think = o.think;
    S.sampling.temperature = o.temp;
    S.sampling.repeat_penalty = 1.25f;
    S.max_tokens = o.max_tokens;
    if (o.json && !o.grammar_file.empty()) {
        std::fprintf(stderr, "use --json OU --grammar, nao os dois\n");
        return false;
    }
    if (o.json) {
        S.json_mode = true;
        if (o.think)
            std::fprintf(stderr,
                "[aviso] --json com --think: os tokens de pensamento sao "
                "proibidos pela gramatica; a resposta sai direto em JSON\n");
    }
    if (!o.grammar_file.empty()) {
        std::ifstream f(o.grammar_file, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "nao consegui ler a gramatica '%s'\n",
                         o.grammar_file.c_str());
            return false;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        Grammar g;
        std::string erro;
        if (!Grammar::compilar(ss.str(), g, erro)) {
            std::fprintf(stderr, "gramatica '%s' invalida: %s\n",
                         o.grammar_file.c_str(), erro.c_str());
            return false;
        }
        S.grammar_text = ss.str();
        if (o.think)
            std::fprintf(stderr,
                "[aviso] --grammar com --think: os tokens de pensamento "
                "sao proibidos pela gramatica\n");
    }
    return true;
}

static std::string one_line(std::string t, size_t n) {
    for (auto& c : t) if (c == '\n' || c == '\r') c = ' ';
    if (t.size() > n) { t.resize(n); while (!t.empty() && ((unsigned char)t.back() & 0xC0) == 0x80) t.pop_back(); t += "..."; }
    return t;
}

static int chat_loop(ChatState& S, bool memoria = true,
                     const std::string& memoria_dir = "");

// ---------- run ----------
// Carrega o modelo e responde uma pergunta só (usado por `run` e `auto`).
static int run_with_model(const std::string& path, Opts& o, const std::string& prompt) {
    ChatState S;
    if (!apply_opts(S, o)) return 1;
    bool to_stdout = o.out.empty();
    if (!load_model_smart(S, path, /*verbose=*/!to_stdout)) return 1;
    chat_init(S, false);

    std::string text = chat_reply(S, prompt, to_stdout, /*live_stats=*/true);
    if (to_stdout) std::printf("\n");
    if (!S.grammar_note.empty())
        std::fprintf(stderr, "[gramatica] %s\n", S.grammar_note.c_str());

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
    ChatState S;
    if (!apply_opts(S, o)) return 1;
    if (!load_model_smart(S, path, true)) return 1;
    chat_init(S, true);
    std::printf("\n=== Luna Chat ===\n%s\n", identity_report(S).c_str());
    std::printf("Comandos: /quem /think on|off /clear /temp F /max N /save arq /ramificacoes /ramificar /exit /help\n\n");
    return chat_loop(S, o.memoria, o.memoria_dir);
}

// ---------- loop do chat (compartilhado por `chat` e `auto`) ----------
static int chat_loop(ChatState& S, bool memoria_on,
                     const std::string& memoria_dir) {
    // Memoria tipo Obsidian: app guarda notas locais (modelo nao salva).
    memoria::Cofre cofre(memoria_dir);
    if (!memoria_on) cofre.desativar();
    std::string erro_mem;
    if (cofre.ativo() && cofre.garantir(erro_mem))
        std::printf("[memoria:app-notas cofre=%s — app guarda, modelo "
                    "nao salva; /memoria ve o perfil]\n\n",
                    cofre.dir().c_str());
    std::string last_reply;
    while (true) {
        std::printf("\033[36mvoce > \033[0m");
        std::fflush(stdout);

        std::string line;
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;

        if (line == "/exit" || line == "/quit") break;
        if (line == "/help") {
            std::printf("/quem            quem e o modelo carregado\n"
                        "/clear           apaga a conversa atual\n"
                        "/ramificacoes    lista as ramificacoes da conversa\n"
                        "/ramificar       força a troca de ramificação agora\n"
                        "/temp F /max N /save arq.txt /exit\n");
            continue;
        }
        if (line.rfind("/think", 0) == 0) {
            std::string v = line.size() > 7 ? line.substr(7) : "";
            if (v == "on" || v == "off") {
                S.think = (v == "on");
                S.backend->reset();
                S.initialized = false;      // refaz a janela no novo formato
                chat_init(S, true);
            }
            std::printf("pensamento (<think>): %s\n\n", S.think ? "ligado" : "desligado");
            continue;
        }
        if (line == "/quem") { std::printf("%s\n", identity_report(S).c_str()); continue; }
        if (line == "/memoria") {
            auto fatos = cofre.perfil();
            if (fatos.empty()) std::printf("(nenhum fato guardado ainda)\n\n");
            for (auto& f : fatos)
                std::printf("- %s: %s (%s, %s)\n", f.categoria.c_str(),
                            f.valor.c_str(), f.origem.c_str(), f.data.c_str());
            std::printf("\n");
            continue;
        }
        if (line == "/ramificacoes") { std::printf("%s\n", branches_report(S).c_str()); continue; }
        if (line == "/ramificar") {
            if (force_branch(S, true)) std::printf("[%s]\n\n", S.branch_note.c_str());
            else std::printf("a conversa ainda cabe na janela — nada para ramificar\n\n");
            continue;
        }
        if (line == "/clear") {
            reset_conversation(S);
            chat_init(S, true);
            std::printf("conversa apagada\n\n");
            continue;
        }
        if (line.rfind("/temp", 0) == 0) {
            // c_str()+6 em "/temp" (5 chars) lia alem do fim da string; e
            // "/temp abc" virava 0 (guloso) sem avisar. Agora valida.
            const char* arg = line.size() > 6 ? line.c_str() + 6 : "";
            char* endp = nullptr;
            float v = (float)std::strtod(arg, &endp);
            if (endp != arg && v >= 0.f) {
                S.sampling.temperature = v;
                std::printf("temp: %.2f%s\n\n", v, v == 0.f ? " (guloso)" : "");
            } else {
                std::printf("uso: /temp 0.7   (0 = guloso, sem aleatoriedade)\n\n");
            }
            continue;
        }
        if (line.rfind("/max", 0) == 0) {
            int v = line.size() > 5 ? std::atoi(line.c_str() + 5) : 0;
            if (v > 0) { S.max_tokens = v; std::printf("max: %d\n\n", v); }
            else std::printf("uso: /max 200\n\n");
            continue;
        }
        if (line.rfind("/save", 0) == 0) {
            std::string fname = line.size() > 6 ? line.substr(6) : "resposta.txt";
            if (last_reply.empty()) { std::printf("nada pra salvar ainda\n\n"); continue; }
            std::printf(save_text_to_file(fname, last_reply) ? "salvo em '%s'\n\n" : "nao consegui escrever em '%s'\n\n", fname.c_str());
            continue;
        }

        // Limpa o turno anterior e extrai o fato dito AGORA antes de
        // responder (entra no sinal deste turno); grava depois.
        S.memoria_sinal.clear();
        S.memoria_rota.clear();
        if (cofre.ativo()) {
            std::string rota;
            S.memoria_sinal = cofre.sinal_para_turno(
                line, "conversa", rota, 700,
                nome_modelo_para_prompt(S.identity.name, S.identity.file));
            S.memoria_rota = rota;
        }
        {
            const std::string rotulo =
                nome_modelo_para_prompt(S.identity.name, S.identity.file);
            std::printf("\033[32m%s > \033[0m",
                        rotulo.empty() ? "modelo" : rotulo.c_str());
        }
        std::fflush(stdout);
        last_reply = chat_reply(S, line, /*stream_stdout=*/true, /*live_stats=*/true);
        if (!S.memoria_rota.empty())
            std::printf("[%s]\n", S.memoria_rota.c_str());
        if (cofre.ativo() && !last_reply.empty())
            cofre.registrar_turno(line, last_reply, "conversa");
        if (!S.branch_note.empty()) std::printf("[%s]\n", S.branch_note.c_str());
        if (!S.grammar_note.empty())
            std::printf("[gramatica] %s\n", S.grammar_note.c_str());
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

    ChatState S;
    if (!apply_opts(S, o)) return 1;
    if (!load_model_smart(S, path, true)) return 1;
    chat_init(S, true);

    std::printf("\n=== Luna Chat ===\n%s\n", identity_report(S).c_str());
    std::printf("Comandos: /quem /think on|off /clear /temp F /max N /save arq /ramificacoes /ramificar /exit /help\n\n");

    return chat_loop(S, o.memoria, o.memoria_dir);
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

// ---------- encoder: extrair a torre visual do mmproj ----------
// `luna encoder extrair <mmproj.gguf> <saida.gguf> [--forcar]`
// Separa o ENCODER de visao (a torre ViT) do projetor do mmproj e
// grava um arquivo proprio da Luna (luna-encoder), para a rota do
// projetor universal: o encoder vira peca da Luna e quem casa com
// cada modelo de texto e um .lproj treinado para o par. A CLI so
// resolve/valida/recusa e chama extrair_encoder_visual (frente
// encoder, ver o include no topo); ela nao copia tensor nenhum por
// conta propria e nunca altera o mmproj de origem.
static void ajuda_encoder(FILE* saida) {
    std::fprintf(saida,
        "luna encoder — torre visual propria da Luna (projetor global)\n"
        "\n"
        "Uso:\n"
        "  luna encoder extrair <mmproj.gguf> <saida.gguf> [--forcar]\n"
        "  luna encoder --help\n"
        "\n"
        "O que faz:\n"
        "  Le um mmproj (o projetor de visao .gguf que acompanha um modelo\n"
        "  VL, ex: o do LFM2.5-VL) e extrai SO a torre visual (encoder)\n"
        "  para <saida.gguf>, um luna-encoder da Luna. O mmproj original\n"
        "  nao e alterado. O projetor que vinha no mmproj NAO vai junto:\n"
        "  na rota universal quem traduz a imagem para cada modelo de\n"
        "  texto e um arquivo .lproj treinado para o par encoder+modelo.\n"
        "\n"
        "Argumentos:\n"
        "  <mmproj.gguf>  caminho completo OU pedaco do nome do arquivo;\n"
        "                 nome parcial procura nas pastas de modelo\n"
        "                 (./models, ./Modelos, ~/Modelos,\n"
        "                 ~/storage/shared/Modelos, $LUNA_MODELS_DIR...)\n"
        "                 e so aceita arquivo clip/mmproj.\n"
        "  <saida.gguf>   onde gravar o luna-encoder (tem que terminar\n"
        "                 em .gguf; a pasta de destino ja tem que existir).\n"
        "  --forcar       sobrescreve <saida.gguf> se ele ja existir.\n"
        "                 Sem --forcar, saida existente e recusada.\n"
        "\n"
        "Recusas (nada e gravado): mmproj nao achado ou ambiguo, arquivo\n"
        "que nao e mmproj ou mmproj invalido, saida sem .gguf, saida\n"
        "igual a entrada, pasta de destino inexistente, opcao\n"
        "desconhecida, mmproj que nao seja lfm2.\n"
        "\n"
        "Como usar o arquivo extraido (rota universal):\n"
        "  luna describe -m <modelo> --encoder-visao <saida.gguf> \\\n"
        "      --projetor universal --lproj <projetor-treinado.lproj> \\\n"
        "      --image <foto> \"pergunta\"\n"
        "  --encoder-visao aponta o luna-encoder extraido aqui;\n"
        "  --projetor universal escolhe a rota do projetor da Luna\n"
        "  (auto|mmproj|universal|desligado); --lproj e o projetor\n"
        "  TREINADO para esse encoder + esse modelo. Encoder extraido\n"
        "  sozinho nao enxerga por modelo nenhum: sem .lproj treinado\n"
        "  e compativel, a rota universal recusa em vez de responder\n"
        "  sem ver a imagem.\n");
}

static bool termina_com_gguf(const std::string& caminho) {
    if (caminho.size() < 5) return false;
    std::string fim = caminho.substr(caminho.size() - 5);
    for (char& c : fim) c = (char)std::tolower((unsigned char)c);
    return fim == ".gguf";
}

static int cmd_encoder(int argc, char** argv) {
    if (argc < 3 || std::string(argv[2]) == "--help" ||
        std::string(argv[2]) == "-h" || std::string(argv[2]) == "help") {
        ajuda_encoder(stdout);
        return 0;
    }
    if (std::string(argv[2]) != "extrair") {
        std::fprintf(stderr, "encoder: subcomando '%s' desconhecido (so existe 'extrair').\n\n",
                     argv[2]);
        ajuda_encoder(stderr);
        return 1;
    }
    std::string entrada, saida;
    bool forcar = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { ajuda_encoder(stdout); return 0; }
        if (a == "--forcar") { forcar = true; continue; }
        if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "encoder extrair: opcao '%s' desconhecida.\n", a.c_str());
            std::fprintf(stderr, "uso: luna encoder extrair <mmproj.gguf> <saida.gguf> [--forcar]\n");
            return 1;
        }
        if (entrada.empty()) entrada = a;
        else if (saida.empty()) saida = a;
        else {
            std::fprintf(stderr, "encoder extrair: argumento a mais '%s'.\n", a.c_str());
            std::fprintf(stderr, "uso: luna encoder extrair <mmproj.gguf> <saida.gguf> [--forcar]\n");
            return 1;
        }
    }
    if (entrada.empty() || saida.empty()) {
        std::fprintf(stderr, "uso: luna encoder extrair <mmproj.gguf> <saida.gguf> [--forcar]\n");
        std::fprintf(stderr, "detalhes: luna encoder --help\n");
        return 1;
    }
    if (!termina_com_gguf(saida)) {
        std::fprintf(stderr, "encoder extrair: a saida '%s' tem que terminar em .gguf "
                             "(o luna-encoder e um GGUF da Luna).\n", saida.c_str());
        return 1;
    }
    // Entrada: caminho ou nome parcial, nas pastas de modelo, so
    // mmproj (clip) — igual ao --mmproj do describe.
    std::string real;
    if (!resolve_any(entrada, real, ResolveKind::Mmproj)) return 1;

    std::error_code ec;
    std::filesystem::path p_saida(saida);
    std::filesystem::path pai = p_saida.parent_path();
    if (!pai.empty() && !std::filesystem::is_directory(pai, ec)) {
        std::fprintf(stderr, "encoder extrair: a pasta de destino '%s' nao existe "
                             "(crie a pasta ou passe outro caminho de saida).\n",
                     pai.string().c_str());
        return 1;
    }
    // Saida == entrada destruiria o mmproj original: recusa sempre,
    // mesmo com --forcar (compara caminho canonico e, se a saida ja
    // existe, identidade fisica do arquivo).
    auto canon = [](const std::string& p) {
        std::error_code e;
        auto c = std::filesystem::weakly_canonical(
            std::filesystem::absolute(p, e), e);
        return c.string();
    };
    bool mesma = canon(real) == canon(saida);
    if (!mesma && std::filesystem::exists(p_saida, ec))
        mesma = std::filesystem::equivalent(real, saida, ec) && !ec;
    if (mesma) {
        std::fprintf(stderr, "encoder extrair: a saida e o proprio mmproj de entrada "
                             "('%s') — o original nunca e sobrescrito; escolha outro nome.\n",
                     real.c_str());
        return 1;
    }
    if (std::filesystem::exists(p_saida, ec) && !forcar) {
        std::fprintf(stderr, "encoder extrair: '%s' ja existe — use --forcar para "
                             "sobrescrever ou escolha outro nome.\n", saida.c_str());
        return 1;
    }

    // Valida o mmproj antes de chamar a extracao: arquivo que nao e
    // mmproj, ou mmproj com problema, recusa aqui com o motivo.
    MmprojInfo info;
    std::string err;
    if (!load_mmproj(real, info, err)) {
        std::fprintf(stderr, "encoder extrair: %s\n", err.c_str());
        return 1;
    }
    if (!info.valid) {
        std::fprintf(stderr, "encoder extrair: mmproj invalido, nao extraio dele:\n");
        for (auto& p : info.problems)
            std::fprintf(stderr, "  - %s\n", p.c_str());
        std::fprintf(stderr, "diagnostico completo: luna mmproj '%s'\n", real.c_str());
        return 2;
    }

    // Assinatura real da frente encoder (encoder_visual.h):
    // extrair_encoder_visual(mmproj, saida, err), sem resumo;
    // em falha nao deixa saida parcial (temporario + rename).
    if (!extrair_encoder_visual(real, saida, err)) {
        std::fprintf(stderr, "encoder extrair: %s\n",
                     err.empty() ? "a extracao falhou sem dizer o motivo" : err.c_str());
        return 2;
    }
    std::error_code ec2;
    auto bytes = std::filesystem::file_size(p_saida, ec2);
    if (ec2 || bytes == 0) {
        std::fprintf(stderr, "encoder extrair: a extracao disse que deu certo, mas "
                             "'%s' nao existe ou esta vazio — nao confio nesse resultado.\n",
                     saida.c_str());
        return 2;
    }
    std::printf("encoder extraido: %s\n", saida.c_str());
    std::printf("  origem (mmproj intacto): %s\n", real.c_str());
    std::printf("  torre: %s, projetor de origem '%s', %d camada(s), hidden %d, "
                "patch %d, saida do projetor antigo %d dims\n",
                info.encoder.c_str(), info.projector_type.c_str(),
                info.vision.block_count, info.vision.embedding_length,
                info.vision.patch_size, info.vision.projection_dim);
    std::printf("  tamanho: %llu bytes\n", (unsigned long long)bytes);
    std::printf("como usar (rota universal, precisa de .lproj treinado p/ o par):\n"
                "  luna describe -m <modelo> --encoder-visao %s --projetor universal "
                "--lproj <projetor-treinado.lproj> --image <foto> \"pergunta\"\n"
                "sem .lproj treinado e compativel a rota universal recusa — "
                "o encoder sozinho nao faz modelo nenhum enxergar.\n",
                saida.c_str());
    return 0;
}

// Pipeline de visão: a rota do projetor (--projetor
// auto|mmproj|universal|desligado) é avaliada ANTES de codificar
// (visao::avaliar_projetor): auto prefere o mmproj nativo
// compatível; sem ele, o projetor universal da Luna (.lproj
// treinado/destilado/transplantado) sobre encode_cru da torre
// SigLIP2 (mmproj portador ou luna-encoder próprio) injeta em
// qwen2/llama/qwen3/lfm2/lfm3 via forward_embd. Sem rota válida,
// recusa com o motivo — nunca descreve cego. A identidade no
// prompt é a do modelo de TEXTO carregado (system_prompt_text:
// Qwen é Qwen rodando no Luna), não a do encoder/mmproj. A
// resposta é gerada pelo MODELO; com pesos sintéticos ela sai sem
// sentido, mas o pipeline roda e a rota sai rotulada.
static int cmd_describe(int argc, char** argv) {
    std::string modelo, mmproj, imagem, pergunta;
    std::string projetor = "auto", lproj, encoder;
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
        if (!(v = val("--projetor")).empty()) { projetor = v; continue; }
        if (!(v = val("--lproj")).empty()) { lproj = v; continue; }
        if (!(v = val("--encoder-visao")).empty()) { encoder = v; continue; }
        if (!(v = val("--encoder")).empty()) { encoder = v; continue; }
        if (!(v = val("--image")).empty()) { imagem = v; continue; }
        if (!(v = val("--max")).empty()) { max_tokens = std::atoi(v.c_str()); continue; }
        if (!(v = val("--temp")).empty()) { temp = (float)std::atof(v.c_str()); continue; }
        if (!(v = val("--tile-size")).empty()) { tile_size = std::atoi(v.c_str()); continue; }
        if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        if (pergunta.empty() && a[0] != '-') pergunta = a;
    }
    visao::ModoProjetor modo;
    if (!visao::parse_modo_projetor(projetor, modo)) {
        std::fprintf(stderr, "--projetor '%s' invalido: use "
                             "auto|mmproj|universal|desligado\n",
                     projetor.c_str());
        return 1;
    }
    if (modelo.empty() || imagem.empty()) {
        std::fprintf(stderr, "uso: luna describe -m <modelo> [--mmproj <arquivo>] [--projetor auto|mmproj|universal|desligado] [--lproj <projetor.lproj>] [--encoder-visao <luna-encoder>] --image <foto> \"pergunta\" [--max N] [--temp F] [--tile-size N]\n");
        return 1;
    }
    if (pergunta.empty()) pergunta = "descreva a imagem em portugues";

    // 1) LLM (identidade dele manda no prompt e no modelo_id).
    std::string mpath;
    if (!resolve_any(modelo, mpath)) return 1;
    ChatState S;
    Opts o;
    if (!apply_opts(S, o)) return 1;
    if (!load_model_smart(S, mpath, false)) return 1;
    if (temp >= 0.f) S.sampling.temperature = temp;
    if (max_tokens > 0) S.max_tokens = max_tokens;
    int hidden = 0;
    if (const TensorInfo* te = S.gguf.tensor("token_embd.weight")) hidden = (int)te->dims[0];

    // 2) Rota do projetor, antes de codificar qualquer pixel.
    // Arquivo explícito resolve por nome nas pastas de modelo
    // (mmproj) ou precisa existir (lproj/encoder); sem flag,
    // descoberta automática *mmproj*.gguf/*.lproj (ambíguo não
    // chuta, IDs do .lproj obrigatórios).
    visao::ConfigProjetor cfg;
    cfg.modo = modo;
    if (!mmproj.empty()) {
        if (!resolve_any(mmproj, cfg.mmproj_path, ResolveKind::Mmproj))
            return 1;
        cfg.mmproj_explicito = true;
    }
    if (!lproj.empty()) { cfg.lproj_path = lproj; cfg.lproj_explicito = true; }
    if (!encoder.empty()) { cfg.encoder_path = encoder; cfg.encoder_explicito = true; }
    {
        std::vector<std::string> pastas = default_model_dirs();
        size_t barra = mpath.find_last_of('/');
        if (barra != std::string::npos && barra > 0)
            pastas.push_back(mpath.substr(0, barra));
        visao::descobrir_candidatos(pastas, cfg);
    }
    visao::DecisaoProjetor decisao = visao::avaliar_projetor(S, cfg);
    if (!decisao.pronta) {
        std::fprintf(stderr, "visao recusada (%s): %s\n",
                     decisao.rota.c_str(), decisao.motivo.c_str());
        return 2;
    }
    if (!decisao.mmproj_path.empty() && decisao.efetivo == "mmproj")
        std::printf("%s", mmproj_report(decisao.mmproj_info).c_str());
    std::printf("visao: rota %s (projetor=%s efetivo=%s encoder_id=%s "
                "modelo_id=%s)\n",
                decisao.rota.c_str(), visao::nome_modo_projetor(modo),
                decisao.efetivo.c_str(), decisao.encoder_id.c_str(),
                decisao.modelo_id.c_str());
    if (!decisao.lproj_path.empty())
        std::printf("visao: lproj %s%s\n", decisao.lproj_path.c_str(),
                    decisao.id_nao_amarrado ? " (id-nao-amarrado)" : "");
    if (!decisao.encoder_path.empty())
        std::printf("visao: encoder proprio %s\n",
                    decisao.encoder_path.c_str());
    else if (!decisao.mmproj_path.empty())
        std::printf("visao: mmproj %s%s\n", decisao.mmproj_path.c_str(),
                    decisao.efetivo == "universal" ? " (portador)" : "");

    // 3) Foto + codificação pela rota (tiling incluído; teto 0 =
    // tiling inteiro, a janela é conferida abaixo como antes).
    // --tile-size ajusta o plano via info da decisão.
    ImagePixels px;
    std::string err;
    if (!decode_image(imagem, px, err)) {
        std::fprintf(stderr, "imagem: %s\n", err.c_str());
        return 1;
    }
    if (tile_size > 0) decisao.mmproj_info.vision.tile_size = tile_size;
    SinalVisualPendente pend;
    if (!visao::codificar_pixels(S, decisao, px, /*teto_tokens=*/0, pend,
                                 err)) {
        std::fprintf(stderr, "encoder: %s\n", err.c_str());
        return 2;
    }
    int n_img = pend.n_tokens();
    std::printf("imagem: %s, %dx%d -> %d tokens de imagem em %zu vista(s)%s, "
                "%d dims cada\n",
                imagem.c_str(), px.w, px.h, n_img, pend.view_tokens.size(),
                pend.tiled ? " (tiling + thumbnail)" : " (sem tiling)",
                hidden);

    // 4) Prompt: identidade do modelo de texto (system_prompt_text,
    // já emoldurado no template dele) + turno do usuário no mesmo
    // template + marcadores de imagem quando existem no vocab
    // (LFM2.5-VL tem; Qwen/Llama sem marcador recebem só os
    // embeddings, sem inventar token).
    const Tokenizer& tok = S.backend->tokenizer();
    std::string sys = system_prompt_text(S);
    std::string user_pre, user_pos;
    if (tok.id_of("<|im_start|>") >= 0) {
        user_pre = "<|im_start|>user\n";
        user_pos = pergunta + "<|im_end|>\n<|im_start|>assistant\n";
        if (arch_family(S.identity.arch) == "qwen3" && !S.think)
            user_pos += "<think>\n\n</think>\n\n";
    } else if (tok.id_of("<|start_header_id|>") >= 0) {
        user_pre = "<|start_header_id|>user<|end_header_id|>\n\n";
        user_pos = pergunta +
                   "<|eot_id|><|start_header_id|>assistant"
                   "<|end_header_id|>\n\n";
    } else if (sys.find("[INST]") != std::string::npos) {
        user_pos = pergunta + " [/INST]";  // [INST] já aberto no sys
    } else {
        user_pos = "\n" + pergunta + "\n";
    }
    auto ids_pre = tok.encode(sys + user_pre);
    auto ids_pos = tok.encode(user_pos);
    struct FeedItem { int32_t id; const float* emb; };
    std::vector<FeedItem> img_feed;
    auto add_marker = [&](const std::string& name) {
        int32_t id = tok.id_of(name);
        if (id < 0) return;  // sem marcador no vocab: só embeddings
        img_feed.push_back({id, nullptr});
    };
    add_marker("<|image_start|>");
    {
        size_t off = 0;
        for (size_t vi = 0; vi < pend.view_tokens.size(); ++vi) {
            if (pend.tiled) {
                if (vi < pend.view_thumb.size() && pend.view_thumb[vi]) {
                    add_marker("<|img_thumbnail|>");
                } else {
                    char buf[40];
                    std::snprintf(buf, sizeof(buf), "<|img_row_%d_col_%d|>",
                                  vi < pend.view_row.size() ? pend.view_row[vi] : 1,
                                  vi < pend.view_col.size() ? pend.view_col[vi] : 1);
                    add_marker(buf);
                }
            }
            for (int t = 0; t < pend.view_tokens[vi]; ++t)
                img_feed.push_back({-1, &pend.emb[(off + (size_t)t) * (size_t)hidden]});
            off += (size_t)pend.view_tokens[vi];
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
    // Prefill sem LM head: só os logits do último token (ids_pos) são
    // amostrados. Se ids_pos estiver vazio, mantém o caminho antigo nos
    // marcadores pra não ficar sem logits válidos.
    for (int32_t id : ids_pre) S.backend->forward_no_logits(id, pos++);
    for (auto& it : img_feed) {
        if (it.emb) S.backend->forward_embd(it.emb, pos++);
        else if (!ids_pos.empty()) S.backend->forward_no_logits(it.id, pos++);
        else S.backend->forward(it.id, pos++);
    }
    for (size_t i = 0; i < ids_pos.size(); ++i) {
        if (i + 1 < ids_pos.size()) S.backend->forward_no_logits(ids_pos[i], pos++);
        else S.backend->forward(ids_pos[i], pos++);
    }

    // 5) Geração (mesma amostragem do chat, com streaming).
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
    std::fprintf(stderr, "[visao] rota %s; %d tokens gerados em %.1fs (%.1f tok/s), %d tokens de imagem\n",
                 pend.rota.c_str(), gen, el, el > 0 ? gen / el : 0, n_img);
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
    // SentencePiece: o prefixo dummy vira um espaco no comeco do
    // decode (o decode e por peca, para o streaming nao perder os
    // espacos entre palavras). Round-trip certo = original com esse
    // espaco a mais; tira ele so para comparar.
    if (tok.spm_mode() && !volta.empty() && volta[0] == ' ' &&
        (texto.empty() || texto[0] != ' '))
        volta.erase(0, 1);
    std::printf("tokenizer: modo %s, vocab=%d, texto de teste -> %zu tokens, %d descartado(s)\n",
                tok.spm_mode() ? "SentencePiece" :
                tok.char_mode() ? "por caractere" : "BPE",
                tok.vocab_size(), ids.size(), tok.dropped_tokens());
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
    if (!apply_opts(S, o)) return 1;
    if (!load_model_smart(S, path, false)) return 1;
    std::printf("%s", identity_report(S).c_str());
    return 0;
}

// ---------- embeddings (1.7.0) ----------
// Carrega o modelo e devolve o backend pronto para embutir. O ChatState
// fica vivo no chamador (o backend aponta para o GGUF dele).
static bool load_for_embed(const std::string& path, ChatState& S) {
    Opts o;
    if (!apply_opts(S, o)) return false;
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
    if (o.json || !o.grammar_file.empty())
        std::fprintf(stderr,
            "[aviso] --json/--grammar ainda nao valem no serve (so "
            "run/chat/auto nesta fatia); ignorando\n");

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
    ServeOptions so;
    so.port = o.port;
    so.initial_model = path;
    so.models_dir = o.models_dir;
    so.ctx = o.ctx;
    so.host = o.host;
    so.agente = o.agente;
    // Sem --pasta explicita, pasta do agente fica vazia e o serve recusa
    // subir com --agente (nao assume "." nem "~").
    so.pasta_agente = o.pasta_explicita ? o.pasta : "";
    so.modelo_whisper = o.modelo_whisper;
    so.modelo_tts = o.modelo_tts;
    so.modelo_mmproj = o.modelo_mmproj;
    {
        visao::ModoProjetor modo;
        if (!visao::parse_modo_projetor(o.projetor, modo)) {
            std::fprintf(stderr, "--projetor '%s' invalido: use "
                                 "auto|mmproj|universal|desligado\n",
                         o.projetor.c_str());
            return 1;
        }
        so.projetor = visao::nome_modo_projetor(modo);
    }
    so.modelo_lproj = o.modelo_lproj;
    so.modelo_encoder = o.modelo_encoder;
    so.acoes_jogo = o.acoes_jogo;
    so.memoria = o.memoria;
    so.memoria_dir = o.memoria_dir;
    return run_http_server(so);
}

// ---------- agente (beta): modelo + ferramentas seguras (sandbox) ----------
// Escrita (lembrar/esquecer) so com confirmacao do usuario na tela [s/N];
// qualquer resposta que nao seja "s"/"sim" — inclusive EOF — e Nao.
static bool pedir_aprovacao(const std::string& pasta, const std::string& nome,
                            const std::string& argumento) {
    std::fprintf(stderr, "[aprovacao] %s\nAprovar? [s/N] ",
                 descrever_proposta(pasta, nome, argumento).c_str());
    std::fflush(stderr);
    std::string linha;
    if (!std::getline(std::cin, linha)) { std::fprintf(stderr, "\n"); return false; }
    return resposta_aprovacao(linha);
}
static std::string executar_com_aprovacao(const std::string& pasta,
                                          const std::string& nome,
                                          const std::string& argumento) {
    if (!ferramenta_precisa_aprovacao(nome))
        return executar_ferramenta(pasta, nome, argumento);
    bool aprovado = pedir_aprovacao(pasta, nome, argumento);
    return executar_ferramenta_aprovada(pasta, nome, argumento, aprovado);
}
struct ResultadoExecucao { std::string texto; bool escrita_recusada_ou_falhou = false; };
static ResultadoExecucao executar_com_aprovacao_status(const std::string& pasta,
                                                       const std::string& nome,
                                                       const std::string& argumento) {
    ResultadoExecucao r;
    if (!ferramenta_precisa_aprovacao(nome)) {
        r.texto = executar_ferramenta(pasta, nome, argumento);
        return r;
    }
    bool aprovado = pedir_aprovacao(pasta, nome, argumento);
    r.texto = executar_ferramenta_aprovada(pasta, nome, argumento, aprovado);
    r.escrita_recusada_ou_falhou = !aprovado ||
        r.texto.rfind("erro", 0) == 0 || r.texto.rfind("recusado", 0) == 0;
    return r;
}

// ---------- memoria tipo Obsidian (app guarda, modelo nao salva) ----------
static int cmd_memoria(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "uso: luna memoria listar|perfil|buscar <termo>|ver <nota.md>|apagar <nota.md> [--memoria <pasta>]\n");
        return 1;
    }
    Opts o; parse_opts(argc, argv, 3, o);
    std::string arg;
    for (int i = 3; i < argc; ++i) { std::string a = argv[i];
        if (a.rfind("-", 0) == 0) { if (a == "--memoria") i++; continue; }
        if (!arg.empty()) arg += " "; arg += a; }
    memoria::Cofre cofre(o.memoria_dir);
    std::string erro;
    if (!cofre.garantir(erro)) { std::fprintf(stderr, "%s\n", erro.c_str()); return 1; }
    std::string sub = argv[2];
    std::fprintf(stderr, "[memoria:app-notas cofre=%s — app guarda, modelo nao salva]\n",
                 cofre.dir().c_str());
    if (sub == "listar") {
        for (auto& n : cofre.listar())
            std::printf("%s (%lld bytes)\n", n.caminho.c_str(), n.tamanho);
        return 0;
    }
    if (sub == "perfil") {
        auto fatos = cofre.perfil();
        if (fatos.empty()) std::printf("(nenhum fato guardado ainda)\n");
        for (auto& f : fatos)
            std::printf("- %s: %s (%s, %s)\n", f.categoria.c_str(),
                        f.valor.c_str(), f.origem.c_str(), f.data.c_str());
        return 0;
    }
    if (sub == "buscar") {
        for (auto& r : cofre.buscar(arg, 10))
            std::printf("%s [%d] %s\n", r.caminho.c_str(), r.pontos,
                        r.trecho.c_str());
        return 0;
    }
    if (sub == "ver") {
        std::string conteudo;
        if (!cofre.ler(arg, conteudo, erro)) {
            std::fprintf(stderr, "%s\n", erro.c_str()); return 1;
        }
        std::printf("%s\n", conteudo.c_str());
        return 0;
    }
    if (sub == "apagar") {
        if (!cofre.apagar(arg, erro)) {
            std::fprintf(stderr, "%s\n", erro.c_str()); return 1;
        }
        std::printf("apagada: %s\n", arg.c_str());
        return 0;
    }
    std::fprintf(stderr, "subcomando desconhecido: %s\n", sub.c_str());
    return 1;
}
static int cmd_ferramenta(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "uso: luna ferramenta listar|ler|buscar|hora|notas|lembrar|esquecer|rotear [arg] [--pasta <dir>]\n"); return 1; }
    Opts o; parse_opts(argc, argv, 3, o);
    // Argumento pode ter espacos sem aspas: junta tudo que nao e opcao.
    std::string arg;
    for (int i = 3; i < argc; ++i) { std::string a = argv[i];
        if (a.rfind("-", 0) == 0) { if (a == "--pasta") i++; continue; }
        if (!arg.empty()) arg += " "; arg += a; }
    if (std::string(argv[2]) == "rotear") {
        // So a DECISAO do roteador deterministico (sem modelo, sem executar):
        // pra medir a rota regra separada e conferir o rotulo.
        auto d = rotear_pedido_deterministico(arg);
        if (d.achou) std::printf("%s:%s\n", d.nome.c_str(), d.argumento.c_str());
        else std::printf("nenhuma:\n");
        std::fprintf(stderr, "[rota: regra deterministica, nao foi o modelo]\n");
        return 0;
    }
    std::printf("%s\n", executar_com_aprovacao(o.pasta, argv[2], arg).c_str());
    return 0;
}
static int cmd_agente(int argc, char** argv) {
    Opts o; o.temp = 0.0f; o.max_tokens = 160; if (!o.ctx) o.ctx = 1024;
    parse_opts(argc, argv, 2, o);
    if (o.json || !o.grammar_file.empty()) {
        // --json/--grammar do usuario nao valem aqui; a grammar interna de
        // decisao (--decisao-grammar) e outra coisa: ela so restringe o
        // passo de decisao a chamada valida ou RESPONDER.
        std::fprintf(stderr,
            "[aviso] --json/--grammar nao valem no agente; ignorando\n");
        o.json = false;
        o.grammar_file.clear();
    }
    std::string tarefa;
    for (int i = 2; i < argc; ++i) { std::string a = argv[i];
        if (a.rfind("-",0)==0) { if (a=="-m"||a=="--pasta"||a=="--temp"||a=="--max"||a=="--ctx"||a=="--grammar") i++; continue; }
        if (!tarefa.empty()) tarefa += " "; tarefa += a; }
    if (o.model.empty() || tarefa.empty()) { std::fprintf(stderr, "uso: luna agente -m <modelo> [--pasta <dir>] [--decisao-grammar] [--rota-regra] \"tarefa\"\n"); return 1; }
    std::string path; if (!resolve_or_report(o.model, path)) return 1;
    ChatState S; if (!apply_opts(S, o)) return 1;
    if (!load_model_smart(S, path, false)) return 1;
    chat_init(S, false);
    std::string msg = instrucoes_agente(
        nome_modelo_para_prompt(S.identity.name, S.identity.file));
    if (o.decisao_grammar)
        msg += "\nSe for conversa comum (sem ferramenta), responda exatamente: RESPONDER";
    std::string memoria = memoria_para_contexto(o.pasta);
    if (!memoria.empty()) msg += "\n\nNotas guardadas pelo usuario:\n" + memoria;
    msg += "\n\nTarefa: " + tarefa;
    std::vector<std::string> chaves_feitas;
    bool escrita_recusada = false;
    bool rota_pendente = o.rota_regra; // roteador so no pedido original, 1x
    std::string ultimo_resultado, ultima_chamada;
    for (int passo = 0; passo < 4; ++passo) {
        ChamadaFerramenta c;
        if (rota_pendente) {
            rota_pendente = false;
            auto d = rotear_pedido_deterministico(tarefa);
            if (d.achou) {
                c.achou = true; c.nome = d.nome; c.argumento = d.argumento;
                // Rotulo honesto: regra deterministica, NAO foi o modelo.
                std::fprintf(stderr, "[rota: regra deterministica, nao foi o modelo] %s:%s\n",
                             c.nome.c_str(), c.argumento.c_str());
            }
        }
        if (!c.achou) {
            std::string resp;
            if (o.decisao_grammar) {
                S.json_mode = false;
                S.grammar_text = gramatica_decisao_agente(o.pasta, false);
                int max_ant = S.max_tokens; S.max_tokens = 96;
                resp = chat_reply(S, msg, false, false);
                S.max_tokens = max_ant; S.grammar_text.clear();
                if (!S.grammar_note.empty())
                    std::fprintf(stderr, "[gramatica decisao] %s\n", S.grammar_note.c_str());
                std::string limpa = resp;
                size_t a = limpa.find_first_not_of(" \t\r\n");
                size_t b = limpa.find_last_not_of(" \t\r\n");
                limpa = (a == std::string::npos) ? "" : limpa.substr(a, b - a + 1);
                if (limpa == "RESPONDER") {
                    // Conversa: gera livre (sem grammar) a resposta final.
                    std::string livre = (passo == 0)
                        ? tarefa
                        : msg + "\nResponda agora em portugues, curto e direto.";
                    std::string final = chat_reply(S, livre, false, false);
                    std::printf("%s\n", corrigir_final_escrita_recusada(final, escrita_recusada).c_str());
                    return 0;
                }
            } else {
                resp = chat_reply(S, msg, false, false);
            }
            c = parse_ferramenta(resp);
            if (!c.achou) {
                std::printf("%s\n", corrigir_final_escrita_recusada(resp, escrita_recusada).c_str());
                return 0;
            }
            std::fprintf(stderr, "[rota: modelo%s] %s:%s\n",
                         o.decisao_grammar ? " + grammar de decisao" : "",
                         c.nome.c_str(), c.argumento.c_str());
        }
        // Anti-repeticao: chamada identica nao reexecuta (nem [s/N] de novo).
        if (chamada_ja_feita(chaves_feitas, c.nome, c.argumento)) {
            std::fprintf(stderr, "[agente] chamada repetida barrada: %s:%s\n",
                         c.nome.c_str(), c.argumento.c_str());
            std::string saida = "Nao repeti a chamada " + c.nome + ":" + c.argumento +
                " (ja feita nesta tarefa).";
            if (!ultimo_resultado.empty())
                saida += "\nUltimo resultado (" + ultima_chamada + "):\n" + ultimo_resultado;
            std::printf("%s\n", corrigir_final_escrita_recusada(saida, escrita_recusada).c_str());
            return 0;
        }
        chaves_feitas.push_back(chave_chamada(c.nome, c.argumento));
        // lembrar/esquecer param aqui e pedem [s/N] ao usuario; sem o "s",
        // nada e gravado e o modelo recebe a recusa como resultado.
        auto exec = executar_com_aprovacao_status(o.pasta, c.nome, c.argumento);
        if (exec.escrita_recusada_ou_falhou) escrita_recusada = true;
        ultimo_resultado = exec.texto;
        ultima_chamada = c.nome + ":" + c.argumento;
        msg = "Resultado da ferramenta " + c.nome + ":\n" + exec.texto +
              "\n\nTarefa original: " + tarefa +
              "\nResponda agora em portugues, curto e direto, usando o resultado. Nao repita a tarefa.";
        if (exec.escrita_recusada_ou_falhou)
            msg += "\nATENCAO: a escrita foi recusada ou falhou; nada foi gravado nem apagado. Nao afirme que guardou ou apagou.";
        if (o.decisao_grammar)
            msg += "\nSe precisar de outra ferramenta, responda so a chamada; senao responda exatamente: RESPONDER";
    }
    std::fprintf(stderr, "[agente] limite de 4 passos atingido\n");
    std::string saida = "Limite de passos do agente atingido.";
    if (!ultimo_resultado.empty())
        saida += "\nUltimo resultado (" + ultima_chamada + "):\n" + ultimo_resultado;
    std::printf("%s\n", corrigir_final_escrita_recusada(saida, escrita_recusada).c_str());
    return 0;
}

// ---------- audio (frente A: WAV PCM16 + log-mel, sem modelo ainda) ----------
static bool audio_parse_int(const char* texto, int& valor) {
    if (!texto || !*texto) return false;
    char* fim = nullptr;
    const long v = std::strtol(texto, &fim, 10);
    if (!fim || *fim != '\0') return false;
    valor = (int)v;
    return true;
}

static int cmd_audio(int argc, char** argv) {
    if (argc < 4 || (std::string(argv[2]) != "info" &&
                     std::string(argv[2]) != "mel")) {
        std::fprintf(stderr,
            "uso: luna audio info|mel <arquivo.wav> [--alvo 16000] "
            "[--mels 80] [--fft 400] [--hop 160] [--linhas N] [--out arq.bin]\n"
            "  info: taxa, canais, duracao, pico/RMS e o que o resample faz\n"
            "  mel:  features log-mel (padrao Whisper: 16 kHz, fft 400, "
            "hop 160, 80 mels)\n"
            "        --linhas N imprime os N primeiros quadros (padrao 1)\n"
            "        --out grava binario LUNAMEL1: magic 8B + u32le "
            "quadros,mels,taxa,fft,hop + f32le [quadro][mel]\n"
            "  Ainda nao ha modelo de audio: isto so mede/despeja features.\n");
        return 1;
    }
    const std::string modo = argv[2];
    const std::string caminho = argv[3];
    int alvo = 16000, mels = 80, fft = 400, hop = 160, linhas = 1;
    std::string out_path;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        auto pega_int = [&](int& destino) {
            return i + 1 < argc && audio_parse_int(argv[++i], destino);
        };
        if (a == "--alvo")       { if (!pega_int(alvo))   { std::fprintf(stderr, "--alvo precisa de um inteiro\n"); return 1; } }
        else if (a == "--mels")  { if (!pega_int(mels))   { std::fprintf(stderr, "--mels precisa de um inteiro\n"); return 1; } }
        else if (a == "--fft")   { if (!pega_int(fft))    { std::fprintf(stderr, "--fft precisa de um inteiro\n"); return 1; } }
        else if (a == "--hop")   { if (!pega_int(hop))    { std::fprintf(stderr, "--hop precisa de um inteiro\n"); return 1; } }
        else if (a == "--linhas"){ if (!pega_int(linhas)) { std::fprintf(stderr, "--linhas precisa de um inteiro\n"); return 1; } }
        else if (a == "--out")   { if (i + 1 >= argc) { std::fprintf(stderr, "--out precisa de um caminho\n"); return 1; } out_path = argv[++i]; }
        else { std::fprintf(stderr, "opcao desconhecida no audio: %s\n", a.c_str()); return 1; }
    }
    if (alvo <= 0 || linhas < 0) {
        std::fprintf(stderr, "--alvo deve ser > 0 e --linhas >= 0\n");
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    AudioWav wav;
    std::string err;
    if (!load_wav_pcm16(caminho, wav, err)) {
        std::fprintf(stderr, "audio: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> amostras;
    if (!resample_linear(wav.mono, wav.sample_rate, alvo, amostras, err)) {
        std::fprintf(stderr, "audio: %s\n", err.c_str());
        return 1;
    }
    const AudioStats st = audio_stats(wav.mono);

    if (modo == "info") {
        std::printf("arquivo: %s\n", caminho.c_str());
        std::printf("formato: WAV PCM16, %d canal(is), %d Hz\n",
                    wav.channels, wav.sample_rate);
        std::printf("quadros: %zu (%.3f s)\n", wav.mono.size(), wav.duracao_s());
        std::printf("mono: pico %.4f  rms %.4f  dc %+.5f\n",
                    st.pico, st.rms, st.dc);
        if (alvo != wav.sample_rate)
            std::printf("resample linear %d -> %d Hz: %zu amostras "
                        "(sem filtro anti-alias)\n",
                        wav.sample_rate, alvo, amostras.size());
        else
            std::printf("resample: nao precisa (ja esta a %d Hz)\n", alvo);
        return 0;
    }

    MelConfig cfg;
    cfg.sample_rate = alvo;
    cfg.n_fft = fft;
    cfg.hop = hop;
    cfg.n_mels = mels;
    LogMel mel;
    if (!compute_log_mel(amostras, cfg, mel, err)) {
        std::fprintf(stderr, "audio: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();

    float vmin = mel.data[0], vmax = mel.data[0];
    double soma = 0.0;
    for (float v : mel.data) {
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
        soma += v;
    }
    std::printf("log-mel: %d quadros x %d mels (taxa %d Hz, fft %d, hop %d) "
                "de %.3f s de audio\n",
                mel.n_frames, mel.n_mels, alvo, fft, hop, wav.duracao_s());
    std::printf("valores log10: min %.3f  max %.3f  media %.3f\n",
                vmin, vmax, soma / (double)mel.data.size());
    std::printf("tempo (ler+resample+mel): %.1f ms\n", ms);

    const int mostra = std::min(linhas, mel.n_frames);
    for (int q = 0; q < mostra; ++q) {
        std::printf("quadro %d:", q);
        for (int m = 0; m < mel.n_mels; ++m)
            std::printf(" %.3f", mel.at(q, m));
        std::printf("\n");
    }

    if (!out_path.empty()) {
        std::ofstream f(out_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "audio: nao consegui gravar '%s'\n",
                         out_path.c_str());
            return 1;
        }
        auto grava_u32le = [&f](uint32_t v) {
            const char b[4] = {(char)(v & 0xFF), (char)((v >> 8) & 0xFF),
                               (char)((v >> 16) & 0xFF), (char)((v >> 24) & 0xFF)};
            f.write(b, 4);
        };
        f.write("LUNAMEL1", 8);
        grava_u32le((uint32_t)mel.n_frames);
        grava_u32le((uint32_t)mel.n_mels);
        grava_u32le((uint32_t)alvo);
        grava_u32le((uint32_t)fft);
        grava_u32le((uint32_t)hop);
        for (float v : mel.data) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            grava_u32le(bits);
        }
        if (!f) {
            std::fprintf(stderr, "audio: falha gravando '%s'\n", out_path.c_str());
            return 1;
        }
        std::printf("gravado: %s (%zu bytes, LUNAMEL1)\n", out_path.c_str(),
                    8 + 20 + mel.data.size() * 4);
    }
    return 0;
}

int main(int argc, char** argv) {
    force_link_backends();

    if (argc < 2) { usage(argv[0]); return 1; }
    std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") { usage(argv[0]); return 0; }
    if (cmd == "--version" || cmd == "version") { std::printf("luna-lite 1.8.5 (C++20, sem dependencias de ML)\n"); return 0; }
    if (cmd == "embed")                 return cmd_embed(argc, argv);
    if (cmd == "similaridade")          return cmd_similaridade(argc, argv);
    if (cmd == "gpu")                   return cmd_gpu(argc, argv);
    if (cmd == "families")              return cmd_families();
    if (cmd == "mmproj" && argc >= 3)   return cmd_mmproj(argc, argv);
    if (cmd == "encoder")               return cmd_encoder(argc, argv);
    if (cmd == "describe")              return cmd_describe(argc, argv);
    if (cmd == "scan" || cmd == "procurar") return cmd_scan(argc, argv);
    if (cmd == "auto")                  return cmd_auto(argc, argv);
    if (cmd == "validate" && argc >= 3) return cmd_validate(argv[2]);
    if (cmd == "run")                   return cmd_run(argc, argv);
    if (cmd == "chat")                  return cmd_chat(argc, argv);
    if (cmd == "agente")                return cmd_agente(argc, argv);
    if (cmd == "ferramenta")            return cmd_ferramenta(argc, argv);
    if (cmd == "memoria")               return cmd_memoria(argc, argv);
    if (cmd == "serve")                 return cmd_serve(argc, argv);
    if (cmd == "audio")                 return cmd_audio(argc, argv);
    if (cmd == "transcrever")           return stt::cmd_transcrever(argc, argv);
    if (cmd == "falar")                 return tts::cmd_falar(argc, argv);
    if (cmd == "pipeline")              return luna_pipeline::cmd_pipeline(argc, argv);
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
