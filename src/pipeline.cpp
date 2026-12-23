#include "luna/pipeline.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace luna_pipeline {
namespace {

std::vector<uint8_t> ler_bytes(const std::string& caminho, size_t maximo) {
    std::ifstream f(caminho, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamoff tam = f.tellg();
    if (tam <= 0) return {};
    f.seekg(0);
    std::vector<uint8_t> b(std::min<size_t>(maximo, (size_t)tam));
    f.read(reinterpret_cast<char*>(b.data()), (std::streamsize)maximo);
    b.resize((size_t)f.gcount());
    return b;
}

uint16_t le16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
uint32_t le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
uint32_t be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

}  // namespace

std::string aparar(const std::string& s) {
    size_t a = 0, b = s.size();
    auto espaco = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (a < b && espaco(s[a])) ++a;
    while (b > a && espaco(s[b - 1])) --b;
    return s.substr(a, b - a);
}

bool ler_arquivo_texto(const std::string& caminho, std::string& out) {
    std::ifstream f(caminho, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool escrever_arquivo_texto(const std::string& caminho, const std::string& dados) {
    std::ofstream f(caminho, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(dados.data(), (std::streamsize)dados.size());
    return (bool)f;
}

std::string fnv1a64_hex(const std::string& dados) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : dados) {
        h ^= c;
        h *= 1099511628211ull;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    return buf;
}

std::string json_escapar(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o += (char)c;  // UTF-8 passa direto
                }
        }
    }
    return o;
}

// ---------------- cabeçalho de imagem (só header, sem pixels) ----------------
CabecalhoImagem ler_cabecalho_imagem(const std::string& caminho) {
    CabecalhoImagem c;
    std::ifstream f(caminho, std::ios::binary | std::ios::ate);
    if (!f) return c;
    std::streamoff tam = f.tellg();
    if (tam <= 0) return c;
    c.existe = true;
    c.bytes = (uint64_t)tam;
    f.close();

    std::vector<uint8_t> b = ler_bytes(caminho, 65536);
    if (b.size() < 2) return c;

    // PPM P6/P3: "P6 <largura> <altura> <maxval>" (com comentários #).
    if (b[0] == 'P' && (b[1] == '6' || b[1] == '3')) {
        c.formato = "PPM";
        std::string txt(b.begin(), b.end());
        std::istringstream in(txt.substr(2));
        std::string tok;
        int vals[2] = {0, 0}, n = 0;
        while (n < 2 && in >> tok) {
            if (!tok.empty() && tok[0] == '#') { std::string resto; std::getline(in, resto); continue; }
            vals[n++] = std::atoi(tok.c_str());
        }
        if (n == 2 && vals[0] > 0 && vals[1] > 0) { c.largura = vals[0]; c.altura = vals[1]; }
        return c;
    }
    // PNG: assinatura + IHDR (largura/altura big-endian nos bytes 16..23).
    static const uint8_t png_sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (b.size() >= 24 && std::memcmp(b.data(), png_sig, 8) == 0) {
        c.formato = "PNG";
        c.largura = (int)be32(&b[16]);
        c.altura = (int)be32(&b[20]);
        return c;
    }
    // BMP: "BM" + DIB header (largura/altura little-endian em 18/22).
    if (b.size() >= 26 && b[0] == 'B' && b[1] == 'M') {
        c.formato = "BMP";
        c.largura = (int)(int32_t)le32(&b[18]);
        c.altura = std::abs((int)(int32_t)le32(&b[22]));
        return c;
    }
    // JPEG: varre marcadores até um SOF (C0/C1/C2...), que traz altura/largura.
    if (b.size() >= 4 && b[0] == 0xFF && b[1] == 0xD8) {
        c.formato = "JPEG";
        size_t i = 2;
        while (i + 9 < b.size()) {
            if (b[i] != 0xFF) { ++i; continue; }
            uint8_t m = b[i + 1];
            if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) { i += 2; continue; }
            if (m == 0xDA) break;  // início do scan: SOF já devia ter vindo
            size_t seg = ((size_t)b[i + 2] << 8) | b[i + 3];
            bool sof = (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC);
            if (sof && seg >= 7) {
                c.altura = ((int)b[i + 5] << 8) | b[i + 6];
                c.largura = ((int)b[i + 7] << 8) | b[i + 8];
                if (m == 0xC2) {  // SOF2 = progressivo: decoder recusa
                    c.formato = "JPEG progressivo";
                    c.aviso = "foto em JPEG progressivo: a visao nao decodifica; "
                              "converta pra PNG ou JPEG baseline antes";
                }
                break;
            }
            if (seg < 2) break;
            i += 2 + seg;
        }
        if (c.largura == 0 && c.aviso.empty())
            c.aviso = "JPEG sem dimensoes legiveis no cabecalho (corrompido?): "
                      "converta pra PNG ou JPEG baseline antes";
        return c;
    }
    // WebP: RIFF....WEBP — reconhecido p/ avisar, nao decodificado.
    if (b.size() >= 12 && std::memcmp(b.data(), "RIFF", 4) == 0 &&
        std::memcmp(b.data() + 8, "WEBP", 4) == 0) {
        c.formato = "WebP";
        c.aviso = "foto em WebP: a visao nao decodifica; converta pra PNG "
                  "ou JPEG baseline antes";
        return c;
    }
    c.aviso = "formato de imagem nao reconhecido (corrompido ou nao "
              "suportado): use PNG, JPEG baseline, BMP ou PPM";
    return c;  // formato desconhecido, dimensões 0 — honesto, sem chutar
}

// ---------------- subprocesso sem shell ----------------
ResultadoProcesso executar_sem_shell(const std::vector<std::string>& argv, int timeout_seg) {
    ResultadoProcesso r;
    if (argv.empty() || argv[0].empty()) { r.motivo = "comando vazio"; return r; }
#ifdef _WIN32
    r.motivo = "subprocesso sem shell não implementado no Windows (alvo é Termux/Linux)";
    return r;
#else
    int pipe_out[2], pipe_err[2];
    if (pipe(pipe_out) != 0 || pipe(pipe_err) != 0) {
        r.motivo = std::string("pipe falhou: ") + std::strerror(errno);
        return r;
    }
    pid_t pid = fork();
    if (pid < 0) {
        r.motivo = std::string("fork falhou: ") + std::strerror(errno);
        return r;
    }
    if (pid == 0) {
        dup2(pipe_out[1], STDOUT_FILENO);
        dup2(pipe_err[1], STDERR_FILENO);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) dup2(devnull, STDIN_FILENO);
        close(pipe_out[0]); close(pipe_out[1]);
        close(pipe_err[0]); close(pipe_err[1]);
        std::vector<char*> av;
        for (const auto& a : argv) av.push_back(const_cast<char*>(a.c_str()));
        av.push_back(nullptr);
        execvp(av[0], av.data());
        _exit(127);  // exec falhou (binário não achado/sem permissão)
    }
    r.iniciou = true;
    close(pipe_out[1]);
    close(pipe_err[1]);
    auto inicio = std::chrono::steady_clock::now();
    int fds[2] = {pipe_out[0], pipe_err[0]};
    std::string* destinos[2] = {&r.saida, &r.erro};
    bool abertos[2] = {true, true};
    while (abertos[0] || abertos[1]) {
        if (timeout_seg > 0) {
            double el = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - inicio).count();
            if (el > timeout_seg) {
                kill(pid, SIGKILL);
                r.timeout = true;
                r.motivo = "passou do timeout de " + std::to_string(timeout_seg) +
                           "s e foi morto";
                break;
            }
        }
        struct pollfd pf[2];
        for (int k = 0; k < 2; ++k) {
            pf[k].fd = abertos[k] ? fds[k] : -1;
            pf[k].events = POLLIN;
            pf[k].revents = 0;
        }
        int pr = poll(pf, 2, 200);
        if (pr < 0) { if (errno == EINTR) continue; break; }
        for (int k = 0; k < 2; ++k) {
            if (!abertos[k] || !(pf[k].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            char buf[8192];
            ssize_t n = read(fds[k], buf, sizeof(buf));
            if (n > 0) destinos[k]->append(buf, (size_t)n);
            else { abertos[k] = false; close(fds[k]); }
        }
    }
    if (abertos[0]) close(fds[0]);
    if (abertos[1]) close(fds[1]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) r.codigo = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.codigo = 128 + WTERMSIG(status);
    if (r.codigo == 127 && r.saida.empty() && r.erro.empty() && !r.timeout)
        r.motivo = "não consegui executar '" + argv[0] +
                   "' (não existe, não é executável ou não está no PATH)";
    return r;
#endif
}

std::string extrair_descricao_describe(const std::string& stdout_describe) {
    // Contrato atual do cmd_describe (src/main.cpp): a última linha de
    // diagnóstico antes da geração começa com "visao: " e contém
    // "tokens de imagem em". Tudo depois dela é o texto gerado pelo modelo.
    const std::string marca = "tokens de imagem em";
    size_t pos = stdout_describe.rfind(marca);
    if (pos == std::string::npos) return "";
    size_t fim_linha = stdout_describe.find('\n', pos);
    if (fim_linha == std::string::npos) return "";
    return aparar(stdout_describe.substr(fim_linha + 1));
}

// ---------------- WAV ----------------
InfoWav validar_wav(const std::string& caminho) {
    InfoWav info;
    std::vector<uint8_t> b = ler_bytes(caminho, 64u << 20);
    if (b.size() < 44) { info.motivo = "arquivo WAV curto demais (" +
                                       std::to_string(b.size()) + " bytes)"; return info; }
    if (std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
        info.motivo = "não é RIFF/WAVE";
        return info;
    }
    bool tem_fmt = false, tem_data = false;
    uint32_t data_bytes = 0;
    size_t data_off = 0;
    int formato = 0;
    for (size_t i = 12; i + 8 <= b.size();) {
        uint32_t tam = le32(&b[i + 4]);
        size_t corpo = i + 8;
        if (corpo + tam > b.size() && std::memcmp(&b[i], "data", 4) != 0) break;
        if (std::memcmp(&b[i], "fmt ", 4) == 0 && tam >= 16 && corpo + 16 <= b.size()) {
            tem_fmt = true;
            formato = le16(&b[corpo]);
            info.canais = le16(&b[corpo + 2]);
            info.taxa_hz = (int)le32(&b[corpo + 4]);
            info.bits = le16(&b[corpo + 14]);
        } else if (std::memcmp(&b[i], "data", 4) == 0) {
            tem_data = true;
            data_off = corpo;
            data_bytes = std::min<uint32_t>(tam, (uint32_t)(b.size() - corpo));
            break;
        }
        i = corpo + tam + (tam & 1);
    }
    if (!tem_fmt || !tem_data) { info.motivo = "WAV sem chunk fmt/data"; return info; }
    if (formato != 1) { info.motivo = "WAV não é PCM (formato " +
                                      std::to_string(formato) + ")"; return info; }
    if (info.canais <= 0 || info.taxa_hz <= 0 || info.bits != 16) {
        info.motivo = "WAV PCM fora do esperado (canais/taxa/bits)";
        return info;
    }
    info.amostras = data_bytes / (2u * (uint32_t)info.canais);
    info.duracao_seg = (double)info.amostras / (double)info.taxa_hz;
    double pico = 0.0;
    for (size_t i = data_off; i + 1 < data_off + data_bytes; i += 2) {
        int16_t s = (int16_t)le16(&b[i]);
        pico = std::max(pico, std::abs((double)s) / 32768.0);
    }
    info.pico = pico;
    info.valido = info.amostras > 0;
    if (!info.valido) info.motivo = "WAV sem amostras";
    return info;
}

bool escrever_wav_stub_tons(const std::string& texto, const std::string& caminho,
                            InfoWav& info, bool& truncado, std::string& motivo) {
    truncado = false;
    const int taxa = 22050;
    const size_t teto_caracteres = 4000;  // ~2 min de tons; acima, trunca rotulado
    std::string t = aparar(texto);
    if (t.empty()) { motivo = "texto vazio: nada para virar áudio"; return false; }
    if (t.size() > teto_caracteres) { t.resize(teto_caracteres); truncado = true; }

    // Palavras separadas por espaço; pontuação final vira pausa maior.
    std::vector<int16_t> amostras;
    auto silencio = [&](double seg) {
        amostras.insert(amostras.end(), (size_t)(seg * taxa), 0);
    };
    std::istringstream in(t);
    std::string palavra;
    bool primeira = true;
    while (in >> palavra) {
        if (!primeira) silencio(0.04);
        primeira = false;
        // Altura/duração derivadas da palavra: determinístico, sem fingir voz.
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : palavra) { h ^= c; h *= 1099511628211ull; }
        double freq = 180.0 + (double)(h % 140);              // 180..319 Hz
        double dur = 0.09 + 0.012 * std::min<size_t>(palavra.size(), 12);
        size_t n = (size_t)(dur * taxa);
        for (size_t i = 0; i < n; ++i) {
            double fase = 2.0 * M_PI * freq * (double)i / taxa;
            double env = std::sin(M_PI * (double)i / (double)n);  // ataque/saída suaves
            double v = 0.55 * env * (std::sin(fase) + 0.3 * std::sin(2 * fase));
            amostras.push_back((int16_t)std::lround(v * 32767.0));
        }
        char ultimo = palavra.back();
        if (ultimo == '.' || ultimo == '!' || ultimo == '?') silencio(0.28);
        else if (ultimo == ',' || ultimo == ';' || ultimo == ':') silencio(0.14);
    }
    if (amostras.empty()) { motivo = "nenhuma palavra no texto"; return false; }

    std::ofstream f(caminho, std::ios::binary | std::ios::trunc);
    if (!f) { motivo = "não consegui escrever '" + caminho + "'"; return false; }
    uint32_t data_bytes = (uint32_t)(amostras.size() * 2);
    auto w32 = [&](uint32_t v) { char b[4] = {(char)v, (char)(v >> 8),
                                              (char)(v >> 16), (char)(v >> 24)};
                                 f.write(b, 4); };
    auto w16 = [&](uint16_t v) { char b[2] = {(char)v, (char)(v >> 8)}; f.write(b, 2); };
    f.write("RIFF", 4); w32(36 + data_bytes); f.write("WAVE", 4);
    f.write("fmt ", 4); w32(16); w16(1); w16(1);           // PCM, mono
    w32(taxa); w32(taxa * 2); w16(2); w16(16);             // taxa, byte rate, align, bits
    f.write("data", 4); w32(data_bytes);
    f.write(reinterpret_cast<const char*>(amostras.data()), data_bytes);
    f.close();
    if (!f) { motivo = "falha escrevendo '" + caminho + "'"; return false; }
    info = validar_wav(caminho);
    if (!info.valido) { motivo = "WAV stub gerado mas inválido: " + info.motivo; return false; }
    return true;
}

}  // namespace luna_pipeline
