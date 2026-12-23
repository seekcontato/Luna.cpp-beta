#include "luna/apikey.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace luna {
namespace {

// ------------------------------------------------------------------
// SHA-256 próprio (FIPS 180-4), sem dependência externa.
// ------------------------------------------------------------------

constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
             0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19} {}

    void update(const unsigned char* dados, size_t n) {
        total_ += n;
        while (n > 0) {
            size_t livre = sizeof(bloco_) - usado_;
            size_t copia = n < livre ? n : livre;
            std::memcpy(bloco_.data() + usado_, dados, copia);
            usado_ += copia;
            dados += copia;
            n -= copia;
            if (usado_ == sizeof(bloco_)) {
                processar(bloco_.data());
                usado_ = 0;
            }
        }
    }

    std::array<unsigned char, 32> finalizar() {
        uint64_t bits = total_ * 8;
        unsigned char pad = 0x80;
        update_sem_contar(&pad, 1);
        unsigned char zero = 0x00;
        while (usado_ != 56) update_sem_contar(&zero, 1);
        unsigned char tamanho[8];
        for (int i = 0; i < 8; ++i)
            tamanho[i] = static_cast<unsigned char>(bits >> (56 - 8 * i));
        update_sem_contar(tamanho, 8);

        std::array<unsigned char, 32> saida{};
        for (size_t i = 0; i < h_.size(); ++i) {
            saida[i * 4 + 0] = static_cast<unsigned char>(h_[i] >> 24);
            saida[i * 4 + 1] = static_cast<unsigned char>(h_[i] >> 16);
            saida[i * 4 + 2] = static_cast<unsigned char>(h_[i] >> 8);
            saida[i * 4 + 3] = static_cast<unsigned char>(h_[i]);
        }
        return saida;
    }

private:
    void update_sem_contar(const unsigned char* dados, size_t n) {
        uint64_t antes = total_;
        update(dados, n);
        total_ = antes;
    }

    void processar(const unsigned char* bloco) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(bloco[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(bloco[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(bloco[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(bloco[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + s1 + ch + kSha256K[static_cast<size_t>(i)] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_;
    std::array<unsigned char, 64> bloco_{};
    size_t usado_ = 0;
    uint64_t total_ = 0;
};

// Hash SHA-256 da chave em hex minúsculo (64 caracteres).
std::string sha256_hex(const std::string& texto) {
    Sha256 s;
    s.update(reinterpret_cast<const unsigned char*>(texto.data()), texto.size());
    std::array<unsigned char, 32> digest = s.finalizar();
    static const char* hex = "0123456789abcdef";
    std::string saida;
    saida.reserve(64);
    for (unsigned char byte : digest) {
        saida.push_back(hex[byte >> 4]);
        saida.push_back(hex[byte & 0x0f]);
    }
    return saida;
}

// ------------------------------------------------------------------
// Aleatoriedade segura e codificação da chave.
// ------------------------------------------------------------------

bool bytes_aleatorios(unsigned char* destino, size_t n) {
    int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        size_t lidos = 0;
        while (lidos < n) {
            ssize_t r = ::read(fd, destino + lidos, n - lidos);
            if (r <= 0) break;
            lidos += static_cast<size_t>(r);
        }
        ::close(fd);
        if (lidos == n) return true;
    }
    // Reserva: std::random_device (no Linux também lê do kernel).
    try {
        std::random_device rd;
        for (size_t i = 0; i < n; ++i)
            destino[i] = static_cast<unsigned char>(rd() & 0xff);
        return true;
    } catch (...) {
        return false;
    }
}

std::string base64url(const unsigned char* dados, size_t n) {
    static const char* alfabeto =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string saida;
    saida.reserve((n * 8 + 5) / 6);
    size_t i = 0;
    while (i + 3 <= n) {
        uint32_t v = (static_cast<uint32_t>(dados[i]) << 16) |
                     (static_cast<uint32_t>(dados[i + 1]) << 8) |
                     static_cast<uint32_t>(dados[i + 2]);
        saida.push_back(alfabeto[(v >> 18) & 0x3f]);
        saida.push_back(alfabeto[(v >> 12) & 0x3f]);
        saida.push_back(alfabeto[(v >> 6) & 0x3f]);
        saida.push_back(alfabeto[v & 0x3f]);
        i += 3;
    }
    size_t resto = n - i;
    if (resto == 1) {
        uint32_t v = static_cast<uint32_t>(dados[i]) << 16;
        saida.push_back(alfabeto[(v >> 18) & 0x3f]);
        saida.push_back(alfabeto[(v >> 12) & 0x3f]);
    } else if (resto == 2) {
        uint32_t v = (static_cast<uint32_t>(dados[i]) << 16) |
                     (static_cast<uint32_t>(dados[i + 1]) << 8);
        saida.push_back(alfabeto[(v >> 18) & 0x3f]);
        saida.push_back(alfabeto[(v >> 12) & 0x3f]);
        saida.push_back(alfabeto[(v >> 6) & 0x3f]);
    }
    return saida;  // sem padding '=': 32 bytes viram 43 caracteres
}

void apagar_seguro(void* p, size_t n) {
    volatile unsigned char* v = static_cast<volatile unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) v[i] = 0;
}

// ------------------------------------------------------------------
// Arquivo do hash: <dir>/api_key.hash
// ------------------------------------------------------------------

std::string resolver_dir(const std::string& dir) {
    if (!dir.empty()) return dir;
    const char* home = std::getenv("HOME");
    if (home == nullptr || home[0] == '\0') return "";
    return std::string(home) + "/.luna";
}

std::string caminho_hash(const std::string& dir) {
    std::string d = resolver_dir(dir);
    if (d.empty()) return "";
    if (d.back() != '/') d.push_back('/');
    return d + "api_key.hash";
}

bool hash_bem_formado(const std::string& texto) {
    if (texto.size() != 64) return false;
    for (char c : texto) {
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                  (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return true;
}

// Lê o hash guardado (normalizado em minúsculas). String vazia se o
// arquivo não existir ou estiver corrompido.
std::string ler_hash_guardado(const std::string& dir) {
    std::string caminho = caminho_hash(dir);
    if (caminho.empty()) return "";
    std::ifstream entrada(caminho);
    if (!entrada) return "";
    std::string conteudo((std::istreambuf_iterator<char>(entrada)),
                         std::istreambuf_iterator<char>());
    size_t inicio = conteudo.find_first_not_of(" \t\r\n");
    if (inicio == std::string::npos) return "";
    size_t fim = conteudo.find_last_not_of(" \t\r\n");
    std::string hash = conteudo.substr(inicio, fim - inicio + 1);
    if (!hash_bem_formado(hash)) return "";
    for (char& c : hash)
        if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
    return hash;
}

bool gravar_hash(const std::string& dir, const std::string& hash_hex) {
    std::string d = resolver_dir(dir);
    if (d.empty()) return false;

    std::error_code ec;
    bool ja_existia = std::filesystem::is_directory(d, ec);
    if (!ja_existia) {
        std::filesystem::create_directories(d, ec);
        if (ec || !std::filesystem::is_directory(d, ec)) return false;
        // Diretório novo de estado: só o dono entra.
        std::filesystem::permissions(d, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace, ec);
    }

    std::string caminho = caminho_hash(dir);
    std::string temporario =
        caminho + ".tmp." + std::to_string(static_cast<long long>(::getpid()));

    int fd = ::open(temporario.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    // Garante 0600 mesmo se um temporário antigo tinha outra permissão.
    bool ok = ::fchmod(fd, 0600) == 0;
    std::string conteudo = hash_hex + "\n";
    size_t escritos = 0;
    while (ok && escritos < conteudo.size()) {
        ssize_t w = ::write(fd, conteudo.data() + escritos,
                            conteudo.size() - escritos);
        if (w <= 0) {
            ok = false;
            break;
        }
        escritos += static_cast<size_t>(w);
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(temporario.c_str());
        return false;
    }
    // Rename atômico: nunca existe api_key.hash pela metade, e a
    // permissão 0600 do temporário vale para o arquivo final.
    if (::rename(temporario.c_str(), caminho.c_str()) != 0) {
        ::unlink(temporario.c_str());
        return false;
    }
    return true;
}

// Comparação em tempo constante: percorre sempre os 64 caracteres,
// sem sair no primeiro diferente, para não vazar posição por timing.
bool iguais_tempo_constante(const std::string& a, const std::string& b) {
    unsigned int diferenca =
        static_cast<unsigned int>(a.size() ^ b.size());
    size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < 64; ++i) {
        unsigned char ca = i < n ? static_cast<unsigned char>(a[i]) : 0;
        unsigned char cb = i < n ? static_cast<unsigned char>(b[i]) : 0;
        diferenca |= static_cast<unsigned int>(ca ^ cb);
    }
    return diferenca == 0;
}

}  // namespace

std::string apikey_gerar_e_salvar(const std::string& dir) {
    std::array<unsigned char, 32> bytes{};
    if (!bytes_aleatorios(bytes.data(), bytes.size())) return "";
    std::string chave = "luna-" + base64url(bytes.data(), bytes.size());
    apagar_seguro(bytes.data(), bytes.size());

    if (!gravar_hash(dir, sha256_hex(chave))) {
        apagar_seguro(chave.data(), chave.size());
        return "";
    }
    return chave;
}

bool apikey_verificar(const std::string& dir, const std::string& chave) {
    if (chave.empty()) return false;
    std::string guardado = ler_hash_guardado(dir);
    std::string apresentado = sha256_hex(chave);
    if (guardado.empty()) {
        // Mesmo sem chave gravada, faz a comparação completa para o
        // tempo de resposta não revelar se existe chave ou não.
        (void)iguais_tempo_constante(apresentado, std::string(64, '0'));
        return false;
    }
    return iguais_tempo_constante(apresentado, guardado);
}

bool apikey_existe(const std::string& dir) {
    return !ler_hash_guardado(dir).empty();
}

std::string apikey_mascara(const std::string& chave) {
    if (chave.empty()) return "";
    const std::string prefixo = "luna-";
    // Só mostra os últimos 4 se sobrarem pelo menos 5 caracteres
    // escondidos (chave curta demais é mascarada por completo).
    if (chave.rfind(prefixo, 0) == 0 && chave.size() > prefixo.size() + 8)
        return prefixo + "********" + chave.substr(chave.size() - 4);
    return "********";
}

}  // namespace luna
