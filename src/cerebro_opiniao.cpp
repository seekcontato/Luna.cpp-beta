#include "luna/cerebro_opiniao.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace luna::cerebro {
namespace {

constexpr const char* kCabecalho = "# luna-cerebro-preferencias v1";
constexpr const char* kArquivo = "preferencias";

// Opinião só existe com confiança e experiência mínimas: um elogio isolado
// (confiança 0,25) ainda não é opinião; dois sinais (0,40) já são.
constexpr double kConfiancaMinimaOpiniao = 0.35;
constexpr int kExperienciasMinimasOpiniao = 2;

// ---------------------------------------------------------------------------
// Normalização (mesmo espírito de cerebro_memoria.cpp; peça autossuficiente):
// minúsculas, sem acentos, pontuação vira espaço.
// ---------------------------------------------------------------------------

char letra_base(char32_t cp) {
    if ((cp >= 0xC0 && cp <= 0xC5) || (cp >= 0xE0 && cp <= 0xE5)) return 'a';
    if ((cp >= 0xC8 && cp <= 0xCB) || (cp >= 0xE8 && cp <= 0xEB)) return 'e';
    if ((cp >= 0xCC && cp <= 0xCF) || (cp >= 0xEC && cp <= 0xEF)) return 'i';
    if ((cp >= 0xD2 && cp <= 0xD6) || cp == 0xD8 ||
        (cp >= 0xF2 && cp <= 0xF6) || cp == 0xF8) return 'o';
    if ((cp >= 0xD9 && cp <= 0xDC) || (cp >= 0xF9 && cp <= 0xFC)) return 'u';
    if (cp == 0xC7 || cp == 0xE7) return 'c';
    if (cp == 0xD1 || cp == 0xF1) return 'n';
    if (cp == 0xDD || cp == 0xFD || cp == 0xFF || cp == 0x178) return 'y';
    return ' ';
}

std::string normalizar(const std::string& texto) {
    std::string saida;
    saida.reserve(texto.size());
    std::size_t i = 0;
    while (i < texto.size()) {
        const unsigned char c = static_cast<unsigned char>(texto[i]);
        if (c < 0x80) {
            if (c >= 'A' && c <= 'Z') {
                saida.push_back(static_cast<char>(c - 'A' + 'a'));
            } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                saida.push_back(static_cast<char>(c));
            } else {
                saida.push_back(' ');
            }
            ++i;
            continue;
        }
        std::size_t len = 0;
        char32_t cp = 0;
        if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
        bool valido = len > 0 && i + len <= texto.size();
        if (valido) {
            for (std::size_t k = 1; k < len; ++k) {
                const unsigned char cont =
                    static_cast<unsigned char>(texto[i + k]);
                if ((cont & 0xC0) != 0x80) { valido = false; break; }
                cp = static_cast<char32_t>((cp << 6) | (cont & 0x3F));
            }
        }
        if (!valido) {
            saida.push_back(' ');
            ++i;
            continue;
        }
        saida.push_back(letra_base(cp));
        i += len;
    }
    return saida;
}

std::string aparar(const std::string& texto) {
    const std::size_t ini = texto.find_first_not_of(" \t\r\n");
    if (ini == std::string::npos) return "";
    const std::size_t fim = texto.find_last_not_of(" \t\r\n");
    return texto.substr(ini, fim - ini + 1);
}

// Chave do tema: normalizada, espaços internos colapsados.
std::string chave_tema(const std::string& tema) {
    std::istringstream fluxo(normalizar(tema));
    std::string palavra, chave;
    while (fluxo >> palavra) {
        if (!chave.empty()) chave.push_back(' ');
        chave += palavra;
    }
    return chave;
}

// Fala normalizada com espaços nas pontas, para busca de frase inteira
// (" gostei " não casa dentro de "desgostei").
std::string fala_cercada(const std::string& fala) {
    std::istringstream fluxo(normalizar(fala));
    std::string palavra, cercada = " ";
    while (fluxo >> palavra) {
        cercada += palavra;
        cercada.push_back(' ');
    }
    return cercada;
}

bool contem_frase(const std::string& cercada, const char* frase) {
    return cercada.find(std::string(" ") + frase + " ") != std::string::npos;
}

bool contem_alguma(const std::string& cercada,
                   const std::vector<const char*>& frases) {
    return std::any_of(frases.begin(), frases.end(),
                       [&cercada](const char* frase) {
                           return contem_frase(cercada, frase);
                       });
}

// Escape dos campos do arquivo (\\, \t, \n, \r), como nas outras peças.
std::string escapar(const std::string& texto) {
    std::string saida;
    for (const char c : texto) {
        switch (c) {
            case '\\': saida += "\\\\"; break;
            case '\t': saida += "\\t"; break;
            case '\n': saida += "\\n"; break;
            case '\r': saida += "\\r"; break;
            default: saida.push_back(c); break;
        }
    }
    return saida;
}

std::string desescapar(const std::string& texto) {
    std::string saida;
    for (std::size_t i = 0; i < texto.size(); ++i) {
        if (texto[i] == '\\' && i + 1 < texto.size()) {
            const char prox = texto[i + 1];
            if (prox == 't') { saida.push_back('\t'); ++i; continue; }
            if (prox == 'n') { saida.push_back('\n'); ++i; continue; }
            if (prox == 'r') { saida.push_back('\r'); ++i; continue; }
            if (prox == '\\') { saida.push_back('\\'); ++i; continue; }
        }
        saida.push_back(texto[i]);
    }
    return saida;
}

bool escrever_atomico(const std::filesystem::path& destino,
                      const std::string& conteudo) {
    std::filesystem::path temporario = destino;
    temporario += ".tmp";
    {
        std::ofstream arquivo(temporario, std::ios::binary | std::ios::trunc);
        if (!arquivo) return false;
        arquivo << conteudo;
        arquivo.flush();
        if (!arquivo) {
            std::error_code ec;
            std::filesystem::remove(temporario, ec);
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(temporario, destino, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(temporario, ec2);
        return false;
    }
    return true;
}

std::string numero(double valor) {
    std::ostringstream texto;
    texto << std::fixed << std::setprecision(2) << valor;
    std::string s = texto.str();
    std::replace(s.begin(), s.end(), '.', ','); // pt-BR
    return s;
}

const char* rotulo_valencia(double valencia) {
    if (valencia >= 0.6) return "bem favorável";
    if (valencia >= 0.2) return "favorável";
    if (valencia > -0.2) return "neutra";
    if (valencia > -0.6) return "desfavorável";
    return "bem desfavorável";
}

} // namespace

// ---------------------------------------------------------------------------
// OpiniaoAprendida
// ---------------------------------------------------------------------------

bool OpiniaoAprendida::abrir(const std::string& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (!std::filesystem::is_directory(dir, ec)) return false;

    dir_ = dir;
    preferencias_.clear();
    ecos_recusados_ = 0;

    std::ifstream arquivo(std::filesystem::path(dir) / kArquivo,
                          std::ios::binary);
    std::string linha;
    bool versao_ok = false;
    while (std::getline(arquivo, linha)) {
        if (!linha.empty() && linha.back() == '\r') linha.pop_back();
        if (linha.rfind("# luna-cerebro-preferencias", 0) == 0) {
            versao_ok = (linha == kCabecalho);
            continue;
        }
        if (linha.rfind("# ecos_recusados:", 0) == 0) {
            try {
                ecos_recusados_ = std::stoll(linha.substr(17));
            } catch (...) {
                ecos_recusados_ = 0;
            }
            continue;
        }
        if (linha.empty() || linha[0] == '#' || !versao_ok) continue;

        std::vector<std::string> campos;
        std::size_t pos = 0;
        while (true) {
            const std::size_t tab = linha.find('\t', pos);
            if (tab == std::string::npos) {
                campos.push_back(linha.substr(pos));
                break;
            }
            campos.push_back(linha.substr(pos, tab - pos));
            pos = tab + 1;
        }
        if (campos.size() < 9) continue; // linha quebrada: ignora
        Preferencia pref;
        try {
            pref.tema = desescapar(campos[0]);
            pref.valencia = std::stod(campos[1]);
            pref.confianca = std::stod(campos[2]);
            pref.experiencias = std::stoi(campos[3]);
            pref.elogios = std::stoi(campos[4]);
            pref.correcoes = std::stoi(campos[5]);
            pref.retornos = std::stoi(campos[6]);
            pref.ultimo_quando = std::stoll(campos[7]);
            pref.origem_ultima = desescapar(campos[8]);
        } catch (...) {
            continue;
        }
        if (chave_tema(pref.tema).empty()) continue;
        pref.valencia = std::clamp(pref.valencia, -1.0, 1.0);
        pref.confianca = std::clamp(pref.confianca, 0.0, 1.0);
        preferencias_.push_back(std::move(pref));
    }

    // Garante o arquivo versionado no disco desde a abertura.
    return salvar();
}

bool OpiniaoAprendida::salvar() const {
    if (dir_.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    if (!std::filesystem::is_directory(dir_, ec)) return false;

    std::ostringstream conteudo;
    conteudo << kCabecalho << "\n";
    conteudo << "# ecos_recusados: " << ecos_recusados_ << "\n";
    conteudo << "# tema\\tvalencia\\tconfianca\\texperiencias\\telogios"
                "\\tcorrecoes\\tretornos\\tultimo_quando\\torigem_ultima\n";
    for (const Preferencia& pref : preferencias_) {
        conteudo << escapar(pref.tema) << '\t' << std::fixed
                 << std::setprecision(4) << pref.valencia << '\t'
                 << pref.confianca << '\t' << pref.experiencias << '\t'
                 << pref.elogios << '\t' << pref.correcoes << '\t'
                 << pref.retornos << '\t' << pref.ultimo_quando << '\t'
                 << escapar(pref.origem_ultima) << "\n";
    }
    return escrever_atomico(std::filesystem::path(dir_) / kArquivo,
                            conteudo.str());
}

Preferencia OpiniaoAprendida::registrar_sinal(const std::string& tema,
                                              SinalOpiniao sinal,
                                              const std::string& origem,
                                              long long quando) {
    const std::string chave = chave_tema(tema);
    Preferencia vazia;
    vazia.tema = aparar(tema);
    if (chave.empty()) return vazia;

    auto it = std::find_if(preferencias_.begin(), preferencias_.end(),
                           [&chave](const Preferencia& pref) {
                               return chave_tema(pref.tema) == chave;
                           });

    // ANTI-ECO: posição declarada do usuário nunca cria nem move preferência.
    if (sinal == SinalOpiniao::PosicaoUsuario) {
        ++ecos_recusados_;
        salvar();
        return it == preferencias_.end() ? vazia : *it;
    }

    if (it == preferencias_.end()) {
        Preferencia nova;
        nova.tema = aparar(tema);
        preferencias_.push_back(std::move(nova));
        it = preferencias_.end() - 1;
    }
    Preferencia& pref = *it;

    // Valência anda em direção ao alvo com passo que diminui conforme a
    // confiança cresce (posição consolidada não vira com um sinal só).
    const double passo_base = 0.45 * (1.0 - 0.6 * pref.confianca);
    switch (sinal) {
        case SinalOpiniao::Elogio:
            pref.valencia += passo_base * (1.0 - pref.valencia);
            ++pref.elogios;
            break;
        case SinalOpiniao::Correcao:
            pref.valencia += passo_base * (-1.0 - pref.valencia);
            ++pref.correcoes;
            break;
        case SinalOpiniao::RetornoTema:
            ++pref.retornos; // saliência, sem direção
            break;
        case SinalOpiniao::PosicaoUsuario:
            break; // inalcançável (tratado acima)
    }
    pref.valencia = std::clamp(pref.valencia, -1.0, 1.0);
    ++pref.experiencias;

    // Confiança satura com a experiência: n/(n+3). Correção conta menos
    // (a posição estava errada), retorno conta metade (só saliência).
    const double peso = pref.elogios + 0.6 * pref.correcoes +
                        0.5 * pref.retornos;
    pref.confianca = peso / (peso + 3.0);

    pref.ultimo_quando =
        quando != 0 ? quando : static_cast<long long>(std::time(nullptr));
    pref.origem_ultima = origem;
    salvar();
    return pref;
}

bool OpiniaoAprendida::detectar_e_registrar(const std::string& fala,
                                            const std::string& tema_atual,
                                            const std::string& origem,
                                            SinalOpiniao* sinal_detectado) {
    if (chave_tema(tema_atual).empty()) return false;
    const std::string cercada = fala_cercada(fala);

    // Ordem importa: correção antes de elogio ("não gostei" contém
    // "gostei"); posição do usuário antes de elogio (anti-eco: "eu acho
    // que ficou ótimo" é a opinião dele, não experiência dela).
    SinalOpiniao sinal;
    if (contem_alguma(cercada,
                      {"nao e isso", "nao foi isso", "voce errou", "errou",
                       "esta errado", "ta errado", "errado", "nao gostei",
                       "ficou ruim", "muito ruim", "corrige", "corrija",
                       "na verdade nao"})) {
        sinal = SinalOpiniao::Correcao;
    } else if (contem_alguma(cercada,
                             {"eu acho que", "na minha opiniao",
                              "minha opiniao e", "eu gosto de", "eu adoro",
                              "eu odeio", "eu prefiro", "para mim",
                              "eu penso que", "eu acredito que"})) {
        sinal = SinalOpiniao::PosicaoUsuario;
    } else if (contem_alguma(cercada,
                             {"muito bom", "muito bem", "gostei", "adorei",
                              "perfeito", "isso mesmo", "exatamente",
                              "boa resposta", "ficou otimo", "ficou bom",
                              "mandou bem", "parabens", "obrigado",
                              "obrigada", "valeu"})) {
        sinal = SinalOpiniao::Elogio;
    } else if (contem_alguma(cercada,
                             {"voltando ao assunto", "voltando ao tema",
                              "voltando nisso", "de novo sobre",
                              "falando de novo", "sobre aquilo de novo",
                              "retomando o assunto"})) {
        sinal = SinalOpiniao::RetornoTema;
    } else {
        return false;
    }

    registrar_sinal(tema_atual, sinal, origem);
    if (sinal_detectado != nullptr) *sinal_detectado = sinal;
    return true;
}

Opiniao OpiniaoAprendida::opiniao(const std::string& tema) const {
    Opiniao resultado;
    resultado.tema = aparar(tema);
    const std::string chave = chave_tema(tema);
    const auto it = std::find_if(preferencias_.begin(), preferencias_.end(),
                                 [&chave](const Preferencia& pref) {
                                     return chave_tema(pref.tema) == chave;
                                 });
    if (it != preferencias_.end()) {
        resultado.tema = it->tema;
        resultado.valencia = it->valencia;
        resultado.confianca = it->confianca;
        resultado.experiencias = it->experiencias;
    }
    resultado.tem = it != preferencias_.end() &&
                    it->confianca >= kConfiancaMinimaOpiniao &&
                    it->experiencias >= kExperienciasMinimasOpiniao;

    std::ostringstream texto;
    if (resultado.tem) {
        texto << "Minha posição aprendida sobre " << resultado.tema << " é "
              << rotulo_valencia(resultado.valencia) << " (valência "
              << numero(resultado.valencia) << ", confiança "
              << numero(resultado.confianca) << ", de "
              << resultado.experiencias
              << " experiência(s) nas nossas conversas: " << it->elogios
              << " elogio(s), " << it->correcoes << " correção(ões), "
              << it->retornos
              << " retorno(s) ao tema). Ela veio dessa experiência, não de "
                 "copiar a sua posição.";
    } else if (it != preferencias_.end() && it->experiencias > 0) {
        texto << "Ainda não tenho opinião formada sobre " << resultado.tema
              << ": só tive " << it->experiencias
              << " experiência(s) com esse tema (confiança "
              << numero(it->confianca)
              << "), pouco para uma posição própria honesta.";
    } else {
        texto << "Ainda não tenho opinião sobre " << resultado.tema
              << ": não tive experiência com esse tema nas nossas conversas, "
                 "e não vou inventar uma nem repetir a sua.";
    }
    resultado.texto = texto.str();
    return resultado;
}

Afeto OpiniaoAprendida::afeto(const std::string& tema,
                              int episodios_com_tema) const {
    const Opiniao op = opiniao(tema);
    Afeto resultado;
    resultado.tema = op.tema;
    resultado.valencia = op.valencia;
    resultado.confianca = op.confianca;
    resultado.experiencias = op.experiencias;
    resultado.episodios = episodios_com_tema;
    resultado.tem = op.tem && op.valencia >= 0.6 && op.confianca >= 0.5 &&
                    op.experiencias >= 3 && episodios_com_tema >= 2;
    std::ostringstream texto;
    if (resultado.tem) {
        texto << "Tenho afeto funcional por " << resultado.tema
              << ", Senhor: é uma preferência aprendida forte (valência "
              << numero(op.valencia) << ", confiança "
              << numero(op.confianca) << ", de " << op.experiencias
              << " experiência(s)) e guardo " << episodios_com_tema
              << " episódio(s) com isso na memória. Nasceu da minha "
                 "experiência nas nossas conversas, não de copiar o que "
                 "você declarou — é afeto funcional do meu motor, não "
                 "amor humano.";
    } else if (op.tem && op.valencia > 0) {
        texto << "Ainda não é afeto por " << resultado.tema
              << ", Senhor: tenho uma preferência positiva em formação "
                 "(valência "
              << numero(op.valencia) << ", confiança "
              << numero(op.confianca) << ", " << op.experiencias
              << " experiência(s), " << episodios_com_tema
              << " episódio(s) guardado(s)), mas afeto funcional pede "
                 "preferência forte e memória com a coisa — e eu não "
                 "finjo amor humano.";
    } else {
        texto << "Não tenho afeto por " << resultado.tema
              << ", Senhor: não formei preferência forte nem guardo "
                 "memória suficiente com isso, e não vou inventar um "
                 "sentimento nem repetir o seu.";
    }
    resultado.texto = texto.str();
    return resultado;
}

bool OpiniaoAprendida::tem_opiniao(const std::string& tema) const {
    return opiniao(tema).tem;
}

std::string OpiniaoAprendida::sinal_para_prompt(const std::string& tema) const {
    const Opiniao atual = opiniao(tema);
    if (!atual.tem) return ""; // sem opinião: nada a injetar, nada a inventar
    std::ostringstream texto;
    texto << "[opinião própria aprendida] Sobre " << atual.tema
          << ", sua posição é " << rotulo_valencia(atual.valencia)
          << " (valência " << numero(atual.valencia) << ", confiança "
          << numero(atual.confianca) << ", " << atual.experiencias
          << " experiências). Se perguntarem sua opinião, expresse essa "
             "posição como sua, com a confiança que ela tem; não copie a "
             "posição declarada pelo usuário.\n";
    return texto.str();
}

std::vector<Preferencia> OpiniaoAprendida::preferencias() const {
    std::vector<Preferencia> ordenadas = preferencias_;
    std::sort(ordenadas.begin(), ordenadas.end(),
              [](const Preferencia& a, const Preferencia& b) {
                  if (a.confianca != b.confianca) return a.confianca > b.confianca;
                  return a.tema < b.tema;
              });
    return ordenadas;
}

std::size_t OpiniaoAprendida::total_temas() const {
    return preferencias_.size();
}

long long OpiniaoAprendida::ecos_recusados() const { return ecos_recusados_; }

std::string OpiniaoAprendida::relatorio() const {
    std::ostringstream texto;
    texto << "Opiniões/preferências aprendidas da Luna\n";
    texto << "Diretório: "
          << (dir_.empty() ? "(não aberto, só em RAM)" : dir_) << "\n";
    texto << "Temas com experiência: " << preferencias_.size() << "\n";
    texto << "Posições do usuário recusadas como eco: " << ecos_recusados_
          << "\n";
    for (const Preferencia& pref : preferencias()) {
        texto << "- " << pref.tema << ": "
              << rotulo_valencia(pref.valencia) << " (valência "
              << numero(pref.valencia) << ", confiança "
              << numero(pref.confianca) << ", " << pref.experiencias
              << " experiência(s)"
              << (opiniao(pref.tema).tem ? ", opinião formada"
                                         : ", ainda sem opinião")
              << ")\n";
    }
    return texto.str();
}

} // namespace luna::cerebro
