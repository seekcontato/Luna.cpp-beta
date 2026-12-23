#include "luna/cerebro_memoria.h"

#include <algorithm>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace luna::cerebro {
namespace {

constexpr std::size_t kMaxEpisodios = 512;
constexpr const char* kCabecalhoEpisodios = "# luna-cerebro-memoria v1";
constexpr const char* kCabecalhoIdentidade = "# luna-cerebro-identidade v1";
constexpr const char* kArquivoEpisodios = "episodios.tsv";
constexpr const char* kArquivoIdentidade = "identidade.txt";

// ---------------------------------------------------------------------------
// Normalização de texto: minúsculas, sem acentos, pontuação vira espaço.
// Serve para comparar palavras ("GATO", "gato" e "gáto" viram "gato").
// ---------------------------------------------------------------------------

char letra_base(char32_t cp) {
    if ((cp >= 0xC0 && cp <= 0xC5) || (cp >= 0xE0 && cp <= 0xE5)) return 'a';
    if ((cp >= 0xC8 && cp <= 0xCB) || (cp >= 0xE8 && cp <= 0xEB)) return 'e';
    if ((cp >= 0xCC && cp <= 0xCF) || (cp >= 0xEC && cp <= 0xEF)) return 'i';
    if ((cp >= 0xD2 && cp <= 0xD6) || cp == 0xD8 ||
        (cp >= 0xF2 && cp <= 0xF6) || cp == 0xF8) return 'o';
    if ((cp >= 0xD9 && cp <= 0xDC) || (cp >= 0xF9 && cp <= 0xFC)) return 'u';
    if (cp == 0xC7 || cp == 0xE7) return 'c'; // ç
    if (cp == 0xD1 || cp == 0xF1) return 'n'; // ñ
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
        // Decodifica um codepoint UTF-8 (2 a 4 bytes); byte inválido vira espaço.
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

// Palavras de conteúdo: normalizadas, sem palavras vazias do pt-BR.
std::vector<std::string> palavras_conteudo(const std::string& texto) {
    static const std::unordered_set<std::string> vazias = {
        "a", "o", "e", "de", "do", "da", "dos", "das", "em", "no", "na",
        "nos", "nas", "um", "uma", "uns", "umas", "que", "com", "por",
        "para", "pra", "pelo", "pela", "pelos", "pelas", "se", "eu", "voce",
        "vc", "ele", "ela", "eles", "elas", "meu", "minha", "meus",
        "minhas", "seu", "sua", "seus", "suas", "isso", "isto", "esse",
        "essa", "este", "esta", "ao", "aos", "as", "os", "foi", "ser",
        "sao", "era", "como", "mais", "muito", "ja", "nao", "sim", "tambem",
        "quando", "onde", "quem", "qual", "quais", "porque", "entao", "ai",
        "la", "ca", "me", "te", "lhe", "dele", "dela", "deles", "delas",
        "num", "numa", "sobre", "entre", "ate", "apos", "sem", "sob", "oi",
        "ola", "ta", "to", "ne", "eh", "ah", "oh",
    };
    std::vector<std::string> palavras;
    std::istringstream fluxo(normalizar(texto));
    std::string palavra;
    while (fluxo >> palavra) {
        if (palavra.size() >= 2 && vazias.count(palavra) == 0) {
            palavras.push_back(palavra);
        }
    }
    return palavras;
}

// Igualdade com tolerância a plural/flexão: uma palavra ser prefixo da
// outra (gato/gatos, funciona/funcionar) conta como a mesma.
bool mesma_palavra(const std::string& a, const std::string& b) {
    if (a == b) return true;
    const std::size_t menor = std::min(a.size(), b.size());
    if (menor < 4) return false;
    return a.compare(0, menor, b, 0, menor) == 0;
}

// ---------------------------------------------------------------------------
// Escape para os arquivos: \ vira \\, tabulação \t, quebra de linha \n.
// ---------------------------------------------------------------------------

std::string escapar(const std::string& texto) {
    std::string saida;
    saida.reserve(texto.size());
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
    saida.reserve(texto.size());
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

// Escrita atômica: grava no temporário ao lado e renomeia por cima.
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

// ---------------------------------------------------------------------------
// Fatos
// ---------------------------------------------------------------------------

// Chave de um fato "prefixo: valor" (normalizada), ou "" se não tiver prefixo.
std::string chave_fato(const std::string& fato) {
    const std::size_t pos = fato.find(':');
    if (pos == std::string::npos) return "";
    return aparar(normalizar(fato.substr(0, pos)));
}

// Acrescenta sem duplicar (comparação normalizada). Se `substituir` e já
// houver fato com a mesma chave, o novo toma o lugar do antigo — é assim
// que "meu nome é X" corrige um nome aprendido antes.
void adicionar_fato(std::vector<std::string>& fatos, const std::string& fato,
                    bool substituir) {
    const std::string limpo = aparar(fato);
    if (limpo.empty()) return;
    const std::string norm = aparar(normalizar(limpo));
    for (const std::string& existente : fatos) {
        if (aparar(normalizar(existente)) == norm) return; // já sabe
    }
    if (substituir) {
        const std::string chave = chave_fato(limpo);
        if (!chave.empty()) {
            fatos.erase(std::remove_if(fatos.begin(), fatos.end(),
                                       [&chave](const std::string& f) {
                                           return chave_fato(f) == chave;
                                       }),
                        fatos.end());
        }
    }
    fatos.push_back(limpo);
}

// Um token da fala original, com a posição em bytes para recortar o valor
// com a grafia que o usuário usou ("Duque de Caxias", não normalizado).
struct Token {
    std::size_t inicio = 0;
    std::size_t fim = 0;
    std::string norm;
};

std::vector<Token> tokenizar(const std::string& texto) {
    std::vector<Token> tokens;
    std::size_t i = 0;
    while (i < texto.size()) {
        const unsigned char c = static_cast<unsigned char>(texto[i]);
        const bool letra = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                           (c >= '0' && c <= '9') || c >= 0x80;
        if (!letra) { ++i; continue; }
        const std::size_t inicio = i;
        while (i < texto.size()) {
            const unsigned char d = static_cast<unsigned char>(texto[i]);
            const bool dentro = (d >= 'a' && d <= 'z') ||
                                (d >= 'A' && d <= 'Z') ||
                                (d >= '0' && d <= '9') || d >= 0x80;
            if (!dentro) break;
            ++i;
        }
        Token token;
        token.inicio = inicio;
        token.fim = i;
        token.norm = aparar(normalizar(texto.substr(inicio, i - inicio)));
        if (!token.norm.empty()) tokens.push_back(std::move(token));
    }
    return tokens;
}

struct PadraoFato {
    std::vector<std::string> sequencia; // tokens normalizados
    const char* prefixo;                // vira "prefixo: valor"
    bool unico;                         // substitui fato anterior da chave
    std::size_t max_palavras;           // tamanho máximo do valor
};

// Formas reconhecidas na fala do usuário (já normalizadas: "é" vira "e").
// As mais longas vêm primeiro para "eu gosto de" ganhar de "gosto de".
const std::vector<PadraoFato>& padroes_fato() {
    static const std::vector<PadraoFato> padroes = {
        {{"pode", "me", "chamar", "de"}, "nome do usuário", true, 4},
        {{"meu", "gato", "se", "chama"}, "gato do usuário", true, 3},
        {{"nome", "do", "meu", "gato", "e"}, "gato do usuário", true, 3},
        {{"nome", "da", "minha", "gata", "e"}, "gata do usuário", true, 3},
        {{"nome", "do", "meu", "cachorro", "e"}, "cachorro do usuário", true, 3},
        {{"meu", "cachorro", "se", "chama"}, "cachorro do usuário", true, 3},
        {{"minha", "gata", "se", "chama"}, "gata do usuário", true, 3},
        {{"meu", "cachorro", "se", "chama"}, "cachorro do usuário", true, 3},
        {{"minha", "cachorra", "se", "chama"}, "cachorra do usuário", true, 3},
        {{"meu", "cao", "se", "chama"}, "cachorro do usuário", true, 3},
        {{"meu", "nome", "e"}, "nome do usuário", true, 4},
        {{"minha", "cidade", "e"}, "cidade do usuário", true, 5},
        {{"minha", "idade", "e"}, "idade do usuário", true, 3},
        {{"eu", "gosto", "de"}, "gosto do usuário", false, 6},
        {{"me", "chamo"}, "nome do usuário", true, 4},
        {{"moro", "em"}, "cidade do usuário", true, 5},
        {{"gosto", "de"}, "gosto do usuário", false, 6},
        {{"eu", "adoro"}, "gosto do usuário", false, 6},
        {{"adoro"}, "gosto do usuário", false, 6},
    };
    return padroes;
}

bool casa_padrao(const std::vector<Token>& tokens, std::size_t pos,
                 const PadraoFato& padrao) {
    if (pos + padrao.sequencia.size() > tokens.size()) return false;
    for (std::size_t k = 0; k < padrao.sequencia.size(); ++k) {
        if (tokens[pos + k].norm != padrao.sequencia[k]) return false;
    }
    return true;
}

// Extrai fatos de uma fala: "meu nome é Sergio e moro em Duque de Caxias"
// aprende os dois. O valor para em pontuação de fim de frase, em "e/mas/que"
// ou no limite de palavras do padrão.
void extrair_fatos(const std::string& fala, std::vector<std::string>& fatos) {
    const std::vector<Token> tokens = tokenizar(fala);
    std::size_t i = 0;
    while (i < tokens.size()) {
        bool consumiu = false;
        for (const PadraoFato& padrao : padroes_fato()) {
            if (!casa_padrao(tokens, i, padrao)) continue;
            const std::size_t ini_valor = i + padrao.sequencia.size();
            std::size_t fim_valor = ini_valor; // exclusivo
            while (fim_valor < tokens.size() &&
                   fim_valor - ini_valor < padrao.max_palavras) {
                const Token& token = tokens[fim_valor];
                if (token.norm == "e" || token.norm == "mas" ||
                    token.norm == "porem" || token.norm == "que" ||
                    token.norm == "porque") {
                    break;
                }
                // Pontuação de fim de frase antes do token encerra o valor.
                const std::size_t anterior = fim_valor == ini_valor
                                                 ? tokens[ini_valor - 1].fim
                                                 : tokens[fim_valor - 1].fim;
                const std::string entre =
                    fala.substr(anterior, token.inicio - anterior);
                if (entre.find_first_of(".!?;\n") != std::string::npos) break;
                ++fim_valor;
            }
            if (fim_valor > ini_valor) {
                const std::string valor = aparar(fala.substr(
                    tokens[ini_valor].inicio,
                    tokens[fim_valor - 1].fim - tokens[ini_valor].inicio));
                if (!valor.empty()) {
                    adicionar_fato(fatos,
                                   std::string(padrao.prefixo) + ": " + valor,
                                   padrao.unico);
                }
                i = fim_valor;
                consumiu = true;
            }
            break; // padrão casou (com ou sem valor): não tenta os menores
        }
        if (!consumiu) ++i;
    }
}

void aparar_anel(std::vector<Episodio>& episodios) {
    if (episodios.size() > kMaxEpisodios) {
        episodios.erase(episodios.begin(),
                        episodios.begin() +
                            static_cast<std::ptrdiff_t>(episodios.size() -
                                                         kMaxEpisodios));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Memoria
// ---------------------------------------------------------------------------

bool Memoria::abrir(const std::string& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (!std::filesystem::is_directory(dir, ec)) return false;

    dir_ = dir;
    episodios_.clear();
    fatos_.clear();

    const std::filesystem::path base(dir);

    std::ifstream arq_episodios(base / kArquivoEpisodios, std::ios::binary);
    std::string linha;
    while (std::getline(arq_episodios, linha)) {
        if (!linha.empty() && linha.back() == '\r') linha.pop_back();
        if (linha.empty() || linha[0] == '#') continue; // cabeçalho/comentário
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
        if (campos.size() < 4) continue; // linha quebrada: ignora, não trava
        Episodio episodio;
        episodio.usuario = desescapar(campos[0]);
        episodio.resposta = desescapar(campos[1]);
        episodio.origem = desescapar(campos[2]);
        try {
            episodio.quando = std::stoll(campos[3]);
        } catch (...) {
            episodio.quando = 0;
        }
        episodios_.push_back(std::move(episodio));
    }
    aparar_anel(episodios_);

    std::ifstream arq_identidade(base / kArquivoIdentidade, std::ios::binary);
    while (std::getline(arq_identidade, linha)) {
        if (!linha.empty() && linha.back() == '\r') linha.pop_back();
        if (linha.empty() || linha[0] == '#') continue;
        adicionar_fato(fatos_, desescapar(linha), false);
    }

    // Garante os arquivos versionados no disco desde a abertura.
    return salvar();
}

void Memoria::registrar(const std::string& usuario,
                        const std::string& resposta,
                        const std::string& origem) {
    Episodio episodio;
    episodio.usuario = usuario;
    episodio.resposta = resposta;
    episodio.origem = origem;
    episodio.quando = static_cast<long long>(std::time(nullptr));
    episodios_.push_back(std::move(episodio));
    aparar_anel(episodios_);
    extrair_fatos(usuario, fatos_);
    salvar();
}

std::vector<Episodio> Memoria::recordar(const std::string& consulta,
                                        std::size_t maximo) const {
    std::vector<Episodio> resultado;
    if (maximo == 0 || episodios_.empty()) return resultado;

    // Palavras de conteúdo distintas da consulta.
    std::vector<std::string> termos;
    for (const std::string& palavra : palavras_conteudo(consulta)) {
        if (std::find(termos.begin(), termos.end(), palavra) == termos.end()) {
            termos.push_back(palavra);
        }
    }

    struct Candidato {
        std::size_t indice;
        std::size_t pontos;
    };
    std::vector<Candidato> relevantes;
    if (!termos.empty()) {
        for (std::size_t i = 0; i < episodios_.size(); ++i) {
            const std::vector<std::string> palavras = palavras_conteudo(
                episodios_[i].usuario + " " + episodios_[i].resposta);
            std::size_t pontos = 0;
            for (const std::string& termo : termos) {
                const bool achou =
                    std::any_of(palavras.begin(), palavras.end(),
                                [&termo](const std::string& palavra) {
                                    return mesma_palavra(termo, palavra);
                                });
                if (achou) ++pontos;
            }
            if (pontos > 0) relevantes.push_back({i, pontos});
        }
        std::sort(relevantes.begin(), relevantes.end(),
                  [this](const Candidato& a, const Candidato& b) {
                      if (a.pontos != b.pontos) return a.pontos > b.pontos;
                      if (episodios_[a.indice].quando !=
                          episodios_[b.indice].quando) {
                          return episodios_[a.indice].quando >
                                 episodios_[b.indice].quando;
                      }
                      return a.indice > b.indice;
                  });
    }

    std::unordered_set<std::size_t> incluidos;
    for (const Candidato& candidato : relevantes) {
        if (resultado.size() >= maximo) break;
        resultado.push_back(episodios_[candidato.indice]);
        incluidos.insert(candidato.indice);
    }
    // Completa com os mais recentes que ainda não entraram.
    for (std::size_t i = episodios_.size(); i-- > 0 &&
         resultado.size() < maximo;) {
        if (incluidos.count(i) == 0) resultado.push_back(episodios_[i]);
    }
    return resultado;
}

void Memoria::aprender_fato(const std::string& fato) {
    adicionar_fato(fatos_, fato, false);
    salvar();
}

std::vector<std::string> Memoria::fatos() const { return fatos_; }

std::string Memoria::identidade_texto() const {
    std::ostringstream texto;
    texto << "Sou a Luna, uma assistente local com cérebro próprio: guardo "
             "memória das conversas e aprendo fatos sobre quem fala comigo, "
             "tudo neste aparelho, sem depender da nuvem.\n";
    if (fatos_.empty()) {
        texto << "Ainda não conheço nenhum fato sobre o usuário.\n";
    } else {
        texto << "Fatos que conheço sobre o usuário:\n";
        for (const std::string& fato : fatos_) texto << "- " << fato << "\n";
    }
    texto << "Tenho " << episodios_.size() << " episódio(s) na memória.\n";
    return texto.str();
}

bool Memoria::salvar() const {
    if (dir_.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    if (!std::filesystem::is_directory(dir_, ec)) return false;
    const std::filesystem::path base(dir_);

    std::ostringstream conteudo_episodios;
    conteudo_episodios << kCabecalhoEpisodios << "\n";
    for (const Episodio& episodio : episodios_) {
        conteudo_episodios << escapar(episodio.usuario) << '\t'
                           << escapar(episodio.resposta) << '\t'
                           << escapar(episodio.origem) << '\t'
                           << episodio.quando << "\n";
    }

    std::ostringstream conteudo_identidade;
    conteudo_identidade << kCabecalhoIdentidade << "\n";
    for (const std::string& fato : fatos_) {
        conteudo_identidade << escapar(fato) << "\n";
    }

    const bool ok_episodios =
        escrever_atomico(base / kArquivoEpisodios, conteudo_episodios.str());
    const bool ok_identidade = escrever_atomico(
        base / kArquivoIdentidade, conteudo_identidade.str());
    return ok_episodios && ok_identidade;
}

std::string Memoria::relatorio() const {
    std::ostringstream texto;
    texto << "Memória do cérebro da Luna\n";
    texto << "Diretório: " << (dir_.empty() ? "(não aberto, só em RAM)" : dir_)
          << "\n";
    texto << "Episódios: " << episodios_.size() << " de no máximo "
          << kMaxEpisodios << "\n";
    texto << "Fatos conhecidos: " << fatos_.size() << "\n";
    for (const std::string& fato : fatos_) texto << "- " << fato << "\n";
    if (!episodios_.empty()) {
        texto << "Último episódio (" << episodios_.back().origem
              << "): " << episodios_.back().usuario << "\n";
    }
    return texto.str();
}

std::size_t Memoria::total_episodios() const { return episodios_.size(); }

} // namespace luna::cerebro
