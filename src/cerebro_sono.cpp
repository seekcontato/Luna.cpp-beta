#include "luna/cerebro_sono.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>

namespace luna::cerebro {
namespace {

constexpr const char* kCabecalho = "# luna-cerebro-sono v1";
constexpr const char* kArquivo = "sono";

// ---------------------------------------------------------------------------
// Normalização e palavras de conteúdo (mesmo espírito de cerebro_memoria.cpp;
// peça autossuficiente). Assinatura de um episódio = palavras de conteúdo da
// fala do usuário, distintas e ordenadas: "meu gato é o Breg!" e "o Breg é
// meu gato" têm a mesma assinatura e contam como repetição.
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

std::string assinatura(const std::string& fala) {
    std::vector<std::string> palavras = palavras_conteudo(fala);
    std::sort(palavras.begin(), palavras.end());
    palavras.erase(std::unique(palavras.begin(), palavras.end()),
                   palavras.end());
    std::string chave;
    for (const std::string& palavra : palavras) {
        if (!chave.empty()) chave.push_back(' ');
        chave += palavra;
    }
    return chave;
}

// Fala curta de confirmação do episódio anterior.
bool eh_confirmacao(const std::string& fala) {
    std::istringstream fluxo(normalizar(fala));
    std::string palavra, cercada = " ";
    while (fluxo >> palavra) {
        cercada += palavra;
        cercada.push_back(' ');
    }
    static const char* frases[] = {
        "isso mesmo", "exatamente", "e verdade", "confirmado", "confirmo",
        "correto", "certissimo", "isso ai", "perfeito e isso",
    };
    for (const char* frase : frases) {
        if (cercada.find(std::string(" ") + frase + " ") !=
            std::string::npos) {
            return true;
        }
    }
    return false;
}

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

std::string resumir(const std::string& fala) {
    std::string limpa = aparar(fala);
    if (limpa.size() > 120) limpa = limpa.substr(0, 117) + "...";
    return limpa;
}

} // namespace

// ---------------------------------------------------------------------------
// ResultadoConsolidacao / Sono
// ---------------------------------------------------------------------------

std::string ResultadoConsolidacao::relatorio() const {
    std::ostringstream texto;
    texto << "Sono/consolidação: " << episodios_analisados
          << " episódio(s) analisado(s), " << repetidos
          << " repetido(s), " << confirmados << " confirmado(s), "
          << temas_recorrentes << " tema(s) recorrente(s), " << fatos_novos
          << " fato(s) novo(s) de longo prazo, " << enfraquecidos
          << " enfraquecido(s), " << esquecidos << " esquecido(s).\n";
    for (const std::string& fato : fatos_gerados) {
        texto << "- " << fato << "\n";
    }
    return texto.str();
}

Sono::Sono(ParametrosSono parametros) : parametros_(parametros) {}

bool Sono::abrir(const std::string& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (!std::filesystem::is_directory(dir, ec)) return false;

    dir_ = dir;
    registros_.clear();
    ultima_consolidacao_ = 0;

    std::ifstream arquivo(std::filesystem::path(dir) / kArquivo,
                          std::ios::binary);
    std::string linha;
    bool versao_ok = false;
    while (std::getline(arquivo, linha)) {
        if (!linha.empty() && linha.back() == '\r') linha.pop_back();
        if (linha.rfind("# luna-cerebro-sono", 0) == 0) {
            versao_ok = (linha == kCabecalho);
            continue;
        }
        if (linha.rfind("# ultima_consolidacao:", 0) == 0) {
            try {
                ultima_consolidacao_ = std::stoll(linha.substr(22));
            } catch (...) {
                ultima_consolidacao_ = 0;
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
        if (campos.size() < 6) continue;
        Registro registro;
        try {
            registro.assinatura = desescapar(campos[0]);
            registro.forca = std::stod(campos[1]);
            registro.vezes_visto = std::stoi(campos[2]);
            registro.ultimo_quando = std::stoll(campos[3]);
            registro.estado = campos[4];
            registro.resumo = desescapar(campos[5]);
        } catch (...) {
            continue;
        }
        if (registro.assinatura.empty()) continue;
        if (registro.estado != "ativo" && registro.estado != "consolidado" &&
            registro.estado != "esquecido") {
            registro.estado = "ativo";
        }
        registros_.push_back(std::move(registro));
    }
    return salvar();
}

bool Sono::salvar() const {
    if (dir_.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    if (!std::filesystem::is_directory(dir_, ec)) return false;

    std::ostringstream conteudo;
    conteudo << kCabecalho << "\n";
    conteudo << "# ultima_consolidacao: " << ultima_consolidacao_ << "\n";
    conteudo << "# assinatura\\tforca\\tvezes_visto\\tultimo_quando"
                "\\testado\\tresumo\n";
    for (const Registro& registro : registros_) {
        conteudo << escapar(registro.assinatura) << '\t' << std::fixed
                 << std::setprecision(4) << registro.forca << '\t'
                 << registro.vezes_visto << '\t' << registro.ultimo_quando
                 << '\t' << registro.estado << '\t'
                 << escapar(registro.resumo) << "\n";
    }
    return escrever_atomico(std::filesystem::path(dir_) / kArquivo,
                            conteudo.str());
}

ResultadoConsolidacao Sono::consolidar(Memoria& memoria, long long agora) {
    ResultadoConsolidacao resultado;
    const long long instante =
        agora != 0 ? agora : static_cast<long long>(std::time(nullptr));

    // Todos os episódios do anel (máx. 512), do mais recente ao mais antigo;
    // invertemos para ordem cronológica (confirmação olha o anterior).
    std::vector<Episodio> episodios = memoria.recordar("", 512);
    std::reverse(episodios.begin(), episodios.end());
    resultado.episodios_analisados = static_cast<int>(episodios.size());

    const std::vector<std::string> fatos_antes = memoria.fatos();
    const std::set<std::string> conhecidos(fatos_antes.begin(),
                                           fatos_antes.end());
    auto promover = [&](const std::string& fato) {
        resultado.fatos_gerados.push_back(fato);
        if (conhecidos.count(fato) == 0) ++resultado.fatos_novos;
        memoria.aprender_fato(fato); // deduplica e persiste
    };

    // Agrupa por assinatura; conta episódios por palavra (tema recorrente).
    struct Grupo {
        int vezes = 0;
        std::string exemplo;      // fala original mais recente
        std::string origem;
        long long ultimo_quando = 0;
    };
    std::map<std::string, Grupo> grupos;
    std::map<std::string, std::set<std::size_t>> episodios_por_palavra;
    for (std::size_t i = 0; i < episodios.size(); ++i) {
        const Episodio& episodio = episodios[i];
        // Confirmação pura ("isso mesmo") não é conteúdo: não agrupa, não
        // vira tema, não entra no livro — só promove o episódio anterior.
        if (eh_confirmacao(episodio.usuario)) continue;
        const std::string chave = assinatura(episodio.usuario);
        if (!chave.empty()) {
            Grupo& grupo = grupos[chave];
            ++grupo.vezes;
            grupo.exemplo = episodio.usuario;
            grupo.origem = episodio.origem;
            grupo.ultimo_quando =
                std::max(grupo.ultimo_quando, episodio.quando);
        }
        std::set<std::string> distintas;
        for (const std::string& palavra :
             palavras_conteudo(episodio.usuario)) {
            distintas.insert(palavra);
        }
        for (const std::string& palavra : distintas) {
            episodios_por_palavra[palavra].insert(i);
        }
    }

    // Funde assinaturas parecidas (paráfrase repetida): "meu gato se chama
    // Breg" e "o Breg é meu gato" compartilham 2 de 3 palavras de conteúdo
    // (Jaccard 0,67) e contam como o mesmo episódio repetido. Limiar 0,6
    // com pelo menos 2 palavras em comum, para não fundir temas distintos
    // que só dividem uma palavra.
    std::map<std::string, std::string> assinatura_para_grupo;
    {
        struct Cluster {
            std::string chave;
            std::set<std::string> palavras;
            Grupo grupo;
        };
        std::vector<Cluster> clusters;
        for (const auto& [chave, grupo] : grupos) {
            std::set<std::string> palavras;
            std::istringstream fluxo(chave);
            std::string palavra;
            while (fluxo >> palavra) palavras.insert(palavra);
            Cluster* destino = nullptr;
            for (Cluster& cluster : clusters) {
                std::size_t comuns = 0;
                for (const std::string& p : palavras) {
                    if (cluster.palavras.count(p) > 0) ++comuns;
                }
                const std::size_t uniao =
                    palavras.size() + cluster.palavras.size() - comuns;
                if (comuns >= 2 && uniao > 0 &&
                    static_cast<double>(comuns) / uniao >= 0.6) {
                    destino = &cluster;
                    break;
                }
            }
            if (destino == nullptr) {
                clusters.push_back(Cluster{chave, palavras, grupo});
                assinatura_para_grupo[chave] = chave;
            } else {
                destino->grupo.vezes += grupo.vezes;
                if (grupo.ultimo_quando >= destino->grupo.ultimo_quando) {
                    destino->grupo.exemplo = grupo.exemplo;
                    destino->grupo.origem = grupo.origem;
                    destino->grupo.ultimo_quando = grupo.ultimo_quando;
                }
                destino->palavras.insert(palavras.begin(), palavras.end());
                assinatura_para_grupo[chave] = destino->chave;
            }
        }
        grupos.clear();
        for (const Cluster& cluster : clusters) {
            grupos[cluster.chave] = cluster.grupo;
        }
    }

    auto achar_registro = [this](const std::string& chave) -> Registro* {
        for (Registro& registro : registros_) {
            if (registro.assinatura == chave) return &registro;
        }
        return nullptr;
    };

    // 1) Repetidos viram fato de longo prazo, com origem.
    std::set<std::string> consolidados_agora;
    for (const auto& [chave, grupo] : grupos) {
        if (grupo.vezes < parametros_.repeticoes_minimas) continue;
        ++resultado.repetidos;
        consolidados_agora.insert(chave);
        std::ostringstream fato;
        fato << "fato repetido pelo usuário: " << resumir(grupo.exemplo)
             << " (visto " << grupo.vezes << " vezes; origem: "
             << (grupo.origem.empty() ? "desconhecida" : grupo.origem) << ")";
        promover(fato.str());
    }

    // 2) Confirmados: confirmação promove o episódio anterior.
    for (std::size_t i = 1; i < episodios.size(); ++i) {
        if (!eh_confirmacao(episodios[i].usuario)) continue;
        const Episodio& anterior = episodios[i - 1];
        if (eh_confirmacao(anterior.usuario)) continue;
        std::string chave = assinatura(anterior.usuario);
        const auto it_grupo = assinatura_para_grupo.find(chave);
        if (it_grupo != assinatura_para_grupo.end()) chave = it_grupo->second;
        if (chave.empty() || consolidados_agora.count(chave) > 0) continue;
        consolidados_agora.insert(chave);
        ++resultado.confirmados;
        std::ostringstream fato;
        fato << "fato confirmado pelo usuário: " << resumir(anterior.usuario)
             << " (origem: "
             << (anterior.origem.empty() ? "desconhecida" : anterior.origem)
             << ")";
        promover(fato.str());
    }

    // 3) Temas recorrentes (palavra em muitos episódios distintos).
    for (const auto& [palavra, indices] : episodios_por_palavra) {
        if (static_cast<int>(indices.size()) <
            parametros_.episodios_tema_minimo) {
            continue;
        }
        ++resultado.temas_recorrentes;
        std::ostringstream fato;
        fato << "tema recorrente: " << palavra << " (em " << indices.size()
             << " episódios; origem: consolidação do sono)";
        promover(fato.str());
    }

    // 4) Livro do sono: atualiza força/estado de cada grupo e decai os
    // fracos. Repetição reforça; idade enfraquece (meia-vida); abaixo do
    // limiar, esquecido (lógico — ver limite honesto no cabeçalho).
    for (const auto& [chave, grupo] : grupos) {
        Registro* registro = achar_registro(chave);
        if (registro == nullptr) {
            registros_.push_back(Registro{});
            registro = &registros_.back();
            registro->assinatura = chave;
            registro->forca = 1.0;
        }
        const bool consolidado = consolidados_agora.count(chave) > 0;
        registro->vezes_visto = grupo.vezes;
        registro->ultimo_quando = grupo.ultimo_quando;
        registro->resumo = resumir(grupo.exemplo);
        if (consolidado) {
            registro->estado = "consolidado";
            registro->forca = std::min(2.0, 1.0 + 0.25 * grupo.vezes);
            continue;
        }
        if (registro->estado == "consolidado") continue; // já é longo prazo
        // Força pela idade desde a última vez visto (sem data = sem decair).
        double nova_forca = registro->forca;
        if (grupo.ultimo_quando > 0 && instante > grupo.ultimo_quando &&
            parametros_.meia_vida_dias > 0) {
            const double idade_dias =
                static_cast<double>(instante - grupo.ultimo_quando) / 86400.0;
            nova_forca = std::pow(0.5, idade_dias /
                                            parametros_.meia_vida_dias);
            // Repetição recente segura a força um pouco acima do puro tempo.
            nova_forca *= 1.0 + 0.1 * (grupo.vezes - 1);
        }
        if (nova_forca < registro->forca - 1e-9) ++resultado.enfraquecidos;
        registro->forca = nova_forca;
        if (registro->forca < parametros_.limiar_esquecimento &&
            registro->estado != "esquecido") {
            registro->estado = "esquecido";
            ++resultado.esquecidos;
        } else if (registro->estado == "esquecido" &&
                   registro->forca >= parametros_.limiar_esquecimento) {
            registro->estado = "ativo"; // voltou a aparecer: revive
        }
    }

    ultima_consolidacao_ = instante;
    salvar();
    return resultado;
}

std::string Sono::relatorio() const {
    int ativos = 0, consolidados = 0, esquecidos = 0;
    for (const Registro& registro : registros_) {
        if (registro.estado == "consolidado") ++consolidados;
        else if (registro.estado == "esquecido") ++esquecidos;
        else ++ativos;
    }
    std::ostringstream texto;
    texto << "Sono/consolidação da Luna\n";
    texto << "Diretório: "
          << (dir_.empty() ? "(não aberto, só em RAM)" : dir_) << "\n";
    texto << "Registros: " << registros_.size() << " (" << ativos
          << " ativo(s), " << consolidados << " consolidado(s), "
          << esquecidos << " esquecido(s))\n";
    texto << "Última consolidação: "
          << (ultima_consolidacao_ == 0
                  ? std::string("nunca")
                  : std::to_string(ultima_consolidacao_))
          << "\n";
    for (const Registro& registro : registros_) {
        std::ostringstream forca;
        forca << std::fixed << std::setprecision(2) << registro.forca;
        std::string forca_pt = forca.str();
        std::replace(forca_pt.begin(), forca_pt.end(), '.', ',');
        texto << "- [" << registro.estado << "] " << registro.resumo
              << " (força " << forca_pt << ", visto "
              << registro.vezes_visto << " vez(es))\n";
    }
    return texto.str();
}

std::size_t Sono::total_registros() const { return registros_.size(); }

long long Sono::ultima_consolidacao() const { return ultima_consolidacao_; }

} // namespace luna::cerebro
