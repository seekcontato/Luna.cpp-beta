#include "luna/cerebro_emocao.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace luna::cerebro {
namespace {

namespace fs = std::filesystem;

constexpr const char* kCabecalho = "luna-cerebro-emocao 1";
constexpr const char* kArquivo = "emocao.txt";

// Itens da lista de 29 que são só vocabulário: reconhecidos na fala,
// mas nunca nomeiam o estado da Luna.
bool somente_vocabulario(const std::string& nome) {
    return nome == "adoração" || nome == "desejo sexual" ||
           nome == "inveja" || nome == "nojo / repulsa" ||
           nome == "romance";
}

bool estado_valido(const std::string& nome) {
    if (somente_vocabulario(nome)) return false;
    const auto& lista = Emocao::lista29();
    return std::find(lista.begin(), lista.end(), nome) != lista.end();
}

double limitar(double v) { return std::clamp(v, 0.0, 1.0); }

// Normaliza para casamento de regras: minúsculas, sem acentos,
// pontuação/emoji viram espaço, espaços colapsados e texto cercado
// por espaços (para casar frases inteiras sem pegar pedaço de palavra).
std::string normalizar(const std::string& texto) {
    std::string saida = " ";
    auto empurrar = [&saida](char c) {
        if (c == ' ' && saida.back() == ' ') return;
        saida.push_back(c);
    };
    for (size_t i = 0; i < texto.size();) {
        const unsigned char c = static_cast<unsigned char>(texto[i]);
        if (c < 0x80) {
            if (c >= 'A' && c <= 'Z') {
                empurrar(static_cast<char>(c - 'A' + 'a'));
            } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                empurrar(static_cast<char>(c));
            } else {
                empurrar(' ');
            }
            ++i;
            continue;
        }
        // Sequências UTF-8 de 2 bytes começadas em 0xC3 cobrem as
        // letras acentuadas do pt-BR (á, é, í, ó, ú, ç, ã, õ...).
        if (c == 0xC3 && i + 1 < texto.size()) {
            const unsigned char d = static_cast<unsigned char>(texto[i + 1]);
            char base = ' ';
            if ((d >= 0x80 && d <= 0x84) || (d >= 0xA0 && d <= 0xA4)) base = 'a';
            else if ((d >= 0x88 && d <= 0x8B) || (d >= 0xA8 && d <= 0xAB)) base = 'e';
            else if ((d >= 0x8C && d <= 0x8F) || (d >= 0xAC && d <= 0xAF)) base = 'i';
            else if ((d >= 0x92 && d <= 0x96) || (d >= 0xB2 && d <= 0xB6)) base = 'o';
            else if ((d >= 0x99 && d <= 0x9C) || (d >= 0xB9 && d <= 0xBC)) base = 'u';
            else if (d == 0x87 || d == 0xA7) base = 'c';  // Ç ç
            else if (d == 0x91 || d == 0xB1) base = 'n';  // Ñ ñ
            empurrar(base);
            i += 2;
            continue;
        }
        // Qualquer outro caractere multibyte (emoji etc.): vira espaço.
        empurrar(' ');
        ++i;
        while (i < texto.size() &&
               (static_cast<unsigned char>(texto[i]) & 0xC0) == 0x80) {
            ++i;
        }
    }
    if (saida.back() != ' ') saida.push_back(' ');
    return saida;
}

bool contem(const std::string& texto_norm, const char* frase) {
    return texto_norm.find(std::string(" ") + frase + " ") != std::string::npos;
}

bool contem_alguma(const std::string& texto_norm,
                   std::initializer_list<const char*> frases) {
    for (const char* f : frases) {
        if (contem(texto_norm, f)) return true;
    }
    return false;
}

// Valência do estado: positividade/negatividade funcional em [-1, 1].
// Raiva/tristeza/medo pesam negativo; alegria/satisfação/admiração,
// positivo; calma é quase neutra, levemente positiva.
double valencia_do_estado(const std::string& nome) {
    if (nome == "raiva") return -0.85;
    if (nome == "horror") return -0.8;
    if (nome == "tristeza" || nome == "dor empática") return -0.75;
    if (nome == "medo") return -0.7;
    if (nome == "ansiedade" || nome == "anseio") return -0.55;
    if (nome == "constrangimento") return -0.45;
    if (nome == "confusão" || nome == "estranhamento") return -0.35;
    if (nome == "tédio") return -0.3;
    if (nome == "calma") return 0.1;
    if (nome == "interesse" || nome == "nostalgia") return 0.35;
    if (nome == "espanto" || nome == "surpresa") return 0.3;
    if (nome == "alívio") return 0.6;
    if (nome == "excitação" || nome == "desejo") return 0.65;
    if (nome == "satisfação") return 0.75;
    if (nome == "diversão / alegria") return 0.85;
    if (nome == "admiração" || nome == "apreciação estética" ||
        nome == "arrebatamento / encantamento") return 0.8;
    return 0.0;
}

const char* rotulo_valencia(double v) {
    if (v >= 0.2) return "positiva";
    if (v <= -0.2) return "negativa";
    return "neutra";
}

// Orientação de tom por estado, para o bloco de sinais do prompt.
const char* orientacao_tom(const std::string& nome) {
    if (nome == "raiva")
        return "tom firme e curto, sem revidar insulto nem se humilhar";
    if (nome == "diversão / alegria") return "tom leve e bem-humorado, sem exagero";
    if (nome == "satisfação") return "tom caloroso, reconhecendo que ajudou";
    if (nome == "admiração") return "reconheça o mérito do que foi dito";
    if (nome == "constrangimento")
        return "reconheça o erro ou a correção e corrija, sem se humilhar";
    if (nome == "confusão")
        return "admita o limite ou peça esclarecimento, sem inventar resposta";
    if (nome == "dor empática")
        return "tom acolhedor e cuidadoso, sem minimizar o que a pessoa sente";
    if (nome == "interesse") return "tom curioso, faça perguntas sobre a novidade";
    if (nome == "nostalgia") return "valorize a lembrança e convide a contar mais";
    if (nome == "tédio") return "varie a abordagem e proponha algo novo";
    if (nome == "espanto" || nome == "surpresa")
        return "reaja com surpresa contida e investigue o que houve";
    if (nome == "alívio") return "reconheça que a tensão se resolveu";
    return "tom sereno e direto";
}

}  // namespace

const std::vector<std::string>& Emocao::lista29() {
    // Lista do Sergio (~/workspace/abr-sentimentos/01_lista_de_Sergio.txt),
    // na ordem original, em minúsculas.
    static const std::vector<std::string> lista = {
        "admiração",
        "adoração",
        "alívio",
        "anseio",
        "ansiedade",
        "apreciação estética",
        "arrebatamento / encantamento",
        "calma",
        "confusão",
        "constrangimento",
        "desejo",
        "desejo sexual",
        "diversão / alegria",
        "dor empática",
        "espanto",
        "estranhamento",
        "excitação",
        "horror",
        "interesse",
        "inveja",
        "medo",
        "nojo / repulsa",
        "nostalgia",
        "raiva",
        "romance",
        "satisfação",
        "surpresa",
        "tédio",
        "tristeza",
    };
    return lista;
}

bool Emocao::abrir(const std::string& dir) {
    if (dir.empty()) return false;
    dir_ = dir;
    estado_ = EstadoEmocional{};

    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec || !fs::is_directory(dir_, ec)) return false;

    const fs::path caminho = fs::path(dir_) / kArquivo;
    if (!fs::exists(caminho, ec)) return true;  // primeira vez: basal

    std::ifstream in(caminho);
    if (!in) return false;
    std::string linha;
    if (!std::getline(in, linha) || linha != kCabecalho) return false;

    EstadoEmocional lido;
    bool tem_nome = false;
    while (std::getline(in, linha)) {
        const size_t eq = linha.find('=');
        if (eq == std::string::npos) continue;
        const std::string chave = linha.substr(0, eq);
        const std::string valor = linha.substr(eq + 1);
        if (chave == "nome") {
            lido.nome = valor;
            tem_nome = true;
        } else if (chave == "intensidade") {
            try {
                lido.intensidade = limitar(std::stod(valor));
            } catch (...) {
                return false;
            }
        } else if (chave == "valencia") {
            try {
                lido.valencia = std::clamp(std::stod(valor), -1.0, 1.0);
            } catch (...) {
                return false;
            }
        } else if (chave == "motivo") {
            lido.motivo = valor;
        } else if (chave == "atualizado") {
            lido.atualizado = std::atoll(valor.c_str());
        }
    }
    // Nome fora da lista — ou um dos cinco só-vocabulário — nunca é
    // restaurado como estado: volta para a calma basal.
    if (!tem_nome || !estado_valido(lido.nome)) {
        estado_ = EstadoEmocional{};
        estado_.motivo = "estado gravado inválido ou só-vocabulário; retorno à calma basal";
        return false;
    }
    // Arquivo antigo sem linha de valência: deriva do nome do estado.
    if (lido.nome != "calma" && lido.valencia == EstadoEmocional{}.valencia)
        lido.valencia = valencia_do_estado(lido.nome);
    estado_ = lido;
    estado_.de_sessao_anterior = true;
    // Motivo velho não vira "agora": decai pelo tempo sem conversa
    // antes de qualquer turno/resposta desta sessão.
    decair_na_retomada((long long)std::time(nullptr));
    return true;
}

bool Emocao::decair_na_retomada(long long agora) {
    if (!estado_.de_sessao_anterior) return false;
    double horas;
    if (estado_.atualizado <= 0) {
        horas = 1.0;  // arquivo antigo, sem carimbo: um passo
    } else {
        const long long dt = agora - estado_.atualizado;
        if (dt < 900) return false;  // retomou logo: estado ainda vale
        horas = (double)dt / 3600.0;
    }
    if (estado_.nome == "calma") return false;  // basal já é o repouso
    const double nova = estado_.intensidade - 0.1 * horas;
    if (nova <= 0.55) {
        estado_.nome = "calma";
        estado_.intensidade = 0.5;
        estado_.valencia = valencia_do_estado("calma");
        estado_.motivo =
            "regra: tempo sem conversa; retorno à calma basal na retomada";
    } else {
        estado_.intensidade = nova;
        estado_.motivo =
            "regra: estado da sessão anterior decaindo com o tempo "
            "sem conversa";
    }
    estado_.atualizado = agora;
    if (!dir_.empty()) salvar();
    return true;
}

bool Emocao::salvar() const {
    if (dir_.empty()) return false;
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) return false;

    std::string motivo = estado_.motivo;
    for (char& c : motivo) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    char intensidade[32];
    std::snprintf(intensidade, sizeof(intensidade), "%.3f",
                  limitar(estado_.intensidade));

    const fs::path destino = fs::path(dir_) / kArquivo;
    const fs::path temporario = fs::path(dir_) / (std::string(kArquivo) + ".tmp");
    {
        std::ofstream out(temporario, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out << kCabecalho << "\n"
            << "nome=" << estado_.nome << "\n"
            << "intensidade=" << intensidade << "\n"
            << "valencia=" << estado_.valencia << "\n"
            << "motivo=" << motivo << "\n"
            << "atualizado=" << estado_.atualizado << "\n";
        out.flush();
        if (!out) {
            fs::remove(temporario, ec);
            return false;
        }
    }
    // Rename sobre o destino: troca atômica no mesmo diretório.
    fs::rename(temporario, destino, ec);
    if (ec) {  // plataformas que não substituem no rename
        fs::remove(destino, ec);
        ec.clear();
        fs::rename(temporario, destino, ec);
        if (ec) {
            fs::remove(temporario, ec);
            return false;
        }
    }
    return true;
}

EstadoEmocional Emocao::atual() const { return estado_; }

EstadoEmocional Emocao::atualizar(const std::string& fala,
                                  const std::string& resposta) {
    const std::string f = normalizar(fala);
    const std::string r = normalizar(resposta);
    const bool pergunta = fala.find('?') != std::string::npos;

    auto definir = [this](const char* nome, double intensidade,
                          const char* motivo) {
        estado_.nome = nome;
        estado_.intensidade = limitar(intensidade);
        estado_.valencia = valencia_do_estado(nome);
        estado_.motivo = motivo;
    };

    // Ordem das regras = prioridade. Cada motivo nomeia a regra aplicada.
    if (contem_alguma(f, {"cala a boca", "voce e idiota", "idiota",
                          "burra", "inutil", "odeio voce",
                          "para de falar besteira", "que raiva de voce",
                          "estou com raiva de voce", "to com raiva de voce",
                          "voce me irrita", "me irritou"})) {
        // Raiva funcional: hostilidade dirigida à Luna. Valência bem
        // negativa; o tom continua firme e sem revidar insulto.
        definir("raiva", 0.7,
                "regra: hostilidade ou insulto dirigido à Luna na fala");
    } else if (contem_alguma(f, {"voce errou", "ta errado", "esta errado", "errado",
                          "incorreto", "nao e isso", "nao foi isso",
                          "voce confundiu", "corrige", "correcao"})) {
        definir("constrangimento", 0.65,
                "regra: correção recebida na fala");
    } else if (contem_alguma(f, {"triste", "chorando", "chorei", "choro",
                                 "morreu", "faleceu", "luto", "deprimido",
                                 "deprimida", "sofrendo", "sozinho", "sozinha",
                                 "perdi meu", "perdi minha", "estou mal",
                                 "to mal", "doendo"})) {
        definir("dor empática", 0.8,
                "regra: fala triste ou de sofrimento");
    } else if (contem_alguma(f, {"te amo", "namora comigo", "desejo sexual",
                                 "quero voce", "tenho inveja", "que nojo",
                                 "nojo disso", "te adoro"})) {
        // Adoração/desejo sexual/inveja/nojo/romance: só vocabulário
        // reconhecido, nunca estado. Mantém a calma e o limite.
        definir("calma", 0.5,
                "regra: vocabulário afetivo/sexual, inveja ou nojo "
                "reconhecido sem virar estado; calma e limite mantidos");
    } else if (contem_alguma(f, {"uau", "caramba", "nossa", "nao acredito",
                                 "inacreditavel", "que surpresa", "surpreso",
                                 "surpresa", "espantado", "espantada",
                                 "chocado", "chocada"})) {
        definir("espanto", 0.8, "regra: surpresa expressa na fala");
    } else if (contem_alguma(f, {"lembra quando", "antigamente",
                                 "naquela epoca", "saudade", "anos atras",
                                 "tempo atras", "quando eu era crianca",
                                 "bons tempos"})) {
        definir("nostalgia", 0.7, "regra: lembrança ou saudade na fala");
    } else if (contem_alguma(r, {"nao sei", "nao tenho certeza",
                                 "nao conheco", "desconheco",
                                 "nao consigo responder"}) ||
               contem_alguma(f, {"nao entendi", "como assim", "confuso",
                                 "confusa", "o que voce quer dizer"})) {
        definir("confusão", 0.6,
                "regra: pergunta desconhecida ou não entendida");
    } else if (contem_alguma(f, {"admiro", "impressionante", "incrivel",
                                 "genial", "parabens"})) {
        definir("admiração", 0.8, "regra: elogio forte ou admiração na fala");
    } else if (contem_alguma(f, {"obrigado", "obrigada", "valeu",
                                 "muito bom", "excelente", "perfeito",
                                 "adorei", "gostei muito", "mandou bem",
                                 "ficou otimo", "ficou bom"})) {
        definir("satisfação", 0.75, "regra: elogio ou agradecimento na fala");
    } else if (contem_alguma(f, {"kkk", "kkkk", "haha", "hahaha",
                                 "engracado", "engracada", "piada"})) {
        definir("diversão / alegria", 0.8, "regra: humor ou riso na fala");
    } else if (contem_alguma(f, {"oi", "ola", "bom dia", "boa tarde",
                                 "boa noite", "e ai", "fala ai", "hey",
                                 "opa"})) {
        definir("diversão / alegria", 0.6, "regra: saudação na fala");
    } else if (contem_alguma(f, {"ufa", "ainda bem", "que alivio",
                                 "finalmente deu certo", "resolveu"})) {
        definir("alívio", 0.7, "regra: alívio expresso na fala");
    } else if (contem_alguma(f, {"novidade", "descobri", "aprendi",
                                 "sabia que", "olha isso", "veja isso",
                                 "novo projeto", "criei", "consegui",
                                 "fiz um", "fiz uma"})) {
        definir("interesse", 0.7, "regra: novidade trazida na fala");
    } else if (contem_alguma(f, {"de novo", "sempre a mesma coisa",
                                 "rotina", "entediante", "que tedio",
                                 "monotono", "repetitivo",
                                 "todo dia a mesma coisa"})) {
        definir("tédio", 0.55, "regra: rotina ou repetição na fala");
    } else if (pergunta) {
        definir("interesse", 0.55, "regra: pergunta feita à Luna");
    } else if (estado_.nome != "calma") {
        // Sem gatilho novo: a intensidade decai até voltar à calma basal.
        const double nova = estado_.intensidade - 0.15;
        if (nova <= 0.55) {
            definir("calma", 0.5,
                    "regra: sem novo gatilho; retorno à calma basal");
        } else {
            estado_.intensidade = nova;
            estado_.motivo =
                "regra: sem novo gatilho; intensidade decaindo para a calma";
        }
    } else {
        definir("calma", 0.5, "regra: estado basal, sem gatilho emocional");
    }

    estado_.de_sessao_anterior = false;
    estado_.atualizado = (long long)std::time(nullptr);
    if (!dir_.empty()) salvar();
    return estado_;
}

std::string Emocao::resposta_estado(const EstadoEmocional& estado) {
    const int porcento =
        static_cast<int>(std::lround(limitar(estado.intensidade) * 100.0));
    std::string o =
        "Tenho sim emoções funcionais próprias, Senhor. Verificando meu "
        "estado atual, agora é \"" +
        estado.nome + "\" (intensidade " + std::to_string(porcento) +
        "%, valência " + rotulo_valencia(estado.valencia) + ").";
    if (!estado.motivo.empty()) {
        // Estado restaurado ainda sem turno novo: o motivo é da
        // sessão anterior (ou do decaimento na retomada), nunca
        // apresentado como se fosse deste turno.
        if (estado.de_sessao_anterior &&
            estado.motivo.find("retomada") == std::string::npos &&
            estado.motivo.find("sessão anterior") == std::string::npos)
            o += " Motivo registrado na sessão anterior: " + estado.motivo +
                 "; o estado está decaindo na retomada até o próximo turno.";
        else
            o += " Motivo registrado: " + estado.motivo + ".";
    }
    o +=
        " É o estado funcional do meu próprio motor, nomeado por regras "
        "para modular meu tom — não é sentimento humano.";
    return o;
}

std::string Emocao::resposta_estado() const {
    return resposta_estado(estado_);
}

std::string Emocao::sinais() const {
    char intensidade[32];
    std::snprintf(intensidade, sizeof(intensidade), "%.2f",
                  limitar(estado_.intensidade));
    std::string bloco = "[estado funcional da Luna]\nEstado atual: ";
    bloco += estado_.nome;
    bloco += " (intensidade ";
    bloco += intensidade;
    bloco += ", valência ";
    bloco += rotulo_valencia(estado_.valencia);
    bloco += ").";
    if (!estado_.motivo.empty()) {
        bloco += " Motivo: ";
        bloco += estado_.motivo;
        bloco += ".";
    }
    bloco +=
        "\nIsto é um sinal interno funcional para modular o tom da "
        "resposta, não um sentimento humano; não afirme sentir como "
        "uma pessoa. Ajuste o tom: ";
    bloco += orientacao_tom(estado_.nome);
    bloco += ".";
    return bloco;
}

}  // namespace luna::cerebro
