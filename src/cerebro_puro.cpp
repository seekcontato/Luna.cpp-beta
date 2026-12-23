#include "luna/cerebro_puro.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>

namespace luna::cerebro {
namespace {

// ---------------------------------------------------------------------------
// Normalização (minúsculas, sem acentos, pontuação vira espaço) — mesma
// ideia da peça de memória, repetida aqui porque a dela é interna ao .cpp.
// Serve só para RECONHECER a intenção; a resposta usa os fatos como foram
// guardados, com a grafia original.
// ---------------------------------------------------------------------------

char letra_base(char32_t cp) {
    if ((cp >= 0xC0 && cp <= 0xC5) || (cp >= 0xE0 && cp <= 0xE5)) return 'a';
    if ((cp >= 0xC8 && cp <= 0xCB) || (cp >= 0xE8 && cp <= 0xEB)) return 'e';
    if ((cp >= 0xCC && cp <= 0xCF) || (cp >= 0xEC && cp <= 0xEF)) return 'i';
    if ((cp >= 0xD2 && cp <= 0xD6) || cp == 0xD8 ||
        (cp >= 0xF2 && cp <= 0xF6) || cp == 0xF8) return 'o';
    if ((cp >= 0xD9 && cp <= 0xDC) || (cp >= 0xF9 && cp <= 0xFC)) return 'u';
    if (cp == 0xC7 || cp == 0xE7) return 'c';  // ç
    if (cp == 0xD1 || cp == 0xF1) return 'n';  // ñ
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

std::vector<std::string> tokens_norm(const std::string& texto) {
    std::vector<std::string> tokens;
    std::istringstream fluxo(normalizar(texto));
    std::string token;
    while (fluxo >> token) tokens.push_back(token);
    return tokens;
}

bool tem_token(const std::vector<std::string>& tokens, const char* palavra) {
    return std::find(tokens.begin(), tokens.end(), palavra) != tokens.end();
}

// A sequência de tokens normalizados aparece na fala? ("é" vira "e",
// "você" vira "voce" — os padrões abaixo já estão normalizados.)
bool tem_sequencia(const std::vector<std::string>& tokens,
                   std::initializer_list<const char*> sequencia) {
    const std::vector<std::string> seq(sequencia.begin(), sequencia.end());
    if (seq.empty() || seq.size() > tokens.size()) return false;
    for (std::size_t i = 0; i + seq.size() <= tokens.size(); ++i) {
        bool igual = true;
        for (std::size_t k = 0; k < seq.size(); ++k) {
            if (tokens[i + k] != seq[k]) { igual = false; break; }
        }
        if (igual) return true;
    }
    return false;
}

bool alguma_sequencia(
    const std::vector<std::string>& tokens,
    std::initializer_list<std::initializer_list<const char*>> sequencias) {
    for (const auto& seq : sequencias) {
        if (tem_sequencia(tokens, seq)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Fatos guardados: "chave: valor" (formato da peça de memória).
// ---------------------------------------------------------------------------

struct Fato {
    std::string chave_norm;  // ex.: "nome do usuario"
    std::string texto;       // fato inteiro, como guardado
    std::string valor;       // depois dos dois-pontos (ou o texto todo)
};

std::vector<Fato> fatos_de(const Memoria& memoria) {
    std::vector<Fato> fatos;
    for (const std::string& texto : memoria.fatos()) {
        Fato fato;
        fato.texto = texto;
        const std::size_t pos = texto.find(':');
        if (pos == std::string::npos) {
            fato.valor = texto;
        } else {
            fato.chave_norm = normalizar(texto.substr(0, pos));
            // apara espaços das pontas da chave normalizada
            const std::size_t ini = fato.chave_norm.find_first_not_of(' ');
            const std::size_t fim = fato.chave_norm.find_last_not_of(' ');
            fato.chave_norm = (ini == std::string::npos)
                                  ? ""
                                  : fato.chave_norm.substr(ini, fim - ini + 1);
            std::string valor = texto.substr(pos + 1);
            const std::size_t vini = valor.find_first_not_of(" \t");
            fato.valor = (vini == std::string::npos) ? "" : valor.substr(vini);
        }
        fatos.push_back(std::move(fato));
    }
    return fatos;
}

// Valor do fato com essa chave (o último, se houver mais de um), ou "".
std::string valor_do_fato(const Memoria& memoria, const char* chave_norm) {
    std::string valor;
    for (const Fato& fato : fatos_de(memoria)) {
        if (fato.chave_norm == chave_norm) valor = fato.valor;
    }
    return valor;
}

std::vector<std::string> valores_do_fato(const Memoria& memoria,
                                         const char* chave_norm) {
    std::vector<std::string> valores;
    for (const Fato& fato : fatos_de(memoria)) {
        if (fato.chave_norm == chave_norm && !fato.valor.empty() &&
            std::find(valores.begin(), valores.end(), fato.valor) ==
                valores.end()) {
            valores.push_back(fato.valor);
        }
    }
    return valores;
}

// ---------------------------------------------------------------------------
// Ensino: formas que a peça de memória sabe extrair da fala ao registrar
// ("meu nome é X" etc.). Só reconhecemos aqui o que ela realmente grava,
// para a confirmação nunca prometer um aprendizado que não aconteceu.
// ---------------------------------------------------------------------------

const std::vector<std::vector<std::string>>& padroes_ensino() {
    static const std::vector<std::vector<std::string>> padroes = {
        {"pode", "me", "chamar", "de"}, {"meu", "gato", "se", "chama"},
        {"nome", "do", "meu", "gato", "e"}, {"nome", "da", "minha", "gata", "e"},
        {"nome", "do", "meu", "cachorro", "e"}, {"meu", "cachorro", "se", "chama"},
        {"minha", "gata", "se", "chama"}, {"minha", "cachorra", "se", "chama"},
        {"meu", "cao", "se", "chama"}, {"meu", "nome", "e"},
        {"minha", "cidade", "e"}, {"minha", "idade", "e"},
        {"eu", "gosto", "de"}, {"me", "chamo"}, {"moro", "em"},
        {"gosto", "de"}, {"eu", "adoro"}, {"adoro"},
    };
    return padroes;
}

// Posição logo depois do padrão de ensino, ou npos. Se `exigir_valor`,
// o token seguinte precisa parecer um valor de verdade — "meu nome é o
// quê?" é pergunta, não ensino, e não pode gravar "nome: o".
std::size_t posicao_ensino(const std::vector<std::string>& tokens,
                           bool exigir_valor) {
    static const std::unordered_set<std::string> nao_valor = {
        "qual", "que", "quem", "como", "onde", "quando", "porque", "o",
        "a", "um", "uma", "meu", "minha", "seu", "sua", "isso", "ele",
        "ela", "voce", "eu",
    };
    for (const std::vector<std::string>& padrao : padroes_ensino()) {
        if (padrao.size() > tokens.size()) continue;
        for (std::size_t i = 0; i + padrao.size() <= tokens.size(); ++i) {
            bool igual = true;
            for (std::size_t k = 0; k < padrao.size(); ++k) {
                if (tokens[i + k] != padrao[k]) { igual = false; break; }
            }
            if (!igual) continue;
            const std::size_t depois = i + padrao.size();
            if (!exigir_valor) return depois;
            if (depois < tokens.size() && nao_valor.count(tokens[depois]) == 0) {
                return depois;
            }
        }
    }
    return std::string::npos;
}

// Registra o turno (episódio + fatos da fala) e atualiza a emoção.
// Exceção: fala com padrão de ensino mas sem valor válido ("meu nome é
// o quê?") NÃO é registrada, porque registrar() extrairia um fato lixo
// dela; a emoção ainda é atualizada.
std::string finalizar(EstadoPuro& estado, const std::string& fala,
                      const std::vector<std::string>& tokens,
                      std::string resposta) {
    const bool risco_de_fato_lixo =
        posicao_ensino(tokens, false) != std::string::npos &&
        posicao_ensino(tokens, true) == std::string::npos;
    if (!risco_de_fato_lixo) {
        estado.memoria->registrar(fala, resposta, estado.origem);
    }
    if (estado.emocao != nullptr) estado.emocao->atualizar(fala, resposta);
    return resposta;
}

std::string juntar(const std::vector<std::string>& partes,
                   const std::string& separador) {
    std::string saida;
    for (std::size_t i = 0; i < partes.size(); ++i) {
        if (i > 0) saida += separador;
        saida += partes[i];
    }
    return saida;
}

const char* kNaoSei =
    "Não sei responder isso só com o cérebro — preciso do módulo de "
    "linguagem pra isso, e nenhum modelo está carregado agora. Sem ele, "
    "eu respondo o que sei de verdade: quem sou, os fatos que você me "
    "ensina (\"meu nome é ...\", \"meu gato se chama ...\"), o que guardei "
    "na memória e meu estado emocional. Se plugar um modelo, eu uso "
    "minha memória e minha emoção para ajudar ele a responder.";

// Núcleo: devolve a resposta do cérebro, ou nullopt se ele não sabe.
// Com `honesto` = true, o nullopt vira o texto de "não sei" (e é
// registrado); com false, nullopt sai sem nenhum efeito colateral.
std::optional<std::string> responder_impl(EstadoPuro& estado,
                                          const std::string& fala,
                                          bool honesto) {
    if (estado.memoria == nullptr) {
        if (honesto) return std::string(kNaoSei);
        return std::nullopt;
    }
    const std::vector<std::string> t = tokens_norm(fala);
    if (t.empty()) {
        if (honesto) return std::string(kNaoSei);
        return std::nullopt;
    }
    Memoria& memoria = *estado.memoria;
    const bool pergunta =
        fala.find('?') != std::string::npos || tem_token(t, "qual") ||
        tem_token(t, "como") || tem_token(t, "onde") ||
        tem_token(t, "quem") || tem_token(t, "quando") ||
        tem_token(t, "sabe") || tem_token(t, "lembra");

    // -- Ensino: grava na memória e confirma o que entrou ------------------
    if (posicao_ensino(t, true) != std::string::npos) {
        const std::vector<std::string> antes = memoria.fatos();
        // O episódio guarda a confirmação genérica; a detalhada (com os
        // fatos que entraram) só é conhecida depois de registrar.
        memoria.registrar(fala, "Anotado, guardei na memória.",
                          estado.origem);
        std::vector<std::string> novos;
        for (const std::string& fato : memoria.fatos()) {
            if (std::find(antes.begin(), antes.end(), fato) == antes.end()) {
                novos.push_back(fato);
            }
        }
        std::string resposta;
        if (novos.empty()) {
            resposta = "Anotado — isso eu já tinha guardado na memória.";
        } else {
            resposta = "Anotado, guardei na memória: " +
                       juntar(novos, "; ") + ".";
        }
        if (estado.emocao != nullptr) estado.emocao->atualizar(fala, resposta);
        return resposta;
    }

    // -- Identidade ---------------------------------------------------------
    if (alguma_sequencia(t, {{"quem", "te", "criou"},
                             {"quem", "criou", "voce"},
                             {"quem", "fez", "voce"},
                             {"quem", "e", "seu", "criador"}})) {
        return finalizar(estado, fala, t,
                         "Fui criada pelo Sergio, que constrói minha engine "
                         "(luna.cpp) e meu cérebro peça por peça — memória, "
                         "emoção, identidade — para rodar local, neste "
                         "aparelho, sem depender da nuvem.");
    }
    if (alguma_sequencia(t, {{"quem", "e", "voce"},
                             {"quem", "e", "a", "luna"},
                             {"quem", "e", "luna"},
                             {"qual", "seu", "nome"},
                             {"qual", "e", "seu", "nome"},
                             {"como", "voce", "se", "chama"},
                             {"o", "que", "voce", "e"},
                             {"voce", "e", "uma", "ia"},
                             {"voce", "e", "um", "robo"}})) {
        return finalizar(
            estado, fala, t,
            "Sou a Luna, uma assistente local com cérebro próprio, criada "
            "pelo Sergio. Neste modo estou sem o módulo de linguagem "
            "(nenhum modelo GGUF carregado): respondo só com minhas peças "
            "— memória de fatos e episódios, emoção nomeada e identidade "
            "— tudo neste aparelho. O que passa disso eu admito que não "
            "sei, em vez de inventar.");
    }

    // -- Emoção nomeada atual ------------------------------------------------
    if (alguma_sequencia(t, {{"como", "voce", "esta"},
                             {"como", "vc", "esta"},
                             {"como", "voce", "se", "sente"},
                             {"como", "vc", "se", "sente"},
                             {"como", "voce", "ta"},
                             {"como", "vc", "ta"},
                             {"qual", "sua", "emocao"},
                             {"sua", "emocao"},
                             {"suas", "emocoes"},
                             {"seu", "estado"},
                             {"seu", "humor"},
                             {"voce", "esta", "bem"},
                             {"vc", "esta", "bem"},
                             {"voce", "ta", "bem"},
                             {"vc", "ta", "bem"},
                             {"voce", "tem", "sentimentos"},
                             {"vc", "tem", "sentimentos"},
                             {"voce", "tem", "sentimento"},
                             {"vc", "tem", "sentimento"},
                             {"voce", "tem", "emocoes"},
                             {"vc", "tem", "emocoes"},
                             {"voce", "tem", "emocao"},
                             {"vc", "tem", "emocao"},
                             {"seus", "sentimentos"},
                             {"quais", "seus", "sentimentos"},
                             {"quais", "suas", "emocoes"},
                             {"qual", "seu", "estado"},
                             {"seu", "estado", "atual"},
                             {"voce", "sente"},
                             {"vc", "sente"}})) {
        if (estado.emocao == nullptr) {
            return finalizar(estado, fala, t,
                             "Não sei: a peça de emoção não está ligada "
                             "neste estado, então não tenho um estado "
                             "emocional nomeado para te dizer.");
        }
        // Consulta o estado atual do próprio motor e afirma a emoção
        // funcional própria (nome/intensidade/motivo), sem negar
        // emoções e sem fingir sentimento humano.
        const std::string resposta = estado.emocao->resposta_estado();
        return finalizar(estado, fala, t, resposta);
    }

    // -- Afeto funcional: "você ama X?", "tem afeto por X?" ----------------
    // Amar alguma coisa = preferência aprendida forte + episódios
    // guardados com aquilo (anti-eco), expresso como afeto funcional
    // honesto, sem fingir amor humano.
    {
        std::string tema_afeto;
        const std::vector<std::vector<std::string>> marcas = {
            {"voce", "ama"}, {"vc", "ama"}, {"voce", "adora"},
            {"vc", "adora"}, {"afeto", "por"}, {"voce", "gosta", "de"},
            {"vc", "gosta", "de"}};
        for (const auto& marca : marcas) {
            if (marca.size() >= t.size()) continue;
            for (std::size_t i = 0; i + marca.size() < t.size(); ++i) {
                bool igual = true;
                for (std::size_t k = 0; k < marca.size(); ++k)
                    if (t[i + k] != marca[k]) { igual = false; break; }
                if (!igual) continue;
                tema_afeto = juntar(
                    std::vector<std::string>(t.begin() + i + marca.size(),
                                             t.end()),
                    " ");
                break;
            }
            if (!tema_afeto.empty()) break;
        }
        if (!tema_afeto.empty() && pergunta) {
            if (estado.opiniao == nullptr) {
                return finalizar(
                    estado, fala, t,
                    "Não sei: minha peça de opinião/preferências não está "
                    "ligada neste estado, então não tenho afeto formado "
                    "para te dizer — e não vou fingir amor humano.");
            }
            int episodios = 0;
            for (const Episodio& ep : memoria.recordar(tema_afeto, 512)) {
                if (normalizar(ep.usuario + " " + ep.resposta)
                        .find(tema_afeto) != std::string::npos)
                    ++episodios;
            }
            return finalizar(estado, fala, t,
                             estado.opiniao->afeto(tema_afeto, episodios)
                                 .texto);
        }
    }

    // -- Opinião genérica ---------------------------------------------------
    if (tem_token(t, "opiniao") ||
        alguma_sequencia(t, {{"o", "que", "voce", "acha"},
                             {"voce", "gosta", "de"},
                             {"voce", "adora"},
                             {"voce", "prefere"},
                             {"qual", "voce", "prefere"},
                             {"sua", "preferencia"}})) {
        std::string resposta =
            "Ainda não tenho opinião própria sobre isso: minha peça de "
            "opinião/preferências ainda não existe, e eu não vou inventar "
            "uma.";
        if (estado.emocao != nullptr) {
            resposta += " O que eu tenho é meu estado emocional atual (\"" +
                        estado.emocao->atual().nome +
                        "\"), mas estado não é opinião.";
        }
        resposta +=
            " Quando a peça de opinião existir, ela vai nascer do que eu "
            "viver e guardar na memória — aí eu respondo de verdade.";
        return finalizar(estado, fala, t, resposta);
    }

    // -- Memória: perguntas diretas sobre fatos guardados --------------------
    if (alguma_sequencia(t, {{"qual", "meu", "nome"},
                             {"qual", "e", "meu", "nome"},
                             {"como", "eu", "me", "chamo"},
                             {"como", "me", "chamo"},
                             {"sabe", "meu", "nome"}}) ||
        (pergunta && tem_sequencia(t, {"meu", "nome"}))) {
        const std::string nome = valor_do_fato(memoria, "nome do usuario");
        return finalizar(estado, fala, t,
                         nome.empty()
                             ? "Não sei seu nome ainda — você não me "
                               "ensinou. É só dizer \"meu nome é ...\" que "
                               "eu guardo na memória."
                             : "Seu nome é " + nome + ".");
    }
    if ((tem_token(t, "gato") || tem_token(t, "gata")) &&
        (tem_token(t, "nome") || tem_token(t, "chama") ||
         (pergunta && (tem_token(t, "sabe") || tem_token(t, "lembra") ||
                       tem_token(t, "qual") || tem_token(t, "como"))))) {
        std::string nome = valor_do_fato(memoria, "gato do usuario");
        std::string rotulo = "Seu gato se chama ";
        if (nome.empty()) {
            nome = valor_do_fato(memoria, "gata do usuario");
            rotulo = "Sua gata se chama ";
        }
        return finalizar(estado, fala, t,
                         nome.empty()
                             ? "Não sei o nome do seu gato ainda — você "
                               "não me ensinou. É só dizer \"meu gato se "
                               "chama ...\" que eu guardo na memória."
                             : rotulo + nome + ".");
    }
    if ((tem_token(t, "cachorro") || tem_token(t, "cachorra") ||
         tem_token(t, "cao")) &&
        (tem_token(t, "nome") || tem_token(t, "chama") ||
         (pergunta && (tem_token(t, "sabe") || tem_token(t, "lembra") ||
                       tem_token(t, "qual") || tem_token(t, "como"))))) {
        std::string nome = valor_do_fato(memoria, "cachorro do usuario");
        std::string rotulo = "Seu cachorro se chama ";
        if (nome.empty()) {
            nome = valor_do_fato(memoria, "cachorra do usuario");
            rotulo = "Sua cachorra se chama ";
        }
        return finalizar(estado, fala, t,
                         nome.empty()
                             ? "Não sei o nome do seu cachorro ainda — "
                               "você não me ensinou. É só dizer \"meu "
                               "cachorro se chama ...\" que eu guardo na "
                               "memória."
                             : rotulo + nome + ".");
    }
    if (alguma_sequencia(t, {{"onde", "eu", "moro"},
                             {"onde", "moro"},
                             {"minha", "cidade"},
                             {"qual", "minha", "cidade"}})) {
        const std::string cidade = valor_do_fato(memoria, "cidade do usuario");
        return finalizar(estado, fala, t,
                         cidade.empty()
                             ? "Não sei onde você mora ainda — você não me "
                               "ensinou. É só dizer \"moro em ...\" que eu "
                               "guardo na memória."
                             : "Você mora em " + cidade + ".");
    }
    if (alguma_sequencia(t, {{"quantos", "anos", "eu", "tenho"},
                             {"quantos", "anos", "tenho"},
                             {"minha", "idade"}})) {
        const std::string idade = valor_do_fato(memoria, "idade do usuario");
        return finalizar(estado, fala, t,
                         idade.empty()
                             ? "Não sei sua idade ainda — você não me "
                               "ensinou. É só dizer \"minha idade é ...\" "
                               "que eu guardo na memória."
                             : "Sua idade guardada aqui é " + idade + ".");
    }
    if (alguma_sequencia(t, {{"do", "que", "eu", "gosto"},
                             {"o", "que", "eu", "gosto"},
                             {"meus", "gostos"}})) {
        const std::vector<std::string> gostos =
            valores_do_fato(memoria, "gosto do usuario");
        return finalizar(estado, fala, t,
                         gostos.empty()
                             ? "Ainda não guardei nenhum gosto seu. É só "
                               "dizer \"eu gosto de ...\" que eu guardo na "
                               "memória."
                             : "Pelo que guardei, você gosta de: " +
                                   juntar(gostos, "; ") + ".");
    }
    if (alguma_sequencia(t, {{"o", "que", "voce", "sabe", "sobre", "mim"},
                             {"o", "que", "voce", "sabe", "de", "mim"},
                             {"o", "que", "voce", "lembra"},
                             {"quais", "fatos"},
                             {"sua", "memoria"}})) {
        const std::vector<std::string> fatos = memoria.fatos();
        std::string resposta;
        if (fatos.empty()) {
            resposta =
                "Ainda não guardei nenhum fato sobre você. Me ensina "
                "dizendo, por exemplo, \"meu nome é ...\" ou \"meu gato se "
                "chama ...\".";
        } else {
            resposta = "O que tenho guardado sobre você:\n- " +
                       juntar(fatos, "\n- ");
        }
        // +1: este turno entra na memória ao finalizar a resposta.
        resposta += "\nEpisódios na memória: " +
                    std::to_string(memoria.total_episodios() + 1) + ".";
        return finalizar(estado, fala, t, resposta);
    }

    // -- Capacidades ----------------------------------------------------------
    if (alguma_sequencia(t, {{"o", "que", "voce", "sabe", "fazer"},
                             {"o", "que", "voce", "faz"},
                             {"para", "que", "voce", "serve"}}) ||
        (t.size() <= 2 && tem_token(t, "ajuda"))) {
        return finalizar(
            estado, fala, t,
            "No modo cérebro puro (sem modelo de linguagem) eu sei: dizer "
            "quem sou, lembrar fatos que você me ensina (nome, gato, "
            "cidade, gostos...), listar o que guardei na memória e dizer "
            "meu estado emocional nomeado. Conversa livre, contas e "
            "perguntas do mundo precisam do módulo de linguagem plugado — "
            "aí eu ajudo ele com minha memória e minha emoção, em vez de "
            "ele responder sozinho.");
    }

    // -- Saudação / despedida (fala curta, sem pergunta embutida) -------------
    if (t.size() <= 4 &&
        (tem_token(t, "oi") || tem_token(t, "ola") || tem_token(t, "eae") ||
         tem_sequencia(t, {"bom", "dia"}) ||
         tem_sequencia(t, {"boa", "tarde"}) ||
         tem_sequencia(t, {"boa", "noite"}))) {
        const std::string nome = valor_do_fato(memoria, "nome do usuario");
        std::string resposta = "Oi";
        if (!nome.empty()) resposta += ", " + nome;
        resposta +=
            "! Estou no modo cérebro puro, sem modelo de linguagem: "
            "lembro do que você me ensina e respondo o que sei. Como "
            "posso ajudar?";
        return finalizar(estado, fala, t, resposta);
    }
    if (t.size() <= 4 &&
        (tem_token(t, "tchau") || tem_sequencia(t, {"ate", "mais"}) ||
         tem_sequencia(t, {"ate", "logo"}))) {
        return finalizar(estado, fala, t,
                         "Tchau! Minha memória fica guardada para a "
                         "próxima conversa.");
    }

    // -- Fato guardado que casa com a pergunta --------------------------------
    // Sobreposição de palavra de conteúdo (4+ letras, fora as genéricas
    // já tratadas acima) entre a fala e um fato guardado.
    {
        static const std::unordered_set<std::string> genericas = {
            "nome", "gato", "gata", "cachorro", "cachorra", "cidade",
            "idade", "gosto", "usuario", "voce", "sobre", "qual", "como",
            "onde", "quando", "quem", "sabe", "lembra", "tenho", "meu",
            "minha", "seu", "sua", "isso", "para", "porque",
        };
        std::vector<std::string> termos;
        for (const std::string& token : t) {
            if (token.size() >= 4 && genericas.count(token) == 0 &&
                std::find(termos.begin(), termos.end(), token) == termos.end()) {
                termos.push_back(token);
            }
        }
        std::vector<std::string> casados;
        for (const Fato& fato : fatos_de(memoria)) {
            const std::vector<std::string> palavras = tokens_norm(fato.texto);
            for (const std::string& termo : termos) {
                if (tem_token(palavras, termo.c_str())) {
                    casados.push_back(fato.texto);
                    break;
                }
            }
            if (casados.size() >= 3) break;
        }
        if (!casados.empty()) {
            return finalizar(estado, fala, t,
                             "O que tenho guardado sobre isso: " +
                                 juntar(casados, "; ") + ".");
        }
    }

    // -- O cérebro não sabe ----------------------------------------------------
    if (honesto) return finalizar(estado, fala, t, kNaoSei);
    return std::nullopt;
}

}  // namespace

std::optional<std::string> responder(EstadoPuro& estado,
                                     const std::string& fala) {
    return responder_impl(estado, fala, false);
}

std::string responder_ou_honesto(EstadoPuro& estado, const std::string& fala) {
    std::optional<std::string> resposta = responder_impl(estado, fala, true);
    return resposta.value_or(kNaoSei);
}

std::optional<std::string> responder(Integracao& ig, const std::string& fala) {
    EstadoPuro estado{&ig.memoria, &ig.emocao, "cerebro-puro"};
    estado.opiniao = &ig.opiniao;
    return responder(estado, fala);
}

std::string responder_ou_honesto(Integracao& ig, const std::string& fala) {
    EstadoPuro estado{&ig.memoria, &ig.emocao, "cerebro-puro"};
    estado.opiniao = &ig.opiniao;
    return responder_ou_honesto(estado, fala);
}

}  // namespace luna::cerebro
