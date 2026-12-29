#include "luna/memoria_notas.h"
#include "luna/identidade_modelo.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace luna {
namespace memoria {
namespace fs = std::filesystem;
namespace {

// ---- texto: minusculas sem acento p/ casar padroes e buscar ----
std::string dobrar(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { o += (char)std::tolower(c); ++i; continue; }
        // UTF-8 2 bytes: letras latinas acentuadas comuns em pt-BR.
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            unsigned cp = ((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            char base = 0;
            if (cp >= 0xE0 && cp <= 0xE5) base = 'a';
            else if (cp >= 0xE8 && cp <= 0xEB) base = 'e';
            else if (cp >= 0xEC && cp <= 0xEF) base = 'i';
            else if (cp >= 0xF2 && cp <= 0xF6) base = 'o';
            else if (cp >= 0xF9 && cp <= 0xFC) base = 'u';
            else if (cp == 0xE7) base = 'c';
            else if (cp == 0xF1) base = 'n';
            else if (cp >= 0xC0 && cp <= 0xC5) base = 'a';
            else if (cp >= 0xC8 && cp <= 0xCB) base = 'e';
            else if (cp >= 0xCC && cp <= 0xCF) base = 'i';
            else if (cp >= 0xD2 && cp <= 0xD6) base = 'o';
            else if (cp >= 0xD9 && cp <= 0xDC) base = 'u';
            else if (cp == 0xC7) base = 'c';
            if (base) { o += base; i += 2; continue; }
        }
        o += s[i++];
    }
    return o;
}

std::string aparar(std::string s) {
    while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
    while (!s.empty() && (std::isspace((unsigned char)s.back()) ||
           s.back() == '.' || s.back() == ',' || s.back() == '!' ||
           s.back() == '?')) s.pop_back();
    return s;
}

// Valor depois de um marcador no texto dobrado, cortado na 1a pontuacao
// forte ou conjuncao comum; devolve o trecho do texto ORIGINAL (mesmos
// indices so valem p/ ASCII — acento dobra 2 bytes p/ 1, entao o valor
// sai do texto dobrado mesmo, legivel e sem acento; aceitavel p/ nota).
std::string valor_apos(const std::string& dobrado, const std::string& marcador,
                       size_t max_chars = 60) {
    size_t p = dobrado.find(marcador);
    if (p == std::string::npos) return "";
    std::string resto = dobrado.substr(p + marcador.size());
    size_t corte = resto.find_first_of(".;!?\n");
    if (corte != std::string::npos) resto = resto.substr(0, corte);
    for (const char* conj : {" e eu ", " mas ", " porque ", " que eu "}) {
        size_t c = resto.find(conj);
        if (c != std::string::npos && c > 2) resto = resto.substr(0, c);
    }
    resto = aparar(resto);
    if (resto.size() > max_chars) resto = aparar(resto.substr(0, max_chars));
    return resto;
}

// Nome e curto e a frase continua depois dele ("oi meu nome e marina
// gostaria de saber..."): valor_apos engoliria o resto da frase como
// se fosse nome. Aqui o nome sao 1-3 palavras (nome composto/sobrenome,
// particula de/da/do no meio nao conta), parando em pontuacao, na
// conjuncao "e" e em verbos/palavras que comecam a continuacao.
bool palavra_para_nome(const std::string& w) {
    static const char* paradas[] = {
        "e", "gostaria", "quero", "queria", "preciso", "tenho", "moro",
        "mora", "sou", "estou", "estava", "trabalho", "trabalha",
        "gosto", "adoro", "amo", "odeio", "detesto", "por", "pra",
        "para", "obrigado", "obrigada", "prazer", "tudo", "bem", "oi",
        "ola", "pode", "poderia", "voce", "vc", "me", "te", "ajuda",
        "ajudar", "saber", "conversar", "falar", "vim", "venho",
        "nasci", "faco", "estudo", "atualmente", "hoje", "agora",
        "entao", "mas", "porque", "que", "como", "qual", "quando",
        "onde", "quem", "nao", "sim", "muito", "um", "uma", "o", "a",
        "os", "as", "ao", "aos", "ser", "estar", "ir", "vou", "vai",
        "tambem", "aqui", "ai", "la", "favor", "com", "sem", "sobre",
        "depois", "antes", "sempre", "nunca", "ja", "ainda", "so",
        // Pergunta sobre o dado nao e apresentacao ("meu nome e idade?").
        "idade", "nome", "endereco", "cidade", "trabalho", "profissao",
        "telefone", "email", "aniversario",
        // "sou o/a X" so e nome se X nao for pronome, papel ou
        // adjetivo ("sou o dono", "sou a assistente", "sou o mesmo"
        // nao apresentam ninguem).
        "eu", "ele", "ela", "dono", "dona", "criador", "criadora",
        "assistente", "usuario", "usuaria", "cliente", "autor",
        "autora", "responsavel", "primeiro", "primeira", "segundo",
        "segunda", "mesmo", "mesma", "outro", "outra", "unico",
        "unica", "novo", "nova", "maior", "menor", "melhor", "pior",
        "ultimo", "ultima", "brasileiro", "brasileira",
        "desenvolvedor", "programador",
    };
    for (const char* p : paradas) if (w == p) return true;
    return false;
}

std::string extrair_nome(const std::string& d) {
    // "sou o/a <nome>" e apresentacao comum ("Sou o rafael") e vem
    // DEPOIS dos marcadores explicitos: se a frase traz os dois, o
    // explicito (geralmente mais completo) vence. Sem artigo nao
    // entra ("sou brasileiro/desenvolvedor" nao e nome). Negacao
    // logo antes continua barrada abaixo ("nao sou o rafael").
    static const char* marcadores[] = {
        "meu nome e: ", "meu nome e ", "me chamo ",
        "pode me chamar de ", "me chama de ",
        "sou o ", "sou a ",
    };
    for (const char* m : marcadores) {
        std::string marcador = m;
        for (size_t p = d.find(marcador); p != std::string::npos;
             p = d.find(marcador, p + 1)) {
            // Negacao logo antes nao e apresentacao ("nao me chamo X").
            std::string antes = d.substr(0, p);
            if ((antes.size() >= 4 &&
                 antes.compare(antes.size() - 4, 4, "nao ") == 0) ||
                (antes.size() >= 6 &&
                 antes.compare(antes.size() - 6, 6, "nunca ") == 0))
                continue;
            size_t i = p + marcador.size();
            std::string nome;
            int palavras_nome = 0;
            while (i < d.size() && palavras_nome < 3) {
                while (i < d.size() && d[i] == ' ') ++i;
                // Pontuacao encerra o nome ("marina, gostaria...").
                if (i >= d.size() ||
                    std::string(",.;!?:\n").find(d[i]) != std::string::npos)
                    break;
                size_t j = i;
                while (j < d.size() &&
                       (std::isalpha((unsigned char)d[j]) ||
                        (d[j] == '-' && j > i && j + 1 < d.size() &&
                         std::isalpha((unsigned char)d[j + 1]))))
                    ++j;
                if (j == i) break;  // digito/simbolo: nao e nome
                std::string w = d.substr(i, j - i);
                bool particula = (w == "de" || w == "da" || w == "do" ||
                                  w == "das" || w == "dos");
                if (particula) {
                    // So entra no meio ("maria de lourdes"), nunca
                    // abrindo nem fechando o nome.
                    if (palavras_nome == 0) break;
                    size_t k = j;
                    while (k < d.size() && d[k] == ' ') ++k;
                    size_t l = k;
                    while (l < d.size() &&
                           std::isalpha((unsigned char)d[l])) ++l;
                    std::string prox = d.substr(k, l - k);
                    if (prox.size() < 2 || palavra_para_nome(prox)) break;
                    nome += " " + w;
                    i = j;
                    continue;
                }
                if (w.size() < 2 || palavra_para_nome(w)) break;
                if (!nome.empty()) nome += " ";
                nome += w;
                ++palavras_nome;
                i = j;
            }
            if (palavras_nome > 0) return nome;
        }
    }
    return "";
}

bool valor_valido(const std::string& v) {
    if (v.size() < 2 || v.size() > 60) return false;
    // Recusa restos de pergunta/negacao que nao sao fato.
    static const char* ruins[] = {"o que", "qual", "como", "onde", "quando",
                                  "quem", "porque", "nao sei", "nada"};
    for (const char* r : ruins) if (v.rfind(r, 0) == 0) return false;
    return true;
}

// Tetos do cofre (busca roda a cada turno via sinal_para: nao pode
// ler o cofre inteiro sem limite nem aceitar consulta gigante).
constexpr size_t kMaxNotaBytes = 512 * 1024;    // escrever/ler nota
constexpr size_t kMaxBuscaBytesNota = 256 * 1024;  // por nota na busca
constexpr size_t kMaxBuscaArquivos = 1000;
constexpr size_t kMaxBuscaTermos = 8;
constexpr size_t kMaxListarNotas = 5000;
constexpr size_t kMaxFatosPerfil = 200;
constexpr size_t kMaxTextoTurno = 8000;  // usuario/assistente guardados

// Le no maximo teto bytes (nota editada a mao gigante nao entra
// inteira na RAM; busca/perfil trabalham com o comeco dela).
std::string ler_arquivo(const std::string& path,
                        size_t teto = kMaxBuscaBytesNota) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::string out;
    out.resize(teto);
    f.read(&out[0], (std::streamsize)teto);
    out.resize((size_t)f.gcount());
    return out;
}

bool gravar_arquivo(const std::string& path, const std::string& conteudo) {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f << conteudo;
    return (bool)f;
}

std::vector<std::string> palavras(const std::string& dobrado) {
    std::vector<std::string> out;
    std::string atual;
    for (char c : dobrado) {
        if (std::isalnum((unsigned char)c)) atual += c;
        else { if (atual.size() >= 3) out.push_back(atual); atual.clear(); }
    }
    if (atual.size() >= 3) out.push_back(atual);
    return out;
}

bool categoria_unica(const std::string& c) {
    return c == "nome" || c == "idade" || c == "cidade" || c == "trabalho";
}

// Nome novo e OUTRA pessoa? Mesmo nome, ou um completando o outro
// ("marina" -> "marina silva"), e a mesma pessoa; nome diferente e
// troca de pessoa no perfil unico.
bool troca_de_pessoa(const std::vector<Fato>& atuais,
                     const std::vector<Fato>& novos) {
    std::string nome_novo;
    for (auto& n : novos)
        if (n.categoria == "nome") nome_novo = dobrar(n.valor);
    if (nome_novo.empty()) return false;
    for (auto& f : atuais) {
        if (f.categoria != "nome") continue;
        std::string nome_velho = dobrar(f.valor);
        if (nome_velho == nome_novo) continue;
        auto prefixo = [](const std::string& a, const std::string& b) {
            return a.size() > b.size() && a.compare(0, b.size(), b) == 0 &&
                   a[b.size()] == ' ';
        };
        if (prefixo(nome_novo, nome_velho) ||
            prefixo(nome_velho, nome_novo))
            continue;
        return true;
    }
    return false;
}

// Funde fatos novos nos atuais: categoria unica substitui, multipla
// acumula sem duplicar; teto de fatos (sai o mais velho nao-unico).
// Mesma regra p/ persistir (registrar_turno) e p/ o sinal do turno
// atual (sinal_para_turno) — o sinal nunca mostra o que o perfil
// nao guardaria.
//
// TROCA DE PESSOA (nome novo diferente do guardado): o perfil e
// unico, entao os fatos da pessoa anterior (idade, cidade, gostos,
// projetos...) NAO passam p/ a nova — misturar pessoas e o erro a
// evitar. Limpa os atuais e ficam so os fatos ditos neste turno
// junto do nome novo. Preco honesto: corrigir o nome da MESMA
// pessoa p/ um nome totalmente diferente tambem limpa o perfil
// (as notas de conversa no cofre nao sao apagadas).
void fundir_fatos(std::vector<Fato>& atuais,
                  const std::vector<Fato>& novos) {
    if (troca_de_pessoa(atuais, novos)) atuais.clear();
    for (auto& n : novos) {
        if (categoria_unica(n.categoria))
            atuais.erase(std::remove_if(atuais.begin(), atuais.end(),
                [&](const Fato& f) { return f.categoria == n.categoria; }),
                atuais.end());
        bool ja = false;
        for (auto& f : atuais)
            if (f.categoria == n.categoria && f.valor == n.valor) ja = true;
        if (!ja) atuais.push_back(n);
    }
    while (atuais.size() > kMaxFatosPerfil) {
        auto it = std::find_if(atuais.begin(), atuais.end(),
            [](const Fato& f) { return !categoria_unica(f.categoria); });
        atuais.erase(it != atuais.end() ? it : atuais.begin());
    }
}

// Monta o sinal minimo rotulado. turno_atual >= 0 entra na rota
// (fatos extraidos do turno que esta sendo respondido).
std::string montar_sinal(const std::vector<Fato>& fatos,
                         const std::vector<ResultadoBusca>& notas,
                         std::string& rota, size_t teto_chars,
                         long long turno_atual,
                         const std::string& nome_modelo) {
    if (fatos.empty() && notas.empty()) return "";
    // Sinal CURTO e DIRETO p/ modelo pequeno (Qwen 0.5B): o texto
    // antigo era longo, meta ("o modelo nao salvou isto") e opcional
    // ("use so se ajudar") — o modelo ignorava, inventava ou dizia
    // estar sem acesso a memoria. Agora: nome em destaque na 1a
    // linha, fatos em lista curta e regras imperativas no fim (logo
    // antes da pergunta, onde o modelo pequeno mais presta atencao).
    // A honestidade "quem guarda e o app" fica no cabecalho e na
    // rota rotulada, nao numa explicacao dentro do sinal.
    std::string nome;
    for (auto& f : fatos)
        if (f.categoria == "nome") { nome = f.valor; break; }
    const bool so_nome = fatos.size() == 1 && !nome.empty() &&
                         notas.empty();

    // Papeis explicitos e curtos: o sinal longo/meta fazia o modelo
    // negar memoria ou copiar a descricao do assistente p/ a
    // pessoa. Quem responde e o modelo carregado, pelo proprio
    // nome (Qwen/LFM/...), rodando no Luna — Luna e o motor/
    // projeto, nao o nome dele. Nome da pessoa aqui ja e o do
    // turno atual quando dito agora (sinal_para_turno funde antes).
    std::string cabeca = "[Memória do app]\n";
    cabeca += "Papéis: " + clausula_identidade_modelo(nome_modelo) +
              " (motor/projeto, não seu nome). Quem fala com você é ";
    if (!nome.empty()) cabeca += nome + ", pessoa humana.\n";
    else cabeca += "pessoa humana.\n";

    std::string corpo;
    for (auto& f : fatos) {
        if (f.categoria == "nome") continue;  // ja em destaque acima
        corpo += f.categoria + ": " + f.valor + "; ";
    }
    for (auto& n : notas)
        if (!n.trecho.empty())
            corpo += "Nota [[" + n.titulo + "]]: " + n.trecho + "; ";
    if (!corpo.empty()) corpo += "\n";

    std::string regras;
    if (so_nome)
        regras = "Você só sabe o nome guardado. ";
    regras += "Não confunda a pessoa com você nem com outra pessoa. "
              "Nome dito agora vence o guardado. Use só estes fatos; "
              "o resto, diga que não sabe. Não invente nem diga que "
              "está sem acesso à memória.";

    // Teto corta o CORPO (fatos extras/notas), nunca o nome nem as
    // regras do fim — cortar o fim era o que apagava a instrucao.
    std::string s = cabeca + corpo + regras;
    if (s.size() > teto_chars) {
        size_t orcamento = teto_chars > cabeca.size() + regras.size() + 4
            ? teto_chars - cabeca.size() - regras.size() - 4 : 0;
        std::string corpo_curto = corpo.substr(0, orcamento);
        // Nao partir um caractere UTF-8 no meio.
        while (!corpo_curto.empty() &&
               (unsigned char)corpo_curto.back() >= 0x80 &&
               ((unsigned char)corpo_curto.back() & 0xC0) == 0x80)
            corpo_curto.pop_back();
        if (!corpo_curto.empty() &&
            (unsigned char)corpo_curto.back() >= 0xC0)
            corpo_curto.pop_back();
        s = cabeca + corpo_curto + "...\n" + regras;
        if (s.size() > teto_chars) s = s.substr(0, teto_chars);
    }
    rota = "memoria:app-notas fatos=" + std::to_string(fatos.size()) +
           " notas=" + std::to_string(notas.size());
    if (turno_atual >= 0)
        rota += " turno_atual=" + std::to_string(turno_atual);
    return s;
}

}  // namespace

std::string data_hoje() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    char buf[16];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm);
    return buf;
}

std::string agora_carimbo() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    char buf[24];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &tm);
    return buf;
}

std::vector<Fato> extrair_fatos(const std::string& texto_usuario,
                                const std::string& origem,
                                const std::string& data) {
    std::vector<Fato> out;
    std::string d = " " + dobrar(texto_usuario) + " ";
    auto add = [&](const std::string& cat, std::string valor) {
        valor = aparar(valor);
        if (!valor_valido(valor)) return;
        for (auto& f : out)
            if (f.categoria == cat && f.valor == valor) return;
        out.push_back({cat, valor, origem, data});
    };
    // nome (com ou sem acento: dobrar() ja virou "e" de "é";
    // extrair_nome corta onde a frase continua)
    add("nome", extrair_nome(d));
    // idade: "tenho N anos"
    {
        size_t p = d.find("tenho ");
        while (p != std::string::npos) {
            size_t i = p + 6;
            while (i < d.size() && d[i] == ' ') ++i;
            size_t j = i;
            while (j < d.size() && std::isdigit((unsigned char)d[j])) ++j;
            if (j > i && d.compare(j, 5, " anos") == 0) {
                int idade = std::atoi(d.substr(i, j - i).c_str());
                if (idade >= 3 && idade <= 120)
                    add("idade", std::to_string(idade) + " anos");
                break;
            }
            p = d.find("tenho ", p + 1);
        }
    }
    // cidade
    for (const char* m : {"moro em ", "sou de ", "moro no ", "moro na "}) {
        std::string v = valor_apos(d, m, 40);
        if (!v.empty()) { add("cidade", v); break; }
    }
    // trabalho / o que faz
    if (d.find("sou desenvolvedor") != std::string::npos)
        add("trabalho", "desenvolvedor");
    else if (d.find("sou programador") != std::string::npos)
        add("trabalho", "programador");
    else
        for (const char* m : {"trabalho como ", "trabalho com ",
                              "minha profissao e ", "eu faco ",
                              "eu trabalho "}) {
            std::string v = valor_apos(d, m, 50);
            if (!v.empty()) { add("trabalho", v); break; }
        }
    // gostos (nao_gosto antes p/ nao casar "gosto" dentro da negacao)
    // Espaco antes: sem ele "amo " casa dentro de "me chamo ".
    for (const char* m : {"nao gosto de ", " odeio ", " detesto "}) {
        std::string v = valor_apos(d, m);
        if (!v.empty()) { add("nao_gosto", v); break; }
    }
    if (d.find("nao gosto") == std::string::npos)
        for (const char* m : {"eu gosto de ", "gosto de ", " adoro ", " amo "}) {
            std::string v = valor_apos(d, m);
            if (!v.empty()) { add("gosto", v); break; }
        }
    // projeto
    for (const char* m : {"meu projeto se chama ", "meu projeto e ",
                          "estou construindo ", "estou fazendo um ",
                          "estou fazendo uma ", "meu app se chama "}) {
        std::string v = valor_apos(d, m, 50);
        if (!v.empty()) { add("projeto", v); break; }
    }
    // preferencia
    for (const char* m : {"eu prefiro ", "prefiro ", "sempre respondo ",
                          "me responde sempre ", "responde sempre "}) {
        std::string v = valor_apos(d, m, 50);
        if (!v.empty()) { add("preferencia", v); break; }
    }
    return out;
}

// ---------------------------------------------------------------- Cofre

Cofre::Cofre(std::string dir) : dir_(std::move(dir)) {
    if (dir_.empty()) {
        if (const char* env = std::getenv("LUNA_MEMORIA_DIR"); env && *env)
            dir_ = env;
        else if (const char* home = std::getenv("HOME"); home && *home)
            dir_ = std::string(home) + "/.luna/memoria";
        else
            dir_ = ".luna/memoria";
    }
}

bool Cofre::garantir(std::string& erro) {
    if (!ativo_) return true;
    std::error_code ec;
    fs::create_directories(dir_ + "/Conversas", ec);
    if (ec) { erro = "nao consegui criar o cofre em " + dir_; return false; }
    std::string perfil = dir_ + "/Perfil.md";
    if (!fs::exists(perfil)) {
        std::string conteudo =
            "---\ntipo: perfil\norigem: aplicativo luna (memoria local)\n---\n\n"
            "# Perfil\n\n"
            "O que o aplicativo guardou sobre o usuario, a partir do que "
            "ele mesmo disse. Edite ou apague a vontade — o modelo nao "
            "salva nada, quem guarda e o app.\n\n## Fatos\n\n";
        if (!gravar_arquivo(perfil, conteudo)) {
            erro = "nao consegui criar Perfil.md em " + dir_;
            return false;
        }
    }
    return true;
}

bool Cofre::caminho_seguro(const std::string& rel, std::string& abs) const {
    if (rel.empty() || rel.size() > 200) return false;
    if (rel.find("..") != std::string::npos) return false;
    if (rel.front() == '/' || rel.find('\\') != std::string::npos) return false;
    if (rel.size() < 3 || rel.compare(rel.size() - 3, 3, ".md") != 0)
        return false;
    for (char c : rel)
        if ((unsigned char)c < 0x20) return false;
    abs = dir_ + "/" + rel;
    return true;
}

std::vector<Fato> Cofre::perfil() const {
    std::vector<Fato> out;
    std::string conteudo = ler_arquivo(dir_ + "/Perfil.md");
    std::istringstream linhas(conteudo);
    std::string linha;
    while (std::getline(linhas, linha)) {
        // "- categoria: valor (origem, AAAA-MM-DD)"
        if (linha.rfind("- ", 0) != 0) continue;
        size_t dois = linha.find(": ");
        if (dois == std::string::npos) continue;
        Fato f;
        f.categoria = linha.substr(2, dois - 2);
        std::string resto = linha.substr(dois + 2);
        size_t paren = resto.rfind(" (");
        if (paren != std::string::npos && !resto.empty() && resto.back() == ')') {
            std::string meta = resto.substr(paren + 2, resto.size() - paren - 3);
            size_t virgula = meta.rfind(", ");
            if (virgula != std::string::npos) {
                f.origem = meta.substr(0, virgula);
                f.data = meta.substr(virgula + 2);
            }
            resto = resto.substr(0, paren);
        }
        f.valor = aparar(resto);
        if (!f.categoria.empty() && !f.valor.empty()) out.push_back(f);
    }
    return out;
}

std::vector<Fato> Cofre::registrar_turno(const std::string& usuario,
                                         const std::string& assistente,
                                         const std::string& origem) {
    if (!ativo_ || usuario.empty()) return {};
    std::string erro;
    if (!garantir(erro)) return {};
    // Turno guardado tem teto (prompt gigante nao vira nota gigante
    // nem custo de extracao sem fim).
    std::string usuario_curto = usuario.substr(0, kMaxTextoTurno);
    std::string assistente_curto = assistente.substr(0, kMaxTextoTurno);
    std::vector<Fato> novos =
        extrair_fatos(usuario_curto, origem, data_hoje());

    // Perfil: categoria unica substitui, multipla acumula sem duplicar.
    if (!novos.empty()) {
        std::vector<Fato> atuais = perfil();
        fundir_fatos(atuais, novos);
        std::string conteudo =
            "---\ntipo: perfil\norigem: aplicativo luna (memoria local)\n---\n\n"
            "# Perfil\n\n"
            "O que o aplicativo guardou sobre o usuario, a partir do que "
            "ele mesmo disse. Edite ou apague a vontade — o modelo nao "
            "salva nada, quem guarda e o app.\n\n## Fatos\n\n";
        for (auto& f : atuais)
            conteudo += "- " + f.categoria + ": " + f.valor + " (" +
                        (f.origem.empty() ? origem : f.origem) + ", " +
                        (f.data.empty() ? data_hoje() : f.data) + ")\n";
        conteudo += "\nLiga com: [[Conversas]]\n";
        gravar_arquivo(dir_ + "/Perfil.md", conteudo);
    }

    // Nota da conversa desta sessao (append por turno). Cheia
    // (teto de nota), gira p/ uma nota nova em vez de crescer sem fim.
    if (!nota_conversa_.empty()) {
        std::error_code ec;
        auto tam = fs::file_size(dir_ + "/" + nota_conversa_, ec);
        if (!ec && tam > kMaxNotaBytes) nota_conversa_.clear();
    }
    if (nota_conversa_.empty()) {
        std::string carimbo = agora_carimbo();
        for (char& c : carimbo) if (c == ' ' || c == ':') c = '-';
        nota_conversa_ = "Conversas/" + carimbo + ".md";
        std::error_code ec;
        for (int i = 2; fs::exists(dir_ + "/" + nota_conversa_) &&
                        fs::file_size(dir_ + "/" + nota_conversa_, ec) >
                            kMaxNotaBytes; ++i)
            nota_conversa_ =
                "Conversas/" + carimbo + "-" + std::to_string(i) + ".md";
        // Cabecalho so em nota nova: sessao nova no mesmo minuto
        // continua a nota existente, nao apaga a conversa anterior.
        if (!fs::exists(dir_ + "/" + nota_conversa_))
            gravar_arquivo(dir_ + "/" + nota_conversa_,
                "---\ntipo: conversa\norigem: " + origem + "\ndata: " +
                data_hoje() + "\n---\n\n# Conversa " + agora_carimbo() +
                "\n\nLiga com: [[Perfil]]\n");
    }
    std::string bloco = "\n## " + agora_carimbo() + " (" + origem + ")\n\n"
                        "**Usuario:** " + usuario_curto + "\n";
    if (!assistente_curto.empty())
        bloco += "\n**Assistente:** " + assistente_curto + "\n";
    for (auto& f : novos)
        bloco += "\n> Guardado no [[Perfil]]: " + f.categoria + " = " +
                 f.valor + " (extracao por regra do app)\n";
    std::ofstream f(dir_ + "/" + nota_conversa_, std::ios::binary | std::ios::app);
    if (f) f << bloco;
    return novos;
}

std::vector<ResultadoBusca> Cofre::buscar(const std::string& consulta,
                                          size_t maximo) const {
    std::vector<ResultadoBusca> out;
    if (!ativo_) return out;
    if (maximo > 20) maximo = 20;
    std::set<std::string> termos;
    for (auto& p : palavras(dobrar(consulta.substr(0, 256)))) {
        termos.insert(p);
        if (termos.size() >= kMaxBuscaTermos) break;
    }
    if (termos.empty()) return out;
    std::error_code ec;
    if (!fs::exists(dir_)) return out;
    size_t vistos = 0, entradas = 0;
    for (auto& e : fs::recursive_directory_iterator(dir_, ec)) {
        if (vistos >= kMaxBuscaArquivos || ++entradas > 20000) break;
        if (!e.is_regular_file() || e.path().extension() != ".md") continue;
        ++vistos;
        std::string rel = fs::relative(e.path(), dir_, ec).string();
        std::string conteudo =
            ler_arquivo(e.path().string(), kMaxBuscaBytesNota);
        std::string dobrado = dobrar(conteudo);
        int pontos = 0;
        for (auto& t : termos) {
            size_t p = 0;
            while ((p = dobrado.find(t, p)) != std::string::npos) {
                ++pontos; p += t.size();
                if (pontos >= 50) break;
            }
            if (pontos >= 50) break;
            if (dobrar(rel).find(t) != std::string::npos) pontos += 3;
        }
        if (pontos == 0) continue;
        // Trecho: primeira linha com algum termo.
        std::string trecho;
        std::istringstream linhas(conteudo);
        std::string linha;
        while (std::getline(linhas, linha)) {
            std::string dl = dobrar(linha);
            bool tem = false;
            for (auto& t : termos) if (dl.find(t) != std::string::npos) tem = true;
            if (tem && linha.size() > 3) { trecho = aparar(linha); break; }
        }
        if (trecho.size() > 160) trecho = trecho.substr(0, 160) + "...";
        std::string titulo = e.path().stem().string();
        out.push_back({rel, titulo, trecho, pontos});
    }
    std::sort(out.begin(), out.end(),
              [](const ResultadoBusca& a, const ResultadoBusca& b) {
                  return a.pontos > b.pontos;
              });
    if (out.size() > maximo) out.resize(maximo);
    return out;
}

std::string Cofre::sinal_para(const std::string& pergunta, std::string& rota,
                              size_t teto_chars,
                              const std::string& nome_modelo) const {
    rota.clear();
    if (!ativo_) return "";
    std::vector<Fato> fatos = perfil();
    std::vector<ResultadoBusca> notas = buscar(pergunta, 3);
    // A nota da conversa atual e o Perfil ja entram pelos fatos.
    notas.erase(std::remove_if(notas.begin(), notas.end(),
        [&](const ResultadoBusca& n) {
            return n.caminho == "Perfil.md" || n.caminho == nota_conversa_;
        }), notas.end());
    return montar_sinal(fatos, notas, rota, teto_chars, -1, nome_modelo);
}

std::string Cofre::sinal_para_turno(const std::string& pergunta,
                                    const std::string& origem,
                                    std::string& rota,
                                    size_t teto_chars,
                                    const std::string& nome_modelo) const {
    rota.clear();
    if (!ativo_) return "";
    // Extrai ANTES de responder: o fato dito agora (ex: o nome) ja
    // entra no sinal deste turno, nao so no proximo. Nao persiste:
    // registrar_turno grava depois da resposta, com a mesma fusao.
    std::vector<Fato> novos = extrair_fatos(
        pergunta.substr(0, kMaxTextoTurno), origem, data_hoje());
    std::vector<Fato> fatos = perfil();
    // Troca de pessoa neste turno: nota antiga do cofre pode ser da
    // pessoa anterior, entao nao entra no sinal deste turno.
    bool trocou = troca_de_pessoa(fatos, novos);
    fundir_fatos(fatos, novos);
    // Fato do turno atual na frente: o teto do sinal corta o fim, e
    // o que o usuario acabou de dizer nao pode ser o cortado.
    std::stable_partition(fatos.begin(), fatos.end(),
        [&](const Fato& f) {
            for (auto& n : novos)
                if (f.categoria == n.categoria && f.valor == n.valor)
                    return true;
            return false;
        });
    std::vector<ResultadoBusca> notas =
        trocou ? std::vector<ResultadoBusca>{} : buscar(pergunta, 3);
    notas.erase(std::remove_if(notas.begin(), notas.end(),
        [&](const ResultadoBusca& n) {
            return n.caminho == "Perfil.md" || n.caminho == nota_conversa_;
        }), notas.end());
    return montar_sinal(fatos, notas, rota, teto_chars,
                        (long long)novos.size(), nome_modelo);
}

std::vector<NotaInfo> Cofre::listar() const {
    std::vector<NotaInfo> out;
    std::error_code ec;
    if (!fs::exists(dir_)) return out;
    size_t entradas = 0;
    for (auto& e : fs::recursive_directory_iterator(dir_, ec)) {
        if (out.size() >= kMaxListarNotas || ++entradas > 20000) break;
        if (!e.is_regular_file() || e.path().extension() != ".md") continue;
        NotaInfo n;
        n.caminho = fs::relative(e.path(), dir_, ec).string();
        n.titulo = e.path().stem().string();
        n.tamanho = (long long)e.file_size(ec);
        auto mt = e.last_write_time(ec);
        n.modificada_em = (long long)std::chrono::duration_cast<
            std::chrono::seconds>(mt.time_since_epoch()).count();
        out.push_back(n);
    }
    std::sort(out.begin(), out.end(),
              [](const NotaInfo& a, const NotaInfo& b) {
                  return a.caminho < b.caminho;
              });
    return out;
}

bool Cofre::ler(const std::string& rel, std::string& conteudo,
                std::string& erro) const {
    std::string abs;
    if (!caminho_seguro(rel, abs)) { erro = "caminho invalido (so .md dentro do cofre)"; return false; }
    if (!fs::exists(abs)) { erro = "nota nao encontrada: " + rel; return false; }
    std::error_code ec;
    auto tam = fs::file_size(abs, ec);
    if (!ec && tam > kMaxNotaBytes) {
        erro = "nota grande demais (max 512 KiB): " + rel;
        return false;
    }
    conteudo = ler_arquivo(abs, kMaxNotaBytes);
    return true;
}

bool Cofre::escrever(const std::string& rel, const std::string& conteudo,
                     std::string& erro) {
    std::string abs;
    if (!caminho_seguro(rel, abs)) { erro = "caminho invalido (so .md dentro do cofre)"; return false; }
    if (conteudo.size() > kMaxNotaBytes) { erro = "nota grande demais (max 512 KiB)"; return false; }
    if (!gravar_arquivo(abs, conteudo)) { erro = "nao consegui gravar " + rel; return false; }
    return true;
}

bool Cofre::apagar(const std::string& rel, std::string& erro) {
    std::string abs;
    if (!caminho_seguro(rel, abs)) { erro = "caminho invalido (so .md dentro do cofre)"; return false; }
    std::error_code ec;
    if (!fs::remove(abs, ec)) { erro = "nota nao encontrada: " + rel; return false; }
    if (rel == nota_conversa_) nota_conversa_.clear();
    return true;
}

}  // namespace memoria
}  // namespace luna
