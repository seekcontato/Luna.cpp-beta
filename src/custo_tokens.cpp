#include "luna/custo_tokens.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace luna {
namespace {

constexpr const char* kCabecalho = "luna-custo-tokens v1";
constexpr const char* kArquivo = "custo.txt";

// Preço válido: finito e não negativo; qualquer outra coisa vira 0.
double preco_valido(double v) {
    if (!std::isfinite(v) || v < 0) return 0;
    return v;
}

long long contagem_valida(long long v) { return v < 0 ? 0 : v; }

std::string nome_modelo(const std::string& modelo) {
    return modelo.empty() ? "(sem nome)" : modelo;
}

// ------------------------------------------------------------------
// Formatação pt-BR
// ------------------------------------------------------------------

// Agrupa a parte inteira de mil em mil com '.', ex.: 1234567 ->
// "1.234.567".
std::string agrupar_milhar(std::string digitos) {
    std::string saida;
    int grupo = 0;
    for (size_t i = digitos.size(); i-- > 0;) {
        if (grupo == 3) {
            saida.push_back('.');
            grupo = 0;
        }
        saida.push_back(digitos[i]);
        ++grupo;
    }
    return std::string(saida.rbegin(), saida.rend());
}

std::string formatar_inteiro(long long v) {
    bool negativo = v < 0;
    // Sem estourar no LLONG_MIN: trabalha com o valor sem sinal.
    unsigned long long u =
        negativo ? 0ULL - static_cast<unsigned long long>(v)
                 : static_cast<unsigned long long>(v);
    std::string s = agrupar_milhar(std::to_string(u));
    return negativo ? "-" + s : s;
}

// Casas decimais conforme a magnitude: valor grande usa 2 (centavos);
// valor pequeno usa mais, até 6, para não virar "0,00" no relatório.
// Zeros à direita são cortados, mantendo no mínimo 2 casas.
int casas_decimais(double v) {
    double a = std::fabs(v);
    if (a == 0 || a >= 1.0) return 2;
    if (a >= 0.01) return 4;
    return 6;
}

std::string formatar_valor(double v) {
    if (!std::isfinite(v)) v = 0;
    int casas = casas_decimais(v);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", casas, v);
    std::string bruto(buf);  // ex.: "-1234.5000" (ponto decimal do C)

    bool negativo = !bruto.empty() && bruto[0] == '-';
    if (negativo) bruto.erase(bruto.begin());
    size_t ponto = bruto.find('.');
    std::string inteira =
        ponto == std::string::npos ? bruto : bruto.substr(0, ponto);
    std::string fracao =
        ponto == std::string::npos ? "" : bruto.substr(ponto + 1);
    while (fracao.size() > 2 && fracao.back() == '0') fracao.pop_back();
    while (fracao.size() < 2) fracao.push_back('0');

    // "-0,00" não existe: se arredondou para zero, sem sinal.
    bool zero = inteira.find_first_not_of('0') == std::string::npos &&
                fracao.find_first_not_of('0') == std::string::npos;
    std::string s = agrupar_milhar(inteira) + "," + fracao;
    return (negativo && !zero) ? "-" + s : s;
}

std::string formatar_moeda(const std::string& moeda, double v) {
    std::string valor = formatar_valor(v);
    if (!valor.empty() && valor[0] == '-')
        return "-" + moeda + " " + valor.substr(1);
    return moeda + " " + valor;
}

// ------------------------------------------------------------------
// Arquivo de configuração: <dir>/custo.txt
// ------------------------------------------------------------------

std::string resolver_dir(const std::string& dir) {
    if (!dir.empty()) return dir;
    const char* home = std::getenv("HOME");
    if (home == nullptr || home[0] == '\0') return "";
    return std::string(home) + "/.luna";
}

std::string caminho_config(const std::string& dir) {
    std::string d = resolver_dir(dir);
    if (d.empty()) return "";
    if (d.back() != '/') d.push_back('/');
    return d + kArquivo;
}

std::string aparar(const std::string& s) {
    size_t inicio = s.find_first_not_of(" \t\r\n");
    if (inicio == std::string::npos) return "";
    size_t fim = s.find_last_not_of(" \t\r\n");
    return s.substr(inicio, fim - inicio + 1);
}

// Número em texto com ponto decimal, independente de locale
// (from_chars não depende do locale do processo). Exige consumir
// o texto inteiro; o resultado ainda passa por preco_valido.
bool ler_numero(const std::string& texto, double& saida) {
    if (texto.empty()) return false;
    double v = 0;
    const char* inicio = texto.data();
    const char* fim = inicio + texto.size();
    auto r = std::from_chars(inicio, fim, v);
    if (r.ec != std::errc() || r.ptr != fim) return false;
    if (!std::isfinite(v) || v < 0) return false;
    saida = v;
    return true;
}

std::string escrever_numero(double v) {
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof(buf), v);
    if (r.ec == std::errc()) return std::string(buf, r.ptr);
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

}  // namespace

void CalculadoraCusto::definir_preco(const PrecoTokens& preco) {
    preco_.entrada_por_mil = preco_valido(preco.entrada_por_mil);
    preco_.saida_por_mil = preco_valido(preco.saida_por_mil);
    preco_.moeda = aparar(preco.moeda);
    if (preco_.moeda.empty()) preco_.moeda = "R$";
}

PrecoTokens CalculadoraCusto::preco() const { return preco_; }

void CalculadoraCusto::registrar(const std::string& modelo,
                                 long long entrada, long long saida) {
    entrada = contagem_valida(entrada);
    saida = contagem_valida(saida);
    UsoTokens& uso = por_modelo_[nome_modelo(modelo)];
    uso.entrada += entrada;
    uso.saida += saida;
    total_.entrada += entrada;
    total_.saida += saida;
}

UsoTokens CalculadoraCusto::uso_total() const { return total_; }

UsoTokens CalculadoraCusto::uso_modelo(const std::string& modelo) const {
    auto it = por_modelo_.find(nome_modelo(modelo));
    if (it == por_modelo_.end()) return UsoTokens{};
    return it->second;
}

double CalculadoraCusto::custo(const UsoTokens& uso) const {
    double entrada = static_cast<double>(contagem_valida(uso.entrada));
    double saida = static_cast<double>(contagem_valida(uso.saida));
    return (entrada / 1000.0) * preco_.entrada_por_mil +
           (saida / 1000.0) * preco_.saida_por_mil;
}

double CalculadoraCusto::custo_total() const { return custo(total_); }

std::string CalculadoraCusto::relatorio() const {
    std::string s;
    s += "Custo por tokens (comparação com API paga)\n";
    s += "local: custo zero; calculadora compara com API paga\n";
    s += "Preço configurado: entrada " +
         formatar_moeda(preco_.moeda, preco_.entrada_por_mil) +
         " por mil tokens; saída " +
         formatar_moeda(preco_.moeda, preco_.saida_por_mil) +
         " por mil tokens\n";
    if (preco_.entrada_por_mil == 0 && preco_.saida_por_mil == 0)
        s += "Preço não configurado (zero): o custo equivalente "
             "fica em zero até definir um preço de referência.\n";
    if (por_modelo_.empty()) {
        s += "Nenhum uso registrado.\n";
    } else {
        for (const auto& [modelo, uso] : por_modelo_) {
            s += "- " + modelo + ": entrada " +
                 formatar_inteiro(uso.entrada) + " tokens, saída " +
                 formatar_inteiro(uso.saida) +
                 " tokens, custo equivalente " +
                 formatar_moeda(preco_.moeda, custo(uso)) + "\n";
        }
    }
    s += "Total: entrada " + formatar_inteiro(total_.entrada) +
         " tokens, saída " + formatar_inteiro(total_.saida) +
         " tokens, custo equivalente " +
         formatar_moeda(preco_.moeda, custo_total()) + "\n";
    return s;
}

bool CalculadoraCusto::salvar_config(const std::string& dir) const {
    std::string d = resolver_dir(dir);
    if (d.empty()) return false;

    std::error_code ec;
    if (!std::filesystem::is_directory(d, ec)) {
        std::filesystem::create_directories(d, ec);
        if (ec || !std::filesystem::is_directory(d, ec)) return false;
    }

    std::string conteudo;
    conteudo += kCabecalho;
    conteudo += "\nentrada_por_mil=" +
                escrever_numero(preco_.entrada_por_mil);
    conteudo += "\nsaida_por_mil=" + escrever_numero(preco_.saida_por_mil);
    conteudo += "\nmoeda=" + preco_.moeda + "\n";

    std::string caminho = caminho_config(dir);
    std::string temporario =
        caminho + ".tmp." + std::to_string(static_cast<long long>(::getpid()));

    int fd = ::open(temporario.c_str(),
                    O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    bool ok = true;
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
    // Rename atômico: nunca existe custo.txt pela metade.
    if (::rename(temporario.c_str(), caminho.c_str()) != 0) {
        ::unlink(temporario.c_str());
        return false;
    }
    return true;
}

bool CalculadoraCusto::carregar_config(const std::string& dir) {
    std::string caminho = caminho_config(dir);
    if (caminho.empty()) return false;
    std::ifstream entrada(caminho);
    if (!entrada) return false;

    std::string linha;
    if (!std::getline(entrada, linha)) return false;
    if (aparar(linha) != kCabecalho) return false;  // versão desconhecida

    // Monta o preço novo à parte: só aplica se o arquivo inteiro
    // estiver válido, sem deixar a calculadora meio configurada.
    PrecoTokens novo;
    bool tem_entrada = false, tem_saida = false, tem_moeda = false;
    while (std::getline(entrada, linha)) {
        std::string limpa = aparar(linha);
        if (limpa.empty() || limpa[0] == '#') continue;
        size_t igual = limpa.find('=');
        if (igual == std::string::npos) return false;
        std::string chave = aparar(limpa.substr(0, igual));
        std::string valor = aparar(limpa.substr(igual + 1));
        if (chave == "entrada_por_mil") {
            if (tem_entrada || !ler_numero(valor, novo.entrada_por_mil))
                return false;
            tem_entrada = true;
        } else if (chave == "saida_por_mil") {
            if (tem_saida || !ler_numero(valor, novo.saida_por_mil))
                return false;
            tem_saida = true;
        } else if (chave == "moeda") {
            if (tem_moeda || valor.empty() || valor.size() > 16)
                return false;
            novo.moeda = valor;
            tem_moeda = true;
        }
        // Chave desconhecida dentro da v1: ignora (compatibilidade).
    }
    if (!tem_entrada || !tem_saida) return false;
    definir_preco(novo);
    return true;
}

}  // namespace luna
