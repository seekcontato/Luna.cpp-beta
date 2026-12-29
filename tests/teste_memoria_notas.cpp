// Testes da memoria tipo Obsidian (app guarda, modelo nao salva).
#include "luna/memoria_notas.h"
#include <cstdio>
#include <filesystem>
#include <string>

static int checks = 0, falhas = 0;
#define CHECK(cond, nome) do { ++checks; if (!(cond)) { ++falhas; \
    std::printf("FALHOU: %s (linha %d)\n", nome, __LINE__); } } while (0)

using namespace luna::memoria;
namespace fs = std::filesystem;

static bool tem_fato(const std::vector<Fato>& v, const std::string& cat,
                     const std::string& trecho) {
    for (auto& f : v)
        if (f.categoria == cat && f.valor.find(trecho) != std::string::npos)
            return true;
    return false;
}

int main() {
    // Extracao por regra (so do que o usuario disse).
    // Nome/cidade FICTICIOS de teste (nada de dado real no repo).
    auto f1 = extrair_fatos("Oi, meu nome e Marina, tenho 30 anos e moro em "
                            "Vila Exemplo", "conversa", "2026-12-29");
    CHECK(tem_fato(f1, "nome", "marina"), "extrai nome");
    CHECK(tem_fato(f1, "idade", "30"), "extrai idade");
    CHECK(tem_fato(f1, "cidade", "vila exemplo"), "extrai cidade");
    auto f2 = extrair_fatos("sou desenvolvedor e gosto de gatos", "conversa",
                            "2026-12-29");
    CHECK(tem_fato(f2, "trabalho", "desenvolvedor"), "extrai trabalho");
    CHECK(tem_fato(f2, "gosto", "gatos"), "extrai gosto");
    auto f3 = extrair_fatos("nao gosto de acordar cedo, meu projeto se chama "
                            "Mansao Mental", "ligacao", "2026-12-29");
    CHECK(tem_fato(f3, "nao_gosto", "acordar"), "extrai nao_gosto");
    CHECK(!tem_fato(f3, "gosto", "acordar"), "negacao nao vira gosto");
    CHECK(tem_fato(f3, "projeto", "mansao"), "extrai projeto");
    auto f4 = extrair_fatos("qual e a capital do Brasil?", "conversa",
                            "2026-12-29");
    CHECK(f4.empty(), "pergunta sem fato nao inventa");
    auto f5 = extrair_fatos("prefiro respostas curtas", "conversa",
                            "2026-12-29");
    CHECK(tem_fato(f5, "preferencia", "curtas"), "extrai preferencia");

    // Cofre em pasta temporaria.
    std::string dir = (fs::temp_directory_path() / "luna-memoria-teste").string();
    fs::remove_all(dir);
    Cofre cofre(dir);
    std::string erro;
    CHECK(cofre.garantir(erro), "garante cofre");
    CHECK(fs::exists(dir + "/Perfil.md"), "cria Perfil.md");

    auto novos = cofre.registrar_turno(
        "meu nome e Marina e gosto de programar em C", "Prazer, Marina!",
        "conversa");
    CHECK(novos.size() >= 2, "registra fatos do turno");
    auto perfil = cofre.perfil();
    CHECK(tem_fato(perfil, "nome", "marina"), "perfil guarda nome");
    CHECK(tem_fato(perfil, "gosto", "programar"), "perfil guarda gosto");

    // Categoria unica substitui; multipla acumula sem duplicar.
    cofre.registrar_turno("tenho 30 anos", "ok", "conversa");
    cofre.registrar_turno("tenho 31 anos", "ok", "conversa");
    cofre.registrar_turno("gosto de programar em C", "ok", "conversa");
    perfil = cofre.perfil();
    int idades = 0, gostos_c = 0;
    for (auto& f : perfil) {
        if (f.categoria == "idade") { ++idades; CHECK(f.valor.find("31") != std::string::npos, "idade nova substitui"); }
        if (f.categoria == "gosto" && f.valor.find("programar") != std::string::npos) ++gostos_c;
    }
    CHECK(idades == 1, "idade unica");
    CHECK(gostos_c == 1, "gosto nao duplica");

    // Nota de conversa com links.
    auto notas = cofre.listar();
    CHECK(notas.size() >= 2, "lista notas (perfil + conversa)");
    std::string conteudo;
    bool achou_link = false;
    for (auto& n : notas)
        if (cofre.ler(n.caminho, conteudo, erro) &&
            conteudo.find("[[Perfil]]") != std::string::npos)
            achou_link = true;
    CHECK(achou_link, "nota de conversa liga [[Perfil]]");

    // Sinal minimo rotulado.
    std::string rota;
    std::string sinal = cofre.sinal_para("voce lembra meu nome?", rota);
    CHECK(sinal.find("marina") != std::string::npos, "sinal traz nome");
    CHECK(sinal.find("modelo nao salvou") != std::string::npos,
          "sinal rotula app guarda");
    CHECK(rota.rfind("memoria:app-notas", 0) == 0, "rota rotulada");
    CHECK(sinal.size() <= 710, "sinal com teto");

    // Busca.
    auto res = cofre.buscar("programar", 5);
    CHECK(!res.empty(), "busca acha nota");

    // CRUD + trava de caminho.
    CHECK(cofre.escrever("Ideias/teste.md", "# Teste\n[[Perfil]]\n", erro),
          "escreve nota nova");
    CHECK(cofre.ler("Ideias/teste.md", conteudo, erro) &&
          conteudo.find("Teste") != std::string::npos, "le nota");
    CHECK(!cofre.ler("../fora.md", conteudo, erro), "trava ..");
    CHECK(!cofre.escrever("/abs.md", "x", erro), "trava absoluto");
    CHECK(!cofre.escrever("sem-extensao.txt", "x", erro), "trava nao-md");
    CHECK(cofre.apagar("Ideias/teste.md", erro), "apaga nota");
    CHECK(!cofre.ler("Ideias/teste.md", conteudo, erro), "apagada some");

    // Tetos: consulta gigante nao trava a busca; fatos tem teto.
    std::string consulta_gigante;
    for (int i = 0; i < 500; ++i) consulta_gigante += "programar ";
    CHECK(cofre.buscar(consulta_gigante, 5).size() <= 5,
          "busca com consulta gigante limitada");
    for (int i = 0; i < 205; ++i)
        cofre.registrar_turno("gosto de coisa" + std::to_string(i), "ok",
                              "conversa");
    CHECK(cofre.perfil().size() <= 200, "perfil com teto de fatos");
    CHECK(tem_fato(cofre.perfil(), "nome", "marina"),
          "teto de fatos nao apaga categoria unica");

    // Desligado: nao registra nem injeta.
    Cofre desligado(dir);
    desligado.desativar();
    CHECK(desligado.registrar_turno("meu nome e Outro", "oi", "conversa").empty(),
          "desligado nao registra");
    std::string rota2;
    CHECK(desligado.sinal_para("nome?", rota2).empty() && rota2.empty(),
          "desligado nao injeta");

    fs::remove_all(dir);
    std::printf("%d checks, %d falhas\n", checks, falhas);
    return falhas ? 1 : 0;
}
