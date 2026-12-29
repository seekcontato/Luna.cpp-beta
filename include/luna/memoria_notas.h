#pragma once
#include <string>
#include <vector>

namespace luna {
namespace memoria {

// -----------------------------------------------------------------------------
// Memoria tipo Obsidian NO APLICATIVO (fatia memoria-notas).
//
// Quem guarda e o APP, nao o modelo: os pesos do GGUF nao mudam e o
// modelo nao "salva" nada. Conversas viram notas markdown locais
// ligadas por [[links]] num cofre (vault) no aparelho; o importante
// sobre o usuario (nome, idade, o que faz, gostos, projetos,
// preferencias) e extraido por REGRA do app a partir do que o
// usuario disse, com origem e data, e volta como sinal minimo no
// proximo turno. Rota rotulada: "memoria:app-notas" — nunca fingir
// que o modelo lembrou sozinho.
//
// Privacidade: tudo local, nenhum envio p/ rede. O usuario pode ver,
// editar e apagar qualquer nota (API /api/memoria/* e os arquivos
// .md direto no cofre — abre no Obsidian de verdade, se quiser).
// Desliga com --sem-memoria no serve.
// -----------------------------------------------------------------------------

struct Fato {
    std::string categoria;  // nome|idade|cidade|trabalho|gosto|nao_gosto|projeto|preferencia
    std::string valor;
    std::string origem;     // ex: "conversa", "ligacao", "manual"
    std::string data;       // AAAA-MM-DD
};

struct NotaInfo {
    std::string caminho;    // relativo ao cofre, ex: "Perfil.md"
    std::string titulo;
    long long tamanho = 0;
    long long modificada_em = 0;  // epoch s
};

struct ResultadoBusca {
    std::string caminho;
    std::string titulo;
    std::string trecho;
    int pontos = 0;
};

// Extrai fatos do que o USUARIO disse (nunca da resposta do modelo).
// Regras pt-BR explicitas; sem padrao casado, nenhum fato (nao inventa).
std::vector<Fato> extrair_fatos(const std::string& texto_usuario,
                                const std::string& origem,
                                const std::string& data);

class Cofre {
public:
    // dir vazio = padrao (~/.luna/memoria, ou $LUNA_MEMORIA_DIR).
    explicit Cofre(std::string dir = "");
    const std::string& dir() const { return dir_; }
    bool ativo() const { return ativo_; }
    void desativar() { ativo_ = false; }

    // Cria o cofre (Perfil.md + Conversas/) se nao existir.
    bool garantir(std::string& erro);

    // Registra um turno: nota da conversa (append) + fatos novos no
    // Perfil.md. Devolve os fatos extraidos neste turno.
    std::vector<Fato> registrar_turno(const std::string& usuario,
                                      const std::string& assistente,
                                      const std::string& origem);

    // Fatos atuais do Perfil.md (parse das linhas "- categoria: valor").
    std::vector<Fato> perfil() const;

    // Sinal minimo p/ injetar no turno: perfil + notas relevantes a
    // pergunta, com teto de caracteres. Vazio se nada guardado.
    // rota (saida): "memoria:app-notas fatos=N notas=M".
    std::string sinal_para(const std::string& pergunta, std::string& rota,
                           size_t teto_chars = 700) const;

    // Busca por palavras nas notas (titulo pesa mais). Sem rede.
    std::vector<ResultadoBusca> buscar(const std::string& consulta,
                                       size_t maximo = 5) const;

    // CRUD com trava de caminho: so .md dentro do cofre, sem "..".
    std::vector<NotaInfo> listar() const;
    bool ler(const std::string& caminho_rel, std::string& conteudo,
             std::string& erro) const;
    bool escrever(const std::string& caminho_rel,
                  const std::string& conteudo, std::string& erro);
    bool apagar(const std::string& caminho_rel, std::string& erro);

private:
    std::string dir_;
    bool ativo_ = true;
    std::string nota_conversa_;  // nota da sessao atual (relativa)
    bool caminho_seguro(const std::string& rel, std::string& abs) const;
};

std::string data_hoje();       // AAAA-MM-DD local
std::string agora_carimbo();   // AAAA-MM-DD HH:MM local

}  // namespace memoria
}  // namespace luna
