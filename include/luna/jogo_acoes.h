#pragma once
#include <map>
#include <string>
#include <vector>

namespace luna {
namespace jogo {

// -----------------------------------------------------------------------------
// Porta preparada p/ comandos de jogo (opt-in, DESLIGADO por padrao).
//
// Nesta rodada NADA executa toque/tecla de verdade: a acao proposta
// fica "aguardando_aprovacao", o usuario aprova/recusa, e mesmo
// aprovada ela so e REGISTRADA (plugin de exemplo apenas loga).
// executada e sempre false e a rota diz isso: "acao:registrada-
// nao-executada". Executar de verdade (acessibilidade/toque) e outra
// rodada, com decisao propria do Sergio.
//
// Demonstracoes: o usuario mostra (sinal visual + comando/acao dele
// + resultado) e fica registrado em memoria local (JSONL no
// aparelho) p/ recuperar padroes depois. Rotulo honesto: aprendizado
// por demonstracao/memoria — NAO e treino do modelo GGUF, os pesos
// nao mudam.
// -----------------------------------------------------------------------------

struct Acao {
    std::string id;
    std::string tipo;       // toque|arrastar|tecla|esperar
    double x = -1, y = -1;  // 0..1 (fracao da tela)
    double x2 = -1, y2 = -1;
    std::string tecla;      // ex: "a", "espaco", "seta_cima"
    int duracao_ms = 0;
    std::string motivo;
    std::string estado = "aguardando_aprovacao";
    // aguardando_aprovacao|aprovada_registrada|recusada
    bool executada = false;  // sempre false nesta rodada
    long long criada_em = 0;
};

// Valida e saneia. false + erro pt-BR se fora do protocolo.
bool validar_acao(Acao& a, std::string& erro);

class FilaAcoes {
public:
    // Propoe (ja validada): ganha id/estado. Teto de pendentes.
    bool propor(Acao a, std::string& erro);
    // Usuario aprova/recusa. false = id nao encontrado/ja decidido.
    bool decidir(const std::string& id, bool aprovar);
    const std::vector<Acao>& listar() const { return acoes_; }
    size_t pendentes() const;
private:
    std::vector<Acao> acoes_;
    unsigned long long seq_ = 0;
};

struct Demonstracao {
    std::string id;
    std::string fonte;       // selfie|traseira|tela|plugin...
    std::string comando;     // o que o usuario fez/disse
    std::string acao_tipo;   // toque|arrastar|tecla|esperar|texto
    std::string resultado;   // o que aconteceu depois
    std::string nota;
    std::string frame_fonte; // sinal visual ligado (metadados)
    int frame_w = 0, frame_h = 0;
    long long criada_em = 0;
};

// Tetos das demonstracoes (memoria e arquivo nao crescem sem fim).
inline constexpr size_t kMaxDemonstracoesMemoria = 500;
inline constexpr long long kMaxDemonstracoesJsonlBytes = 4LL << 20;

class MemoriaDemonstracoes {
public:
    // Registra em memoria e, se caminho_jsonl nao vazio, anexa no
    // arquivo local (cria diretorio pai se der). acao_tipo fora de
    // toque|arrastar|tecla|esperar|texto (ou vazio) e recusado;
    // fonte/id sao saneados e truncados. Arquivo acima do teto e
    // compactado (reescrito com as recentes) em vez de crescer.
    bool registrar(Demonstracao d, const std::string& caminho_jsonl,
                   std::string& erro);
    // Carrega JSONL existente (ultimas N, so a cauda de ate
    // kMaxDemonstracoesJsonlBytes) p/ recuperar apos reiniciar.
    // Linha envenenada e saneada igual ao registrar.
    int carregar(const std::string& caminho_jsonl);
    std::vector<Demonstracao> recentes(size_t limite) const;
    // Padroes simples: contagem por "acao_tipo:comando" (o que mais
    // se repete nas demonstracoes). Memoria, nao treino.
    std::map<std::string, int> padroes() const;
    size_t total() const { return demos_.size(); }
    static std::string para_json(const Demonstracao& d);
private:
    std::vector<Demonstracao> demos_;
    unsigned long long seq_ = 0;
};

}  // namespace jogo
}  // namespace luna
