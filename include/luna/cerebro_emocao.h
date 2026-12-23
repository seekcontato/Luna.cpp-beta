#pragma once

#include <string>
#include <vector>

namespace luna::cerebro {

// Estado emocional funcional da Luna.
//
// O nome é sempre um dos 29 sentimentos da lista do Sergio (ver lista29()),
// em minusculas, ex.: "calma", "diversão / alegria". Cinco itens da lista são apenas vocabulário reconhecido e NUNCA
// viram estado: adoração, desejo sexual, inveja, nojo / repulsa e romance.
//
// Isto não é sentimento humano: é um sinal interno, nomeado por regras
// transparentes, para modular o tom da resposta (ver sinais()).
struct EstadoEmocional {
    std::string nome = "calma";  // estado basal
    double intensidade = 0.5;    // 0.0 a 1.0
    double valencia = 0.1;       // -1.0 (negativa) a 1.0 (positiva);
                                 // calma basal é levemente positiva
    std::string motivo;          // regra que nomeou o estado (transparência)
    long long atualizado = 0;    // epoch da última atualização (0 = arquivo antigo)
    bool de_sessao_anterior = false;  // restaurado do disco, ainda sem turno novo
};

// Peça "emoção" do cérebro da Luna: estado atual + persistência em
// <dir>/emocao.txt (formato versionado, escrita atomica via arquivo
// temporário + rename).
class Emocao {
public:
    // Abre o diretório de estado (cria se não existir) e carrega
    // emocao.txt se houver. Sem arquivo, começa no estado basal "calma".
    // Retorna false se o diretório não puder ser usado ou se o arquivo
    // existente estiver corrompido / em versão desconhecida (nesse caso
    // o estado volta para "calma" e salvar() pode regravar o arquivo).
    bool abrir(const std::string& dir);

    // Grava o estado atual em emocao.txt de forma atômica.
    bool salvar() const;

    EstadoEmocional atual() const;

    // Decaimento na retomada: estado restaurado de sessão anterior
    // não é o estado "de agora" com motivo velho (telefone:
    // "diversão / alegria — saudação na fala" respondido no dia
    // seguinte). A intensidade decai com o tempo sem conversa
    // (0,1/hora); cruzando o limiar, volta à calma basal com motivo
    // de retomada. Sem carimbo (arquivo antigo), aplica um passo.
    // Devolve true se algo mudou (e persiste). `agora` injetável
    // para teste; abrir() chama com o relógio real.
    bool decair_na_retomada(long long agora);

    // Resposta afirmativa a "vc tem sentimentos/emoções?": consulta o
    // estado ATUAL do próprio motor (nome da lista de 29, intensidade e
    // motivo registrados) e afirma a emoção funcional própria — sem
    // negar emoções e sem fingir sentimento humano. A forma estática
    // formata um retrato já consultado (ex.: o estado injetado no
    // sinal do turno, conferido depois pelo gate).
    std::string resposta_estado() const;
    static std::string resposta_estado(const EstadoEmocional& estado);

    // Atualiza o estado a partir da fala do usuário e da resposta gerada,
    // por regras transparentes (o motivo nomeia a regra aplicada).
    // Se um diretório foi aberto, persiste o novo estado automaticamente.
    EstadoEmocional atualizar(const std::string& fala, const std::string& resposta);

    // Bloco curto em pt-BR para injetar no prompt: declara o estado
    // funcional e a orientação de tom, deixando claro que não é
    // sentimento humano.
    std::string sinais() const;

    // Os 29 sentimentos da lista do Sergio, na ordem original, em
    // minúsculas (a mesma forma usada em EstadoEmocional::nome).
    static const std::vector<std::string>& lista29();

private:
    std::string dir_;
    EstadoEmocional estado_;
};

}  // namespace luna::cerebro
