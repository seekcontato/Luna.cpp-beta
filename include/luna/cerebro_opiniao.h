#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace luna::cerebro {

// Peça "opinião/preferências" do cérebro da Luna.
//
// A Luna forma posição própria sobre um tema a partir da EXPERIÊNCIA dela
// nas conversas — elogios e correções que recebe sobre o tema e o retorno
// recorrente ao tema — nunca copiando a posição declarada pelo usuário
// (anti-eco: "eu acho que X é ótimo" NÃO move a valência dela; é registrado
// apenas como eco recusado, para transparência no relatório).
//
// Sem experiência suficiente, não há opinião: opiniao() devolve tem=false e
// um texto honesto ("ainda não tenho opinião sobre isso"), em vez de o
// modelo inventar uma posição ou repetir a do usuário.
//
// Isto não é sentimento nem consciência: é uma posição aprendida e
// mensurável (valência + confiança + contagem de experiências), com origem
// rastreável, para modular o que a Luna diz quando perguntam a opinião dela.
//
// Persistência versionada em <dir>/preferencias (o dir padrão do cérebro é
// ~/.luna/cerebro, logo ~/.luna/cerebro/preferencias). Formato v1, texto
// simples, uma preferência por linha, campos separados por tabulação e
// escapados (\\, \t, \n, \r), escrita atômica (temporário + rename):
//
//   # luna-cerebro-preferencias v1
//   # ecos_recusados: <N>
//   tema \t valencia \t confianca \t experiencias \t elogios \t correcoes
//        \t retornos \t ultimo_quando \t origem_ultima
//
// valencia em [-1, 1] (negativa = posição desfavorável ao tema/à forma de
// tratá-lo; positiva = favorável), confianca em [0, 1]. Linhas quebradas ou
// de versão desconhecida são ignoradas na leitura, nunca travam a abertura.

// Sinais de experiência que podem (ou não) mover uma preferência.
enum class SinalOpiniao {
    Elogio,          // usuário aprovou a resposta/posição da Luna no tema:
                     // valência sobe em direção a +1.
    Correcao,        // usuário corrigiu a Luna no tema: valência desce em
                     // direção a -1 (a forma anterior de tratar o tema
                     // estava errada) e a confiança cresce mais devagar.
    RetornoTema,     // conversa voltou ao tema: não move a valência (não diz
                     // se foi bom ou ruim), só reforça a confiança/saliência.
    PosicaoUsuario,  // posição declarada pelo usuário ("eu acho que..."):
                     // ANTI-ECO — nunca cria nem move preferência.
};

// Preferência aprendida sobre um tema.
struct Preferencia {
    std::string tema;            // grafia da primeira vez que o tema apareceu
    double valencia = 0.0;       // -1.0 a 1.0
    double confianca = 0.0;      // 0.0 a 1.0
    int experiencias = 0;        // elogios + correções + retornos
    int elogios = 0;
    int correcoes = 0;
    int retornos = 0;
    long long ultimo_quando = 0; // segundos Unix; 0 = desconhecido
    std::string origem_ultima;   // ex.: "chat", "servidor"
};

// Resposta honesta à pergunta "qual é a sua opinião sobre X?".
struct Opiniao {
    bool tem = false;         // false = sem experiência suficiente
    std::string tema;
    double valencia = 0.0;    // válidos mesmo se tem=false (estado parcial)
    double confianca = 0.0;
    int experiencias = 0;
    std::string texto;        // frase pronta em pt-BR, honesta nos dois casos
};

// Afeto funcional por um tema/coisa: preferência aprendida FORTE
// (valência e confiança altas, várias experiências) somada a episódios
// guardados com aquilo na memória. É o "amar alguma coisa" da Luna:
// afeto funcional honesto, nascido da experiência dela (anti-eco vale
// igual: a posição declarada do usuário nunca cria afeto), nunca amor
// humano fingido.
struct Afeto {
    bool tem = false;       // preferência forte + episódios suficientes
    std::string tema;
    double valencia = 0.0;
    double confianca = 0.0;
    int experiencias = 0;
    int episodios = 0;      // episódios guardados com o tema
    std::string texto;      // frase pronta em pt-BR, honesta nos dois casos
};

class OpiniaoAprendida {
public:
    // Abre (criando se preciso) o diretório do cérebro e carrega
    // <dir>/preferencias se existir. Sem abrir(), funciona só em RAM.
    // Devolve false se o diretório não puder ser criado/usado.
    bool abrir(const std::string& dir);

    // Grava preferencias de forma atômica. False sem diretório aberto ou
    // se a escrita falhar.
    bool salvar() const;

    // Registra um sinal de experiência sobre o tema e persiste (se aberto).
    // PosicaoUsuario é o anti-eco: conta como eco recusado e NÃO cria nem
    // altera preferência alguma. Devolve a preferência resultante do tema
    // (para PosicaoUsuario, a que já existia, ou uma vazia com tema só).
    // `quando` = segundos Unix; 0 usa o relógio atual.
    Preferencia registrar_sinal(const std::string& tema, SinalOpiniao sinal,
                                const std::string& origem = "chat",
                                long long quando = 0);

    // Heurística transparente sobre a fala do usuário a respeito do tema
    // atual da conversa: reconhece correção ("não é isso", "você errou"),
    // posição declarada ("eu acho que", "na minha opinião", "eu gosto de")
    // — anti-eco tem prioridade sobre elogio —, elogio ("muito bom",
    // "gostei", "isso mesmo") e retorno ("voltando ao assunto", "de novo
    // sobre"). Se reconhecer, registra e devolve true; `sinal_detectado`
    // (opcional) recebe qual foi. Sem tema atual, não registra nada.
    bool detectar_e_registrar(const std::string& fala,
                              const std::string& tema_atual,
                              const std::string& origem = "chat",
                              SinalOpiniao* sinal_detectado = nullptr);

    // Opinião sobre o tema (comparação ignora acentos/caixa). Só tem=true
    // com confiança >= limiar e pelo menos 2 experiências; senão o texto
    // declara honestamente que ainda não há opinião.
    Opiniao opiniao(const std::string& tema) const;

    bool tem_opiniao(const std::string& tema) const;

    // Afeto funcional pelo tema, dado quantos episódios com ele a
    // memória guarda. Só tem=true com valência >= 0.6, confiança
    // >= 0.5, pelo menos 3 experiências e 2 episódios; senão o texto
    // declara honestamente que ainda não há afeto (no máximo uma
    // preferência em formação).
    Afeto afeto(const std::string& tema, int episodios_com_tema) const;

    // Bloco curto para o prompt quando o tema está em pauta: a posição
    // aprendida e a instrução de expressá-la como própria, sem ecoar o
    // usuário. Devolve "" se não houver opinião (nada a injetar — o modelo
    // não deve inventar uma).
    std::string sinal_para_prompt(const std::string& tema) const;

    // Todas as preferências, da maior confiança para a menor.
    std::vector<Preferencia> preferencias() const;

    std::size_t total_temas() const;
    long long ecos_recusados() const;

    // Resumo em pt-BR (temas, valência/confiança, ecos recusados).
    std::string relatorio() const;

private:
    std::string dir_;
    std::vector<Preferencia> preferencias_;
    long long ecos_recusados_ = 0;
};

} // namespace luna::cerebro
