#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace luna::cerebro {

// Um turno guardado na memória episódica: o que o usuário disse, o que a
// Luna respondeu, de onde veio o turno (ex.: "chat", "servidor") e quando
// aconteceu (segundos desde a época Unix; 0 = desconhecido).
struct Episodio {
    std::string usuario, resposta, origem;
    long long quando = 0;
};

// Memória + identidade do cérebro da Luna.
//
// Persistência versionada dentro do diretório aberto com abrir():
//   episodios.tsv   — anel com no máximo 512 episódios (os mais antigos
//                     saem quando o anel enche), um por linha, campos
//                     separados por tabulação e escapados.
//   identidade.txt  — fatos aprendidos sobre o usuário, um por linha.
// Ambos começam com um cabeçalho de versão ("# luna-cerebro-... v1") e são
// escritos de forma atômica (arquivo temporário + rename), para uma queda
// no meio da escrita nunca deixar a memória pela metade.
//
// registrar() e aprender_fato() salvam automaticamente quando há um
// diretório aberto; sem abrir(), a memória funciona só em RAM.
class Memoria {
public:
    // Abre (criando se preciso) o diretório da memória e carrega o que já
    // estiver salvo nele. Devolve false se o diretório não puder ser
    // criado/lido/escrito.
    bool abrir(const std::string& dir);

    // Guarda um turno no anel de episódios e extrai fatos automáticos da
    // fala do usuário ("meu nome é X", "meu gato se chama X", "moro em X",
    // "eu gosto de X", entre outras formas parecidas).
    void registrar(const std::string& usuario, const std::string& resposta,
                   const std::string& origem);

    // Devolve até `maximo` episódios: primeiro os mais relevantes para a
    // consulta (sobreposição de palavras de conteúdo, ignorando acentos e
    // caixa), completando com os mais recentes se sobrar espaço. Consulta
    // vazia devolve simplesmente os mais recentes.
    std::vector<Episodio> recordar(const std::string& consulta,
                                   std::size_t maximo) const;

    // Aprende um fato explícito (ex.: "nome do usuário: Sergio"). Fatos
    // repetidos (ignorando acentos/caixa) não são duplicados.
    void aprender_fato(const std::string& fato);

    // Todos os fatos conhecidos, na ordem em que foram aprendidos.
    std::vector<std::string> fatos() const;

    // Quem a Luna é, em pt-BR, incluindo os fatos conhecidos — texto pronto
    // para entrar no prompt como identidade.
    std::string identidade_texto() const;

    // Grava episodios.tsv e identidade.txt de forma atômica.
    // Devolve false se nenhum diretório foi aberto ou a escrita falhar.
    bool salvar() const;

    // Resumo em pt-BR do estado da memória (diretório, contagens, fatos).
    std::string relatorio() const;

    std::size_t total_episodios() const;

private:
    std::string dir_;
    std::vector<Episodio> episodios_;
    std::vector<std::string> fatos_;
};

} // namespace luna::cerebro
