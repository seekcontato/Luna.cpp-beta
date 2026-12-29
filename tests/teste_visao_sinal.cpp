// teste_visao_sinal.cpp — sinal visual de plugin/camera + acoes de
// jogo opt-in + demonstracoes (sem modelo, sem rede).
#include "luna/visao_sinal.h"
#include "luna/jogo_acoes.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luna;

static int g_checks = 0, g_falhas = 0;
#define CHECA(cond, msg)                                       \
    do {                                                       \
        ++g_checks;                                            \
        if (!(cond)) {                                         \
            ++g_falhas;                                        \
            std::printf("FALHOU %s:%d %s\n", __FILE__,         \
                        __LINE__, msg);                        \
        }                                                      \
    } while (0)

// PPM P6 16x16 vermelho (formato que o decoder ja aceita).
static std::vector<uint8_t> ppm16() {
    std::string h = "P6\n16 16\n255\n";
    std::vector<uint8_t> b(h.begin(), h.end());
    for (int i = 0; i < 16 * 16; ++i) {
        b.push_back(255); b.push_back(0); b.push_back(0);
    }
    return b;
}

// PNG minimo montado a mao (decoder nao confere CRC): IHDR + IDAT
// zlib com bloco armazenado (stored) de `raw` bytes zero.
static std::vector<uint8_t> png_teste(int w, int h, size_t raw) {
    std::vector<uint8_t> b = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    auto chunk = [&](const char* tipo, const std::vector<uint8_t>& dados) {
        uint32_t n = (uint32_t)dados.size();
        b.push_back((uint8_t)(n >> 24)); b.push_back((uint8_t)(n >> 16));
        b.push_back((uint8_t)(n >> 8)); b.push_back((uint8_t)n);
        for (int i = 0; i < 4; ++i) b.push_back((uint8_t)tipo[i]);
        b.insert(b.end(), dados.begin(), dados.end());
        b.insert(b.end(), {0, 0, 0, 0});  // CRC (ignorado)
    };
    std::vector<uint8_t> ihdr = {
        (uint8_t)(w >> 24), (uint8_t)(w >> 16), (uint8_t)(w >> 8),
        (uint8_t)w, (uint8_t)(h >> 24), (uint8_t)(h >> 16),
        (uint8_t)(h >> 8), (uint8_t)h, 8, 2, 0, 0, 0};  // RGB 8 bits
    chunk("IHDR", ihdr);
    std::vector<uint8_t> idat = {0x78, 0x01};  // zlib
    size_t falta = raw;
    while (falta > 0) {
        size_t bloco = falta > 65535 ? 65535 : falta;
        idat.push_back(falta == bloco ? 1 : 0);  // BFINAL + stored
        idat.push_back((uint8_t)bloco);
        idat.push_back((uint8_t)(bloco >> 8));
        idat.push_back((uint8_t)~(uint8_t)bloco);
        idat.push_back((uint8_t)~(uint8_t)(bloco >> 8));
        idat.insert(idat.end(), bloco, 0);
        falta -= bloco;
    }
    idat.insert(idat.end(), {0, 0, 0, 0});  // adler (ignorado)
    chunk("IDAT", idat);
    chunk("IEND", {});
    return b;
}

int main() {
    // base64 + data URI + invalido
    std::vector<uint8_t> out;
    CHECA(visao::base64_decode("aGVsbG8=", out) &&
          std::string(out.begin(), out.end()) == "hello", "base64 simples");
    CHECA(visao::base64_decode("data:image/jpeg;base64,aGVsbG8=", out),
          "base64 data uri");
    CHECA(!visao::base64_decode("!!!", out), "base64 invalido recusa");

    // formato pelo conteudo
    CHECA(visao::detectar_formato(ppm16()) == "ppm", "detecta ppm");
    CHECA(visao::detectar_formato({0xFF, 0xD8, 0xFF, 0}) == "jpeg",
          "detecta jpeg");
    CHECA(visao::detectar_formato({1, 2, 3, 4}).empty(),
          "formato desconhecido vazio");

    // fonte saneada (selfie/traseira/tela passam; lixo nao)
    CHECA(visao::sanear_fonte("Selfie") == "selfie", "fonte selfie");
    CHECA(visao::sanear_fonte("tela") == "tela", "fonte tela");
    CHECA(visao::sanear_fonte("../etc/passwd") == "etc-passwd" ||
          visao::sanear_fonte("../etc/passwd").find('/') ==
              std::string::npos,
          "fonte sem barra");
    CHECA(visao::sanear_fonte("") == "plugin", "fonte vazia vira plugin");

    // validar frame: bom, lixo, grande
    visao::FrameSinal f;
    f.fonte = "tela";
    f.bytes = ppm16();
    std::string erro;
    CHECA(visao::validar_frame(f, erro) && f.w == 16 && f.h == 16 &&
          f.formato == "ppm", "frame ppm valido");
    visao::FrameSinal lixo;
    lixo.bytes = {9, 9, 9, 9, 9};
    CHECA(!visao::validar_frame(lixo, erro) && !erro.empty(),
          "frame lixo recusa com motivo");
    visao::FrameSinal grande;
    grande.bytes.assign(visao::kMaxFrameBytes + 1, 0);
    CHECA(!visao::validar_frame(grande, erro), "frame grande recusa");
    CHECA(erro.find("teto") != std::string::npos,
          "frame grande: erro diz o teto de 2 MiB");
    // JPEG cortado (sem EOI): erro nomeia truncamento + bytes, p/
    // nao confundir upload cortado com imagem invalida.
    visao::FrameSinal cortado;
    cortado.bytes = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F',
                     'I', 'F', 0x00};
    CHECA(!visao::validar_frame(cortado, erro), "jpeg cortado recusa");
    CHECA(erro.find("EOI") != std::string::npos &&
          erro.find("truncado") != std::string::npos,
          "jpeg cortado: erro diz truncado/sem EOI");

    // rate limit por fonte
    visao::LimitadorTaxa taxa(1000);
    CHECA(taxa.permitir("tela", 0), "taxa: primeiro passa");
    CHECA(!taxa.permitir("tela", 500), "taxa: rapido demais barra");
    CHECA(taxa.permitir("selfie", 500), "taxa: outra fonte passa");
    CHECA(taxa.permitir("tela", 1000), "taxa: depois do intervalo passa");

    // guarda: mais recente por fonte, consumir limpa, expira
    visao::GuardaSinais guarda;
    visao::FrameSinal a; a.fonte = "tela"; a.bytes = ppm16();
    a.recebido_em = 100; a.w = 16; a.h = 16;
    visao::FrameSinal b = a; b.fonte = "selfie"; b.recebido_em = 110;
    guarda.guardar(a);
    guarda.guardar(b);
    CHECA(guarda.espiar(115).fonte == "selfie", "guarda: mais recente");
    CHECA(guarda.consumir(115).fonte == "selfie", "guarda: consumir");
    CHECA(guarda.consumir(115).vazio(), "guarda: consumiu, limpou");
    guarda.guardar(a);
    CHECA(guarda.espiar(100 + visao::kSinalValidadeS + 1).vazio(),
          "guarda: frame expirado nao entra");

    // sem modelo/backend: motivo claro, nunca finge visao
    ChatState sem_modelo;
    CHECA(!visao::motivo_sem_visao(sem_modelo, "").empty(),
          "sem modelo: motivo de sem-visao");
    SinalVisualPendente pend;
    CHECA(!visao::codificar_frame(sem_modelo, "", f, pend, erro) &&
          !pend.ativo, "codificar sem visao recusa");

    // acoes de jogo: validacao + aprovacao + nunca executa
    jogo::Acao toque;
    toque.tipo = "toque"; toque.x = 0.5; toque.y = 0.5;
    CHECA(jogo::validar_acao(toque, erro), "acao toque valida");
    jogo::Acao fora;
    fora.tipo = "toque"; fora.x = 1.5; fora.y = 0.5;
    CHECA(!jogo::validar_acao(fora, erro), "toque fora da tela recusa");
    jogo::Acao tecla;
    tecla.tipo = "tecla"; tecla.tecla = "espaco";
    CHECA(jogo::validar_acao(tecla, erro), "tecla valida");
    jogo::Acao ruim;
    ruim.tipo = "apagar_tudo";
    CHECA(!jogo::validar_acao(ruim, erro), "tipo desconhecido recusa");

    jogo::FilaAcoes fila;
    CHECA(fila.propor(toque, erro), "fila propoe");
    std::string id = fila.listar().back().id;
    CHECA(fila.listar().back().estado == "aguardando_aprovacao" &&
          !fila.listar().back().executada, "aguarda aprovacao, nao executou");
    CHECA(fila.decidir(id, true), "usuario aprova");
    CHECA(fila.listar().back().estado == "aprovada_registrada" &&
          !fila.listar().back().executada,
          "aprovada = registrada, executada continua false");
    CHECA(!fila.decidir(id, false), "ja decidida nao muda");

    // demonstracoes: memoria local jsonl + padroes + recuperar
    const std::string caminho = "/tmp/luna_teste_demos.jsonl";
    std::remove(caminho.c_str());
    jogo::MemoriaDemonstracoes mem;
    jogo::Demonstracao d;
    d.fonte = "tela"; d.comando = "pular"; d.acao_tipo = "toque";
    d.resultado = "personagem pulou"; d.frame_fonte = "tela";
    d.frame_w = 512; d.frame_h = 288; d.criada_em = 123;
    CHECA(mem.registrar(d, caminho, erro), "demo registra");
    CHECA(mem.registrar(d, caminho, erro), "demo registra de novo");
    CHECA(mem.padroes()["toque:pular"] == 2, "padrao contado");
    jogo::MemoriaDemonstracoes mem2;
    CHECA(mem2.carregar(caminho) == 2, "demo recupera do arquivo");
    CHECA(mem2.recentes(1).front().comando == "pular",
          "demo recuperada com comando");
    CHECA(jogo::MemoriaDemonstracoes::para_json(d).find(
              "nao e treino do GGUF") != std::string::npos,
          "rotulo honesto no json");
    std::remove(caminho.c_str());

    // PNG: dimensao fora do teto recusa no cabecalho; inflate que
    // expande alem do declarado para no teto (bomba nao aloca).
    visao::FrameSinal png_largo;
    png_largo.fonte = "tela";
    png_largo.bytes = png_teste(5000, 16, 16);  // lado > 4096
    CHECA(!visao::validar_frame(png_largo, erro) &&
          erro.find("teto") != std::string::npos,
          "png lado acima do teto recusa antes de alocar");
    visao::FrameSinal png_bomba;
    png_bomba.fonte = "tela";
    png_bomba.bytes = png_teste(16, 16, 2000);  // declara 784, expande 2000
    CHECA(!visao::validar_frame(png_bomba, erro) &&
          erro.find("expande") != std::string::npos,
          "png inflate acima do declarado recusa");
    visao::FrameSinal png_bom;
    png_bom.fonte = "tela";
    png_bom.bytes = png_teste(16, 16, (16 * 3 + 1) * 16);
    CHECA(visao::validar_frame(png_bom, erro) && png_bom.w == 16 &&
          png_bom.formato == "png", "png valido passa");

    // Tetos de fontes: guarda e limitador nao crescem sem fim
    // rotacionando nome de fonte.
    visao::GuardaSinais guarda2;
    for (int i = 0; i < 20; ++i) {
        visao::FrameSinal x;
        x.fonte = "fonte" + std::to_string(i);
        x.bytes = ppm16();
        x.recebido_em = 1000 + i;
        guarda2.guardar(x);
    }
    CHECA(guarda2.fontes() <= visao::kMaxFontes,
          "guarda com teto de fontes");
    CHECA(guarda2.espiar(1020).fonte == "fonte19",
          "guarda mantem a fonte mais recente");
    visao::LimitadorTaxa taxa2(1000);
    int aceitas = 0;
    for (int i = 0; i < 200; ++i)
        if (taxa2.permitir("f" + std::to_string(i), 0)) ++aceitas;
    CHECA(aceitas == (int)visao::kMaxFontesTaxa,
          "limitador com teto de fontes ativas");
    CHECA(taxa2.permitir("nova", 2000),
          "limitador libera fonte nova apos vencer o intervalo");

    // Demonstracao: acao_tipo fora da lista recusa; caixa normaliza.
    jogo::MemoriaDemonstracoes mem3;
    jogo::Demonstracao ruim_demo;
    ruim_demo.comando = "x";
    ruim_demo.acao_tipo = "apagar_tudo";
    CHECA(!mem3.registrar(ruim_demo, "", erro),
          "demo acao_tipo desconhecido recusa");
    jogo::Demonstracao maiuscula;
    maiuscula.comando = "pular";
    maiuscula.acao_tipo = "TOQUE";
    maiuscula.fonte = "../TELA!!";
    CHECA(mem3.registrar(maiuscula, "", erro) &&
          mem3.recentes(1).front().acao_tipo == "toque" &&
          mem3.recentes(1).front().fonte == "tela",
          "demo acao_tipo/fonte saneados");

    // Teto de tokens de imagem por janela: tiling acima do teto
    // vira overview em codificar_frame (ver a imagem menor em vez
    // de descartar). Overview de 234 tokens cabe na janela 512.
    CHECA(visao::teto_tokens_imagem(2048, 200) == 1816,
          "teto janela 2048");
    CHECA(visao::teto_tokens_imagem(1024, 200) == 792,
          "teto janela 1024: tiling 1770 nao cabe, overview sim");
    CHECA(visao::teto_tokens_imagem(512, 96) == 280,
          "teto janela 512: overview 234 cabe");
    CHECA(visao::teto_tokens_imagem(256, 200) == 64,
          "teto janela 256: piso 64");

    std::printf("visao_sinal: %d checks, %d falhas\n", g_checks, g_falhas);
    return g_falhas ? 1 : 0;
}
