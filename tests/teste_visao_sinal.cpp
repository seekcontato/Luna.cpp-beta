// teste_visao_sinal.cpp — sinal visual de plugin/camera + acoes de
// jogo opt-in + demonstracoes (sem modelo, sem rede).
#include "luna/visao_sinal.h"
#include "luna/jogo_acoes.h"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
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

// ---- fixtures da rota do projetor (sinteticos, sem modelo real) ----
// Backend stub: so declara forward_embd; quem codifica e o encoder.
struct BackendStub : IArchBackend {
    Tokenizer tok;
    std::vector<float> lg{0.f};
    bool load(GgufFile&) override { return true; }
    void forward(int32_t, int) override {}
    void reset() override {}
    const float* logits() const override { return lg.data(); }
    int vocab_size() const override { return 128; }
    int max_seq_len() const override { return 2048; }
    const Tokenizer& tokenizer() const override { return tok; }
    std::string chat_template() const override { return "chatml"; }
    std::string model_name() const override { return "stub"; }
    bool supports_forward_embd() const override { return true; }
};

// GGUF minimo: metadados string/u32/f32/bool/arr-f32 + tensores F32
// com padrao deterministico (sinal atravessa o encoder).
struct FixtureGguf {
    std::vector<std::pair<std::string, std::string>> meta_str;
    std::vector<std::pair<std::string, uint32_t>> meta_u32;
    std::vector<std::pair<std::string, bool>> meta_bool;
    std::vector<std::pair<std::string, std::vector<uint64_t>>> tensores;
    void escrever(const std::string& caminho) const {
        std::ofstream f(caminho, std::ios::binary);
        auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
        auto u64 = [&](uint64_t v) { f.write((const char*)&v, 8); };
        auto str = [&](const std::string& x) {
            u64(x.size()); f.write(x.data(), (std::streamsize)x.size());
        };
        f.write("GGUF", 4); u32(3);
        u64(tensores.size());
        u64(meta_str.size() + meta_u32.size() + meta_bool.size());
        for (auto& kv : meta_str) { str(kv.first); u32(8); str(kv.second); }
        for (auto& kv : meta_u32) { str(kv.first); u32(4); u32(kv.second); }
        for (auto& kv : meta_bool) {
            str(kv.first); u32(7);
            uint8_t b = kv.second ? 1 : 0;
            f.write((const char*)&b, 1);
        }
        std::vector<uint64_t> offs, tamanhos;
        uint64_t off = 0;
        for (auto& t : tensores) {
            uint64_t n = 1;
            for (auto d : t.second) n *= d;
            tamanhos.push_back(4 * n);
            if (off % 32) off += 32 - (off % 32);
            offs.push_back(off);
            off += 4 * n;
        }
        for (size_t i = 0; i < tensores.size(); ++i) {
            str(tensores[i].first);
            u32((uint32_t)tensores[i].second.size());
            for (auto d : tensores[i].second) u64(d);
            u32(0); u64(offs[i]);
        }
        size_t corpo = (size_t)f.tellp();
        if (corpo % 32) {
            std::vector<char> pad(32 - (corpo % 32), 0);
            f.write(pad.data(), (std::streamsize)pad.size());
            corpo += pad.size();
        }
        for (size_t i = 0; i < tensores.size(); ++i) {
            size_t alvo = corpo + (size_t)offs[i];
            size_t agora = (size_t)f.tellp();
            if (alvo > agora) {
                std::vector<char> pad(alvo - agora, 0);
                f.write(pad.data(), (std::streamsize)pad.size());
            }
            std::vector<float> vals(tamanhos[i] / 4);
            for (size_t k = 0; k < vals.size(); ++k)
                vals[k] = 0.01f * (float)((k % 7) + 1);
            f.write((const char*)vals.data(), (std::streamsize)tamanhos[i]);
        }
    }
};

// Modelo de texto minimo: arch + token_embd [hidden, vocab].
static void escreve_modelo(const std::string& caminho,
                           const std::string& arch,
                           const std::string& nome, int hidden) {
    FixtureGguf g;
    g.meta_str = {{"general.architecture", arch}, {"general.name", nome}};
    g.tensores = {{"token_embd.weight", {(uint64_t)hidden, 128}}};
    g.escrever(caminho);
}

// mmproj lfm2 minimo: torre emb=64 patch=4 scale=2 (d_in=256,
// encoder_id siglip2-64x4), projecao 64. Mesmo desenho do fixture
// de teste_unidade.cpp.
static void escreve_mmproj(const std::string& caminho) {
    FixtureGguf g;
    g.meta_str = {{"general.architecture", "clip"},
                  {"general.name", "mmproj-teste"},
                  {"clip.projector_type", "lfm2"}};
    g.meta_bool = {{"clip.has_vision_encoder", true},
                   {"clip.has_text_encoder", false},
                   {"clip.use_gelu", true}};
    g.meta_u32 = {{"clip.vision.block_count", 2},
                  {"clip.vision.embedding_length", 64},
                  {"clip.vision.feed_forward_length", 128},
                  {"clip.vision.attention.head_count", 2},
                  {"clip.vision.patch_size", 4},
                  {"clip.vision.image_size", 16},
                  {"clip.vision.projection_dim", 64},
                  {"clip.vision.projector.scale_factor", 2}};
    g.tensores = {{"v.patch_embd.weight", {4, 4, 3, 64}},
                  {"v.patch_embd.bias", {64}},
                  {"v.position_embd.weight", {64, 16}}};
    for (int i = 0; i < 2; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        g.tensores.push_back({p + "attn_q.weight", {64, 64}});
        g.tensores.push_back({p + "attn_k.weight", {64, 64}});
        g.tensores.push_back({p + "attn_v.weight", {64, 64}});
        g.tensores.push_back({p + "attn_out.weight", {64, 64}});
        g.tensores.push_back({p + "ln1.weight", {64}});
        g.tensores.push_back({p + "ln2.weight", {64}});
        g.tensores.push_back({p + "ffn_up.weight", {64, 128}});
        g.tensores.push_back({p + "ffn_down.weight", {128, 64}});
    }
    g.tensores.push_back({"v.post_ln.weight", {64}});
    g.tensores.push_back({"mm.input_norm.weight", {256}});
    g.tensores.push_back({"mm.1.weight", {256, 128}});
    g.tensores.push_back({"mm.1.bias", {128}});
    g.tensores.push_back({"mm.2.weight", {128, 64}});
    g.tensores.push_back({"mm.2.bias", {64}});
    g.escrever(caminho);
}

// .lproj linear d_in=256 -> d_out=64 com estado/IDs dados.
static void escreve_lproj(const std::string& caminho, EstadoProjetor estado,
                          const std::string& encoder_id,
                          const std::string& modelo_id,
                          const std::string& metodo = "fixture") {
    ProjetorUniversal p;
    ProjetorConfig c;
    c.d_in = 256; c.d_hidden = 0; c.d_out = 64; c.merge = 2;
    p.inicializar(c, 7);
    p.cfg.estado = estado;
    p.cfg.encoder_id = encoder_id;
    p.cfg.modelo_id = modelo_id;
    p.cfg.metodo = metodo;
    std::string erro;
    p.salvar(caminho, erro);
}

static ChatState estado_modelo(const std::string& caminho,
                               const std::string& arch,
                               const std::string& nome) {
    ChatState S;
    S.gguf.load(caminho);
    S.backend = std::make_unique<BackendStub>();
    S.identity.arch = arch;
    S.identity.name = nome;
    S.identity.file = caminho;
    S.model_path = caminho;
    S.max_tokens = 200;
    return S;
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


    // ---- rota do projetor (--projetor auto|mmproj|universal|desligado) ----
    {
        namespace fs = std::filesystem;
        const std::string dir = "/tmp/luna_teste_rota";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
        escreve_modelo(dir + "/qwen-teste.gguf", "qwen2", "Qwen-teste", 64);
        escreve_modelo(dir + "/lfm-teste.gguf", "lfm2", "LFM-teste", 64);
        escreve_mmproj(dir + "/mmproj-teste.gguf");
        escreve_mmproj(dir + "/mmproj-outro.gguf");
        escreve_lproj(dir + "/qwen.lproj", EstadoProjetor::TreinadoPares,
                      "siglip2-64x4", "qwen2-h64");
        escreve_lproj(dir + "/qwen2.lproj", EstadoProjetor::DestiladoMmproj,
                      "siglip2-64x4", "Qwen-teste");
        escreve_lproj(dir + "/cru.lproj", EstadoProjetor::NaoTreinado,
                      "siglip2-64x4", "qwen2-h64");
        escreve_lproj(dir + "/semid.lproj", EstadoProjetor::TreinadoPares,
                      "", "");
        escreve_lproj(dir + "/outromodelo.lproj",
                      EstadoProjetor::TreinadoPares, "siglip2-64x4",
                      "llama-h64");
        escreve_lproj(dir + "/outroencoder.lproj",
                      EstadoProjetor::TreinadoPares, "siglip2-768x4",
                      "qwen2-h64");
        ChatState qwen = estado_modelo(dir + "/qwen-teste.gguf", "qwen2",
                                       "Qwen-teste");
        ChatState lfm = estado_modelo(dir + "/lfm-teste.gguf", "lfm2",
                                      "LFM-teste");
        auto cfg_auto = [&]() {
            visao::ConfigProjetor c;
            c.candidatos_mmproj = {dir + "/mmproj-teste.gguf"};
            return c;
        };

        visao::ModoProjetor modo;
        CHECA(visao::parse_modo_projetor("universal", modo) &&
              modo == visao::ModoProjetor::Universal &&
              !visao::parse_modo_projetor("magico", modo),
              "parse --projetor: valores da lista, fora recusa");

        visao::ConfigProjetor desligado = cfg_auto();
        desligado.modo = visao::ModoProjetor::Desligado;
        visao::DecisaoProjetor dd = visao::avaliar_projetor(lfm, desligado);
        CHECA(!dd.pronta && dd.efetivo == "desligado" &&
              dd.motivo.find("desligado") != std::string::npos,
              "desligado recusa mesmo com mmproj compativel");

        visao::DecisaoProjetor dn = visao::avaliar_projetor(lfm, cfg_auto());
        CHECA(dn.pronta && dn.efetivo == "mmproj" &&
              dn.rota == "visao:siglip2+lfm2(mmproj)" &&
              dn.encoder_id == "siglip2-64x4" &&
              dn.modelo_id == "lfm2-h64",
              "auto prefere mmproj nativo compativel (lfm2)");

        visao::DecisaoProjetor ds = visao::avaliar_projetor(qwen, cfg_auto());
        CHECA(!ds.pronta &&
              ds.motivo.find("mmproj nativo") != std::string::npos &&
              ds.motivo.find("universal") != std::string::npos,
              "auto qwen2 sem .lproj: recusa com os dois motivos");

        visao::ConfigProjetor com_lproj = cfg_auto();
        com_lproj.candidatos_lproj = {dir + "/qwen.lproj"};
        visao::DecisaoProjetor du = visao::avaliar_projetor(qwen, com_lproj);
        CHECA(du.pronta && du.efetivo == "universal" &&
              du.encoder_id == "siglip2-64x4" &&
              du.modelo_id == "qwen2-h64" && !du.id_nao_amarrado &&
              du.rota.find("mmproj-portador") != std::string::npos,
              "auto qwen2: universal amarrado via mmproj portador");

        visao::FrameSinal frame;
        frame.fonte = "tela";
        frame.bytes = ppm16();
        visao::validar_frame(frame, erro);
        SinalVisualPendente pend_u;
        CHECA(visao::codificar_frame(qwen, com_lproj, frame, pend_u, erro) &&
              pend_u.ativo && pend_u.hidden == 64 &&
              pend_u.n_tokens() > 0 &&
              pend_u.rota.find("universal") != std::string::npos,
              "codificar universal: encode_cru+.lproj gera embeddings");

        visao::ConfigProjetor cru = cfg_auto();
        cru.modo = visao::ModoProjetor::Universal;
        cru.lproj_path = dir + "/cru.lproj";
        cru.lproj_explicito = true;
        visao::DecisaoProjetor dc = visao::avaliar_projetor(qwen, cru);
        CHECA(!dc.pronta &&
              dc.motivo.find("NAO_TREINADO") != std::string::npos,
              "universal nao-treinado recusa (so treinado/destilado/"
              "transplantado)");

        visao::ConfigProjetor semid_desc = cfg_auto();
        semid_desc.candidatos_lproj = {dir + "/semid.lproj"};
        visao::DecisaoProjetor dsd =
            visao::avaliar_projetor(qwen, semid_desc);
        CHECA(!dsd.pronta &&
              dsd.motivo.find("sem encoder_id/modelo_id") !=
                  std::string::npos,
              "descoberto sem IDs recusa (amarracao obrigatoria)");

        visao::ConfigProjetor semid_exp = cfg_auto();
        semid_exp.modo = visao::ModoProjetor::Universal;
        semid_exp.lproj_path = dir + "/semid.lproj";
        semid_exp.lproj_explicito = true;
        visao::DecisaoProjetor dse = visao::avaliar_projetor(qwen, semid_exp);
        CHECA(dse.pronta && dse.id_nao_amarrado &&
              dse.rota.find("id-nao-amarrado") != std::string::npos,
              "explicito sem IDs entra rotulado id-nao-amarrado");

        visao::ConfigProjetor errado = cfg_auto();
        errado.modo = visao::ModoProjetor::Universal;
        errado.lproj_path = dir + "/outromodelo.lproj";
        errado.lproj_explicito = true;
        visao::DecisaoProjetor dm = visao::avaliar_projetor(qwen, errado);
        CHECA(!dm.pronta &&
              dm.motivo.find("llama-h64") != std::string::npos,
              "modelo_id de outra familia recusa");

        errado.lproj_path = dir + "/outroencoder.lproj";
        visao::DecisaoProjetor de = visao::avaliar_projetor(qwen, errado);
        CHECA(!de.pronta &&
              de.motivo.find("siglip2-768x4") != std::string::npos,
              "encoder_id de outra torre recusa");

        visao::ConfigProjetor ambiguo = cfg_auto();
        ambiguo.candidatos_lproj = {dir + "/qwen.lproj",
                                    dir + "/qwen2.lproj"};
        visao::DecisaoProjetor da = visao::avaliar_projetor(qwen, ambiguo);
        CHECA(!da.pronta &&
              da.motivo.find("ambigua") != std::string::npos,
              "dois .lproj validos descobertos: ambiguo nao chuta");

        visao::ConfigProjetor dois_mm = cfg_auto();
        dois_mm.modo = visao::ModoProjetor::Mmproj;
        dois_mm.candidatos_mmproj.push_back(dir + "/mmproj-outro.gguf");
        visao::DecisaoProjetor dmm = visao::avaliar_projetor(lfm, dois_mm);
        visao::ConfigProjetor auto_amb = dois_mm;
        auto_amb.modo = visao::ModoProjetor::Auto;
        auto_amb.candidatos_lproj = {dir + "/qwen.lproj"};
        visao::DecisaoProjetor daa = visao::avaliar_projetor(qwen, auto_amb);
        // No auto, os dois mmproj tambem sao dois portadores
        // validos p/ o mesmo .lproj: combo ambiguo recusa igual —
        // fallback so entra com combo universal UNICO (caso qwen
        // acima, nativo incompativel + um portador).
        CHECA(!dmm.pronta &&
              dmm.motivo.find("ambiguo") != std::string::npos &&
              !daa.pronta &&
              daa.motivo.find("ambigua") != std::string::npos,
              "mmproj ambiguo recusa no modo mmproj e no auto "
              "(nao chuta arquivo em nenhuma rota)");

#if !LUNA_TEM_ENCODER_VISUAL
        visao::ConfigProjetor com_encoder = com_lproj;
        com_encoder.modo = visao::ModoProjetor::Universal;
        com_encoder.encoder_path = dir + "/encoder.lenc";
        com_encoder.encoder_explicito = true;
        com_encoder.mmproj_path = dir + "/mmproj-teste.gguf";
        com_encoder.mmproj_explicito = true;
        com_encoder.candidatos_mmproj.clear();
        visao::DecisaoProjetor dfb =
            visao::avaliar_projetor(qwen, com_encoder);
        CHECA(dfb.pronta && dfb.efetivo == "universal" &&
              dfb.rota.find("fallback-portador") != std::string::npos,
              "encoder proprio sem suporte neste build: fallback "
              "mmproj portador rotulado");

        com_encoder.mmproj_path.clear();
        com_encoder.mmproj_explicito = false;
        visao::DecisaoProjetor dse2 =
            visao::avaliar_projetor(qwen, com_encoder);
        CHECA(!dse2.pronta &&
              dse2.motivo.find("portador") != std::string::npos,
              "encoder proprio sem suporte e sem portador: recusa "
              "com o motivo");
#else
        CHECA(true, "encoder proprio com suporte: fallback nao se aplica");
        CHECA(true, "encoder proprio com suporte: recusa nao se aplica");
#endif

        visao::CacheAvaliacaoProjetor cache;
        visao::DecisaoProjetor c1 = cache.avaliar(qwen, com_lproj);
        visao::DecisaoProjetor c2 = cache.avaliar(qwen, com_lproj);
        escreve_lproj(dir + "/qwen.lproj", EstadoProjetor::NaoTreinado,
                      "siglip2-64x4", "qwen2-h64",
                      "fixture-trocado-com-outro-tamanho");
        visao::DecisaoProjetor c3 = cache.avaliar(qwen, com_lproj);
        CHECA(c1.pronta && c2.pronta && !c3.pronta &&
              cache.tamanho() == 2,
              "cache: mesma chave reaproveita, arquivo trocado "
              "(size/mtime) reavalia");

        for (int i = 0; i < 12; ++i) {
            visao::ConfigProjetor outra = com_lproj;
            outra.candidatos_lproj = {dir + "/qwen.lproj",
                                      dir + "/extra" +
                                          std::to_string(i) + ".lproj"};
            cache.avaliar(qwen, outra);
        }
        visao::ConfigProjetor desc;
        visao::descobrir_candidatos({dir}, desc);
        CHECA(cache.tamanho() <= visao::CacheAvaliacaoProjetor::kMaxEntradas &&
              desc.candidatos_mmproj.size() == 2 &&
              desc.candidatos_lproj.size() == 6,
              "cache com teto de 8; descoberta acha *mmproj*/*.lproj");
    }

    std::printf("visao_sinal: %d checks, %d falhas\n", g_checks, g_falhas);
    return g_falhas ? 1 : 0;
}
