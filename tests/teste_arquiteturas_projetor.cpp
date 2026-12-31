// teste_arquiteturas_projetor.cpp — registro de arquiteturas do
// projetor global (fixtures GGUF sintéticas, rotuladas).
//
// Sintético prova a MECÂNICA: famílias injetáveis/recusadas, ficha
// GGUF (general.architecture + n_embd com token_embd vencendo),
// montagem "familia-hNNN" não treinada e validação contra troca de
// família. Não prova visão real nem alinhamento semântico.
#include "luna/arquiteturas_projetor.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace luna;

static int falhas = 0, total = 0;
static void check(bool ok, const char* nome) {
    ++total;
    std::printf("%s %s\n", ok ? "[ok]  " : "[FALHA]", nome);
    if (!ok) ++falhas;
}

// GGUF v3 mínimo: metadados dados + token_embd.weight opcional
// (dims GGUF [n_embd, vocab], F32 zerado). Só a ficha é exercitada;
// nenhum peso é lido.
static bool escrever_gguf(
    const std::string& path,
    const std::vector<std::pair<std::string, std::string>>& meta_str,
    const std::vector<std::pair<std::string, uint32_t>>& meta_u32,
    bool com_token_embd, uint64_t n_embd, uint64_t vocab) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto u64 = [&](uint64_t v) { f.write((const char*)&v, 8); };
    auto str = [&](const std::string& s) {
        u64(s.size());
        f.write(s.data(), (std::streamsize)s.size());
    };
    f.write("GGUF", 4);
    u32(3);
    u64(com_token_embd ? 1 : 0);
    u64(meta_str.size() + meta_u32.size());
    for (const auto& kv : meta_str) {
        str(kv.first);
        u32(8);  // String
        str(kv.second);
    }
    for (const auto& kv : meta_u32) {
        str(kv.first);
        u32(4);  // U32
        u32(kv.second);
    }
    if (com_token_embd) {
        str("token_embd.weight");
        u32(2);
        u64(n_embd);
        u64(vocab);
        u32(0);  // F32
        u64(0);  // offset
        const size_t corpo = (size_t)f.tellp();
        if (corpo % 32) {
            std::vector<char> pad(32 - (corpo % 32), 0);
            f.write(pad.data(), (std::streamsize)pad.size());
        }
        std::vector<float> zeros((size_t)(n_embd * vocab), 0.f);
        f.write((const char*)zeros.data(),
                (std::streamsize)(zeros.size() * sizeof(float)));
    }
    return f.good();
}

int main() {
    const std::string tmp = "/tmp/luna_arquiteturas_projetor_teste_";
    std::string err;

    // ---- registro: famílias injetáveis ----
    check(arquitetura_projetor_injetavel("qwen2") &&
              arquitetura_projetor_injetavel("qwen2.5") &&
              familias_projetor_injetaveis().size() == 5,
          "qwen2 (e sub-versao qwen2.5) injetavel; 5 familias no registro");
    check(arquitetura_projetor_injetavel("llama") &&
              arquitetura_projetor_injetavel("llama3") &&
              arquitetura_projetor_injetavel("llama3.2"),
          "llama/llama3/llama3.2 injetavel (familia llama)");
    check(arquitetura_projetor_injetavel("qwen3") &&
              arquitetura_projetor_injetavel("qwen3.1"),
          "qwen3 (e sub-versao) injetavel");
    check(arquitetura_projetor_injetavel("lfm2") &&
              arquitetura_projetor_injetavel("lfm2.5"),
          "lfm2 (e sub-versao lfm2.5) injetavel");
    check(arquitetura_projetor_injetavel("lfm3") &&
              arquitetura_projetor_injetavel("lfm3.1"),
          "lfm3 (e sub-versao) injetavel");
    // ---- registro: recusas honestas ----
    const std::string motivo_gpt2 = motivo_recusa_projetor("gpt2");
    std::printf("    gpt2: %s\n", motivo_gpt2.c_str());
    check(!arquitetura_projetor_injetavel("gpt2") &&
              motivo_gpt2.find("position_embd") != std::string::npos &&
              motivo_gpt2.find("forward_embd") != std::string::npos,
          "gpt2 recusado citando position_embd/forward_embd");
    check(!arquitetura_projetor_injetavel("qwen2vl") &&
              !arquitetura_projetor_injetavel("qwen35"),
          "sufixo com letras/digitos colados nao casa (qwen2vl/qwen35)");
    check(!arquitetura_projetor_injetavel("arquitetura-inventada") &&
              !motivo_recusa_projetor("arquitetura-inventada").empty() &&
              !arquitetura_projetor_injetavel("clip"),
          "desconhecida e clip recusados com motivo");

    // ---- ficha GGUF: token_embd vence o metadado ----
    // qwen2.5 com qwen2.embedding_length=999 divergindo do
    // token_embd [8, 16]: n_embd tem que sair 8, da tabela.
    const std::string p_qwen = tmp + "qwen.gguf";
    if (!escrever_gguf(p_qwen, {{"general.architecture", "qwen2.5"}},
                       {{"qwen2.embedding_length", 999}}, true, 8, 16))
        return 2;
    FichaModeloProjetor ficha_qwen;
    bool ok = ler_ficha_modelo_projetor(p_qwen, ficha_qwen, err);
    std::printf("    ficha qwen: familia=%s n_embd=%d metadata=%d "
                "fonte=%s modelo_id=%s\n",
                ficha_qwen.familia.c_str(), ficha_qwen.n_embd,
                ficha_qwen.n_embd_metadata, ficha_qwen.fonte_n_embd.c_str(),
                ficha_qwen.modelo_id.c_str());
    check(ok && ficha_qwen.familia == "qwen2" && ficha_qwen.n_embd == 8 &&
              ficha_qwen.n_embd_metadata == 999 &&
              ficha_qwen.metadata_diverge &&
              ficha_qwen.fonte_n_embd == "token_embd.weight" &&
              ficha_qwen.injetavel && ficha_qwen.modelo_id == "qwen2-h8",
          "ficha qwen2.5: token_embd vence metadata, id qwen2-h8");

    // llama3 com chaves no prefixo da família (llama.*).
    const std::string p_llama = tmp + "llama.gguf";
    if (!escrever_gguf(p_llama, {{"general.architecture", "llama3"}},
                       {{"llama.embedding_length", 12}}, true, 12, 16))
        return 2;
    FichaModeloProjetor ficha_llama;
    ok = ler_ficha_modelo_projetor(p_llama, ficha_llama, err);
    check(ok && ficha_llama.familia == "llama" && ficha_llama.n_embd == 12 &&
              ficha_llama.n_embd_metadata == 12 &&
              !ficha_llama.metadata_diverge && ficha_llama.injetavel &&
              ficha_llama.modelo_id == "llama-h12",
          "ficha llama3: familia llama, metadata llama.*, id llama-h12");

    // Sem token_embd: metadado sozinho não prova o n_embd.
    const std::string p_sem_token = tmp + "sem_token.gguf";
    if (!escrever_gguf(p_sem_token, {{"general.architecture", "qwen2"}},
                       {{"qwen2.embedding_length", 8}}, false, 0, 0))
        return 2;
    FichaModeloProjetor ficha_ruim;
    check(!ler_ficha_modelo_projetor(p_sem_token, ficha_ruim, err) &&
              err.find("token_embd") != std::string::npos,
          "ficha sem token_embd recusa (metadata nao basta)");

    // Sem general.architecture: não dá para saber a família.
    const std::string p_sem_arch = tmp + "sem_arch.gguf";
    if (!escrever_gguf(p_sem_arch, {}, {{"qwen2.embedding_length", 8}},
                       true, 8, 16))
        return 2;
    check(!ler_ficha_modelo_projetor(p_sem_arch, ficha_ruim, err) &&
              err.find("general.architecture") != std::string::npos,
          "ficha sem general.architecture recusa");

    // ---- montar projetor familia-hNNN, não treinado ----
    ProjetorUniversal projetor;
    ok = montar_projetor_para_modelo(ficha_qwen, /*d_in_encoder=*/16,
                                     "enc-sintetico-d16", projetor, err);
    std::printf("    montado: d_in=%d d_hidden=%d d_out=%d encoder=%s "
                "modelo=%s estado=%s\n",
                projetor.cfg.d_in, projetor.cfg.d_hidden, projetor.cfg.d_out,
                projetor.cfg.encoder_id.c_str(),
                projetor.cfg.modelo_id.c_str(),
                ProjetorUniversal::nome_estado(projetor.cfg.estado));
    check(ok && projetor.cfg.d_in == 16 && projetor.cfg.d_hidden == 8 &&
              projetor.cfg.d_out == 8 &&
              projetor.cfg.encoder_id == "enc-sintetico-d16" &&
              projetor.cfg.modelo_id == "qwen2-h8",
          "montar qwen2-h8: MLP d_hidden=n_embd, IDs amarrados");

    std::vector<float> tokens(16, 0.25f), saida;
    check(projetor.cfg.estado == EstadoProjetor::NaoTreinado &&
              !projetor.utilizavel() &&
              !projetor.forward(tokens, 1, saida, err),
          "montado nasce NAO treinado e forward recusa");

    // Montar para gpt2 / desconhecida: recusa antes de alocar.
    const std::string p_gpt2 = tmp + "gpt2.gguf";
    if (!escrever_gguf(p_gpt2, {{"general.architecture", "gpt2"}},
                       {{"gpt2.embedding_length", 8}}, true, 8, 16))
        return 2;
    FichaModeloProjetor ficha_gpt2;
    if (!ler_ficha_modelo_projetor(p_gpt2, ficha_gpt2, err)) return 2;
    ProjetorUniversal recusado;
    check(!ficha_gpt2.injetavel &&
              !montar_projetor_para_modelo(ficha_gpt2, 16, "enc-sintetico-d16",
                                           recusado, err) &&
              err.find("position_embd") != std::string::npos,
          "montar para gpt2 recusa citando position_embd");

    FichaModeloProjetor ficha_desconhecida;
    ficha_desconhecida.arquitetura = "arquitetura-inventada";
    ficha_desconhecida.familia = "arquitetura-inventada";
    ficha_desconhecida.n_embd = 8;
    ficha_desconhecida.modelo_id = "arquitetura-inventada-h8";
    check(!montar_projetor_para_modelo(ficha_desconhecida, 16,
                                       "enc-sintetico-d16", recusado, err) &&
              !err.empty(),
          "montar para arquitetura desconhecida recusa");

    // ---- validação: troca de família/dimensão/encoder ----
    check(projetor_compativel_com_modelo(projetor, ficha_qwen, 16,
                                         "enc-sintetico-d16", err),
          "compativel estrutural com o par certo (mesmo nao treinado)");

    // Mesmo hidden, outra família: llama-h8 não aceita qwen2-h8.
    FichaModeloProjetor ficha_llama_h8;
    ficha_llama_h8.arquitetura = "llama";
    ficha_llama_h8.familia = "llama";
    ficha_llama_h8.n_embd = 8;
    ficha_llama_h8.modelo_id = "llama-h8";
    check(!projetor_compativel_com_modelo(projetor, ficha_llama_h8, 16,
                                          "enc-sintetico-d16", err) &&
              err.find("qwen2-h8") != std::string::npos &&
              err.find("llama-h8") != std::string::npos,
          "troca de familia com mesmo hidden recusa (qwen2-h8 x llama-h8)");

    // Mesma família, outro hidden.
    FichaModeloProjetor ficha_qwen_h12 = ficha_qwen;
    ficha_qwen_h12.n_embd = 12;
    ficha_qwen_h12.modelo_id = "qwen2-h12";
    check(!projetor_compativel_com_modelo(projetor, ficha_qwen_h12, 16,
                                          "enc-sintetico-d16", err),
          "mesma familia com hidden diferente recusa");

    check(!projetor_compativel_com_modelo(projetor, ficha_qwen, 16,
                                          "outro-encoder", err),
          "troca de encoder recusa");

    ProjetorUniversal sem_id = projetor;
    sem_id.cfg.modelo_id.clear();
    check(!projetor_compativel_com_modelo(sem_id, ficha_qwen, 16,
                                          "enc-sintetico-d16", err),
          "projetor sem modelo_id recusa (familia nao provavel)");

    // Portão completo: compatível mas não treinado continua recusando.
    check(!validar_projetor_para_modelo(projetor, ficha_qwen, 16,
                                        "enc-sintetico-d16", err),
          "validar completo recusa projetor nao treinado");

    // Transplante sintético (pesos dele mesmo, só mecânica de estado):
    // com estado utilizável e par certo, o portão completo aceita.
    ProjetorUniversal fonte = projetor;
    ok = projetor.transplantar(fonte.ln_g, fonte.ln_b, fonte.w1, fonte.b1,
                               fonte.w2, fonte.b2, err);
    check(ok && projetor.utilizavel() &&
              validar_projetor_para_modelo(projetor, ficha_qwen, 16,
                                           "enc-sintetico-d16", err),
          "validar completo aceita transplantado no par certo");

    std::printf("\n%d/%d testes passaram\n", total - falhas, total);
    return falhas ? 1 : 0;
}
