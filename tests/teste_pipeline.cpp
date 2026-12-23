// teste_pipeline.cpp — núcleo do `luna pipeline` (frente D integrada).
// Sintético, sem modelo/rede: cabeçalho de imagem, WAV stub/validação,
// extração da descrição do describe, subprocesso sem shell, utilidades.
// O encadeamento de ponta a ponta é tests/testar_pipeline.py.
#include "luna/pipeline.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace luna_pipeline;

static int passaram = 0, falharam = 0;
#define CHECA(cond, nome)                                                     \
    do {                                                                      \
        if (cond) { ++passaram; std::printf("ok   %s\n", nome); }             \
        else { ++falharam; std::printf("FALHOU %s (linha %d)\n", nome, __LINE__); } \
    } while (0)

static bool gravar_bytes(const std::string& caminho,
                         const std::vector<unsigned char>& dados) {
    std::ofstream f(caminho, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(dados.data()),
            static_cast<std::streamsize>(dados.size()));
    return static_cast<bool>(f);
}

int main() {
    const std::string dir = "teste_pipeline_tmp";
    // ---- cabeçalho de imagem: só formato/dimensões, nunca conteúdo
    {
        // PNG mínimo: assinatura + IHDR com 800x600
        std::vector<unsigned char> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                                          0, 0, 0, 13, 'I', 'H', 'D', 'R',
                                          0, 0, 0x03, 0x20, 0, 0, 0x02, 0x58,
                                          8, 2, 0, 0, 0};
        CHECA(gravar_bytes(dir + ".png", png), "fixture png grava");
        auto cab = ler_cabecalho_imagem(dir + ".png");
        CHECA(cab.existe && cab.formato == "PNG" && cab.largura == 800 &&
              cab.altura == 600, "cabecalho PNG 800x600");
        std::remove((dir + ".png").c_str());
    }
    {
        std::vector<unsigned char> lixo = {'n', 'a', 'o', ' ', 'e', ' ', 'i', 'm', 'g'};
        CHECA(gravar_bytes(dir + ".bin", lixo), "fixture lixo grava");
        auto cab = ler_cabecalho_imagem(dir + ".bin");
        CHECA(cab.existe && cab.largura == 0 && cab.altura == 0,
              "formato desconhecido sem dimensao chutada");
        std::remove((dir + ".bin").c_str());
        auto nao = ler_cabecalho_imagem(dir + "_nao_existe.png");
        CHECA(!nao.existe, "imagem inexistente: existe=false");
    }
    // ---- stub de tons + validação de WAV
    {
        InfoWav info; bool truncado = false; std::string motivo;
        CHECA(escrever_wav_stub_tons("ola mundo, tudo bem?", dir + ".wav",
                                     info, truncado, motivo),
              "stub-tons escreve WAV");
        CHECA(info.valido && info.canais == 1 && info.bits == 16 &&
              info.taxa_hz == 22050 && info.duracao_seg > 0 && info.pico > 0,
              "stub-tons: PCM16 mono 22050 com som");
        auto v = validar_wav(dir + ".wav");
        CHECA(v.valido && v.amostras == info.amostras, "validar_wav confere o stub");
        std::remove((dir + ".wav").c_str());
        auto invalido = validar_wav(dir + "_nao_existe.wav");
        CHECA(!invalido.valido && !invalido.motivo.empty(),
              "validar_wav recusa inexistente com motivo");
    }
    // ---- contrato do describe: descrição é o que vem depois da linha visao:
    {
        std::string saida =
            "mmproj ok\nimagem: foto.png 800x600\n"
            "visao: 256 tokens de imagem em 1.2 s\n"
            "Um gato cinza no sofa.\n";
        CHECA(aparar(extrair_descricao_describe(saida)) ==
              "Um gato cinza no sofa.", "extrai descricao depois da linha visao:");
        CHECA(extrair_descricao_describe("sem a linha\ntexto\n").empty(),
              "sem linha visao: vazio (falha de contrato, nao inventa)");
    }
    // ---- subprocesso sem shell: $(...) chega literal, não executa
    {
#ifndef _WIN32
        auto r = executar_sem_shell({"echo", "$(echo INJETADO)"}, 10);
        CHECA(r.iniciou && r.codigo == 0 &&
              r.saida.find("$(echo INJETADO)") != std::string::npos,
              "sem shell: $(...) literal no argv");
        auto nao = executar_sem_shell({"binario-que-nao-existe-luna"}, 10);
        CHECA(!nao.iniciou || nao.codigo != 0,
              "binario inexistente nao finge sucesso");
#endif
    }
    // ---- utilidades do manifesto
    CHECA(fnv1a64_hex("abc") == fnv1a64_hex("abc") &&
          fnv1a64_hex("abc") != fnv1a64_hex("abd"), "fnv1a64 deterministico");
    CHECA(json_escapar("a\"b\\c\n") == "a\\\"b\\\\c\\n", "json_escapar");
    CHECA(aparar("  ola \n") == "ola", "aparar");

    std::printf("\n%d passaram, %d falharam\n", passaram, falharam);
    return falharam == 0 ? 0 : 1;
}
