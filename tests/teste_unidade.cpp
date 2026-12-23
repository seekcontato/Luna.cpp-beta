// Testes unitários do luna-lite (sem modelo, sem rede).
//
// Compilar e rodar:
//   cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
//   cmake --build build -j
//   ./build/luna_testes
//
// Cada teste devolve 0 se passou; no primeiro erro o programa imprime
// o que falhou e sai com código 1. Nada aqui depende de um .gguf real:
// o teste de GGUF corrompido escreve arquivos temporários em /tmp.
#include "luna/gguf.h"
#include "luna/gpu.h"
#include "luna/mmproj.h"
#include "luna/vision.h"
#include "luna/jpeg.h"
#include "luna/backend.h"
#include "luna/models.h"
#include "luna/quant.h"
#include "luna/tokenizer.h"
#include "luna/sampler.h"
#include "luna/embed.h"
#include "luna/engine.h"
#include "luna/httpserver.h"
#include "luna/cerebro_integracao.h"
#include "luna/cerebro_puro.h"
#include "jpeg_fixtures.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <chrono>
#include <ctime>
#include <vector>
#ifndef _WIN32
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

using namespace luna;

static int falhas = 0;
#define CHECA(cond) do { \
    if (!(cond)) { ++falhas; std::printf("FALHOU %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    else { std::printf("ok: %s\n", #cond); } \
} while (0)

static void teste_row_bytes() {
    // O bug: (n/blck)*block truncava — Q4_K com n=384 devolvia 144
    // bytes em vez de 288 (2 blocos de 256).
    CHECA(ggml_row_bytes(GgmlType::Q4_K, 384) == 288);
    CHECA(ggml_row_bytes(GgmlType::Q4_K, 256) == 144);
    CHECA(ggml_row_bytes(GgmlType::Q4_K, 257) == 288);
    CHECA(ggml_row_bytes(GgmlType::Q4_0, 100) == 72);   // ceil(100/32)=4 blocos
    CHECA(ggml_row_bytes(GgmlType::Q4_0, 32) == 18);
    CHECA(ggml_row_bytes(GgmlType::F32, 384) == 1536);
    CHECA(ggml_row_bytes(GgmlType::F16, 0) == 0);
    CHECA(ggml_row_bytes((GgmlType)99, 10) == 0);
}

static void teste_dequant_cauda() {
    // n não múltiplo do bloco: a dequantização não pode escrever além
    // de n nem deixar a cauda sem escrever.
    std::vector<uint8_t> src(18 * 4, 0);  // 4 blocos Q4_0
    for (auto& b : src) b = 0x88;         // nibbles 8 -> valor 0 * d
    // d = 1.0f em fp16 = 0x3C00, no início de cada bloco
    for (int k = 0; k < 4; ++k) { src[k * 18] = 0x00; src[k * 18 + 1] = 0x3C; }
    std::vector<float> y(40, -123.f);
    dequant_q4_0(src.data(), y.data(), 40);
    bool ok = true;
    for (int i = 0; i < 40; ++i) if (y[i] != 0.f) ok = false;
    CHECA(ok);
    // Q8_0 com cauda
    std::vector<uint8_t> src8(34 * 2, 0);
    for (int k = 0; k < 2; ++k) { src8[k * 34] = 0x00; src8[k * 34 + 1] = 0x3C; }
    std::vector<float> y8(40, -123.f);
    dequant_q8_0(src8.data(), y8.data(), 40);
    ok = true;
    for (int i = 0; i < 40; ++i) if (y8[i] != 0.f) ok = false;
    CHECA(ok);
}

static void teste_fp16() {
    CHECA(fp32_to_fp16(1.5f) == 0x3E00);
    CHECA(fp32_to_fp16(0.0f) == 0x0000);
    CHECA(std::fabs(fp16_to_fp32(fp32_to_fp16(3.14159f)) - 3.14159f) < 0.002f);
    CHECA(fp32_to_fp16(70000.f) == 0x7C00);  // inf
}

static void teste_tokenizer_char() {
    // Modo por caractere (MiniGPT): acentos não podem sumir.
    Tokenizer tok;
    std::vector<std::string> tokens = {"E", "r", "a", " ", "c", "ç", "ã", "o", "\n", "v", "e", "z"};
    CHECA(tok.load(tokens, {}, -1, -1));
    CHECA(tok.char_mode());
    std::string texto = "Era ção\nvez";
    auto ids = tok.encode(texto);
    CHECA(tok.dropped_tokens() == 0);
    CHECA(tok.decode(ids, false) == texto);
    CHECA((int)ids.size() == 11);
}

static void teste_tokenizer_bpe_fallback() {
    // Merge que produz token fora do vocab (o caso 'Â' do Colab):
    // o BPE desfaz o merge em vez de descartar o texto.
    Tokenizer tok;
    std::vector<std::string> tokens = {"A", "B", "C"};
    std::vector<std::string> merges = {"A B"};  // "AB" não existe no vocab
    CHECA(tok.load(tokens, merges, -1, -1));
    CHECA(!tok.char_mode());
    auto ids = tok.encode("AB");
    CHECA(ids.size() == 2);
    CHECA(tok.dropped_tokens() == 0);
    CHECA(tok.decode(ids, false) == "AB");
}

static void teste_sampler() {
    SamplingParams p;
    p.temperature = 0.f;  // guloso
    Sampler s(p);
    std::vector<float> logits = {0.f, 5.f, 1.f, -2.f};
    CHECA(s.sample(logits, 4, {}) == 1);

    // Vocab pequeno: id 0 é caractere comum e DEVE ser penalizado por
    // repetição (antes era isento como se fosse especial de SmolLM2).
    SamplingParams p2;
    p2.temperature = 0.f;
    p2.repeat_penalty = 2.0f;
    p2.repeat_last_n = 64;
    Sampler s2(p2);
    s2.set_special_ids(-1, -1);
    std::vector<float> lg = {10.f, 9.f, 0.f};
    std::vector<int32_t> hist = {0};
    int r = s2.sample(lg, 3, hist);
    CHECA(r == 1);  // 10/2=5 < 9, então o argmax muda para o id 1

    // Logits inválidos não derrubam o sampler.
    Sampler s3(p);
    std::vector<float> vazio;
    CHECA(s3.sample(vazio, 0, {}) == 0);
}

static void teste_familias() {
    force_link_backends();

    // Suportadas: sub-versão com separador + só dígitos cai na família.
    CHECA(arch_family("qwen2") == "qwen2");
    CHECA(arch_family("qwen2.5") == "qwen2");
    CHECA(arch_family("QWEN2.5") == "qwen2");
    CHECA(arch_family("qwen2_5") == "qwen2");
    CHECA(arch_family("qwen2-5") == "qwen2");
    CHECA(arch_family("qwen2.5.1") == "qwen2");
    CHECA(arch_family("qwen3") == "qwen3");
    CHECA(arch_family("qwen3.1") == "qwen3");
    CHECA(arch_family("qwen3.2") == "qwen3");
    CHECA(arch_family("lfm2") == "lfm2");
    CHECA(arch_family("lfm2.1") == "lfm2");
    CHECA(arch_family("lfm2.5") == "lfm2");
    CHECA(arch_family("lfm2_5") == "lfm2");
    CHECA(arch_family("lfm3") == "lfm3");
    CHECA(arch_family("lfm3.1") == "lfm3");
    CHECA(arch_family("gpt2") == "gpt2");
    CHECA(arch_family("gpt2.0") == "gpt2");

    // Reconhecidas, SEM backend — o pedido do Sergio (lfm1 1.x em diante).
    // Família resolvida, mas nada é mapeado para outro backend.
    CHECA(arch_family("lfm1") == "lfm1");
    CHECA(arch_family("lfm1.0") == "lfm1");
    CHECA(arch_family("lfm1.2") == "lfm1");
    CHECA(arch_family("lfm1_0") == "lfm1");
    CHECA(arch_family("lfm1-2") == "lfm1");
    CHECA(arch_family("qwen") == "qwen");
    CHECA(arch_family("qwen1") == "qwen");
    CHECA(arch_family("qwen1.5") == "qwen");
    CHECA(arch_family("qwen35") == "qwen35");
    CHECA(arch_family("qwen2moe") == "qwen2moe");
    CHECA(arch_family("qwen2vl") == "qwen2vl");
    CHECA(arch_family("qwen3moe") == "qwen3moe");
    CHECA(arch_family("lfm2moe") == "lfm2moe");
    CHECA(arch_family("lfm2-bidir") == "lfm2-bidir");
    CHECA(arch_family("llama") == "llama");
    CHECA(arch_family("llama3") == "llama");
    CHECA(arch_family("llama3.2") == "llama");
    CHECA(arch_family("gemma3") == "gemma3");
    CHECA(arch_family("gemma3n") == "gemma3n");
    CHECA(arch_family("phi3") == "phi3");

    // Negativos: dígitos colados e sufixo com letras NÃO casam com a
    // família "errada" — qwen35 não é qwen3, qwen2moe não é qwen2.
    CHECA(arch_family("qwen35") != "qwen3");
    CHECA(arch_family("qwen2moe") != "qwen2");
    CHECA(arch_family("qwen2vl") != "qwen2");
    CHECA(arch_family("lfm2moe") != "lfm2");
    CHECA(arch_family("lfm2-bidir") != "lfm2");

    // Status: suportada / reconhecida-sem-backend / desconhecida.
    CHECA(arch_support("qwen2.5") == ArchSupport::Supported);
    CHECA(arch_support("lfm2.5") == ArchSupport::Supported);
    CHECA(arch_support("lfm3.1") == ArchSupport::Supported);
    CHECA(arch_support("gpt2") == ArchSupport::Supported);
    CHECA(arch_support("lfm1") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("lfm1.2") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("qwen") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("qwen1.5") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("qwen35") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("llama") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("gemma3") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("modelo-inexistente") == ArchSupport::Unknown);
    CHECA(arch_support("") == ArchSupport::Unknown);

    // Suporte real: lfm1/qwen NÃO devolvem backend de outra família.
    CHECA(is_arch_supported("qwen2.5"));
    CHECA(is_arch_supported("lfm2.5"));
    CHECA(is_arch_supported("lfm3.1"));
    CHECA(is_arch_supported("gpt2"));
    CHECA(!is_arch_supported("lfm1"));
    CHECA(!is_arch_supported("lfm1.2"));
    CHECA(!is_arch_supported("qwen"));
    CHECA(!is_arch_supported("qwen1.5"));
    CHECA(!is_arch_supported("qwen35"));
    CHECA(!is_arch_supported("llama"));
    CHECA(!is_arch_supported("modelo-inexistente"));
    CHECA(create_backend("qwen2.5") != nullptr);
    CHECA(create_backend("lfm2.5") != nullptr);
    CHECA(create_backend("lfm1") == nullptr);
    CHECA(create_backend("lfm1.2") == nullptr);
    CHECA(create_backend("qwen") == nullptr);
    CHECA(create_backend("qwen35") == nullptr);

    // Mensagem em pt-BR: vazia quando suporta, clara quando não suporta.
    CHECA(arch_support_message("qwen2.5").empty());
    std::string msg_lfm1 = arch_support_message("lfm1");
    CHECA(!msg_lfm1.empty());
    CHECA(msg_lfm1.find("lfm1") != std::string::npos);
    CHECA(msg_lfm1.find("sem backend") != std::string::npos);
    CHECA(!family_note("lfm1").empty());
    CHECA(family_note("qwen2.5").empty());
    CHECA(arch_support_message("modelo-inexistente").find("desconhecida") != std::string::npos);

    // Listas para o comando `luna families`.
    auto sup = supported_family_names();
    CHECA(sup.size() == 5);
    auto rec = recognized_family_names();
    bool tem_lfm1 = false, tem_qwen = false;
    for (auto& f : rec) { if (f == "lfm1") tem_lfm1 = true; if (f == "qwen") tem_qwen = true; }
    CHECA(tem_lfm1);
    CHECA(tem_qwen);
}

static void teste_quantizacoes() {
    // Cada tipo novo: tamanho do bloco, valores por bloco, row_bytes e
    // um vetor de dequantização com valores calculados à mão a partir
    // do ggml (ggml-quants.c / ggml-common.h, llama.cpp master).
    // fp16(1.0) = 0x3C00, fp16(0.5) = 0x3800, fp16(0.25) = 0x3400.
    auto fp16_1 = [](std::vector<uint8_t>& b, size_t off) {
        b[off] = 0x00; b[off + 1] = 0x3C;
    };

    // ---- tamanhos e blocos ----
    CHECA(ggml_type_size(GgmlType::Q4_1) == 20 && ggml_blck_size(GgmlType::Q4_1) == 32);
    CHECA(ggml_type_size(GgmlType::Q5_1) == 24 && ggml_blck_size(GgmlType::Q5_1) == 32);
    CHECA(ggml_type_size(GgmlType::Q8_1) == 36 && ggml_blck_size(GgmlType::Q8_1) == 32);
    CHECA(ggml_type_size(GgmlType::Q2_K) == 84 && ggml_blck_size(GgmlType::Q2_K) == 256);
    CHECA(ggml_type_size(GgmlType::Q3_K) == 110 && ggml_blck_size(GgmlType::Q3_K) == 256);
    CHECA(ggml_type_size(GgmlType::Q8_K) == 292 && ggml_blck_size(GgmlType::Q8_K) == 256);
    CHECA(ggml_type_size(GgmlType::BF16) == 2 && ggml_blck_size(GgmlType::BF16) == 1);
    CHECA(ggml_type_size(GgmlType::I8) == 1 && ggml_blck_size(GgmlType::I8) == 1);
    CHECA(ggml_type_size(GgmlType::I16) == 2 && ggml_blck_size(GgmlType::I16) == 1);
    CHECA(ggml_type_size(GgmlType::I32) == 4 && ggml_blck_size(GgmlType::I32) == 1);
    CHECA(ggml_type_size(GgmlType::I64) == 8 && ggml_blck_size(GgmlType::I64) == 1);
    CHECA(ggml_type_size(GgmlType::F64) == 8 && ggml_blck_size(GgmlType::F64) == 1);
    CHECA(ggml_type_size(GgmlType::Q1_0) == 18 && ggml_blck_size(GgmlType::Q1_0) == 128);
    CHECA(ggml_type_size(GgmlType::Q2_0) == 18 && ggml_blck_size(GgmlType::Q2_0) == 64);
    CHECA(ggml_type_size(GgmlType::IQ4_NL) == 18 && ggml_blck_size(GgmlType::IQ4_NL) == 32);
    CHECA(ggml_type_size(GgmlType::IQ4_XS) == 136 && ggml_blck_size(GgmlType::IQ4_XS) == 256);
    CHECA(ggml_type_size(GgmlType::TQ1_0) == 54 && ggml_blck_size(GgmlType::TQ1_0) == 256);
    CHECA(ggml_type_size(GgmlType::TQ2_0) == 66 && ggml_blck_size(GgmlType::TQ2_0) == 256);
    CHECA(ggml_type_size(GgmlType::MXFP4) == 17 && ggml_blck_size(GgmlType::MXFP4) == 32);
    CHECA(ggml_type_size(GgmlType::NVFP4) == 36 && ggml_blck_size(GgmlType::NVFP4) == 64);
    CHECA(ggml_type_size(GgmlType::F8_E4M3) == 1 && ggml_blck_size(GgmlType::F8_E4M3) == 1);
    CHECA(ggml_type_size(GgmlType::IQ2_XXS) == 66 && ggml_blck_size(GgmlType::IQ2_XXS) == 256);
    CHECA(ggml_type_size(GgmlType::IQ2_XS) == 74 && ggml_blck_size(GgmlType::IQ2_XS) == 256);
    CHECA(ggml_type_size(GgmlType::IQ2_S) == 82 && ggml_blck_size(GgmlType::IQ2_S) == 256);
    CHECA(ggml_type_size(GgmlType::IQ3_XXS) == 98 && ggml_blck_size(GgmlType::IQ3_XXS) == 256);
    CHECA(ggml_type_size(GgmlType::IQ3_S) == 110 && ggml_blck_size(GgmlType::IQ3_S) == 256);
    CHECA(ggml_type_size(GgmlType::IQ1_S) == 50 && ggml_blck_size(GgmlType::IQ1_S) == 256);
    CHECA(ggml_type_size(GgmlType::IQ1_M) == 56 && ggml_blck_size(GgmlType::IQ1_M) == 256);
    CHECA(ggml_type_size(GgmlType::Q4_0_4_4) == 18 && ggml_blck_size(GgmlType::Q4_0_4_4) == 32);
    CHECA(ggml_type_size(GgmlType::Q4_0_4_8) == 18 && ggml_blck_size(GgmlType::Q4_0_4_8) == 32);
    CHECA(ggml_type_size(GgmlType::Q4_0_8_8) == 18 && ggml_blck_size(GgmlType::Q4_0_8_8) == 32);
    CHECA(ggml_type_size(GgmlType::Q4_2) == 0 && ggml_type_size(GgmlType::Q4_3) == 0);
    CHECA(ggml_type_size((GgmlType)99) == 0 && std::string(ggml_type_name((GgmlType)99)) == "?");
    CHECA(std::string(ggml_type_name(GgmlType::Q8_K)) == "Q8_K");
    CHECA(std::string(ggml_type_name(GgmlType::IQ4_XS)) == "IQ4_XS");
    CHECA(std::string(ggml_type_name(GgmlType::NVFP4)) == "NVFP4");
    CHECA(ggml_row_bytes(GgmlType::Q2_K, 256) == 84);
    CHECA(ggml_row_bytes(GgmlType::Q2_K, 384) == 168);
    CHECA(ggml_row_bytes(GgmlType::IQ4_XS, 256) == 136);
    CHECA(ggml_row_bytes(GgmlType::TQ1_0, 256) == 54);
    CHECA(ggml_row_bytes(GgmlType::MXFP4, 32) == 17);
    CHECA(ggml_row_bytes(GgmlType::F8_E4M3, 100) == 100);
    CHECA(ggml_row_bytes(GgmlType::Q1_0, 128) == 18);
    CHECA(ggml_row_bytes(GgmlType::Q1_0, 129) == 36);

    // ---- dequantização: valores calculados à mão ----
    {   // Q4_1: d=1.0, m=0.5; qs[0]=0x10 -> y[0]=0.5, y[16]=1.5
        std::vector<uint8_t> b(20, 0);
        fp16_1(b, 0); b[2] = 0x00; b[3] = 0x38; b[4] = 0x10; b[5] = 0x21;
        std::vector<float> y(32, -9.f);
        dequant_q4_1(b.data(), y.data(), 32);
        CHECA(y[0] == 0.5f && y[16] == 1.5f && y[1] == 1.5f && y[17] == 2.5f);
        // cauda: n=40 não escreve além de 40
        std::vector<uint8_t> b2(40, 0);
        fp16_1(b2, 0); b2[2] = 0x00; b2[3] = 0x38; fp16_1(b2, 20); b2[22] = 0x00; b2[23] = 0x38;
        std::vector<float> y2(40, -123.f);
        dequant_q4_1(b2.data(), y2.data(), 40);
        bool ok = true;
        for (int i = 0; i < 40; ++i) if (y2[i] != 0.5f) ok = false;
        CHECA(ok);
    }
    {   // Q5_1: d=1.0, m=0.0, qh[0]=0x01 -> bit alto do valor 0: y[0]=16
        std::vector<uint8_t> b(24, 0);
        fp16_1(b, 0); b[4] = 0x01;
        std::vector<float> y(32, -9.f);
        dequant_q5_1(b.data(), y.data(), 32);
        CHECA(y[0] == 16.f && y[16] == 0.f && y[1] == 0.f);
    }
    {   // Q8_1: d=0.5, s=123 (ignorado); qs = 2 -> 1.0, -4 -> -2.0
        std::vector<uint8_t> b(36, 0);
        b[0] = 0x00; b[1] = 0x38; b[2] = 0x00; b[3] = 0x42;
        b[4] = 0x02; b[5] = 0xFC;
        std::vector<float> y(32, -9.f);
        dequant_q8_1(b.data(), y.data(), 32);
        CHECA(y[0] == 1.0f && y[1] == -2.0f);
    }
    {   // Q2_K: d=1.0, dmin=0.25, escalas 0x11 -> dl=1, ml=0.25
        std::vector<uint8_t> b(84, 0);
        for (int i = 0; i < 16; ++i) b[i] = 0x11;
        b[16] = 0xE4; b[17] = 0xFF; b[32] = 0x00;
        fp16_1(b, 80); b[82] = 0x00; b[83] = 0x34;
        std::vector<float> y(256, -9.f);
        dequant_q2_K(b.data(), y.data(), 256);
        bool ok = y[0] == -0.25f && y[1] == 2.75f && y[16] == -0.25f;
        for (int i = 0; i < 256; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
    }
    {   // Q3_K: d=1.0, 16 escalas de 6 bits = 33 -> dl = 1*(33-32) = 1.
        // Empacotamento do quantizador: bytes 0..7 = 0x11, bytes 8..11 = 0xAA.
        std::vector<uint8_t> b(110, 0);
        for (int i = 0; i < 32; ++i) b[i] = 0xFF;               // hmask: bit alto ligado
        b[32] = 0xE4; b[33] = 0x01; b[48] = 0x02;               // qs
        for (int i = 0; i < 8; ++i) b[96 + i] = 0x11;
        for (int i = 0; i < 4; ++i) b[104 + i] = 0xAA;
        fp16_1(b, 108);
        std::vector<float> y(256, -9.f);
        dequant_q3_K(b.data(), y.data(), 256);
        bool ok = y[0] == 0.f && y[1] == 1.f && y[16] == 2.f;
        for (int i = 0; i < 256; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
        // hmask zerado: o bit alto some -> valor - 4
        std::vector<uint8_t> b2 = b;
        for (int i = 0; i < 32; ++i) b2[i] = 0x00;
        std::vector<float> y2(256, -9.f);
        dequant_q3_K(b2.data(), y2.data(), 256);
        CHECA(y2[0] == -4.f && y2[1] == -3.f);
    }
    {   // Q8_K: d=2.0f (float32), qs 3 -> 6.0, -2 -> -4.0
        // n=300 cobre 2 blocos de 256: o buffer PRECISA ter 2 blocos
        // (2*292 bytes) — antes só tinha 1 e a leitura do 2º bloco
        // saía do heap (o ASan pegou; em Release passava por sorte).
        std::vector<uint8_t> b(2 * 292, 0);
        b[0] = 0x00; b[1] = 0x00; b[2] = 0x00; b[3] = 0x40;
        b[4] = 0x03; b[5] = 0xFE;
        b[292 + 0] = 0x00; b[292 + 1] = 0x00; b[292 + 2] = 0x80; b[292 + 3] = 0x3F;  // d=1.0f
        b[292 + 4] = 0x07;  // qs[0]=7 -> 7.0
        std::vector<float> y(300, -9.f);
        dequant_q8_K(b.data(), y.data(), 300);
        bool ok = y[0] == 6.0f && y[1] == -4.0f && y[256] == 7.0f;
        for (int i = 0; i < 300; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
    }
    {   // BF16 / inteiros / F64
        std::vector<uint8_t> b = {0x80, 0x3F, 0x00, 0x40, 0x00, 0xC0};
        std::vector<float> y(3, -9.f);
        dequant_bf16(b.data(), y.data(), 3);
        CHECA(y[0] == 1.0f && y[1] == 2.0f && y[2] == -2.0f);
        int8_t v8[1] = {-5};
        float y8[1]; dequant_i8(v8, y8, 1); CHECA(y8[0] == -5.f);
        int16_t v16[1] = {1000};
        float y16[1]; dequant_i16(v16, y16, 1); CHECA(y16[0] == 1000.f);
        int32_t v32[1] = {-123456};
        float y32[1]; dequant_i32(v32, y32, 1); CHECA(y32[0] == -123456.f);
        int64_t v64[1] = {1000000000000LL};
        float y64[1]; dequant_i64(v64, y64, 1); CHECA(y64[0] == 1e12f);
        double v64f[1] = {0.25};
        float yf[1]; dequant_f64(v64f, yf, 1); CHECA(yf[0] == 0.25f);
    }
    {   // Q1_0: d=1.0, qs[0]=0x01 -> y[0]=+1, resto -1
        std::vector<uint8_t> b(18, 0);
        fp16_1(b, 0); b[2] = 0x01;
        std::vector<float> y(128, -9.f);
        dequant_q1_0(b.data(), y.data(), 128);
        CHECA(y[0] == 1.f && y[1] == -1.f && y[127] == -1.f);
    }
    {   // Q2_0: d=0.5, qs[0]=0xE4 -> -0.5, 0, 0.5, 1.0
        std::vector<uint8_t> b(18, 0);
        b[0] = 0x00; b[1] = 0x38; b[2] = 0xE4;
        std::vector<float> y(64, -9.f);
        dequant_q2_0(b.data(), y.data(), 64);
        CHECA(y[0] == -0.5f && y[1] == 0.f && y[2] == 0.5f && y[3] == 1.0f);
    }
    {   // IQ4_NL: d=1.0, qs[0]=0x10 -> y[0]=-127, y[16]=-104 (tabela kvalues)
        std::vector<uint8_t> b(18, 0);
        fp16_1(b, 0); b[2] = 0x10;
        std::vector<float> y(32, -9.f);
        dequant_iq4_nl(b.data(), y.data(), 32);
        CHECA(y[0] == -127.f && y[16] == -104.f);
    }
    {   // IQ4_XS: d=1.0, ls=33 -> dl=1; qs[0]=0x10 -> y[0]=-127, y[16]=-104
        std::vector<uint8_t> b(136, 0);
        fp16_1(b, 0); b[2] = 0x02; b[3] = 0x00; b[4] = 0x01; b[8] = 0x10;
        std::vector<float> y(256, -9.f);
        dequant_iq4_xs(b.data(), y.data(), 256);
        bool ok = y[0] == -127.f && y[16] == -104.f;
        for (int i = 0; i < 256; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
    }
    {   // MXFP4: e=128 -> d = 0.5*2^1 = 1.0; qs[0]=0x21 -> y[0]=1, y[16]=2
        std::vector<uint8_t> b(17, 0);
        b[0] = 128; b[1] = 0x21;
        std::vector<float> y(32, -9.f);
        dequant_mxfp4(b.data(), y.data(), 32);
        CHECA(y[0] == 1.f && y[16] == 2.f);
    }
    {   // NVFP4: escala UE4M3 0x40 -> 2.0 * 0.5 = 1.0; qs[0]=0x21 -> y[0]=1, y[8]=2
        std::vector<uint8_t> b(36, 0);
        for (int i = 0; i < 4; ++i) b[i] = 0x40;
        b[4] = 0x21;
        std::vector<float> y(64, -9.f);
        dequant_nvfp4(b.data(), y.data(), 64);
        CHECA(y[0] == 1.f && y[8] == 2.f);
    }
    {   // F8_E4M3: 0x38=1.0, 0x40=2.0, 0xC0=-2.0, 0x00=0, 0x01=2^-9
        uint8_t b[5] = {0x38, 0x40, 0xC0, 0x00, 0x01};
        float y[5];
        dequant_f8_e4m3(b, y, 5);
        CHECA(y[0] == 1.0f && y[1] == 2.0f && y[2] == -2.0f && y[3] == 0.f &&
              std::fabs(y[4] - 0.001953125f) < 1e-9f);
    }
    {   // TQ1_0: d=1.0, tudo zero -> todos -1; qs[0]=255 -> y[0]=+1
        std::vector<uint8_t> b(54, 0);
        fp16_1(b, 52);
        std::vector<float> y(256, -9.f);
        dequant_tq1_0(b.data(), y.data(), 256);
        bool ok = true;
        for (int i = 0; i < 256; ++i) if (y[i] != -1.f) ok = false;
        CHECA(ok);
        std::vector<uint8_t> b2 = b;
        b2[0] = 0xFF;
        std::vector<float> y2(256, -9.f);
        dequant_tq1_0(b2.data(), y2.data(), 256);
        CHECA(y2[0] == 1.f && y2[1] == -1.f && y2[32] == 1.f);
    }
    {   // TQ2_0: d=1.0, qs[0]=0xE4 -> y[0]=-1, y[32]=0, y[64]=+1, y[96]=+2
        std::vector<uint8_t> b(66, 0);
        fp16_1(b, 64); b[0] = 0xE4;
        std::vector<float> y(256, -9.f);
        dequant_tq2_0(b.data(), y.data(), 256);
        CHECA(y[0] == -1.f && y[32] == 0.f && y[64] == 1.f && y[96] == 2.f);
    }

    // ---- reconhecidos, mas SEM suporte: tamanho certo, sem dequant ----
    CHECA(get_dequant(GgmlType::IQ2_XXS) == nullptr);
    CHECA(get_dequant(GgmlType::IQ2_XS) == nullptr);
    CHECA(get_dequant(GgmlType::IQ2_S) == nullptr);
    CHECA(get_dequant(GgmlType::IQ3_XXS) == nullptr);
    CHECA(get_dequant(GgmlType::IQ3_S) == nullptr);
    CHECA(get_dequant(GgmlType::IQ1_S) == nullptr);
    CHECA(get_dequant(GgmlType::IQ1_M) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_0_4_4) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_0_4_8) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_0_8_8) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_2) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_3) == nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::IQ2_XXS) != nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::IQ1_M) != nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::Q4_0_4_4) != nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::Q4_2) != nullptr);
    std::string motivo = ggml_type_unsupported_reason(GgmlType::IQ2_XXS);
    CHECA(motivo.find("grade") != std::string::npos);
    // Suportados não têm motivo; desconhecido também não.
    CHECA(ggml_type_unsupported_reason(GgmlType::Q4_K) == nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::Q8_K) == nullptr);
    CHECA(ggml_type_unsupported_reason((GgmlType)99) == nullptr);
    // E todos os suportados têm dequantizador.
    CHECA(get_dequant(GgmlType::Q4_1) != nullptr);
    CHECA(get_dequant(GgmlType::Q5_1) != nullptr);
    CHECA(get_dequant(GgmlType::Q8_1) != nullptr);
    CHECA(get_dequant(GgmlType::Q2_K) != nullptr);
    CHECA(get_dequant(GgmlType::Q3_K) != nullptr);
    CHECA(get_dequant(GgmlType::Q8_K) != nullptr);
    CHECA(get_dequant(GgmlType::BF16) != nullptr);
    CHECA(get_dequant(GgmlType::Q1_0) != nullptr);
    CHECA(get_dequant(GgmlType::Q2_0) != nullptr);
    CHECA(get_dequant(GgmlType::IQ4_NL) != nullptr);
    CHECA(get_dequant(GgmlType::IQ4_XS) != nullptr);
    CHECA(get_dequant(GgmlType::TQ1_0) != nullptr);
    CHECA(get_dequant(GgmlType::TQ2_0) != nullptr);
    CHECA(get_dequant(GgmlType::MXFP4) != nullptr);
    CHECA(get_dequant(GgmlType::NVFP4) != nullptr);
    CHECA(get_dequant(GgmlType::F8_E4M3) != nullptr);
    CHECA(get_dequant(GgmlType::I8) != nullptr);
    CHECA(get_dequant(GgmlType::F64) != nullptr);
}

// ---- scan / seleção de modelos ----
// GGUF mínimo válido: cabeçalho v3, 0 tensores, 1 metadado
// (general.architecture = arch). O parser só precisa do cabeçalho.
static void escreve_gguf_minimo(const std::string& caminho, const std::string& arch) {
    std::ofstream f(caminho, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto u64 = [&](uint64_t v) { f.write((const char*)&v, 8); };
    auto str = [&](const std::string& s) { u64(s.size()); f.write(s.data(), (std::streamsize)s.size()); };
    f.write("GGUF", 4);
    u32(3);       // versão
    u64(0);       // tensor_count
    u64(1);       // metadata_count
    str("general.architecture");
    u32(8);       // String
    str(arch);
}

static void teste_scan_selecao() {
    const std::string base = "/tmp/luna_testes_scan";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base + "/sub");
    fs::create_directories(base + "/nivel1/nivel2/nivel3/nivel4");

    escreve_gguf_minimo(base + "/alpha-qwen.gguf", "qwen2");
    escreve_gguf_minimo(base + "/beta-gpt.gguf", "gpt2");
    escreve_gguf_minimo(base + "/sub/gama-llama.gguf", "llama");
    { std::ofstream f(base + "/quebrado.gguf", std::ios::binary); f.write("isto nao e um gguf", 17); }
    { std::ofstream f(base + "/nota.txt"); f << "nao e modelo, o scan ignora"; }
    escreve_gguf_minimo(base + "/nivel1/nivel2/nivel3/nivel4/fundo.gguf", "gpt2");

    // Scan: acha os 4 .gguf até 3 níveis (o fundo, no 4º nível, fica fora;
    // o .txt é ignorado). Ordem: por nome de arquivo.
    auto achados = scan_models({base}, 3);
    CHECA(achados.size() == 4);
    CHECA(achados[0].filename == "alpha-qwen.gguf");
    CHECA(achados[0].arch == "qwen2" && achados[0].load_ok);
    CHECA(achados[1].filename == "beta-gpt.gguf");
    CHECA(achados[1].arch == "gpt2" && achados[1].load_ok);
    CHECA(achados[2].filename == "gama-llama.gguf");
    CHECA(achados[2].arch == "llama" && achados[2].load_ok);
    CHECA(achados[3].filename == "quebrado.gguf");
    CHECA(!achados[3].load_ok && achados[3].arch == "?");

    // Pasta vazia / inexistente / sem permissão: lista vazia, sem travar.
    fs::create_directories(base + "/vazia");
    CHECA(scan_models({base + "/vazia"}, 3).empty());
    CHECA(scan_models({base + "/nao-existe"}, 3).empty());
    CHECA(scan_models({}, 3).empty());

    // Pasta "Modelos" (Android, /storage/emulated/0/Modelos): o scan
    // a encontra como qualquer outra pasta de modelos.
    fs::create_directories(base + "/Modelos");
    escreve_gguf_minimo(base + "/Modelos/delta-qwen.gguf", "qwen2");
    auto em_modelos = scan_models({base + "/Modelos"}, 3);
    CHECA(em_modelos.size() == 1);
    CHECA(em_modelos[0].filename == "delta-qwen.gguf");
    CHECA(em_modelos[0].arch == "qwen2" && em_modelos[0].load_ok);

    // Pastas padrão: incluem ./models e a pasta atual, e as variantes
    // da pasta "Modelos" do Android.
    auto padrao = default_model_dirs();
    bool tem_models = false, tem_atual = false;
    bool tem_modelos_rel = false, tem_modelos_abs = false;
    bool tem_modelos_home = false, tem_modelos_shared = false;
    const char* home_env = std::getenv("HOME");
    std::string home = home_env ? home_env : "";
    for (auto& d : padrao) {
        if (d == "models") tem_models = true;
        if (d == ".") tem_atual = true;
        if (d == "Modelos") tem_modelos_rel = true;
        if (d == "/storage/emulated/0/Modelos") tem_modelos_abs = true;
        if (!home.empty() && d == home + "/Modelos") tem_modelos_home = true;
        if (!home.empty() && d == home + "/storage/shared/Modelos") tem_modelos_shared = true;
    }
    CHECA(tem_models && tem_atual);
    CHECA(tem_modelos_rel && tem_modelos_abs);
    if (!home.empty()) CHECA(tem_modelos_home && tem_modelos_shared);
    // scan_models_default não pode derrubar nada (mesmo sem modelos).
    (void)scan_models_default();

    // Seleção por número (1 = primeiro da lista).
    std::string caminho;
    std::vector<ModelEntry> cands;
    CHECA(select_model_by_input(achados, "1", caminho, cands));
    CHECA(caminho == achados[0].path);
    CHECA(select_model_by_input(achados, "2", caminho, cands));
    CHECA(caminho == achados[1].path);
    CHECA(select_model_by_input(achados, " 3 ", caminho, cands));  // espaços ok
    CHECA(caminho == achados[2].path);
    CHECA(!select_model_by_input(achados, "0", caminho, cands));
    CHECA(!select_model_by_input(achados, "9", caminho, cands));
    CHECA(!select_model_by_input(achados, "99", caminho, cands));

    // Seleção por nome parcial (sem diferenciar maiúsculas/minúsculas).
    CHECA(select_model_by_input(achados, "qwen", caminho, cands));
    CHECA(caminho == achados[0].path);
    CHECA(select_model_by_input(achados, "BETA", caminho, cands));
    CHECA(caminho == achados[1].path);
    CHECA(select_model_by_input(achados, "llama", caminho, cands));
    CHECA(caminho == achados[2].path);
    // Ambíguo: ".gguf" bate em todos -> não resolve, lista os candidatos.
    CHECA(!select_model_by_input(achados, ".gguf", caminho, cands));
    CHECA(cands.size() == 4);
    // Nenhum: não resolve, candidatos vazios. Vazio também não resolve.
    CHECA(!select_model_by_input(achados, "xyz", caminho, cands));
    CHECA(cands.empty());
    CHECA(!select_model_by_input(achados, "", caminho, cands));
    CHECA(!select_model_by_input(achados, "   ", caminho, cands));
    CHECA(!select_model_by_input({}, "1", caminho, cands));

    // resolve_model_path continua funcionando na pasta de teste.
    std::string resolvido;
    CHECA(resolve_model_path("alpha", {base}, resolvido, cands));
    CHECA(resolvido == achados[0].path);
    CHECA(!resolve_model_path("nao-existe", {base}, resolvido, cands));
    CHECA(cands.empty());

    // ---- 1.5.2: mmproj nunca é modelo; mesmo arquivo por 2 caminhos conta 1x ----
    // Pasta separada com o par do Sergio: LLM LFM2.5-VL-450M + seu mmproj.
    fs::create_directories(base + "/vl");
    escreve_gguf_minimo(base + "/vl/LFM2.5-VL-450M-Q4_K_M.gguf", "lfm2");
    escreve_gguf_minimo(base + "/vl/mmproj-LFM2.5-VL-450m-Q8_0.gguf", "clip");
    auto vl = scan_models({base + "/vl"}, 3);
    CHECA(vl.size() == 2);  // o scan continua LISTANDO o mmproj, marcado como projetor
    CHECA(vl[0].filename == "LFM2.5-VL-450M-Q4_K_M.gguf");
    CHECA(is_runnable_model(vl[0]));
    CHECA(vl[1].arch == "clip" && !is_runnable_model(vl[1]));
    // Nome parcial que bate no LLM e no mmproj resolve só o LLM.
    CHECA(resolve_model_path("LFM2.5-VL-450M", {base + "/vl"}, resolvido, cands));
    CHECA(resolvido == vl[0].path);
    CHECA(cands.size() == 1);
    // O mesmo nome, pedindo projetor, resolve só o mmproj.
    CHECA(resolve_model_path("LFM2.5-VL-450M", {base + "/vl"}, resolvido, cands, ResolveKind::Mmproj));
    CHECA(resolvido == vl[1].path);
    CHECA(cands.size() == 1);
    // Nome que só bate no mmproj não resolve como modelo.
    CHECA(!resolve_model_path("mmproj-LFM2.5", {base + "/vl"}, resolvido, cands));
    CHECA(cands.empty());
    // Escolha por número/nome na lista com mmproj ignora o projetor.
    CHECA(select_model_by_input(vl, "LFM2.5-VL-450M", caminho, cands));
    CHECA(caminho == vl[0].path);
    CHECA(select_model_by_input(vl, "1", caminho, cands));
    CHECA(caminho == vl[0].path);
    CHECA(!select_model_by_input(vl, "2", caminho, cands));  // só há 1 modelo rodável
    // ".gguf" bate nos 2 arquivos, mas só 1 é modelo — resolve para o LLM.
    CHECA(select_model_by_input(vl, ".gguf", caminho, cands));
    CHECA(caminho == vl[0].path);
    CHECA(cands.size() == 1);

    // Mesmo arquivo por dois caminhos (symlink, como
    // ~/storage/shared/Modelos -> /storage/emulated/0/Modelos no
    // Termux): 1 entrada só, no scan e na resolução.
    const std::string base_link = "/tmp/luna_testes_scan_link";
    fs::remove_all(base_link, ec);
    fs::create_directories(base_link);
    fs::create_directory_symlink(base + "/vl", base_link + "/Modelos");
    auto vl_dup = scan_models({base + "/vl", base_link + "/Modelos"}, 3);
    CHECA(vl_dup.size() == 2);
    CHECA(resolve_model_path("LFM2.5-VL-450M", {base + "/vl", base_link + "/Modelos"}, resolvido, cands));
    CHECA(cands.size() == 1);
    CHECA(resolvido == vl[0].path);
    fs::remove_all(base_link, ec);

    fs::remove_all(base, ec);
}

// ---- mmproj (base 1.4.2): validador + compatibilidade + imagem ----
// Escreve um mmproj GGUF mínimo (torre ViT 2 camadas, hidden 64,
// patch 4, imagem 16, projetor LFM2), com pesos F32 zerados.
// `ruim` = tipo de projetor desconhecido + camada 1 do encoder faltando.
static void escreve_mmproj_minimo(const std::string& caminho, const std::string& projetor, bool ruim,
                                  std::vector<uint64_t> patch_dims = {4, 4, 3, 64},
                                  std::vector<uint64_t> mm2_dims = {128, 64},
                                  int emb = 64, int patch = 4, int img = 16, int proj = 64,
                                  int ff = 128, int heads = 2,
                                  float fill = 0.f, bool sem_norm = false,
                                  std::vector<uint64_t> norm_dims = {},
                                  bool sem_projetor = false) {
    // `sem_norm` (1.5.3): omite mm.input_norm.weight, como o mmproj
    // OFICIAL do LFM2.5-VL-450M (só mm.1/mm.2 no projetor). `norm_dims`
    // vazio = tamanho certo (emb*4); passe outro valor para testar a
    // norma com tamanho errado. `sem_projetor`: omite mm.1/mm.2.
    // `fill` > 0: os pesos saem com um padrão determinístico
    // (fill * ((i % 7) + 1)) em vez de zeros — é o que o teste de
    // visão usa para provar que o sinal da imagem atravessa o
    // encoder (com pesos zerados, qualquer imagem daria os mesmos
    // embeddings). O padrão varia por elemento para a LayerNorm não
    // zerar o sinal (pesos constantes virariam zero na normalização).
    // Fixture mínimo: os tensores de bloco (attn/ffn) são só de
    // existência (o validador não checa as dims deles) e por isso
    // ficam pequenos mesmo quando `emb` é grande — o que este
    // helper testa de verdade são as dims de patch_embd/mm.2 e os
    // metadados. Não confunda com um mmproj real completo.
    std::ofstream f(caminho, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto u64 = [&](uint64_t v) { f.write((const char*)&v, 8); };
    auto f32 = [&](float v) { f.write((const char*)&v, 4); };
    auto str = [&](const std::string& s) { u64(s.size()); f.write(s.data(), (std::streamsize)s.size()); };
    auto meta_str = [&](const std::string& k, const std::string& v) { str(k); u32(8); str(v); };
    auto meta_u32 = [&](const std::string& k, uint32_t v) { str(k); u32(4); u32(v); };
    auto meta_f32 = [&](const std::string& k, float v) { str(k); u32(6); f32(v); };
    auto meta_bool = [&](const std::string& k, bool v) { str(k); u32(7); uint8_t b = v ? 1 : 0; f.write((const char*)&b, 1); };
    auto meta_arr_f32 = [&](const std::string& k, std::vector<float> vs) {
        str(k); u32(9); u32(6); u64(vs.size());
        for (float v : vs) f32(v);
    };

    struct MT { std::string nome; std::vector<uint64_t> dims; };
    std::vector<MT> tens;
    // Dims na ordem GGUF (reversa do PyTorch — 1.4.3): patch_embd
    // PyTorch [64, 3, 4, 4] vira GGUF [4, 4, 3, 64]; um linear
    // PyTorch [saida, entrada] vira GGUF [entrada, saida]
    // (ffn_up, ffn_down, mm.1, mm.2) e position_embd vira
    // [embedding, n_patches].
    tens.push_back({"v.patch_embd.weight", patch_dims});
    tens.push_back({"v.patch_embd.bias", {(uint64_t)emb}});
    tens.push_back({"v.position_embd.weight", {(uint64_t)emb, (uint64_t)((img / patch) * (img / patch))}});
    int camadas = ruim ? 1 : 2;
    for (int i = 0; i < camadas; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        tens.push_back({p + "attn_q.weight", {64, 64}});
        tens.push_back({p + "attn_k.weight", {64, 64}});
        tens.push_back({p + "attn_v.weight", {64, 64}});
        tens.push_back({p + "attn_out.weight", {64, 64}});
        tens.push_back({p + "ln1.weight", {64}});
        tens.push_back({p + "ln2.weight", {64}});
        tens.push_back({p + "ffn_up.weight", {64, 128}});
        tens.push_back({p + "ffn_down.weight", {128, 64}});
    }
    tens.push_back({"v.post_ln.weight", {(uint64_t)emb}});
    if (!sem_norm) {
        // A norma cobre os emb*4 canais depois do pixel-unshuffle
        // (igual à entrada do mm.1); norm_dims vazio = tamanho certo.
        std::vector<uint64_t> nd = norm_dims.empty()
            ? std::vector<uint64_t>{(uint64_t)emb * 4} : norm_dims;
        tens.push_back({"mm.input_norm.weight", nd});
    }
    if (!sem_projetor) {
        tens.push_back({"mm.1.weight", {256, 128}});
        tens.push_back({"mm.1.bias", {128}});
        tens.push_back({"mm.2.weight", mm2_dims});
        tens.push_back({"mm.2.bias", {(uint64_t)proj}});
    }

    // Metadados (23 chaves; as 6 últimas são o tiling do LFM2.5-VL,
    // 1.5.1 — total_factor do sintético é 8, então 64 tokens = 4096 px).
    std::vector<std::pair<std::string, std::string>> dummy;  // (só para contar)
    (void)dummy;
    f.write("GGUF", 4);
    u32(3);
    u64(tens.size());
    u64(23);
    meta_str("general.architecture", "clip");
    meta_str("general.name", "mmproj-teste");
    meta_str("clip.projector_type", ruim ? "tipo-xyz" : projetor);
    meta_bool("clip.has_vision_encoder", true);
    meta_bool("clip.has_text_encoder", false);
    meta_bool("clip.use_gelu", true);
    meta_u32("clip.vision.block_count", 2);
    meta_u32("clip.vision.embedding_length", (uint32_t)emb);
    meta_u32("clip.vision.feed_forward_length", (uint32_t)ff);
    meta_u32("clip.vision.attention.head_count", (uint32_t)heads);
    meta_u32("clip.vision.patch_size", (uint32_t)patch);
    meta_u32("clip.vision.image_size", (uint32_t)img);
    meta_u32("clip.vision.projection_dim", (uint32_t)proj);
    meta_u32("clip.vision.projector.scale_factor", 2);
    meta_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    meta_arr_f32("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    meta_arr_f32("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    meta_u32("clip.vision.preproc_min_tiles", 2);
    meta_u32("clip.vision.preproc_max_tiles", 10);
    meta_u32("clip.vision.preproc_tile_size", 512);
    meta_f32("clip.vision.preproc_max_pixels_tolerance", 2.0f);
    meta_u32("clip.vision.image_min_pixels", 4096);
    meta_u32("clip.vision.image_max_pixels", 16384);

    // Infos dos tensores, com offsets alinhados em 32.
    std::vector<uint64_t> offs;
    uint64_t off = 0;
    std::vector<uint64_t> tamanhos;
    for (auto& t : tens) {
        uint64_t n = 1;
        for (auto d : t.dims) n *= d;
        tamanhos.push_back(4 * n);
        if (off % 32) off += 32 - (off % 32);
        offs.push_back(off);
        off += 4 * n;
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        str(tens[i].nome);
        u32((uint32_t)tens[i].dims.size());
        for (auto d : tens[i].dims) u64(d);
        u32(0);  // F32
        u64(offs[i]);
    }
    // Alinha a seção de dados em 32 e escreve os pesos zerados.
    std::streampos pos = f.tellp();
    size_t corpo = (size_t)pos;
    if (corpo % 32) {
        std::vector<char> pad(32 - (corpo % 32), 0);
        f.write(pad.data(), (std::streamsize)pad.size());
        corpo += pad.size();
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        size_t alvo = corpo + (size_t)offs[i];
        size_t agora = (size_t)f.tellp();
        if (alvo > agora) {
            std::vector<char> pad(alvo - agora, 0);
            f.write(pad.data(), (std::streamsize)pad.size());
        }
        size_t n_floats = tamanhos[i] / 4;
        std::vector<float> vals(n_floats);
        for (size_t k = 0; k < n_floats; ++k)
            vals[k] = fill > 0.f ? fill * (float)((k % 7) + 1) : 0.f;
        f.write((const char*)vals.data(), (std::streamsize)tamanhos[i]);
    }
}

static void teste_mmproj() {
    const std::string base = "/tmp/luna_testes_mmproj";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);

    // mmproj válido (lfm2): o validador aceita.
    escreve_mmproj_minimo(base + "/bom.gguf", "lfm2", false);
    GgufFile g;
    CHECA(g.load(base + "/bom.gguf"));
    CHECA(is_mmproj_file(g));
    MmprojInfo info;
    std::string err;
    CHECA(load_mmproj(g, base + "/bom.gguf", info, err));
    CHECA(info.valid);
    CHECA(info.problems.empty());
    CHECA(info.projector_type == "lfm2");
    CHECA(info.llm_family == "lfm2");
    CHECA(info.encoder.find("SigLIP") != std::string::npos);
    CHECA(info.has_vision_encoder && !info.has_text_encoder);
    CHECA(info.vision.block_count == 2 && info.vision.embedding_length == 64);
    CHECA(info.vision.patch_size == 4 && info.vision.image_size == 16);
    CHECA(info.vision.projection_dim == 64 && info.vision.scale_factor == 2);
    CHECA(info.vision.image_mean.size() == 3 && info.vision.image_std.size() == 3);
    // Tokens: imagem 16x16, patch 4 -> 16 patches, unshuffle x2 -> 4.
    CHECA(info.image_tokens_default() == 4);
    CHECA(info.image_tokens(32, 16) == 8);
    CHECA(info.image_tokens(3, 3) == -1);  // menor que um patch
    // 1.5.1 — tiling do LFM2.5-VL: os metadados preproc_* saem do
    // arquivo (ou os padrões quando o mmproj é antigo); tile 512
    // com patch 4 e scale 2 dá (512/4/2)^2 = 4096 tokens/tile.
    CHECA(info.vision.min_tiles == 2 && info.vision.max_tiles == 10);
    CHECA(info.vision.tile_size == 512);
    CHECA(std::fabs(info.vision.max_pixels_tolerance - 2.0f) < 1e-6f);
    CHECA(info.vision.min_image_tokens == 64 && info.vision.max_image_tokens == 256);
    CHECA(info.tile_tokens() == 4096);
    CHECA(info.file_bytes > 0);

    // Compatibilidade do par: lfm2 + hidden 64 ok; hidden errado e
    // família errada são recusados com o motivo em pt-BR.
    CHECA(mmproj_compat(info, "lfm2", 64).empty());
    CHECA(mmproj_compat(info, "lfm2.5", 64).empty());
    std::string c1 = mmproj_compat(info, "lfm2", 1024);
    CHECA(!c1.empty() && c1.find("nao bate") != std::string::npos);
    std::string c2 = mmproj_compat(info, "qwen2", 64);
    CHECA(!c2.empty() && c2.find("incompativel") != std::string::npos);
    // Sem hidden para conferir: só a família é checada.
    CHECA(mmproj_compat(info, "lfm2", 0).empty());

    // Outro tipo conhecido: qwen2vl_merger espera qwen2.
    escreve_mmproj_minimo(base + "/qwen.gguf", "qwen2vl_merger", false);
    MmprojInfo iq;
    CHECA(load_mmproj(base + "/qwen.gguf", iq, err));
    CHECA(iq.valid && iq.llm_family == "qwen2");
    CHECA(mmproj_compat(iq, "qwen2", 64).empty());
    CHECA(!mmproj_compat(iq, "lfm2", 64).empty());

    // mmproj inválido: tipo desconhecido + camada faltando -> recusado.
    escreve_mmproj_minimo(base + "/ruim.gguf", "lfm2", true);
    MmprojInfo ir;
    CHECA(load_mmproj(base + "/ruim.gguf", ir, err));
    CHECA(!ir.valid);
    CHECA(!ir.problems.empty());
    bool achou = false;
    for (auto& p : ir.problems) if (p.find("desconhecido") != std::string::npos || p.find("incompleta") != std::string::npos) achou = true;
    CHECA(achou);
    CHECA(!mmproj_compat(ir, "lfm2", 64).empty());

    // 1.4.3 — formato REAL do mmproj do LFM2.5-VL-1.6B (o que o
    // usuário viu no Termux): v.patch_embd.weight GGUF
    // [16, 16, 3, 1152] (patch 16, 3 canais, hidden 1152),
    // projection_dim 2048, metadados embedding_length 1152,
    // patch 16, imagem 256, FF 4304, 16 heads, scale x2. O
    // validador antigo marcava esse arquivo como INVÁLIDO com
    // 3 problemas falsos; agora tem que validar OK. O rótulo do
    // encoder também tem que ser o certo (SigLIP2 NaFlex, 27
    // camadas, hidden 1152 — não 12/768, que era o SigLIP2-B).
    // (block_count=2 aqui é do fixture mínimo, não do modelo
    // real, que tem 27 camadas; o que se testa são as dims do
    // patch_embd, a saída do projetor e os metadados.)
    escreve_mmproj_minimo(base + "/lfm25-real.gguf", "lfm2", false,
                          {16, 16, 3, 1152}, {128, 2048},
                          1152, 16, 256, 2048, 4304, 16);
    MmprojInfo il;
    CHECA(load_mmproj(base + "/lfm25-real.gguf", il, err));
    CHECA(il.valid);
    CHECA(il.problems.empty());
    CHECA(il.vision.embedding_length == 1152 && il.vision.patch_size == 16);
    CHECA(il.vision.projection_dim == 2048);
    CHECA(il.encoder.find("1152") != std::string::npos);
    CHECA(il.encoder.find("27") != std::string::npos);
    CHECA(mmproj_compat(il, "lfm2", 2048).empty());
    // Tokens do LFM2.5-VL real: imagem 256, patch 16 -> 256
    // patches, unshuffle x2 -> 64 tokens.
    CHECA(il.image_tokens_default() == 64);

    // 1.5.3 — norma de entrada do projetor OPCIONAL: o mmproj
    // OFICIAL do LFM2.5-VL-450M (201 tensores) não tem
    // mm.input_norm.weight (só mm.1/mm.2) e mesmo assim é válido.
    // O validador registra has_mm_input_norm; o encoder pula a
    // normalização nesse caso, como o llama.cpp ("in LFM2-VL input
    // norm is optional"). O mmproj "bom" (com norma) registra true.
    CHECA(info.has_mm_input_norm);
    escreve_mmproj_minimo(base + "/sem-norm.gguf", "lfm2", false,
                          {4, 4, 3, 64}, {128, 64}, 64, 4, 16, 64, 128, 2, 0.f, true);
    MmprojInfo isn;
    CHECA(load_mmproj(base + "/sem-norm.gguf", isn, err));
    CHECA(isn.valid);
    CHECA(isn.problems.empty());
    CHECA(!isn.has_mm_input_norm);
    CHECA(mmproj_compat(isn, "lfm2", 64).empty());
    // Norma PRESENTE com tamanho errado continua sendo problema.
    escreve_mmproj_minimo(base + "/norm-errada.gguf", "lfm2", false,
                          {4, 4, 3, 64}, {128, 64}, 64, 4, 16, 64, 128, 2, 0.f, false, {999});
    MmprojInfo ine;
    CHECA(load_mmproj(base + "/norm-errada.gguf", ine, err));
    CHECA(!ine.valid);
    bool achou_norm = false;
    for (auto& p : ine.problems) if (p.find("mm.input_norm") != std::string::npos) achou_norm = true;
    CHECA(achou_norm);
    // Sem o projetor (mm.1/mm.2) o mmproj continua inválido.
    escreve_mmproj_minimo(base + "/sem-projetor.gguf", "lfm2", false,
                          {4, 4, 3, 64}, {128, 64}, 64, 4, 16, 64, 128, 2, 0.f, false, {}, true);
    MmprojInfo isp;
    CHECA(load_mmproj(base + "/sem-projetor.gguf", isp, err));
    CHECA(!isp.valid);
    bool achou_proj = false;
    for (auto& p : isp.problems) if (p.find("projetor") != std::string::npos) achou_proj = true;
    CHECA(achou_proj);

    // 1.4.3 — a ordem ANTIGA (PyTorch) tem que continuar sendo
    // recusada: patch_embd [64, 3, 4, 4] não é formato GGUF.
    escreve_mmproj_minimo(base + "/patch-ordem-antiga.gguf", "lfm2", false,
                          {64, 3, 4, 4}, {128, 64});
    MmprojInfo io;
    CHECA(load_mmproj(base + "/patch-ordem-antiga.gguf", io, err));
    CHECA(!io.valid);
    bool achou_patch = false;
    for (auto& p : io.problems) if (p.find("patch_embd") != std::string::npos) achou_patch = true;
    CHECA(achou_patch);
    // Saída do projetor na ordem antiga também é recusada:
    // mm.2 GGUF [64, 128] tem saída dims[1] = 128, não 64.
    escreve_mmproj_minimo(base + "/mm2-ordem-antiga.gguf", "lfm2", false,
                          {4, 4, 3, 64}, {64, 128});
    MmprojInfo im;
    CHECA(load_mmproj(base + "/mm2-ordem-antiga.gguf", im, err));
    CHECA(!im.valid);
    bool achou_mm = false;
    for (auto& p : im.problems) if (p.find("projetor") != std::string::npos) achou_mm = true;
    CHECA(achou_mm);

    // Arquivo que não é mmproj: arch gpt2 -> load_mmproj devolve false.
    escreve_gguf_minimo(base + "/nao-mmproj.gguf", "gpt2");
    MmprojInfo in;
    CHECA(!load_mmproj(base + "/nao-mmproj.gguf", in, err));
    CHECA(!err.empty());
    // Arquivo inexistente.
    MmprojInfo ix;
    CHECA(!load_mmproj(base + "/nao-existe.gguf", ix, err));

    // Cabeçalho de imagem: PPM e PNG (só dimensões, sem pixels).
    {
        std::ofstream f(base + "/foto.ppm", std::ios::binary);
        f << "P6\n4 3\n255\n";
        std::vector<char> px(4 * 3 * 3, 0);
        f.write(px.data(), (std::streamsize)px.size());
    }
    int w = 0, h = 0;
    std::string fmt;
    CHECA(read_image_size(base + "/foto.ppm", w, h, fmt, err));
    CHECA(w == 4 && h == 3 && fmt == "PPM");
    {
        std::ofstream f(base + "/foto.png", std::ios::binary);
        unsigned char png[29] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                                 0, 0, 0, 13, 'I', 'H', 'D', 'R',
                                 0, 0, 0, 10,  // largura 10
                                 0, 0, 0, 20,  // altura 20
                                 8, 2, 0, 0, 0};
        f.write((const char*)png, 29);
    }
    CHECA(read_image_size(base + "/foto.png", w, h, fmt, err));
    CHECA(w == 10 && h == 20 && fmt == "PNG");
    CHECA(!read_image_size(base + "/nao-existe.png", w, h, fmt, err));
    { std::ofstream f(base + "/lixo.bin", std::ios::binary); f << "nada aqui"; }
    CHECA(!read_image_size(base + "/lixo.bin", w, h, fmt, err));

    fs::remove_all(base, ec);
}


static bool todos_finitos(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

static void teste_jpeg() {
    // Decodificador JPEG baseline (1.5.1): os fixtures são JPEGs de
    // verdade (gerados por tools/gerar_jpeg_teste.py, embutidos em
    // tests/jpeg_fixtures.h). Os pixels esperados foram conferidos
    // contra o PIL na geração; a tolerância cobre a diferença entre
    // a IDCT float do luna e a do libjpeg (±4 em 4:4:4/cinza, ±6 em
    // 4:2:0 com upsampling por vizinho mais próximo).
    const std::string base = "/tmp/luna_testes_jpeg";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);
    auto escreve = [&](const std::string& nome, const unsigned char* dados, size_t n) {
        std::ofstream f(base + "/" + nome, std::ios::binary);
        f.write((const char*)dados, (std::streamsize)n);
    };
    auto perto = [](int a, int b, int tol) { return std::abs(a - b) <= tol; };
    auto px = [](const ImagePixels& im, int x, int y, int c) {
        return (int)im.rgb[((size_t)y * im.w + (size_t)x) * 3 + c];
    };
    ImagePixels im;
    std::string err;

    // 4:4:4, 8x8, vermelho sólido (PIL, q95): tudo ~ (255, 0, 0).
    escreve("444.jpg", kJpeg444_8x8, sizeof(kJpeg444_8x8));
    CHECA(decode_image(base + "/444.jpg", im, err));
    CHECA(im.w == 8 && im.h == 8);
    {
        bool ok = true;
        for (int y = 0; y < 8 && ok; ++y)
            for (int x = 0; x < 8 && ok; ++x)
                ok = perto(px(im, x, y, 0), 255, 4) && perto(px(im, x, y, 1), 0, 4) &&
                     perto(px(im, x, y, 2), 0, 4);
        CHECA(ok);
    }
    // 4:2:0, 16x16, gradiente (PIL, q90): amostras conferidas com o PIL.
    // Tolerância ±12 (não ±4): o luna faz upsampling de croma por
    // vizinho mais próximo e o libjpeg usa o "fancy upsampling"
    // (filtro triangular) — num gradiente, os dois diferem em até
    // ~meio passo de croma por pixel, o que dá ~9 no RGB. É uma
    // diferença documentada do algoritmo (ver jpeg.h), não erro de
    // decodificação: os cantos (0,0) e (15,15) batem em ±6.
    escreve("420.jpg", kJpeg420_16x16, sizeof(kJpeg420_16x16));
    CHECA(decode_image(base + "/420.jpg", im, err));
    CHECA(im.w == 16 && im.h == 16);
    CHECA(perto(px(im, 0, 0, 0), 4, 6) && perto(px(im, 0, 0, 1), 40, 6) && perto(px(im, 0, 0, 2), 190, 6));
    CHECA(perto(px(im, 7, 8, 0), 115, 12) && perto(px(im, 7, 8, 1), 40, 12) && perto(px(im, 7, 8, 2), 123, 12));
    CHECA(perto(px(im, 15, 15, 0), 250, 6) && perto(px(im, 15, 15, 1), 40, 6) && perto(px(im, 15, 15, 2), 51, 6));
    CHECA(perto(px(im, 3, 12, 0), 51, 12) && perto(px(im, 3, 12, 1), 40, 12) && perto(px(im, 3, 12, 2), 171, 12));
    // Cinza, 8x8, gradiente (PIL, q95): R=G=B em cada pixel.
    escreve("cinza.jpg", kJpegCinza_8x8, sizeof(kJpegCinza_8x8));
    CHECA(decode_image(base + "/cinza.jpg", im, err));
    CHECA(im.w == 8 && im.h == 8);
    CHECA(perto(px(im, 0, 0, 0), 0, 4) && px(im, 0, 0, 0) == px(im, 0, 0, 1) && px(im, 0, 0, 1) == px(im, 0, 0, 2));
    CHECA(perto(px(im, 4, 4, 0), 145, 4) && px(im, 4, 4, 0) == px(im, 4, 4, 1) && px(im, 4, 4, 1) == px(im, 4, 4, 2));
    CHECA(perto(px(im, 7, 7, 0), 255, 4) && px(im, 7, 7, 0) == px(im, 7, 7, 1) && px(im, 7, 7, 1) == px(im, 7, 7, 2));
    // Restart (codificador próprio, 4:2:0, 34x18, RST a cada 2 MCUs,
    // tamanho ímpar). Interior das metades: preciso (±6). Na borda
    // entre as metades (x=16/17) o pixel é uma mistura vermelho/azul
    // e o valor exato depende do upsampling de croma (vizinho mais
    // próximo no luna, triangular no libjpeg): confere só que é uma
    // mistura (R e B altos, G baixo) em vez do valor exato — a borda
    // exata é conferida no fixture 4:4:4 abaixo, sem upsampling.
    escreve("restart.jpg", kJpegRestart_34x18, sizeof(kJpegRestart_34x18));
    CHECA(decode_image(base + "/restart.jpg", im, err));
    CHECA(im.w == 34 && im.h == 18);
    CHECA(perto(px(im, 4, 9, 0), 254, 6) && perto(px(im, 4, 9, 1), 0, 6) && perto(px(im, 4, 9, 2), 0, 6));
    CHECA(perto(px(im, 29, 9, 0), 0, 6) && perto(px(im, 29, 9, 1), 1, 6) && perto(px(im, 29, 9, 2), 254, 6));
    CHECA(px(im, 16, 0, 0) > 100 && px(im, 16, 0, 0) < 220 && px(im, 16, 0, 2) > 80 &&
          px(im, 16, 0, 2) < 190 && px(im, 16, 0, 1) < 60);
    CHECA(px(im, 17, 17, 0) > 40 && px(im, 17, 17, 0) < 140 && px(im, 17, 17, 2) > 90 &&
          px(im, 17, 17, 2) < 180 && px(im, 17, 17, 1) < 30);
    // Restart 4:4:4 (mesma imagem): sem upsampling, a borda é exata.
    escreve("restart444.jpg", kJpegRestart444_34x18, sizeof(kJpegRestart444_34x18));
    CHECA(decode_image(base + "/restart444.jpg", im, err));
    CHECA(im.w == 34 && im.h == 18);
    CHECA(perto(px(im, 4, 9, 0), 254, 4) && perto(px(im, 4, 9, 1), 0, 4) && perto(px(im, 4, 9, 2), 0, 4));
    CHECA(perto(px(im, 29, 9, 0), 0, 4) && perto(px(im, 29, 9, 1), 0, 4) && perto(px(im, 29, 9, 2), 254, 4));
    CHECA(perto(px(im, 16, 0, 0), 254, 4) && perto(px(im, 16, 0, 1), 3, 4) && perto(px(im, 16, 0, 2), 0, 4));
    CHECA(perto(px(im, 17, 17, 0), 0, 4) && perto(px(im, 17, 17, 1), 0, 4) && perto(px(im, 17, 17, 2), 253, 4));
    // Progressivo: recusado com mensagem clara (não é baseline).
    escreve("prog.jpg", kJpegProgressivo_8x8, sizeof(kJpegProgressivo_8x8));
    CHECA(!decode_image(base + "/prog.jpg", im, err));
    CHECA(err.find("progressivo") != std::string::npos);
    // Truncado (metade do fixture 4:4:4): recusado, sem crash.
    {
        std::ofstream f(base + "/cortado.jpg", std::ios::binary);
        f.write((const char*)kJpeg444_8x8, (std::streamsize)(sizeof(kJpeg444_8x8) / 2));
    }
    CHECA(!decode_image(base + "/cortado.jpg", im, err));
    CHECA(err.find("JPEG") != std::string::npos);

    fs::remove_all(base, ec);
}

static void teste_tiling() {
    // Plano de tiling do LFM2.5-VL (1.5.1), conferido contra o
    // processador oficial (transformers Lfm2VlImageProcessorFast,
    // funções rodadas em Python com patch 16, scale 2, min 64,
    // max 256, tile 512, tol 2.0). O limite de 256 tokens é POR
    // VISTA (tile ou thumbnail); o total é (n_tiles + 1) * 256.
    TileConfig cfg;  // padrões: min 2, max 10, tile 512, tol 2.0
    auto plano = [&](int w, int h) { return plan_lfm2_tiling(w, h, 16, 2, cfg); };
    {
        TilePlan p = plano(512, 512);
        CHECA(!p.tiled && p.overview_w == 512 && p.overview_h == 512);
        CHECA(p.overview_tokens == 256 && p.total_tokens == 256);
        p = plano(1024, 1024);
        CHECA(p.tiled && p.grid_cols == 2 && p.grid_rows == 2);
        CHECA(p.overview_w == 512 && p.overview_h == 512);
        CHECA(p.tile_tokens == 256 && p.total_tokens == 5 * 256);
        p = plano(2000, 600);
        CHECA(p.tiled && p.grid_cols == 3 && p.grid_rows == 1);
        CHECA(p.overview_w == 928 && p.overview_h == 256);
        // Thumbnail 928x256: 29x8 = 232 tokens (não 256 — o limite
        // é um teto, não um valor fixo); total 3*256 + 232 = 1000.
        CHECA(p.overview_tokens == 232 && p.total_tokens == 1000);
        p = plano(400, 600);
        CHECA(!p.tiled && p.overview_w == 384 && p.overview_h == 608);
        CHECA(p.overview_tokens == 228 && p.total_tokens == 228);
        p = plano(720, 1600);
        CHECA(p.tiled && p.grid_cols == 2 && p.grid_rows == 4);
        CHECA(p.overview_w == 320 && p.overview_h == 736);
        CHECA(p.overview_tokens == 230 && p.total_tokens == 8 * 256 + 230);
        p = plano(1080, 1920);
        CHECA(p.tiled && p.grid_cols == 2 && p.grid_rows == 4);
        CHECA(p.overview_w == 384 && p.overview_h == 672);
        CHECA(p.overview_tokens == 252 && p.total_tokens == 8 * 256 + 252);
        p = plano(2560, 1440);
        CHECA(p.tiled && p.grid_cols == 4 && p.grid_rows == 2);
        CHECA(p.overview_w == 672 && p.overview_h == 384);
        CHECA(p.overview_tokens == 252 && p.total_tokens == 8 * 256 + 252);
        p = plano(4032, 3024);  // foto de celular
        CHECA(p.tiled && p.grid_cols == 3 && p.grid_rows == 2);
        CHECA(p.overview_w == 576 && p.overview_h == 416);
        CHECA(p.overview_tokens == 234 && p.total_tokens == 6 * 256 + 234);
        p = plano(300, 500);
        CHECA(!p.tiled && p.overview_w == 288 && p.overview_h == 512);
        CHECA(p.overview_tokens == 144 && p.total_tokens == 144);
        p = plano(100, 5000);
        CHECA(!p.tiled && p.overview_w == 64 && p.overview_h == 3616);
        CHECA(p.overview_tokens == 226);
    }
    // smart_resize_dims direto: 400x600 é o caso que muda com
    // float (416x608) e fica certo com double (384x608).
    {
        int ow = 0, oh = 0;
        smart_resize_dims(400, 600, 32, 64, 256, ow, oh);
        CHECA(ow == 384 && oh == 608);
        smart_resize_dims(100, 5000, 32, 64, 256, ow, oh);
        CHECA(ow == 64 && oh == 3616);
    }
    // min_tiles == max_tiles == 1 (do_image_splitting=false): nunca
    // tem tiling, mesmo para foto grande.
    {
        TileConfig c1;
        c1.min_tiles = 1; c1.max_tiles = 1;
        TilePlan p = plan_lfm2_tiling(1024, 1024, 16, 2, c1);
        CHECA(!p.tiled && p.total_tokens == 256);
    }
    // Grade pequena (mmproj sintético, patch 4, scale 2, tile 64):
    // 256x256 vira grade 3x3 (oráculo Python), thumbnail 128x128,
    // 64 tokens/tile, total 9*64 + 256 = 832.
    {
        TileConfig c64;
        c64.tile_size = 64;
        TilePlan p = plan_lfm2_tiling(256, 256, 4, 2, c64);
        CHECA(p.tiled && p.grid_cols == 3 && p.grid_rows == 3);
        CHECA(p.overview_w == 128 && p.overview_h == 128);
        CHECA(p.tile_tokens == 64 && p.overview_tokens == 256);
        CHECA(p.total_tokens == 832);
        p = plan_lfm2_tiling(64, 64, 4, 2, c64);
        CHECA(!p.tiled && p.overview_tokens == 64 && p.total_tokens == 64);
    }
    // tile_config_for saneia valores absurdos do metadata.
    {
        MmprojInfo m;
        m.vision.patch_size = 4; m.vision.scale_factor = 2;
        m.vision.min_tiles = 0; m.vision.max_tiles = 0;
        m.vision.tile_size = 0; m.vision.max_pixels_tolerance = 0.f;
        m.vision.min_image_tokens = 0; m.vision.max_image_tokens = 0;
        TileConfig c = tile_config_for(m);
        CHECA(c.min_tiles == 1 && c.max_tiles == 1 && c.tile_size == 8);
        CHECA(std::fabs(c.tolerance - 2.0f) < 1e-6f);
        CHECA(c.min_tokens == 64 && c.max_tokens == 256);
    }

    // --- vistas: ordem, dimensões e conteúdo ---
    // Imagem 256x256, metade esquerda vermelha, direita azul, com
    // o mmproj sintético (patch 4, scale 2) e tile 64: 9 tiles em
    // ordem de linha + thumbnail por último.
    const std::string base = "/tmp/luna_testes_tiling";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);
    escreve_mmproj_minimo(base + "/bom.gguf", "lfm2", false,
                          {4, 4, 3, 64}, {128, 64}, 64, 4, 16, 64, 128, 2, 0.01f);
    GgufFile g;
    CHECA(g.load(base + "/bom.gguf"));
    MmprojInfo info;
    std::string err;
    CHECA(load_mmproj(g, base + "/bom.gguf", info, err));
    CHECA(info.valid);
    TileConfig c64 = tile_config_for(info);
    c64.tile_size = 64;
    ImagePixels in;
    in.w = 256; in.h = 256;
    in.rgb.assign(256 * 256 * 3, 0);
    for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 256; ++x) {
            size_t i = ((size_t)y * 256 + (size_t)x) * 3;
            if (x < 128) { in.rgb[i] = 255; } else { in.rgb[i + 2] = 255; }
        }
    std::vector<ImageView> views;
    CHECA(preprocess_image_tiled(in, info, c64, views, err));
    CHECA(views.size() == 10);
    for (int i = 0; i < 9; ++i) {
        CHECA(!views[i].thumbnail && views[i].w == 64 && views[i].h == 64);
        CHECA(views[i].row == i / 3 + 1 && views[i].col == i % 3 + 1);
    }
    CHECA(views[9].thumbnail && views[9].w == 128 && views[9].h == 128);
    CHECA(views[9].row == 0 && views[9].col == 0);
    // Conteúdo: tile (1,1) é vermelho, (1,3) é azul (centro do tile,
    // longe da borda do resize). Vermelho normalizado (mean/std 0.5)
    // é (1, -1, -1); azul é (-1, -1, 1).
    auto centro = [&](const ImageView& v) {
        size_t i = ((size_t)(v.h / 2) * v.w + (size_t)(v.w / 2)) * 3;
        return std::array<float, 3>{v.norm[i], v.norm[i + 1], v.norm[i + 2]};
    };
    {
        auto c = centro(views[0]);  // tile (1,1)
        CHECA(std::fabs(c[0] - 1.f) < 1e-4f && std::fabs(c[1] + 1.f) < 1e-4f && std::fabs(c[2] + 1.f) < 1e-4f);
        c = centro(views[2]);  // tile (1,3)
        CHECA(std::fabs(c[0] + 1.f) < 1e-4f && std::fabs(c[1] + 1.f) < 1e-4f && std::fabs(c[2] - 1.f) < 1e-4f);
        c = centro(views[6]);  // tile (3,1)
        CHECA(std::fabs(c[0] - 1.f) < 1e-4f);
        c = centro(views[8]);  // tile (3,3)
        CHECA(std::fabs(c[2] - 1.f) < 1e-4f);
    }
    // Encoder por vista: 64 tokens/tile, 256 no thumbnail, total
    // 832; tiles de cores diferentes dão embeddings diferentes.
    VisionEncoder enc;
    CHECA(enc.load(g, info, err));
    CHECA(enc.n_tokens_for(36, 36) == 25);  // ceil, não floor (1.5.1)
    CHECA(enc.n_tokens_for(64, 64) == 64);
    CHECA(enc.n_tokens_for(128, 128) == 256);
    {
        int total = 0;
        std::vector<float> emb_t11, emb_t13;
        for (size_t vi = 0; vi < views.size(); ++vi) {
            std::vector<float> toks;
            CHECA(enc.encode(views[vi].norm, views[vi].w, views[vi].h, toks, err));
            int nt = (int)(toks.size() / 64);
            CHECA(nt == enc.n_tokens_for(views[vi].w, views[vi].h));
            total += nt;
            if (vi == 0) emb_t11 = toks;
            if (vi == 2) emb_t13 = toks;
            CHECA(todos_finitos(toks));
        }
        CHECA(total == 832);
        CHECA(emb_t11.size() == emb_t13.size() && emb_t11.size() > 0);
        bool dif = false;
        for (size_t i = 0; i < emb_t11.size(); ++i)
            if (std::fabs(emb_t11[i] - emb_t13[i]) > 1e-6f) { dif = true; break; }
        CHECA(dif);
    }

    fs::remove_all(base, ec);
}

static void teste_visao() {
    const std::string base = "/tmp/luna_testes_visao";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);

    // --- pixel-unshuffle: ordem exata do clip.cpp LFM2 ---
    // tokens 4x4, embd 2, scale 2: o patch (x,y) vai para o token
    // (x/2, y/2) com canal e + 2*(x%2) + 4*(y%2).
    {
        std::vector<float> tok(4 * 4 * 2);
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x)
                for (int e = 0; e < 2; ++e)
                    tok[(y * 4 + x) * 2 + e] = (float)(100 * y + 10 * x + e);
        auto out = pixel_unshuffle(tok, 4, 4, 2, 2);
        CHECA(out.size() == 2 * 2 * 8);
        // token (0,0) = patches (0..1, 0..1): canais [e, e+2, e+4, e+6]
        CHECA(out[0] == 0.f && out[1] == 1.f);    // patch (0,0), e=0,1
        CHECA(out[2] == 10.f && out[3] == 11.f);  // patch (1,0)
        CHECA(out[4] == 100.f && out[5] == 101.f);// patch (0,1)
        CHECA(out[6] == 110.f && out[7] == 111.f);// patch (1,1)
        // token (1,1) = patches (2..3, 2..3)
        size_t b = (1 * 2 + 1) * 8;
        CHECA(out[b] == 220.f && out[b + 2] == 230.f && out[b + 4] == 320.f && out[b + 6] == 330.f);
        // scale 1 = identidade.
        auto id = pixel_unshuffle(tok, 4, 4, 2, 1);
        CHECA(id == tok);
    }

    // --- decodificação: PPM, BMP, PNG (pixels de verdade) ---
    ImagePixels px;
    std::string err;
    // PPM 2x2: vermelho, verde / azul, branco.
    {
        std::ofstream f(base + "/img.ppm", std::ios::binary);
        f << "P6\n2 2\n255\n";
        unsigned char dat[12] = {255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255};
        f.write((const char*)dat, 12);
    }
    CHECA(decode_image(base + "/img.ppm", px, err));
    CHECA(px.w == 2 && px.h == 2 && px.rgb.size() == 12);
    CHECA(px.rgb[0] == 255 && px.rgb[1] == 0 && px.rgb[2] == 0);
    CHECA(px.rgb[3] == 0 && px.rgb[4] == 255 && px.rgb[5] == 0);
    CHECA(px.rgb[6] == 0 && px.rgb[7] == 0 && px.rgb[8] == 255);
    CHECA(px.rgb[9] == 255 && px.rgb[10] == 255 && px.rgb[11] == 255);
    // BMP 24 bits 2x2, bottom-up (mesmos pixels, ordem BGR no arquivo).
    {
        std::ofstream f(base + "/img.bmp", std::ios::binary);
        unsigned char hdr[54] = {0};
        hdr[0] = 'B'; hdr[1] = 'M';
        hdr[10] = 54; hdr[14] = 40; hdr[18] = 2; hdr[22] = 2;
        hdr[26] = 1; hdr[28] = 24;
        f.write((const char*)hdr, 54);
        // linha de baixo (azul, branco) + pad, linha de cima (vermelho, verde) + pad
        unsigned char rows[16] = {255, 0, 0, 255, 255, 255, 0, 0,
                                  0, 0, 255, 0, 255, 0, 0, 0};
        f.write((const char*)rows, 16);
    }
    CHECA(decode_image(base + "/img.bmp", px, err));
    CHECA(px.w == 2 && px.h == 2);
    CHECA(px.rgb[0] == 255 && px.rgb[1] == 0 && px.rgb[2] == 0);
    CHECA(px.rgb[9] == 255 && px.rgb[10] == 255 && px.rgb[11] == 255);
    // PNG 2x2 RGB (gerado com zlib em Python): linha 0 = vermelho,
    // verde; linha 1 = vermelho, verde. Testa inflate + unfiltro.
    {
        std::ofstream f(base + "/img.png", std::ios::binary);
        unsigned char png[74] = {
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a, 0x73,
            0x00, 0x00, 0x00, 0x11, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xc0, 0xf0, 0x1f,
            0x8c, 0x80, 0x18, 0x00, 0x1d, 0xf0, 0x03, 0xfd, 0xd3, 0xd0, 0x7d, 0x26, 0x00, 0x00, 0x00, 0x00,
            0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
        f.write((const char*)png, 74);
    }
    CHECA(decode_image(base + "/img.png", px, err));
    CHECA(px.w == 2 && px.h == 2);
    CHECA(px.rgb[0] == 255 && px.rgb[1] == 0 && px.rgb[2] == 0);
    CHECA(px.rgb[3] == 0 && px.rgb[4] == 255 && px.rgb[5] == 0);
    // JPEG falso (só o SOI, sem quadro): recusado com mensagem clara.
    // O JPEG de verdade agora decodifica — ver teste_jpeg().
    {
        std::ofstream f(base + "/img.jpg", std::ios::binary);
        unsigned char jpg[4] = {0xFF, 0xD8, 0xFF, 0xE0};
        f.write((const char*)jpg, 4);
    }
    CHECA(!decode_image(base + "/img.jpg", px, err));
    CHECA(err.find("JPEG") != std::string::npos);
    // Arquivo que não é imagem.
    { std::ofstream f(base + "/lixo.bin", std::ios::binary); f << "nada aqui"; }
    CHECA(!decode_image(base + "/lixo.bin", px, err));

    // --- preprocess: smart resize do clip LFM2 ---
    // Imagem 16x16 com o mmproj sintético (patch 4, scale 2):
    // total_factor 8, mín. 64 tokens -> 64x64.
    escreve_mmproj_minimo(base + "/bom.gguf", "lfm2", false,
                          {4, 4, 3, 64}, {128, 64}, 64, 4, 16, 64, 128, 2, 0.01f);
    GgufFile g;
    CHECA(g.load(base + "/bom.gguf"));
    MmprojInfo info;
    CHECA(load_mmproj(g, base + "/bom.gguf", info, err));
    CHECA(info.valid);
    {
        ImagePixels in;
        in.w = 16; in.h = 16;
        in.rgb.assign(16 * 16 * 3, 0);
        for (int i = 0; i < 16 * 16; ++i) { in.rgb[i * 3] = 255; }  // tudo vermelho
        std::vector<float> norm;
        int ow = 0, oh = 0;
        CHECA(preprocess_image(in, info, norm, ow, oh, err));
        CHECA(ow == 64 && oh == 64);
        CHECA(norm.size() == (size_t)64 * 64 * 3);
        // Vermelho (255,0,0), mean/std 0.5: (1, -1, -1).
        CHECA(std::fabs(norm[0] - 1.f) < 1e-5f && std::fabs(norm[1] + 1.f) < 1e-5f &&
              std::fabs(norm[2] + 1.f) < 1e-5f);
        CHECA(todos_finitos(norm));
    }

    // --- encoder: forma, determinismo e fluxo do sinal ---
    VisionEncoder enc;
    CHECA(enc.load(g, info, err));
    CHECA(enc.llm_hidden() == 64);
    CHECA(enc.n_tokens_for(64, 64) == 64);
    {
        // Imagem vermelha 16x16 -> preprocess 64x64 -> 64 tokens x 64 dims.
        ImagePixels in;
        in.w = 16; in.h = 16;
        in.rgb.assign(16 * 16 * 3, 0);
        for (int i = 0; i < 16 * 16; ++i) in.rgb[i * 3] = 255;
        std::vector<float> norm;
        int ow = 0, oh = 0;
        CHECA(preprocess_image(in, info, norm, ow, oh, err));
        std::vector<float> tok1, tok2;
        CHECA(enc.encode(norm, ow, oh, tok1, err));
        CHECA(tok1.size() == (size_t)64 * 64);
        CHECA(todos_finitos(tok1));
        CHECA(enc.encode(norm, ow, oh, tok2, err));
        CHECA(tok1 == tok2);  // determinístico
        // Imagem azul: os embeddings TÊM que mudar (o sinal atravessa
        // o encoder; com pesos zerados não mudariam).
        ImagePixels in2;
        in2.w = 16; in2.h = 16;
        in2.rgb.assign(16 * 16 * 3, 0);
        for (int i = 0; i < 16 * 16; ++i) in2.rgb[i * 3 + 2] = 255;
        std::vector<float> norm2;
        CHECA(preprocess_image(in2, info, norm2, ow, oh, err));
        std::vector<float> tok3;
        CHECA(enc.encode(norm2, ow, oh, tok3, err));
        float diff = 0.f;
        for (size_t i = 0; i < tok1.size(); ++i) diff = std::max(diff, std::fabs(tok1[i] - tok3[i]));
        CHECA(diff > 1e-6f);
        // E imagem toda preta também difere da vermelha.
        ImagePixels in3;
        in3.w = 16; in3.h = 16;
        in3.rgb.assign(16 * 16 * 3, 0);
        std::vector<float> norm3;
        CHECA(preprocess_image(in3, info, norm3, ow, oh, err));
        std::vector<float> tok4;
        CHECA(enc.encode(norm3, ow, oh, tok4, err));
        float diff2 = 0.f;
        for (size_t i = 0; i < tok1.size(); ++i) diff2 = std::max(diff2, std::fabs(tok1[i] - tok4[i]));
        CHECA(diff2 > 1e-6f);
    }
    // Encoder recusa projetor que não é lfm2.
    {
        escreve_mmproj_minimo(base + "/qwen.gguf", "qwen2vl_merger", false);
        GgufFile gq;
        CHECA(gq.load(base + "/qwen.gguf"));
        MmprojInfo iq;
        CHECA(load_mmproj(gq, base + "/qwen.gguf", iq, err));
        VisionEncoder encq;
        CHECA(!encq.load(gq, iq, err));
        CHECA(err.find("lfm2") != std::string::npos);
    }
    // Encoder com pesos zerados: forma ok, tudo finito (o pipeline
    // não quebra mesmo sem sinal).
    {
        escreve_mmproj_minimo(base + "/zero.gguf", "lfm2", false);
        GgufFile gz;
        CHECA(gz.load(base + "/zero.gguf"));
        MmprojInfo iz;
        CHECA(load_mmproj(gz, base + "/zero.gguf", iz, err));
        VisionEncoder encz;
        CHECA(encz.load(gz, iz, err));
        ImagePixels in;
        in.w = 16; in.h = 16;
        in.rgb.assign(16 * 16 * 3, 128);
        std::vector<float> norm;
        int ow = 0, oh = 0;
        CHECA(preprocess_image(in, iz, norm, ow, oh, err));
        std::vector<float> tok;
        CHECA(encz.encode(norm, ow, oh, tok, err));
        CHECA(tok.size() == (size_t)64 * 64 && todos_finitos(tok));
    }
    // 1.5.3 — encoder com mmproj SEM mm.input_norm (o formato REAL
    // do LFM2.5-VL-450M, 201 tensores): carrega sem erro, codifica,
    // e imagens diferentes geram embeddings diferentes — o sinal
    // atravessa o projetor sem a normalização de entrada.
    {
        escreve_mmproj_minimo(base + "/sem-norm.gguf", "lfm2", false,
                              {4, 4, 3, 64}, {128, 64}, 64, 4, 16, 64, 128, 2, 0.01f, true);
        GgufFile gs;
        CHECA(gs.load(base + "/sem-norm.gguf"));
        MmprojInfo is;
        CHECA(load_mmproj(gs, base + "/sem-norm.gguf", is, err));
        CHECA(is.valid && !is.has_mm_input_norm);
        VisionEncoder encs;
        CHECA(encs.load(gs, is, err));
        auto codifica_cor = [&](int canal) {
            ImagePixels in;
            in.w = 16; in.h = 16;
            in.rgb.assign(16 * 16 * 3, 0);
            for (int i = 0; i < 16 * 16; ++i) in.rgb[i * 3 + canal] = 255;
            std::vector<float> norm;
            int ow = 0, oh = 0;
            CHECA(preprocess_image(in, is, norm, ow, oh, err));
            std::vector<float> tok;
            CHECA(encs.encode(norm, ow, oh, tok, err));
            CHECA(tok.size() == (size_t)64 * 64 && todos_finitos(tok));
            return tok;
        };
        std::vector<float> t_verm = codifica_cor(0);
        std::vector<float> t_azul = codifica_cor(2);
        float diff = 0.f;
        for (size_t i = 0; i < t_verm.size(); ++i)
            diff = std::max(diff, std::fabs(t_verm[i] - t_azul[i]));
        CHECA(diff > 1e-6f);
    }
    // Encoder recusa mmproj sem o projetor (mm.1/mm.2).
    {
        escreve_mmproj_minimo(base + "/sem-projetor.gguf", "lfm2", false,
                              {4, 4, 3, 64}, {128, 64}, 64, 4, 16, 64, 128, 2, 0.f, false, {}, true);
        GgufFile gp;
        CHECA(gp.load(base + "/sem-projetor.gguf"));
        MmprojInfo ip;
        CHECA(load_mmproj(gp, base + "/sem-projetor.gguf", ip, err));
        CHECA(!ip.valid);
        VisionEncoder encp;
        CHECA(!encp.load(gp, ip, err));
        CHECA(err.find("mm.1.weight") != std::string::npos);
    }

    fs::remove_all(base, ec);
}

static void teste_gpu() {
    // A GPU é opcional: estes testes valem com e sem Vulkan no build e
    // com e sem dispositivo. O LUNA_GPU=0 aqui garante o desligamento
    // (o modo é lido uma vez por processo — este teste roda primeiro).
    setenv("LUNA_GPU", "0", 1);
    setenv("LUNA_GPU_CACHE", "1", 1);
#ifdef LUNA_VULKAN
    CHECA(gpu_built_with_vulkan());
#else
    CHECA(!gpu_built_with_vulkan());
#endif
    CHECA(gpu_mode() == GpuMode::Off);
    CHECA(!gpu_maybe_available());
    // A sonda não derruba nada e é estável entre chamadas.
    GpuDeviceInfo d1 = gpu_probe();
    GpuDeviceInfo d2 = gpu_probe();
    CHECA(d1.available == d2.available);
    CHECA(d1.built_with_vulkan == gpu_built_with_vulkan());
    if (!d1.available) CHECA(!d1.reason.empty());
    // Relatório não vazio e em pt-BR.
    std::string rep = gpu_report();
    CHECA(!rep.empty());
    CHECA(rep.find("GPU") != std::string::npos);
    // Com a GPU desligada, gpu_matmul devolve false e NÃO toca na saída.
    {
        float x[4] = {1, 2, 3, 4};
        float w[8] = {1, 0, 0, 0, 0, 1, 0, 0};
        float o[2] = {-777.f, -777.f};
        TensorInfo t;
        t.type = GgmlType::F32;
        t.data = w;
        CHECA(!gpu_matmul(o, x, t, 4, 2, 1));
        CHECA(o[0] == -777.f && o[1] == -777.f);
    }
    // Referência F32 == produto escalar direto (matriz 37x53, lote 3).
    {
        const int NI = 37, NO = 53, B = 3;
        uint32_t s = 999;
        auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return (float)((s >> 8) & 0xFFFF) / 65535.0f - 0.5f;
        };
        std::vector<float> x((size_t)B * NI), w((size_t)NO * NI), ref((size_t)B * NO), got((size_t)B * NO);
        for (auto& v : x) v = rnd();
        for (auto& v : w) v = rnd();
        CHECA(gpu_reference_gemm(ref.data(), x.data(), w.data(), GgmlType::F32, NI, NO, B));
        for (int b = 0; b < B; ++b)
            for (int i = 0; i < NO; ++i) {
                double acc = 0;
                for (int j = 0; j < NI; ++j) acc += (double)w[(size_t)i * NI + j] * x[(size_t)b * NI + j];
                got[(size_t)b * NO + i] = (float)acc;
            }
        double maxd = 0, maxa = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            maxd = std::max(maxd, (double)std::fabs((double)ref[i] - (double)got[i]));
            maxa = std::max(maxa, (double)std::fabs((double)ref[i]));
        }
        CHECA(maxd < 1e-4 * (1.0 + maxa));
    }
    // Referência Q4_K == dequant_q4_K + dot (blocos com d=1, dmin=0,
    // escalas=1 — o valor dequantizado é o nibble 0..15).
    // Inclui n_in NÃO múltiplo de 256 (300) para exercitar a cauda.
    for (int NI : {256, 300, 512}) {
        const int NO = 17, B = 2;
        size_t bpr = ggml_row_bytes(GgmlType::Q4_K, NI);
        std::vector<uint8_t> w((size_t)NO * bpr, 0);
        for (int i = 0; i < NO; ++i) {
            uint8_t* row = w.data() + (size_t)i * bpr;
            for (int k = 0; k < (NI + 255) / 256; ++k) {
                uint8_t* blk = row + (size_t)k * 144;
                blk[0] = 0x00; blk[1] = 0x3C;  // d = 1.0
                blk[2] = 0x00; blk[3] = 0x00;  // dmin = 0.0
                for (int j = 0; j < 12; ++j) blk[4 + j] = 1;
                for (int j = 0; j < 128; ++j)
                    blk[16 + j] = (uint8_t)(((i + j) & 0xF) | (((i * 3 + j) & 0xF) << 4));
            }
        }
        uint32_t s = 4242;
        auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return (float)((s >> 8) & 0xFFFF) / 65535.0f - 0.5f;
        };
        std::vector<float> x((size_t)B * NI), ref((size_t)B * NO), got((size_t)B * NO);
        for (auto& v : x) v = rnd();
        CHECA(gpu_reference_gemm(ref.data(), x.data(), w.data(), GgmlType::Q4_K, NI, NO, B));
        auto deq = get_dequant(GgmlType::Q4_K);
        CHECA(deq != nullptr);
        std::vector<float> row(NI);
        for (int b = 0; b < B; ++b)
            for (int i = 0; i < NO; ++i) {
                deq(w.data() + (size_t)i * bpr, row.data(), NI);
                double acc = 0;
                for (int j = 0; j < NI; ++j) acc += (double)row[j] * x[(size_t)b * NI + j];
                got[(size_t)b * NO + i] = (float)acc;
            }
        double maxd = 0, maxa = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            maxd = std::max(maxd, (double)std::fabs((double)ref[i] - (double)got[i]));
            maxa = std::max(maxa, (double)std::fabs((double)ref[i]));
        }
        CHECA(maxd < 1e-3 * (1.0 + maxa));
    }
    // Tipo sem suporte na referência (Q8_K) e argumentos inválidos.
    {
        float x[4] = {1, 2, 3, 4}, w[8] = {0}, o[2] = {0};
        CHECA(!gpu_reference_gemm(o, x, w, GgmlType::Q8_K, 4, 2, 1));
        CHECA(!gpu_reference_gemm(nullptr, x, w, GgmlType::F32, 4, 2, 1));
        CHECA(!gpu_reference_gemm(o, x, w, GgmlType::F32, 0, 2, 1));
    }
    // Política de offload da 1.6.1 (gpu_would_offload — pura, sem GPU).
    {
        unsetenv("LUNA_GPU_MIN_MACS");
        unsetenv("LUNA_GPU_GEMV");
        // GEMV (lote 1) fica na CPU por padrão, mesmo gigante.
        CHECA(!gpu_would_offload(GgmlType::Q4_K, 896, 4864, 1));
        CHECA(!gpu_would_offload(GgmlType::F32, 1024, 1024, 1));
        // Matmul pequeno (lote>=2 mas abaixo do limiar) fica na CPU.
        CHECA(!gpu_would_offload(GgmlType::Q4_K, 896, 896, 2));
        CHECA(!gpu_would_offload(GgmlType::F32, 37, 53, 3));
        // GEMM grande com lote>=2 pode ir para a GPU.
        CHECA(gpu_would_offload(GgmlType::Q4_K, 1024, 1024, 8));
        CHECA(gpu_would_offload(GgmlType::F32, 896, 4864, 14));
        // Tipo sem shader na GPU nunca vai.
        CHECA(!gpu_would_offload(GgmlType::Q8_K, 1024, 1024, 8));
        CHECA(!gpu_would_offload(GgmlType::Q4_K, 0, 1024, 8));
        // Limiar ajustável por ambiente.
        setenv("LUNA_GPU_MIN_MACS", "100000000", 1);
        CHECA(gpu_min_macs() == 100000000);
        CHECA(!gpu_would_offload(GgmlType::Q4_K, 1024, 1024, 8));
        setenv("LUNA_GPU_MIN_MACS", "1000000", 1);
        CHECA(gpu_would_offload(GgmlType::Q4_K, 1024, 1024, 8));
        unsetenv("LUNA_GPU_MIN_MACS");
        CHECA(gpu_min_macs() == 8 * 1024 * 1024);
        // LUNA_GPU_GEMV=1 reativa o GEMV (só a decisão — sem GPU aqui).
        // (O limiar de MACs continua valendo: um GEMV de 4,3M MACs segue
        // na CPU com o padrão de 8M; por isso o teste baixa o limiar.)
        setenv("LUNA_GPU_MIN_MACS", "1000000", 1);
        setenv("LUNA_GPU_GEMV", "1", 1);
        CHECA(gpu_would_offload(GgmlType::Q4_K, 896, 4864, 1));
        unsetenv("LUNA_GPU_GEMV");
        unsetenv("LUNA_GPU_MIN_MACS");
        CHECA(!gpu_would_offload(GgmlType::Q4_K, 896, 4864, 1));
    }
    // Reempacotamento Q4_K == referência direta (F32 e Q4_K, vários
    // formatos fora do múltiplo do bloco: 37, 300, 896; lotes 1..14).
    // A diferença vem só do arredondamento FP16 das escalas/mins.
    {
        auto confere = [&](GgmlType ty, int NI, int NO, int B) {
            size_t wb = (ty == GgmlType::F32) ? (size_t)NO * NI * sizeof(float)
                                              : (size_t)NO * ggml_row_bytes(ty, NI);
            std::vector<uint8_t> w(wb, 0);
            uint32_t s = 777;
            auto rnd = [&]() {
                s = s * 1664525u + 1013904223u;
                return (float)((s >> 8) & 0xFFFF) / 65535.0f - 0.5f;
            };
            if (ty == GgmlType::F32) {
                float* wf = (float*)w.data();
                for (size_t i = 0; i < (size_t)NO * NI; ++i) wf[i] = rnd();
            } else {
                size_t bpr = ggml_row_bytes(ty, NI);
                for (int i = 0; i < NO; ++i) {
                    uint8_t* row = w.data() + (size_t)i * bpr;
                    for (int k = 0; k < (NI + 255) / 256; ++k) {
                        uint8_t* blk = row + (size_t)k * 144;
                        blk[0] = 0x00; blk[1] = 0x3C;  // d = 1.0
                        blk[2] = 0x00; blk[3] = 0x00;  // dmin = 0.0
                        for (int j = 0; j < 12; ++j) blk[4 + j] = (uint8_t)(1 + ((i + j) % 7));
                        for (int j = 0; j < 128; ++j)
                            blk[16 + j] = (uint8_t)(((i + j) & 0xF) | (((i * 3 + j) & 0xF) << 4));
                    }
                }
            }
            std::vector<float> x((size_t)B * NI), ref((size_t)B * NO), rep((size_t)B * NO);
            for (auto& v : x) v = rnd();
            CHECA(gpu_reference_gemm(ref.data(), x.data(), w.data(), ty, NI, NO, B));
            if (ty == GgmlType::Q4_K) {
                // Stride reempacotado: ngroups*20 bytes, múltiplo de 16.
                size_t rb = gpu_repacked_q4k_row_bytes(NI);
                CHECA(rb == ((((NI + 31) / 32 + 1) & ~1) * 4 + (size_t)((NI + 31) / 32) * 16 + 15) / 16 * 16);
                std::vector<uint8_t> wrep;
                CHECA(gpu_repack_q4k(w.data(), ggml_row_bytes(ty, NI), NI, NO, wrep));
                CHECA(wrep.size() == (size_t)NO * rb);
                CHECA(gpu_reference_gemm_repacked(rep.data(), x.data(), wrep.data(), NI, NO, B));
            } else {
                // F32 não tem reempacotamento: a referência reempacotada
                // não se aplica; compara a direta com ela mesma.
                rep = ref;
            }
            double maxd = 0, maxa = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                maxd = std::max(maxd, (double)std::fabs((double)ref[i] - (double)rep[i]));
                maxa = std::max(maxa, (double)std::fabs((double)ref[i]));
            }
            CHECA(maxd < 5e-3 * (1.0 + maxa));
        };
        confere(GgmlType::F32, 37, 53, 3);
        confere(GgmlType::F32, 256, 17, 8);
        confere(GgmlType::F32, 300, 33, 9);
        confere(GgmlType::F32, 896, 96, 14);
        confere(GgmlType::Q4_K, 256, 17, 2);
        confere(GgmlType::Q4_K, 300, 33, 3);
        confere(GgmlType::Q4_K, 512, 53, 8);
        confere(GgmlType::Q4_K, 896, 96, 14);
        confere(GgmlType::Q4_K, 37, 17, 1);
        // Argumentos inválidos no reempacotamento e na referência.
        {
            float xx[4] = {1, 2, 3, 4}, ww[8] = {0}, oo[2] = {0};
            std::vector<uint8_t> dst;
            CHECA(!gpu_repack_q4k(nullptr, 144, 256, 2, dst));
            CHECA(!gpu_repack_q4k(ww, 0, 256, 2, dst));
            CHECA(!gpu_repack_q4k(ww, 144, 0, 2, dst));
            CHECA(gpu_repacked_q4k_row_bytes(0) == 0);
            CHECA(!gpu_reference_gemm_repacked(nullptr, xx, ww, 4, 2, 1));
            CHECA(!gpu_reference_gemm_repacked(oo, xx, nullptr, 4, 2, 1));
            CHECA(!gpu_reference_gemm_repacked(oo, xx, ww, 0, 2, 1));
        }
    }
    // Política de grupo (gpu_would_offload_multi — pura, sem GPU).
    {
        unsetenv("LUNA_GPU_MIN_MACS");
        unsetenv("LUNA_GPU_GEMV");
        unsetenv("LUNA_GPU_PREFILL");
        // Grupo QKV do prefill (16M MACs, lote 14) vai para a GPU.
        CHECA(gpu_would_offload_multi(16 * 1024 * 1024, 14));
        // Grupo pequeno fica na CPU.
        CHECA(!gpu_would_offload_multi(1000000, 14));
        // GEMV em grupo fica na CPU por padrão.
        CHECA(!gpu_would_offload_multi(16 * 1024 * 1024, 1));
        // LUNA_GPU_PREFILL=0 desliga o prefill (e o grupo junto).
        setenv("LUNA_GPU_PREFILL", "0", 1);
        CHECA(!gpu_prefill_offload_ligado());
        CHECA(!gpu_would_offload(GgmlType::Q4_K, 1024, 1024, 8));
        CHECA(!gpu_would_offload_multi(16 * 1024 * 1024, 14));
        setenv("LUNA_GPU_PREFILL", "1", 1);
        CHECA(gpu_prefill_offload_ligado());
        CHECA(gpu_would_offload_multi(16 * 1024 * 1024, 14));
        unsetenv("LUNA_GPU_PREFILL");
        CHECA(gpu_prefill_offload_ligado());
        // GEMV em grupo com LUNA_GPU_GEMV=1 e limiar baixo vai.
        setenv("LUNA_GPU_MIN_MACS", "1000000", 1);
        setenv("LUNA_GPU_GEMV", "1", 1);
        CHECA(gpu_would_offload_multi(1000000, 1));
        unsetenv("LUNA_GPU_GEMV");
        unsetenv("LUNA_GPU_MIN_MACS");
        CHECA(!gpu_would_offload_multi(1000000, 1));
        CHECA(!gpu_would_offload_multi(0, 14));
        CHECA(!gpu_would_offload_multi(16 * 1024 * 1024, 0));
    }
    // Diagnóstico: contadores começam zerados e o texto não é vazio.
    {
        gpu_stats_reset();
        GpuStats st = gpu_stats();
        CHECA(st.matmul_calls == 0 && st.submits == 0 && st.dispatches == 0);
        CHECA(st.kernel_us == 0 && st.submit_wait_us == 0);
        std::string dg = gpu_diag();
        CHECA(!dg.empty());
        CHECA(dg.find("diagnostico") != std::string::npos);
        // gpu_matmul_multi sem GPU (LUNA_GPU=0) devolve false sem tocar.
        float x[4] = {1, 2, 3, 4};
        float w[8] = {1, 0, 0, 0, 0, 1, 0, 0};
        float o1[2] = {-777.f, -777.f}, o2[2] = {-888.f, -888.f};
        TensorInfo t;
        t.type = GgmlType::F32;
        t.data = w;
        GpuMatmulItem it[2] = {{o1, &t, 2}, {o2, &t, 2}};
        CHECA(!gpu_matmul_multi(x, 4, 2, it, 2));
        CHECA(o1[0] == -777.f && o2[0] == -888.f);
        CHECA(!gpu_matmul_multi(nullptr, 4, 2, it, 2));
        CHECA(!gpu_matmul_multi(x, 4, 2, nullptr, 2));
        CHECA(!gpu_matmul_multi(x, 4, 2, it, 0));
        CHECA(!gpu_matmul_multi(x, 4, 2, it, 9));
    }
    // Cache: limpar não derruba nada e zera as estatísticas.
    gpu_cache_clear();
    CHECA(gpu_cache_entries() == 0);
    CHECA(gpu_cache_bytes() == 0);
}

static void teste_gguf_corrompido() {
    // Arquivo truncado / lixo: load() devolve false, não derruba nada.
    {
        FILE* f = std::fopen("/tmp/luna_testes_lixo.gguf", "wb");
        std::fwrite("isto nao e um gguf nem de longe", 1, 30, f);
        std::fclose(f);
    }
    GgufFile g;
    CHECA(!g.load("/tmp/luna_testes_lixo.gguf"));
    CHECA(!g.load("/tmp/luna_testes_inexistente.gguf"));
    // Arquivo vazio
    {
        FILE* f = std::fopen("/tmp/luna_testes_vazio.gguf", "wb");
        std::fclose(f);
    }
    CHECA(!g.load("/tmp/luna_testes_vazio.gguf"));
    // Magic certo, mas diz que tem 1 metadado e o arquivo acaba ali
    {
        FILE* f = std::fopen("/tmp/luna_testes_cortado.gguf", "wb");
        unsigned char h[24] = {'G', 'G', 'U', 'F', 3, 0, 0, 0,
                               0, 0, 0, 0, 0, 0, 0, 0,  // tensor_count = 0
                               1, 0, 0, 0, 0, 0, 0, 0}; // metadata_count = 1 (não existe)
        std::fwrite(h, 1, 24, f);
        std::fclose(f);
    }
    CHECA(!g.load("/tmp/luna_testes_cortado.gguf"));
}


// ---- Embeddings (1.7.0) ----
// Backend falso e determinístico: o hidden é função pura do token, sem
// modelo. Serve para testar a mecânica (dimensão, norma, pooling,
// erros) sem depender de nenhum .gguf.
class BackendFalso : public IArchBackend {
public:
    bool load(GgufFile&) override { return true; }
    void forward(int32_t t, int) override { set_token(t); }
    void forward_no_logits(int32_t t, int) override { set_token(t); }
    void reset() override { cur_ = -1; }
    int hidden_size() const override { return 64; }
    const float* hidden_state() const override { return h_; }
    const float* logits() const override { return nullptr; }
    int vocab_size() const override { return 1000; }
    int max_seq_len() const override { return 8; }
    const Tokenizer& tokenizer() const override { return tok_; }
    std::string chat_template() const override { return ""; }
    std::string model_name() const override { return "falso"; }
    void set_token(int32_t t) {
        cur_ = t;
        for (int i = 0; i < 64; ++i) {
            int v = (int)((t * 7 + i * 13) % 100);
            h_[i] = (float)v / 100.f - 0.5f;
        }
    }
private:
    int32_t cur_ = -1;
    float h_[64] = {0};
    Tokenizer tok_;
};

static void teste_embed() {
    // Cosseno: identidade, simetria, ortogonal, nulo, dimensão errada.
    std::vector<float> a = {1, 0, 0}, b = {0, 1, 0}, c = {1, 1, 0}, z = {0, 0, 0};
    CHECA(std::fabs(cosine_similarity(a, a) - 1.f) < 1e-6f);
    CHECA(std::fabs(cosine_similarity(a, b)) < 1e-6f);
    CHECA(std::fabs(cosine_similarity(a, c) - cosine_similarity(c, a)) < 1e-6f);
    CHECA(std::fabs(cosine_similarity(a, c) - 0.7071f) < 1e-3f);
    CHECA(cosine_similarity(a, z) == 0.f);
    CHECA(cosine_similarity(a, std::vector<float>{1, 0}) == 0.f);
    auto n = l2_normalize(std::vector<float>{3, 4});
    CHECA(std::fabs(n[0] - 0.6f) < 1e-6f && std::fabs(n[1] - 0.8f) < 1e-6f);
    CHECA(l2_normalize(std::vector<float>{0, 0}) == std::vector<float>({0, 0}));

    // Mecânica com o backend falso (o hidden é função pura do token,
    // preenchido em forward_no_logits).
    BackendFalso fb;
    Embedding e;
    std::string err;
    CHECA(embed_tokens(fb, {5}, "last", e, &err));
    CHECA(e.dim == 64 && e.pooling == "last");
    double norm = 0;
    for (float x : e.vec) norm += (double)x * x;
    CHECA(std::fabs(norm - 1.0) < 1e-5);
    // Determinístico: mesmo texto, mesmo vetor (cosseno 1).
    Embedding e2;
    CHECA(embed_tokens(fb, {5}, "last", e2, &err));
    CHECA(std::fabs(cosine_similarity(e.vec, e2.vec) - 1.f) < 1e-6f);
    // Mean != last com mais de um token; mean de 1 token == last.
    Embedding em;
    CHECA(embed_tokens(fb, {5, 9, 2}, "mean", em, &err));
    Embedding el;
    CHECA(embed_tokens(fb, {5, 9, 2}, "last", el, &err));
    CHECA(cosine_similarity(em.vec, el.vec) < 0.999f);
    Embedding e1m, e1l;
    CHECA(embed_tokens(fb, {5}, "mean", e1m, &err));
    CHECA(embed_tokens(fb, {5}, "last", e1l, &err));
    CHECA(std::fabs(cosine_similarity(e1m.vec, e1l.vec) - 1.f) < 1e-6f);
    // Erros: vazio, pooling inválido, texto maior que o contexto (8).
    CHECA(!embed_tokens(fb, {}, "last", e, &err));
    CHECA(!embed_tokens(fb, {1}, "mediana", e, &err));
    CHECA(!embed_tokens(fb, {1,2,3,4,5,6,7,8,9}, "last", e, &err));

    // Salvar/carregar .emb (round-trip exato).
    CHECA(save_embedding("/tmp/luna_teste.emb", e2));
    Embedding el2;
    CHECA(load_embedding("/tmp/luna_teste.emb", el2));
    CHECA(el2.dim == 64 && el2.vec == e2.vec);
    CHECA(!load_embedding("/tmp/luna_teste_inexistente.emb", el2));
    CHECA(!save_embedding("/tmp", e2));  // diretório, não arquivo

    // Modelo real (opcional): só roda quando o Qwen2.5-0.5B está em
    // models/ — no Termux depois do git pull ele não está, e o teste
    // pula sem falhar. Medido em 2026-12-05 (pooling last): gato x
    // cachorro 0.887 > gato x carro 0.796; frases 0.949 > 0.893.
    if (fs::exists("models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")) {
        ChatState S;
        CHECA(load_model_smart(S, "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", false));
        CHECA(S.backend && S.backend->hidden_size() == 896);
        Embedding eg, ec, ecar, ef1, ef2;
        CHECA(embed_text(*S.backend, "gato", 128, "last", eg, &err));
        CHECA(eg.dim == 896);
        double nn = 0;
        for (float x : eg.vec) nn += (double)x * x;
        CHECA(std::fabs(nn - 1.0) < 1e-4);
        CHECA(embed_text(*S.backend, "cachorro", 128, "last", ec, &err));
        CHECA(embed_text(*S.backend, "carro", 128, "last", ecar, &err));
        float sim_rel = cosine_similarity(eg.vec, ec.vec);
        float sim_irrel = cosine_similarity(eg.vec, ecar.vec);
        std::printf("[embed real] gato x cachorro = %.3f | gato x carro = %.3f\n", sim_rel, sim_irrel);
        CHECA(sim_rel > sim_irrel + 0.03f);
        Embedding eg2;
        CHECA(embed_text(*S.backend, "gato", 128, "last", eg2, &err));
        CHECA(std::fabs(cosine_similarity(eg.vec, eg2.vec) - 1.f) < 1e-6f);
        CHECA(embed_text(*S.backend, "o gato dorme no sofa", 128, "last", ef1, &err));
        CHECA(embed_text(*S.backend, "o cachorro dorme na cama", 128, "last", ef2, &err));
        Embedding ef3;
        CHECA(embed_text(*S.backend, "o carro anda na estrada", 128, "last", ef3, &err));
        CHECA(cosine_similarity(ef1.vec, ef2.vec) > cosine_similarity(ef1.vec, ef3.vec) + 0.03f);
    } else {
        std::printf("[embed real] pulando (sem models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf)\n");
    }
}

// ---- Pensamento do Qwen3 (1.8.3) ----
// Backend roteirizado: a cada forward() de geração ele devolve, via
// logits(), o próximo token de um roteiro fixo. Serve para testar o
// laço de geração (ex: <|im_end|> no meio do <think>) sem depender
// de um modelo real — nenhum .gguf reproduz o defeito sob demanda.
// O prefill (forward_batch) NÃO consome o roteiro: só o forward()
// de geração avança, e só depois de logits() ter sido chamado (se
// o prefill rodar token a token, ele não come o roteiro).
class BackendRoteiro : public IArchBackend {
public:
    BackendRoteiro(Tokenizer tok, std::vector<int32_t> roteiro, int max_seq = 512)
        : tok_(std::move(tok)), roteiro_(std::move(roteiro)),
          max_seq_(max_seq), logits_((size_t)tok_.vocab_size(), 0.f) {}
    bool load(GgufFile&) override { return true; }
    void forward(int32_t, int) override {
        if (pronto_ && idx_ < roteiro_.size()) ++idx_;
        pronto_ = false;
    }
    void forward_batch(const int32_t*, int, int) override {}  // prefill não consome o roteiro
    void reset() override { idx_ = 0; pronto_ = false; }
    const float* logits() const override {
        for (auto& x : logits_) x = 0.f;
        if (idx_ < roteiro_.size()) logits_[roteiro_[idx_]] = 1.f;
        pronto_ = true;
        return logits_.data();
    }
    int vocab_size() const override { return tok_.vocab_size(); }
    int max_seq_len() const override { return max_seq_; }
    const Tokenizer& tokenizer() const override { return tok_; }
    std::string chat_template() const override { return ""; }
    std::string model_name() const override { return "roteiro-qwen3"; }
    bool supports_thinking() const override { return true; }
    int32_t think_open_id() const override { return tok_.id_of("<think>"); }
    int32_t think_close_id() const override { return tok_.id_of("</think>"); }
private:
    Tokenizer tok_;
    std::vector<int32_t> roteiro_;
    int max_seq_;
    size_t idx_ = 0;
    mutable bool pronto_ = false;
    mutable std::vector<float> logits_;
};

// Tokenizer mínimo para o teste do pensamento: ASCII imprimível +
// os especiais do Qwen3. O merge "z z" existe só para não cair no
// modo por caractere (que não tem token único para <|im_end|>);
// "zz" está no vocab, então nenhum merge produz token fora do vocab.
static Tokenizer tokenizer_roteiro() {
    std::vector<std::string> tokens;
    for (int c = 33; c <= 126; ++c) tokens.push_back(std::string(1, (char)c));
    // Espaço no BPE byte-level: o byte 32 vira U+0120 ("Ġ") na
    // codificação, então o vocab precisa do "Ġ" — o " " cru nunca
    // seria emitido pelo bpe() e o espaço sumiria do texto.
    tokens.push_back("\xC4\xA0");  // U+0120
    tokens.push_back("zz");
    tokens.push_back("<think>");
    tokens.push_back("</think>");
    tokens.push_back("<|im_start|>");
    tokens.push_back("<|im_end|>");
    tokens.push_back("<|endoftext|>");
    Tokenizer tok;
    int32_t eos = (int32_t)tokens.size() - 1;  // <|endoftext|>
    CHECA(tok.load(tokens, {"z z"}, -1, eos));
    return tok;
}

static void teste_think_im_end() {
    Tokenizer tok = tokenizer_roteiro();
    const int32_t fim = tok.id_of("<|im_end|>");
    auto junta = [](std::vector<std::vector<int32_t>> partes) {
        std::vector<int32_t> o;
        for (auto& p : partes) o.insert(o.end(), p.begin(), p.end());
        return o;
    };
    auto estado = [&](std::vector<int32_t> roteiro, bool think, int max_tokens) {
        ChatState S;
        S.backend = std::make_unique<BackendRoteiro>(tok, std::move(roteiro));
        S.identity = ModelIdentity{"roteiro-qwen3", "roteiro.gguf", "qwen3", "Q4_K", "0.6B", 0, 0, 512, 0};
        S.think = think;
        S.max_tokens = max_tokens;
        S.sampling.temperature = 0.f;  // guloso: o roteiro é determinístico
        return S;
    };

    // 1) think ligado: <|im_end|> no meio do <think> NÃO para a
    // geração — o pensamento fecha e a resposta vem depois.
    {
        auto roteiro = junta({tok.encode("<think>"), tok.encode("pensando..."), {fim},
                              tok.encode(" mais"), tok.encode("</think>"),
                              tok.encode("resposta final"), {fim}});
        ChatState S = estado(std::move(roteiro), true, 40);
        std::string r = chat_reply(S, "oi", false, false);
        CHECA(r == "resposta final");
        CHECA(S.history.size() == 1 && S.history[0].assistant == "resposta final");
    }
    // 2) think desligado: o mesmo <|im_end|> PARA a geração (nada muda).
    {
        auto roteiro = junta({tok.encode("<think>"), tok.encode("pensando..."), {fim},
                              tok.encode(" mais"), tok.encode("</think>"),
                              tok.encode("resposta final"), {fim}});
        ChatState S = estado(std::move(roteiro), false, 40);
        CHECA(chat_reply(S, "oi", false, false) == "<think>pensando...");
    }
    // 3) think ligado, sem bloco <think>: parada normal no fim.
    {
        auto roteiro = junta({tok.encode("tudo bem"), {fim}});
        ChatState S = estado(std::move(roteiro), true, 40);
        std::string r3 = chat_reply(S, "oi", false, false);
        CHECA(r3 == "tudo bem");
    }
    // 4) think ligado e </think> nunca fecha: max_tokens limita —
    // a geração termina (não trava) e o pensamento cortado some.
    {
        auto roteiro = junta({tok.encode("<think>"), tok.encode("aaaaaaaaaa")});
        ChatState S = estado(std::move(roteiro), true, 5);
        CHECA(chat_reply(S, "oi", false, false).empty());
    }
}

// -----------------------------------------------------------------------------
// Prompt de sistema universal (1.8.5): UM SÓ para todos os modelos, sem
// menção ao luna e sem o nome do modelo. LUNA_SYS_PROMPT="texto" vence o
// padrão; LUNA_SYS_PROMPT=full traz o universal + os detalhes do modelo.
// As exceções de contexto curto do GPT-2/MiniGPT continuam valendo.
static void teste_sys_prompt() {
    const std::string universal =
        "Você é um assistente pessoal rodando localmente neste aparelho. "
        "Responda em português, de forma breve e direta, chamando o usuário de Senhor.";
    Tokenizer tok = tokenizer_roteiro();
    auto estado = [&](const char* arch, const char* name, const char* quant, int max_seq) {
        ChatState S;
        S.backend = std::make_unique<BackendRoteiro>(tok, std::vector<int32_t>{}, max_seq);
        S.identity = ModelIdentity{name, "modelo.gguf", arch, quant, "0.5B", 0, 0, 0, 0};
        return S;
    };
    unsetenv("LUNA_SYS_PROMPT");
    // 1) Padrão: o MESMO texto para dois modelos diferentes — e sem luna.
    {
        auto A = estado("qwen2", "Qwen2.5-0.5B", "Q4_K", 512);
        auto B = estado("lfm2", "LFM2.5-1.2B", "Q4_K_M", 512);
        std::string ta = system_prompt_text(A), tb = system_prompt_text(B);
        CHECA(ta == "<|im_start|>system\n" + universal + "<|im_end|>\n");
        CHECA(ta == tb);
        CHECA(ta.find("luna") == std::string::npos);
        CHECA(ta.find("Qwen2.5") == std::string::npos &&
              ta.find("LFM2.5") == std::string::npos);
    }
    // 2) LUNA_SYS_PROMPT="texto" vence o padrão.
    {
        setenv("LUNA_SYS_PROMPT", "meu prompt proprio", 1);
        auto A = estado("qwen2", "Qwen2.5-0.5B", "Q4_K", 512);
        CHECA(system_prompt_text(A) ==
              "<|im_start|>system\nmeu prompt proprio<|im_end|>\n");
        unsetenv("LUNA_SYS_PROMPT");
    }
    // 3) LUNA_SYS_PROMPT=full: universal + detalhes do modelo, sem luna.
    {
        setenv("LUNA_SYS_PROMPT", "full", 1);
        auto A = estado("qwen2", "Qwen2.5-0.5B", "Q4_K", 512);
        std::string t = system_prompt_text(A);
        CHECA(t.rfind("<|im_start|>system\n" + universal + " Você é o modelo ", 0) == 0);
        CHECA(t.find("Qwen2.5-0.5B") != std::string::npos);
        CHECA(t.find("qwen2") != std::string::npos);
        CHECA(t.find("Q4_K") != std::string::npos);
        CHECA(t.find("luna") == std::string::npos);
        unsetenv("LUNA_SYS_PROMPT");
    }
    // 4) GPT-2/MiniGPT, contexto curto: 128 -> vazio; 256 -> curto;
    // 512 -> universal em texto puro (sem marcadores <|im_start|>).
    {
        auto A = estado("gpt2", "mini-gpt-teste", "F32", 128);
        CHECA(system_prompt_text(A).empty());
        auto B = estado("gpt2", "mini-gpt-teste", "F32", 256);
        CHECA(system_prompt_text(B) ==
              "Voce e mini-gpt-teste. Responda em portugues, de forma breve.\n\n");
        auto C = estado("gpt2", "mini-gpt-teste", "F32", 512);
        CHECA(system_prompt_text(C) == universal + "\n\n");
    }
    unsetenv("LUNA_SYS_PROMPT");
}

// -----------------------------------------------------------------------------
// Ramificações (1.8.4): quando a janela enche, o luna abre uma nova
// ramificação que herda um resumo + os últimos turnos, em vez de descartar
// os turnos antigos. Usa o mesmo BackendRoteiro do teste do pensamento:
// cada geração devolve "resposta" e para no fim de turno. O roteiro é
// repetido 12 vezes porque as gerações entre dois reset() consomem o
// roteiro em sequência (só o reset volta ao começo).
// -----------------------------------------------------------------------------
static void teste_ramificacoes() {
    Tokenizer tok = tokenizer_roteiro();
    auto roteiro_resposta = [&]() {
        std::vector<int32_t> r;
        for (int k = 0; k < 12; ++k) {
            auto p = tok.encode("resposta");
            r.insert(r.end(), p.begin(), p.end());
            r.push_back(tok.eos_id());
        }
        return r;
    };
    auto estado = [&](int ctx_budget) {
        ChatState S;
        S.backend = std::make_unique<BackendRoteiro>(tok, roteiro_resposta());
        S.identity = ModelIdentity{"roteiro-qwen3", "roteiro.gguf", "qwen3", "Q4_K", "0.6B", 0, 0, 512, 0};
        S.ctx_budget = ctx_budget;
        S.max_tokens = 20;
        S.sampling.temperature = 0.f;  // guloso: o roteiro é determinístico
        return S;
    };

    // 1) Janela 512: depois de 10 turnos a janela enche e abre a
    // ramificação 2, com resumo gerado ("resposta", roteirizado) e os
    // últimos turnos herdados. O histórico continua inteiro: uma conversa só.
    {
        ChatState S = estado(512);
        CHECA(S.branch == 1);
        for (int i = 0; i < 10; ++i) {
            std::string r = chat_reply(S, "pergunta " + std::to_string(i), false, false);
            CHECA(r == "resposta");
        }
        CHECA(S.branch == 2);
        CHECA(S.branch_summary == "resposta");
        CHECA(S.branch_from == 6);
        CHECA(S.history.size() == 10);
        CHECA(S.branch_note.find("ramificação 2") != std::string::npos);
        CHECA(S.branch_note.find("resumo") != std::string::npos);
        std::string rep = branches_report(S);
        CHECA(rep.find("ramificação 1") != std::string::npos);
        CHECA(rep.find("ramificação 2") != std::string::npos);
        CHECA(rep.find("atual") != std::string::npos);
        // A ramificação 2 continua respondendo (a janela nova tem o resumo).
        CHECA(chat_reply(S, "pergunta 10", false, false) == "resposta");
        CHECA(S.branch == 2);
        CHECA(S.history.size() == 11);
    }
    // 2) Janela 200 (< 512): o resumo nem é tentado — a ramificação abre
    // com só os últimos turnos herdados, e a marca avisa o motivo.
    {
        ChatState S = estado(200);
        chat_reply(S, "pergunta 0", false, false);
        chat_reply(S, "pergunta 1", false, false);
        CHECA(S.branch == 2);
        CHECA(S.branch_summary.empty());
        CHECA(S.branch_note.find("janela curta demais") != std::string::npos);
        CHECA(S.history.size() == 2);
    }
    // 3) /ramificar: com 1 turno tudo cabe — não faz nada; com 4 turnos
    // já há o que resumir (3 turnos cabem no teto de 40% da janela, o
    // 4º cai fora) — abre a ramificação 2 com resumo.
    {
        ChatState S = estado(512);
        chat_reply(S, "pergunta 0", false, false);
        CHECA(force_branch(S, false) == false);
        CHECA(S.branch == 1);
        chat_reply(S, "pergunta 1", false, false);
        chat_reply(S, "pergunta 2", false, false);
        chat_reply(S, "pergunta 3", false, false);
        CHECA(force_branch(S, false) == true);
        CHECA(S.branch == 2);
        CHECA(S.branch_summary == "resposta");
    }
    // 4) /clear (reset_conversation) volta tudo para a ramificação 1.
    {
        ChatState S = estado(512);
        for (int i = 0; i < 10; ++i) chat_reply(S, "pergunta " + std::to_string(i), false, false);
        CHECA(S.branch == 2);
        reset_conversation(S);
        CHECA(S.branch == 1);
        CHECA(S.branch_summary.empty());
        CHECA(S.branch_from == 0);
        CHECA(S.branch_note.empty());
        CHECA(S.history.empty());
        CHECA(S.branch_starts.size() == 1 && S.branch_summaries.size() == 1);
    }
}

// -----------------------------------------------------------------------------
// Servidor web (1.8.0): sobe o `serve` de verdade com o modelo de teste
// (mini-gpt-teste, 41 MB) numa thread e fala HTTP com ele por socket cru.
// Sem o modelo, pula sem falhar (no Termux, igual ao teste com o modelo
// real do teste_embed). No Windows, pula: o teste usa sockets POSIX.
// -----------------------------------------------------------------------------
#ifndef _WIN32
static bool http_raw(const std::string& req, int port, std::string& resp, int timeout_ms = 5000) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0) { close(fd); return false; }
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = send(fd, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) { close(fd); return false; }
        sent += (size_t)n;
    }
    char buf[8192];
    resp.clear();
    while (true) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    close(fd);
    return true;
}

static bool http_split(const std::string& resp, std::string& status, std::string& headers, std::string& body) {
    size_t p = resp.find("\r\n");
    if (p == std::string::npos) return false;
    status = resp.substr(0, p);
    size_t h = resp.find("\r\n\r\n");
    if (h == std::string::npos) return false;
    headers = resp.substr(0, h);
    body = resp.substr(h + 4);
    if (headers.find("Transfer-Encoding: chunked") != std::string::npos) {
        std::string out;
        size_t i = 0;
        while (i < body.size()) {
            size_t e = body.find("\r\n", i);
            if (e == std::string::npos) break;
            long sz = std::strtol(body.c_str() + i, nullptr, 16);
            if (sz <= 0) break;
            out += body.substr(e + 2, (size_t)sz);
            i = e + 2 + (size_t)sz + 2;
        }
        body = out;
    }
    return true;
}

static bool http_get(int port, const std::string& path, std::string& status, std::string& body) {
    std::string resp, headers;
    if (!http_raw("GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", port, resp)) return false;
    return http_split(resp, status, headers, body);
}

static bool http_post(int port, const std::string& path, const std::string& json, std::string& status, std::string& body) {
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Content-Length: " + std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json;
    std::string resp, headers;
    if (!http_raw(req, port, resp, 30000)) return false;  // generate pode demorar
    return http_split(resp, status, headers, body);
}

static int http_conta_linhas(const std::string& body, const std::string& prefixo) {
    int n = 0;
    size_t p = 0;
    while (p < body.size()) {
        size_t e = body.find('\n', p);
        if (e == std::string::npos) e = body.size();
        if (body.compare(p, prefixo.size(), prefixo) == 0) ++n;
        p = e + 1;
    }
    return n;
}
#endif

static void teste_httpserver() {
#if defined(_WIN32)
    std::printf("(pulando teste_httpserver no Windows)\n");
    return;
#else
    const std::string modelo = "models/mini-gpt-teste.gguf";
    if (!fs::exists(modelo)) {
        std::printf("(pulando teste_httpserver: sem %s)\n", modelo.c_str());
        return;
    }
    int porta = 0;
    for (int p : {18777, 18778, 18779}) {
        std::thread([](int port) {
            run_http_server(port, "models/mini-gpt-teste.gguf", "models", 0);
        }, p).detach();
        for (int i = 0; i < 50 && !porta; ++i) {
            std::string st, body;
            if (http_get(p, "/api/identity", st, body) && st.find("200") != std::string::npos) porta = p;
            else std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (porta) break;
    }
    CHECA(porta != 0);
    if (!porta) return;

    std::string st, body;
    // A página do chat carrega, com os marcadores da nova versão.
    CHECA(http_get(porta, "/", st, body) && st.find("200") != std::string::npos);
    CHECA(body.find("luna-lite") != std::string::npos);
    CHECA(body.find("id=\"prompt\"") != std::string::npos);
    CHECA(body.find("id=\"send\"") != std::string::npos);
    CHECA(body.find("id=\"modelSelect\"") != std::string::npos);
    CHECA(body.find("id=\"tempInput\"") != std::string::npos);
    CHECA(body.find("id=\"maxInput\"") != std::string::npos);
    CHECA(body.find("id=\"stopBtn\"") != std::string::npos);
    CHECA(body.find("data-theme=\"dark\"") != std::string::npos);
    // Escape antes do markdown: a página tem o escapador e o renderizador
    // que o usa; e não tem o padrão antigo (texto cru jogado em innerHTML).
    CHECA(body.find("escapeHtml") != std::string::npos);
    CHECA(body.find("renderMarkdown") != std::string::npos);
    CHECA(body.find("Authorization") != std::string::npos);
    CHECA(body.find("innerHTML = accumulated") == std::string::npos);
    // Aviso de falta de autenticação visível na página.
    CHECA(body.find("chave de API") != std::string::npos);

    // Endpoints antigos continuam respondendo como antes.
    CHECA(http_get(porta, "/api/models", st, body) && st.find("200") != std::string::npos);
    CHECA(body.find("\"models\"") != std::string::npos);
    CHECA(body.find("mini-gpt-teste.gguf") != std::string::npos);
    CHECA(body.find("\"runnable\":true") != std::string::npos);
    CHECA(http_get(porta, "/api/identity", st, body) && st.find("200") != std::string::npos);
    CHECA(body.find("\"loaded\":true") != std::string::npos);
    CHECA(body.find("mini-gpt-teste") != std::string::npos);
    CHECA(http_get(porta, "/api/history", st, body) && st.find("200") != std::string::npos);
    CHECA(body.find("\"turns\"") != std::string::npos);
    // Rotas do cérebro removido (1.8.2) respondem 404.
    CHECA(http_get(porta, "/api/brain", st, body) && st.find("404") != std::string::npos);
    CHECA(http_post(porta, "/api/session", "{\"name\":\"teste-web\"}", st, body) && st.find("404") != std::string::npos);
    CHECA(http_get(porta, "/rota-inexistente", st, body) && st.find("404") != std::string::npos);

    // Streaming de verdade: chunked, linhas de token chegando antes do done.
    {
        std::string req = "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n";
        std::string payload = "{\"prompt\":\"<script>alert(1)</script>\",\"max_tokens\":8,\"temp\":0.7}";
        req += "Content-Length: " + std::to_string(payload.size()) + "\r\nConnection: close\r\n\r\n" + payload;
        std::string resp, headers, b;
        CHECA(http_raw(req, porta, resp, 30000));
        CHECA(http_split(resp, st, headers, b));
        CHECA(st.find("200") != std::string::npos);
        CHECA(headers.find("Transfer-Encoding: chunked") != std::string::npos);
        CHECA(http_conta_linhas(b, "{\"type\":\"token\"") >= 1);
        CHECA(b.find("\"type\":\"done\"") != std::string::npos);
        // O evento done traz a ramificação atual (1.8.4).
        CHECA(b.find("\"branch\":") != std::string::npos);
        // O prompt com <script> fica guardado no histórico como string
        // JSON (não como HTML): o servidor devolve texto, a página é
        // que escapa antes de renderizar.
        CHECA(http_get(porta, "/api/history", st, body) && body.find("alert(1)") != std::string::npos);
    }
    // Prompt vazio é recusado, sem derrubar o servidor.
    CHECA(http_post(porta, "/api/generate", "{\"prompt\":\"\"}", st, body) && st.find("400") != std::string::npos);
    CHECA(http_get(porta, "/api/identity", st, body) && body.find("\"loaded\":true") != std::string::npos);
    // A identidade traz a ramificação atual (1.8.4).
    CHECA(body.find("\"branch\":1") != std::string::npos);

    // Troca de modelo: ok, e falha que não derruba o modelo atual.
    CHECA(http_post(porta, "/api/model", "{\"model\":\"mini-gpt-teste\"}", st, body) && st.find("200") != std::string::npos);
    CHECA(body.find("\"ok\":true") != std::string::npos);
    CHECA(http_post(porta, "/api/model", "{\"model\":\"modelo-que-nao-existe\"}", st, body) && st.find("404") != std::string::npos);
    CHECA(http_get(porta, "/api/identity", st, body) && body.find("\"loaded\":true") != std::string::npos);
    CHECA(body.find("mini-gpt-teste") != std::string::npos);

    // Nova conversa (só em memória; sem sessões desde a 1.8.2).
    CHECA(http_post(porta, "/api/reset", "{}", st, body) && st.find("200") != std::string::npos);
    CHECA(body.find("\"ok\":true") != std::string::npos);

    // save_as continua sanitizado: "../.." não escapa de outputs/.
    CHECA(http_post(porta, "/api/save", "{\"text\":\"oi\",\"filename\":\"../../evil.txt\"}", st, body) && st.find("200") != std::string::npos);
    CHECA(body.find("\"path\":\"outputs/evil.txt\"") != std::string::npos);
    CHECA(fs::exists("outputs/evil.txt"));
    CHECA(!fs::exists("../evil.txt"));
    fs::remove("outputs/evil.txt");
#endif
}

static void teste_cerebro() {
    namespace fs = std::filesystem;
    std::string dir = "/tmp/luna_teste_cerebro";
    fs::remove_all(dir);
    luna::cerebro::Integracao ig;
    CHECA(luna::cerebro::abrir(ig, dir, false));
    std::string ctx, honesta; bool mudou = false;
    std::string nota = luna::cerebro::pos_turno(ig, "meu nome e Caio e meu gato se chama Biscoito",
        "Prazer, Caio.", "", "teste", honesta, mudou);
    CHECA(nota.empty());
    CHECA(ig.memoria.fatos().size() >= 2);
    // recall relevante injeta; saudacao nao (anti-atrator 1.8.2)
    std::string sinal = luna::cerebro::sinal_turno(ig, "qual o nome do meu gato?", ctx);
    CHECA(sinal.find("Biscoito") != std::string::npos);
    std::string sinal_oi = luna::cerebro::sinal_turno(ig, "oi", ctx);
    CHECA(sinal_oi.find("Biscoito") == std::string::npos);
    // gate: capital inventada sem ancora rejeita; ancorada aceita
    auto v1 = luna::cerebro::conferir("qual e a capital da Mongolia?", "A capital e Ulaanbaatar.", "");
    CHECA(!v1.aceita);
    auto v2 = luna::cerebro::conferir("qual e a capital da Franca?", "A capital e Paris.", "Paris e a capital da Franca");
    CHECA(v2.aceita);
    // gate: pergunta direta por fato conhecido + resposta evasiva sem o
    // valor -> corrige com o fato guardado (modelo pequeno evasivo)
    auto v3 = luna::cerebro::conferir("qual e o meu nome?",
        "Seu proprio! Fique a vontade para perguntar.", ctx);
    CHECA(!v3.aceita && v3.nota.find("Caio") != std::string::npos);
    auto v4 = luna::cerebro::conferir("qual e o nome do meu gato?",
        "Seu proprio! Fique a vontade para perguntar.", ctx);
    CHECA(!v4.aceita && v4.nota.find("Biscoito") != std::string::npos);
    // emocao: lista 29, proibidos nunca estado
    CHECA(luna::cerebro::Emocao::lista29().size() == 29);
    auto est = ig.emocao.atualizar("obrigado, muito bom!", "de nada");
    CHECA(est.nome == "satisfação" || est.nome == "satisfacao" || !est.nome.empty());
    // telefone 2026-12-15: "vc tem sentimentos?" -- modelo negou emocoes
    // e o gate nao nomeou o estado. Deteccao ampla + nota honesta.
    {
        std::string nome_estado = ig.emocao.atual().nome;
        std::string sinal_sent = luna::cerebro::sinal_turno(
            ig, "vc tem sentimentos?", ctx);
        CHECA(!sinal_sent.empty());
        CHECA(ig.emocao_injetada == nome_estado);
        std::string nota_sent = luna::cerebro::pos_turno(
            ig, "vc tem sentimentos?",
            "Como assistente, eu não tenho emoções pessoais nem "
            "sentimento. Estou aqui para ajudar com as suas perguntas "
            "ou necessidades específicas!",
            ctx, "teste", honesta, mudou);
        CHECA(nota_sent.find("estado funcional") != std::string::npos);
        CHECA(nota_sent.find(nome_estado) != std::string::npos);
        CHECA(nota_sent.find("não é sentimento humano") != std::string::npos);
        CHECA(honesta == nota_sent);
        // outras formas do Sergio tambem pedem estado
        luna::cerebro::sinal_turno(ig, "eai como vc ta?", ctx);
        CHECA(!ig.emocao_injetada.empty());
        ig.emocao_injetada.clear();
        luna::cerebro::sinal_turno(ig, "vc ta com raiva", ctx);
        CHECA(!ig.emocao_injetada.empty());
        ig.emocao_injetada.clear();
        // pergunta de conceito nao injeta humor
        luna::cerebro::sinal_turno(ig, "o que é sentimento?", ctx);
        CHECA(ig.emocao_injetada.empty());
        // cerebro puro responde a mesma pergunta nomeando o estado
        auto puro = luna::cerebro::responder(ig, "vc tem sentimentos?");
        CHECA(puro.has_value() &&
              puro->find("estado funcional") != std::string::npos &&
              puro->find("não é sentimento humano") != std::string::npos);
    }
    // Estado mora no motor; sinal minimo e factual (exemplo exato),
    // papel do modelo em frase curta, gate barra invencao do sinal.
    {
        ig.emocao.atualizar("obrigado, muito bom!", "de nada");
        std::string sinal_exato =
            luna::cerebro::sinal_turno(ig, "vc tem sentimentos?", ctx);
        CHECA(sinal_exato ==
              "Seu estado atual é satisfação (intensidade 75%, valência "
              "positiva). Motivo registrado: elogio ou agradecimento na "
              "fala.");
        CHECA(luna::cerebro::sinal_sistema(ig).find(
                  "Você é o módulo de linguagem da Luna") !=
              std::string::npos);
        // modelo nomeia mas nega / finge humano: gate responde pelo motor
        std::string nota_negou = luna::cerebro::pos_turno(
            ig, "vc tem sentimentos?",
            "Não tenho emoções, mas estou em satisfação.", ctx, "teste",
            honesta, mudou);
        CHECA(nota_negou.find("Tenho sim emoções funcionais próprias") !=
              std::string::npos);
        CHECA(nota_negou.find("valência positiva") != std::string::npos);
        luna::cerebro::sinal_turno(ig, "vc tem sentimentos?", ctx);
        std::string nota_humano = luna::cerebro::pos_turno(
            ig, "vc tem sentimentos?",
            "Tenho sentimento humano de satisfação.", ctx, "teste",
            honesta, mudou);
        CHECA(nota_humano.find("não é sentimento humano") !=
              std::string::npos);
    }
    // Raiva alcancavel + valencia negativa; satisfacao, positiva.
    {
        auto raiva = ig.emocao.atualizar("cala a boca, você é idiota", "");
        CHECA(raiva.nome == "raiva" && raiva.valencia <= -0.2);
        std::string resp_raiva = ig.emocao.resposta_estado();
        CHECA(resp_raiva.find("raiva") != std::string::npos &&
              resp_raiva.find("valência negativa") != std::string::npos);
        auto pos = ig.emocao.atualizar("obrigado, muito bom!", "de nada");
        CHECA(pos.valencia >= 0.2);
    }
    // Afeto funcional: preferencia forte + episodios; anti-eco nao cria.
    {
        ig.memoria.registrar("vamos falar de python", "claro", "teste");
        ig.memoria.registrar("python de novo hoje", "vamos", "teste");
        for (int i = 0; i < 3; ++i)
            ig.opiniao.registrar_sinal(
                "python", luna::cerebro::SinalOpiniao::Elogio, "teste");
        for (int i = 0; i < 5; ++i)
            ig.opiniao.registrar_sinal(
                "xadrez", luna::cerebro::SinalOpiniao::PosicaoUsuario,
                "teste");
        CHECA(ig.opiniao.afeto("python", 2).tem);
        CHECA(!ig.opiniao.afeto("xadrez", 5).tem);  // anti-eco
        CHECA(!ig.opiniao.afeto("python", 0).tem);  // sem memoria, sem afeto
        std::string sinal_afeto =
            luna::cerebro::sinal_turno(ig, "você ama python?", ctx);
        CHECA(sinal_afeto.find("preferência aprendida por python é forte") !=
              std::string::npos);
        std::string nota_afeto = luna::cerebro::pos_turno(
            ig, "você ama python?",
            "Eu amo python como uma pessoa, é amor humano.", ctx, "teste",
            honesta, mudou);
        CHECA(nota_afeto.find("afeto funcional por python") !=
              std::string::npos);
        CHECA(nota_afeto.find("não") != std::string::npos &&
              nota_afeto.find("amor humano") != std::string::npos);
        luna::cerebro::sinal_turno(ig, "você ama xadrez?", ctx);
        std::string nota_inventado = luna::cerebro::pos_turno(
            ig, "você ama xadrez?", "Tenho afeto por xadrez, eu amo.", ctx,
            "teste", honesta, mudou);
        CHECA(nota_inventado.find("Não tenho afeto por xadrez") !=
              std::string::npos);
        auto puro_afeto = luna::cerebro::responder(ig, "você ama python?");
        CHECA(puro_afeto.has_value() &&
              puro_afeto->find("afeto funcional por python") !=
                  std::string::npos);
    }
    // telefone 2026-12-15: saudacao duplicada -- "Olá! Como posso..."
    // virava correcao "Olá, Caio." anexada. Ja cumprimentou: sem nota.
    {
        luna::cerebro::sinal_turno(ig, "oi", ctx);  // ctx com os fatos
        auto g1 = luna::cerebro::conferir(
            "oi", "Olá! Como posso ajudar você hoje?", ctx);
        CHECA(g1.aceita && g1.nota.empty());
        auto g2 = luna::cerebro::conferir(
            "oi qwen", "Olá! Como posso te auxiliar hoje?", ctx);
        CHECA(g2.aceita && g2.nota.empty());
        auto g3 = luna::cerebro::conferir(
            "oi", "Olá, Caio! Como posso ajudar?", ctx);
        CHECA(g3.aceita && g3.nota.empty());
        // nome errado colado na saudacao continua corrigindo
        auto g4 = luna::cerebro::conferir(
            "oi", "Olá, Pipoca! Como posso ajudar?", ctx);
        CHECA(!g4.aceita && g4.nota.find("Caio") != std::string::npos);
    }
    // Decaimento na retomada (telefone: "diversao / alegria --
    // saudacao na fala" respondido na sessao seguinte, motivo velho).
    {
        std::string dir_e = "/tmp/luna_teste_emocao_retomada";
        fs::remove_all(dir_e);
        fs::create_directories(dir_e);
        auto grava = [&](const std::string& conteudo) {
            std::ofstream f(dir_e + "/emocao.txt");
            f << conteudo;
        };
        // arquivo antigo sem carimbo: um passo de decaimento -> calma
        // basal com motivo de retomada, sem "saudacao" como motivo atual
        grava("luna-cerebro-emocao 1\nnome=diversão / alegria\n"
              "intensidade=0.600\nvalencia=0.85\n"
              "motivo=regra: saudação na fala\n");
        luna::cerebro::Emocao em;
        CHECA(em.abrir(dir_e));
        CHECA(em.atual().nome == "calma");
        CHECA(em.atual().motivo.find("retomada") != std::string::npos);
        CHECA(em.resposta_estado().find("saudação na fala") ==
              std::string::npos);
        CHECA(em.atual().atualizado > 0);  // carimbo gravado
        // estado forte de 30 min atras: decai mas mantem o nome, e o
        // motivo e apresentado como da sessao anterior
        long long agora = (long long)std::time(nullptr);
        grava("luna-cerebro-emocao 1\nnome=raiva\nintensidade=0.700\n"
              "valencia=-0.85\nmotivo=regra: hostilidade na fala\n"
              "atualizado=" + std::to_string(agora - 1800) + "\n");
        luna::cerebro::Emocao em2;
        CHECA(em2.abrir(dir_e));
        CHECA(em2.atual().nome == "raiva");
        CHECA(em2.atual().intensidade < 0.7 &&
              em2.atual().intensidade > 0.55);
        CHECA(em2.resposta_estado().find("sessão anterior") !=
              std::string::npos);
        // retomou logo (<15 min): estado vale, sem decair
        grava("luna-cerebro-emocao 1\nnome=satisfação\n"
              "intensidade=0.750\nvalencia=0.75\n"
              "motivo=regra: elogio ou agradecimento na fala\n"
              "atualizado=" + std::to_string(agora - 60) + "\n");
        luna::cerebro::Emocao em3;
        CHECA(em3.abrir(dir_e));
        CHECA(em3.atual().nome == "satisfação" &&
              em3.atual().intensidade > 0.74);
        CHECA(em3.resposta_estado().find("sessão anterior") !=
              std::string::npos);
        // turno novo limpa a marca de sessao anterior
        em3.atualizar("obrigado, muito bom!", "de nada");
        CHECA(!em3.atual().de_sessao_anterior);
        CHECA(em3.resposta_estado().find("sessão anterior") ==
              std::string::npos);
        fs::remove_all(dir_e);
    }
    // persistencia: reabrir mantem fatos
    luna::cerebro::Integracao ig2;
    CHECA(luna::cerebro::abrir(ig2, dir, false));
    CHECA(ig2.memoria.total_episodios() >= 1);
    CHECA(luna::cerebro::sinal_sistema(ig2).find("Caio") != std::string::npos);
    fs::remove_all(dir);
}

// Galhos de contexto persistentes: cria/retoma, separa, teto vira resumo,
// e a lembranca episodica de um galho nao vaza pro outro.
static void teste_galhos_contexto() {
    namespace fs = std::filesystem;
    std::string dir = "/tmp/luna_teste_galhos";
    fs::remove_all(dir);
    luna::cerebro::Ramificacoes r;
    CHECA(r.abrir(dir));
    CHECA(luna::cerebro::Ramificacoes::slug("Jogo em Python!") == "jogo-em-python");
    bool novo = false;
    auto a = r.criar_ou_retomar("jogo", novo);
    CHECA(novo && a.id == "jogo");
    a.turnos.emplace_back("a senha do cofre do jogo e girassol", "Anotado, Senhor.");
    CHECA(r.salvar_galho(a, true));
    auto b = r.criar_ou_retomar("receita", novo);
    CHECA(novo && b.id == "receita");
    b.turnos.emplace_back("o bolo leva cenoura", "Entendi, Senhor.");
    CHECA(r.salvar_galho(b, true));
    // reabrir: galhos persistem separados e o ativo e o ultimo
    luna::cerebro::Ramificacoes r2;
    CHECA(r2.abrir(dir));
    CHECA(r2.total() == 2);
    CHECA(r2.ativo_id() == "receita");
    const auto* ga = r2.obter("jogo");
    CHECA(ga && ga->turnos.size() == 1 &&
          ga->turnos[0].first.find("girassol") != std::string::npos);
    const auto* gb = r2.obter("receita");
    CHECA(gb && gb->turnos[0].first.find("girassol") == std::string::npos);
    auto a2 = r2.criar_ou_retomar("JOGO", novo);
    CHECA(!novo && a2.turnos.size() == 1);
    // teto de turnos: excedente vira resumo extrativo, nao cresce sem limite
    luna::cerebro::Galho grande;
    grande.id = "grande"; grande.nome = "grande";
    for (int i = 0; i < 80; ++i)
        grande.turnos.emplace_back("fala numero " + std::to_string(i), "ok");
    CHECA(r2.salvar_galho(grande, false));
    const auto* gg = r2.obter("grande");
    CHECA(gg && gg->turnos.size() == 12 && !gg->resumo.empty() &&
          gg->resumo.size() <= 800);
    // retomada compactada (telefone: 9 turnos = 654 tokens/73,7s na
    // abertura): so os ultimos 4 turnos inteiros + resumo curto dos
    // anteriores, com a fala antiga preservada no resumo.
    {
        luna::cerebro::Galho nove;
        nove.id = "nove"; nove.nome = "nove";
        nove.turnos.emplace_back("a senha do cofre e girassol", "Anotado.");
        for (int i = 1; i < 9; ++i)
            nove.turnos.emplace_back(
                "pergunta numero " + std::to_string(i) + " sobre o projeto",
                std::string(300, 'x'));
        auto comp = luna::cerebro::Ramificacoes::compactar_retomada(nove);
        CHECA(comp.turnos.size() ==
              luna::cerebro::Ramificacoes::kTurnosRetomada);
        CHECA(comp.turnos.back().first.find("numero 8") != std::string::npos);
        CHECA(comp.resumo.find("girassol") != std::string::npos);
        CHECA(comp.resumo.size() <=
              luna::cerebro::Ramificacoes::kResumoRetomada);
        // galho pequeno volta igual
        auto pequeno = luna::cerebro::Ramificacoes::compactar_retomada(a);
        CHECA(pequeno.turnos.size() == 1 && pequeno.resumo.empty());
    }
    // recall episodico filtrado por galho (integracao)
    luna::cerebro::Integracao ig;
    CHECA(luna::cerebro::abrir(ig, dir, false));
    std::string ctx, honesta; bool mudou = false;
    ig.galho_id = "jogo";
    luna::cerebro::pos_turno(ig, "a senha do cofre do jogo e girassol",
        "Anotado, Senhor.", "", "chat:galho:jogo", honesta, mudou);
    std::string sinal_jogo = luna::cerebro::sinal_turno(ig, "qual a senha do cofre?", ctx);
    CHECA(sinal_jogo.find("girassol") != std::string::npos);
    ig.galho_id = "receita";
    std::string sinal_receita = luna::cerebro::sinal_turno(ig, "qual a senha do cofre?", ctx);
    CHECA(sinal_receita.find("girassol") == std::string::npos);
    fs::remove_all(dir);
}

// Retomada barata no motor: galho guardado com 9 turnos longos abre
// com teto de tokens (resumo+turnos <= 224 alem do sistema), so os
// ultimos 4 turnos no historico, emocao velha decaida pra calma, e
// o teto nao abre ramificacao nem dura alem do primeiro turno.
static void teste_retomada_galho() {
    namespace fs = std::filesystem;
    std::string dir = "/tmp/luna_teste_retomada";
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        luna::cerebro::Ramificacoes r;
        CHECA(r.abrir(dir));
        luna::cerebro::Galho g;
        g.id = "principal"; g.nome = "principal";
        g.turnos.emplace_back("a senha do cofre e girassol", "Anotado.");
        for (int i = 1; i < 9; ++i)
            g.turnos.emplace_back(
                "pergunta numero " + std::to_string(i) + " sobre o projeto",
                std::string(300, 'x'));
        CHECA(r.salvar_galho(g, true));
        std::ofstream f(dir + "/emocao.txt");
        f << "luna-cerebro-emocao 1\nnome=diversão / alegria\n"
             "intensidade=0.600\nvalencia=0.85\n"
             "motivo=regra: saudação na fala\n";
    }
    Tokenizer tok = tokenizer_roteiro();
    std::vector<int32_t> roteiro;
    for (int k = 0; k < 4; ++k) {
        auto p = tok.encode("resposta");
        roteiro.insert(roteiro.end(), p.begin(), p.end());
        roteiro.push_back(tok.eos_id());
    }
    ChatState S;
    S.backend = std::make_unique<BackendRoteiro>(tok, roteiro, 2048);
    S.identity = ModelIdentity{"roteiro-qwen3", "roteiro.gguf", "qwen3",
                               "Q4_K", "0.6B", 0, 0, 2048, 0};
    S.ctx_budget = 2048;
    S.max_tokens = 20;
    S.sampling.temperature = 0.f;
    S.cerebro = true;
    S.cerebro_dir = dir;
    CHECA(cerebro_preparar(S, false));
    CHECA(S.history.size() == 4);
    CHECA(S.branch_summary.find("girassol") != std::string::npos);
    CHECA(S.galho_retomada_pendente);
    CHECA(S.cerebro_estado->emocao.atual().nome == "calma");
    chat_init(S, false);
    // janela da abertura: sistema + no maximo 224 de resumo/turnos
    CHECA((int)S.tokens_seen.size() <= S.sys_tokens + 224);
    CHECA(S.branch == 1);
    std::string r = chat_reply(S, "vc tem sentimentos?", false, false);
    CHECA(!r.empty());
    CHECA(!S.galho_retomada_pendente);
    CHECA(S.branch == 1);
    fs::remove_all(dir);
}

int main() {
    teste_gpu();
    teste_row_bytes();
    teste_dequant_cauda();
    teste_quantizacoes();
    teste_fp16();
    teste_tokenizer_char();
    teste_tokenizer_bpe_fallback();
    teste_sampler();
    teste_familias();
    teste_scan_selecao();
    teste_mmproj();
    teste_jpeg();
    teste_tiling();
    teste_visao();
    teste_gguf_corrompido();
    teste_embed();
    teste_think_im_end();
    teste_sys_prompt();
    teste_ramificacoes();
    teste_httpserver();
    teste_cerebro();
    teste_galhos_contexto();
    teste_retomada_galho();
    if (falhas) {
        std::printf("\n%d teste(s) FALHARAM\n", falhas);
        return 1;
    }
    std::printf("\ntodos os testes passaram\n");
    return 0;
}
