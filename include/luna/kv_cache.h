#pragma once
// ============================================================================
// KvCache — KV cache compartilhado (frente KV, fase 1 do DESENHO kv-f16)
//
// Extraído do Qwen3Backend, que já tinha o desenho certo: blocos de 128
// posições sob demanda, f16 por padrão (f32 com LUNA_KV_F16=0), layout
// [bloco][camada][K|V][slot][kv_dim]. Migrar o qwen3 pra cá é troca
// mecânica: mesmo layout, mesma conversão (fp32_to_fp16/fp16_to_fp32 de
// gguf.h), nenhum número muda. Os outros backends (qwen2/gpt2/lfm2/lfm3,
// hoje f32 com alocação cheia) migram em fases próprias, medindo cada uma.
//
// Mecânicas além do store/load:
//   - rollback_to(pos): volta a marca d'água (valid_len) sem zerar nem
//     liberar blocos. Em atenção pura é suficiente: as posições >= pos
//     serão sobrescritas antes de serem lidas (atenção causal). É o que
//     reset() faz (rollback_to(0)) e o que uma ramificação/speculative
//     usaria pra descartar um sufixo sem reprocessar o prefixo.
//   - snapshot()/restore(): cópia em memória das posições válidas, pra
//     voltar a um estado mesmo DEPOIS de sobrescrever as posições.
//   - serialize()/deserialize() + save_file()/load_file(): persistência
//     com cabeçalho (magic/versão/dims/modo), impressão digital do modelo
//     (quem chama fornece; ex.: nome+arch+quant) e CRC32. Restaurar em
//     dims/modo/modelo diferentes é RECUSADO e o cache fica intacto.
//     NOTA DE PRODUTO: isto é só a mecânica. Nada aqui liga persistência
//     no engine — hoje a conversa vive só em memória ("nada persiste
//     entre reinícios") e mudar essa promessa é decisão do Sergio.
//
// Contrato de concorrência (o que o qwen3 já fazia, agora explícito):
//   init/ensure/store/rollback/snapshot/serialize são da fase SERIAL,
//   entre forwards. load_head() é const e pode rodar em paralelo na
//   atenção, desde que ensure() já tenha alocado as posições lidas.
//   Snapshot/persistência só fazem sentido ENTRE forwards (todas as
//   camadas escritas até valid_len); no meio de um forward em lote a
//   marca d'água já avançou mas nem toda camada escreveu ainda.
//
// Formato serializado "LKV1" (little-endian; marcador de endian confere):
//   magic[4] u32 versão=1 u32 endian=0x01020304
//   u32 n_layers u32 kv_dim u32 max_seq_len u32 f16(0|1) u32 n_pos
//   u32 fp_len, fp bytes (impressão digital, pode ser vazia)
//   payload: [camada][K|V][pos<n_pos][kv_dim] em f16 ou f32 cru
//   u32 crc32 (IEEE) de tudo antes dele
// ============================================================================
#include "luna/gguf.h"   // fp32_to_fp16 / fp16_to_fp32
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace luna {

class KvCache {
public:
    static constexpr int CHUNK = 128;                 // posições por bloco
    static constexpr size_t TETO_BYTES_PADRAO = (size_t)2 << 30;  // 2 GiB

    // Parse explícito de LUNA_KV_F16: SÓ "0" desliga (f32). Qualquer
    // outra coisa (ausente, "1", lixo) mantém f16. O parse antigo do
    // qwen3 era atoi()==0, então "abc" desligava sem querer.
    static bool f16_from_env(const char* v) {
        return !(v && std::strcmp(v, "0") == 0);
    }

    // n_attn_layers: só camadas com atenção. kv_dim = n_kv_heads*head_dim
    // (gpt2: hidden). Valida com aritmética size_t + teto de bytes:
    // metadata mentiroso devolve false com motivo, não bad_alloc mudo.
    bool init(int n_attn_layers, int kv_dim, int max_seq_len, bool f16,
              size_t teto_bytes = TETO_BYTES_PADRAO) {
        chunks16_.clear(); chunks32_.clear();
        n_layers_ = kv_dim_ = max_seq_ = cap_ = valid_ = 0;
        if (n_attn_layers <= 0 || kv_dim <= 0 || max_seq_len <= 0) {
            std::fprintf(stderr, "[kv] dims invalidas: camadas=%d kv_dim=%d ctx=%d\n",
                         n_attn_layers, kv_dim, max_seq_len);
            return false;
        }
        size_t elems = 0;
        if (!mul_ok((size_t)n_attn_layers, 2, &elems) ||
            !mul_ok(elems, (size_t)max_seq_len, &elems) ||
            !mul_ok(elems, (size_t)kv_dim, &elems)) {
            std::fprintf(stderr, "[kv] tamanho estoura size_t (camadas=%d kv_dim=%d ctx=%d)\n",
                         n_attn_layers, kv_dim, max_seq_len);
            return false;
        }
        const size_t bytes = elems * (f16 ? 2 : 4);
        if (bytes > teto_bytes) {
            std::fprintf(stderr, "[kv] cache pediria %.0f MiB (%s) — acima do teto de %.0f MiB, recusei\n",
                         bytes / 1048576.0, f16 ? "f16" : "f32",
                         teto_bytes / 1048576.0);
            return false;
        }
        n_layers_ = n_attn_layers; kv_dim_ = kv_dim;
        max_seq_ = max_seq_len; f16_ = f16;
        return true;
    }

    bool initialized() const { return n_layers_ > 0; }
    bool f16() const { return f16_; }
    int  cap() const { return cap_; }              // posições alocadas
    int  valid_len() const { return valid_; }      // marca d'água
    int  max_seq_len() const { return max_seq_; }
    int  n_layers() const { return n_layers_; }
    int  kv_dim() const { return kv_dim_; }

    // Bytes realmente alocados (blocos) e bytes lógicos das posições
    // válidas (o que a persistência grava, sem cabeçalho).
    size_t bytes_allocated() const {
        size_t n = 0;
        for (auto& c : chunks16_) n += c.size() * 2;
        for (auto& c : chunks32_) n += c.size() * 4;
        return n;
    }
    size_t bytes_valid() const {
        return (size_t)n_layers_ * 2 * (size_t)valid_ * (size_t)kv_dim_ *
               (f16_ ? 2 : 4);
    }

    // Garante bloco pra posição pos (fase serial). false fora do ctx.
    bool ensure(int pos) {
        if (!initialized() || pos < 0 || pos >= max_seq_) return false;
        if (pos + 1 <= cap_) return true;
        const size_t per_chunk =
            (size_t)n_layers_ * 2 * CHUNK * (size_t)kv_dim_;
        while (cap_ < pos + 1) {
            if (f16_) chunks16_.emplace_back(per_chunk, 0);
            else      chunks32_.emplace_back(per_chunk, 0.f);
            cap_ += CHUNK;
        }
        return true;
    }

    // Escreve a linha inteira (kv_dim floats) de K (which=0) ou V (1).
    // Avança a marca d'água. Fase serial.
    bool store(int layer, int pos, int which, const float* src) {
        if (!src || layer < 0 || layer >= n_layers_ ||
            (which != 0 && which != 1) || !ensure(pos)) return false;
        const size_t off = offset(layer, pos, which, 0);
        const size_t c = (size_t)pos / CHUNK;
        if (f16_) {
            conv_f32_to_f16(chunks16_[c].data() + off, src, kv_dim_);
        } else {
            std::memcpy(chunks32_[c].data() + off, src,
                        (size_t)kv_dim_ * sizeof(float));
        }
        if (pos + 1 > valid_) valid_ = pos + 1;
        return true;
    }

    // Lê len floats a partir de off dentro da linha (ex.: uma cabeça).
    // Const e paralelizável. Posição não alocada/fora: zera dst e
    // devolve false (nunca entrega lixo de outra conversa).
    bool load_head(int layer, int pos, int which, int off,
                   float* dst, int len) const {
        if (!dst || len <= 0) return false;
        const bool ok = initialized() && layer >= 0 && layer < n_layers_ &&
                        (which == 0 || which == 1) && pos >= 0 &&
                        pos < cap_ && off >= 0 && off + len <= kv_dim_;
        if (!ok) { std::memset(dst, 0, (size_t)len * sizeof(float)); return false; }
        const size_t base = offset(layer, pos, which, off);
        const size_t c = (size_t)pos / CHUNK;
        if (f16_) {
            conv_f16_to_f32(dst, chunks16_[c].data() + base, len);
        } else {
            std::memcpy(dst, chunks32_[c].data() + base,
                        (size_t)len * sizeof(float));
        }
        return true;
    }

    // ---- Rollback -------------------------------------------------------
    // Volta a marca d'água pra pos (0 <= pos <= valid_len). Não zera nem
    // libera: o prefixo [0,pos) continua válido e reutilizável, o sufixo
    // será sobrescrito. Pra voltar depois de sobrescrever, use snapshot.
    bool rollback_to(int pos) {
        if (!initialized() || pos < 0 || pos > valid_) return false;
        valid_ = pos;
        return true;
    }
    // Libera os blocos (pressão de memória). valid_len volta a 0.
    void release() {
        chunks16_.clear(); chunks32_.clear();
        chunks16_.shrink_to_fit(); chunks32_.shrink_to_fit();
        cap_ = valid_ = 0;
    }

    // ---- Snapshot em memória --------------------------------------------
    struct Snapshot {
        int n_pos = 0;
        std::vector<uint8_t> bytes;   // mesmo formato da persistência
        bool empty() const { return bytes.empty(); }
        size_t size_bytes() const { return bytes.size(); }
    };
    Snapshot snapshot(const std::string& fingerprint = "") const {
        Snapshot s; s.n_pos = valid_; s.bytes = serialize(fingerprint);
        return s;
    }
    bool restore(const Snapshot& s, const std::string& fingerprint = "") {
        return deserialize(s.bytes, fingerprint);
    }

    // ---- Persistência -----------------------------------------------------
    std::vector<uint8_t> serialize(const std::string& fingerprint = "") const {
        std::vector<uint8_t> out;
        if (!initialized()) return out;
        const size_t payload = bytes_valid();
        out.reserve(4 + 4 * 8 + fingerprint.size() + payload + 4);
        out.insert(out.end(), {'L', 'K', 'V', '1'});
        put_u32(out, 1);                       // versão
        put_u32(out, 0x01020304u);             // marcador de endian
        put_u32(out, (uint32_t)n_layers_);
        put_u32(out, (uint32_t)kv_dim_);
        put_u32(out, (uint32_t)max_seq_);
        put_u32(out, f16_ ? 1u : 0u);
        put_u32(out, (uint32_t)valid_);
        put_u32(out, (uint32_t)fingerprint.size());
        out.insert(out.end(), fingerprint.begin(), fingerprint.end());
        // Payload em ordem lógica [camada][K|V][pos][kv_dim]: só as
        // posições válidas (bloco parcial não grava o rabo zerado).
        const size_t elem = f16_ ? 2 : 4;
        const size_t row = (size_t)kv_dim_ * elem;
        const size_t base = out.size();
        out.resize(base + payload + 4);
        uint8_t* dst = out.data() + base;
        for (int l = 0; l < n_layers_; ++l)
            for (int w = 0; w < 2; ++w)
                for (int p = 0; p < valid_; ++p) {
                    const size_t c = (size_t)p / CHUNK;
                    const size_t off = offset(l, p, w, 0);
                    const uint8_t* src = f16_
                        ? (const uint8_t*)(chunks16_[c].data() + off)
                        : (const uint8_t*)(chunks32_[c].data() + off);
                    std::memcpy(dst, src, row);
                    dst += row;
                }
        const uint32_t crc = crc32(out.data(), base + payload);
        std::memcpy(dst, &crc, 4);
        return out;
    }

    // Recusa (sem tocar no cache) se: magic/versão/endian errados, dims
    // ou modo f16 diferentes dos do init, impressão digital diferente da
    // esperada (quando esperada não-vazia), tamanho exato errado ou CRC
    // não bate. max_seq_len gravado pode diferir: só exige n_pos caber.
    bool deserialize(const std::vector<uint8_t>& in,
                     const std::string& expected_fingerprint = "") {
        if (!initialized()) return false;
        const size_t kHeader = 4 + 4 * 8;
        if (in.size() < kHeader + 4) return false;
        if (std::memcmp(in.data(), "LKV1", 4) != 0) return false;
        const uint8_t* p = in.data() + 4;
        auto rd = [&]() { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
        const uint32_t versao = rd(), endian = rd();
        const uint32_t nl = rd(), kd = rd(), /*ms*/ _ms = rd();
        const uint32_t f16 = rd(), n_pos = rd(), fp_len = rd();
        (void)_ms;
        if (versao != 1 || endian != 0x01020304u) return false;
        if ((int)nl != n_layers_ || (int)kd != kv_dim_) return false;
        if ((f16 != 0) != f16_) return false;
        if (n_pos > (uint32_t)max_seq_) return false;
        if (fp_len > 4096) return false;
        size_t payload = 0;
        if (!mul_ok((size_t)nl * 2, (size_t)n_pos, &payload) ||
            !mul_ok(payload, (size_t)kd, &payload) ||
            !mul_ok(payload, f16_ ? 2 : 4, &payload)) return false;
        if (in.size() != kHeader + fp_len + payload + 4) return false;
        if (!expected_fingerprint.empty()) {
            if (fp_len != expected_fingerprint.size() ||
                std::memcmp(p, expected_fingerprint.data(), fp_len) != 0)
                return false;
        }
        uint32_t crc_gravado;
        std::memcpy(&crc_gravado, in.data() + in.size() - 4, 4);
        if (crc32(in.data(), in.size() - 4) != crc_gravado) return false;

        // Tudo conferido: só agora mexe no cache.
        const uint8_t* src = p + fp_len;
        const size_t elem = f16_ ? 2 : 4;
        if (n_pos > 0 && !ensure((int)n_pos - 1)) return false;
        for (int l = 0; l < n_layers_; ++l)
            for (int w = 0; w < 2; ++w)
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    const size_t c = pos / CHUNK;
                    const size_t off = offset(l, (int)pos, w, 0);
                    uint8_t* dst = f16_
                        ? (uint8_t*)(chunks16_[c].data() + off)
                        : (uint8_t*)(chunks32_[c].data() + off);
                    std::memcpy(dst, src, (size_t)kv_dim_ * elem);
                    src += (size_t)kv_dim_ * elem;
                }
        valid_ = (int)n_pos;
        return true;
    }

    // Grava via arquivo temporário + rename (não deixa arquivo pela
    // metade se cair no meio). Quem chama escolhe o caminho.
    bool save_file(const std::string& path,
                   const std::string& fingerprint = "") const {
        const std::vector<uint8_t> bytes = serialize(fingerprint);
        if (bytes.empty()) return false;
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        if (std::fclose(f) != 0 || !ok) { std::remove(tmp.c_str()); return false; }
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str()); return false;
        }
        return true;
    }
    bool load_file(const std::string& path,
                   const std::string& expected_fingerprint = "") {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        // Teto de leitura: o maior payload que este cache aceitaria.
        const size_t max_payload = (size_t)n_layers_ * 2 *
            (size_t)max_seq_ * (size_t)kv_dim_ * (f16_ ? 2 : 4);
        if (sz <= 0 || (size_t)sz > max_payload + 8192) {
            std::fclose(f); return false;
        }
        std::vector<uint8_t> in((size_t)sz);
        const bool ok = std::fread(in.data(), 1, in.size(), f) == in.size();
        std::fclose(f);
        return ok && deserialize(in, expected_fingerprint);
    }

    static uint32_t crc32(const uint8_t* data, size_t n) {
        static uint32_t table[256];
        static const bool pronto = [] {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k)
                    c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                table[i] = c;
            }
            return true;
        }();
        (void)pronto;
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0; i < n; ++i)
            c = table[(c ^ data[i]) & 0xFF] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }

private:
    // Conversao f16<->f32 vetorizada (frente performance): a escalar de
    // gguf.h era o custo dominante da leitura do KV em f16 (medido na
    // frente KV: varredura serial f16 varias vezes a do memcpy f32).
    // NEON (fcvtl/fcvtn, base do AArch64 — Helio G80 incluido) e F16C
    // (x86, despacho em runtime) convertem 8/4 por instrucao.
    // Equivalencia: f16->f32 e exata (subnormal, inf, zero com sinal);
    // f32->f16 arredonda pro par mais proximo, igual a fp32_to_fp16.
    // Unica divergencia possivel: payload de NaN (o hardware preserva/
    // canoniza diferente do escalar) — K/V NaN ja seria modelo quebrado.
    // Teste cobre finito/inf/subnormal contra o caminho escalar.
    static void conv_f16_to_f32(float* dst, const uint16_t* src, int n) {
        int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; i + 8 <= n; i += 8) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
            vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
#elif defined(__x86_64__) && defined(__GNUC__)
        if (has_f16c()) { conv_f16_to_f32_f16c(dst, src, n); return; }
#endif
        for (; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
    }
    static void conv_f32_to_f16(uint16_t* dst, const float* src, int n) {
        int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; i + 8 <= n; i += 8) {
            const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
            const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
            vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
        }
#elif defined(__x86_64__) && defined(__GNUC__)
        if (has_f16c()) { conv_f32_to_f16_f16c(dst, src, n); return; }
#endif
        for (; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
    }
#if defined(__x86_64__) && defined(__GNUC__)
    static bool has_f16c() {
        static const bool v = __builtin_cpu_supports("f16c");
        return v;
    }
    __attribute__((target("f16c")))
    static void conv_f16_to_f32_f16c(float* dst, const uint16_t* src, int n) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const __m128i h = _mm_loadl_epi64((const __m128i*)(src + i));
            _mm_storeu_ps(dst + i, _mm_cvtph_ps(h));
        }
        for (; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
    }
    __attribute__((target("f16c")))
    static void conv_f32_to_f16_f16c(uint16_t* dst, const float* src, int n) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const __m128i h = _mm_cvtps_ph(
                _mm_loadu_ps(src + i),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storel_epi64((__m128i*)(dst + i), h);
        }
        for (; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
    }
#endif

    static bool mul_ok(size_t a, size_t b, size_t* out) {
        if (a != 0 && b > SIZE_MAX / a) return false;
        *out = a * b; return true;
    }
    static void put_u32(std::vector<uint8_t>& out, uint32_t v) {
        uint8_t b[4]; std::memcpy(b, &v, 4);
        out.insert(out.end(), b, b + 4);
    }
    // Layout idêntico ao qwen3 original dentro do bloco:
    // [camada][K|V][slot][kv_dim]
    size_t offset(int layer, int pos, int which, int off) const {
        const size_t slot = (size_t)pos % CHUNK;
        return ((size_t)layer * 2 + (size_t)which) * CHUNK * (size_t)kv_dim_ +
               slot * (size_t)kv_dim_ + (size_t)off;
    }

    int n_layers_ = 0, kv_dim_ = 0, max_seq_ = 0;
    bool f16_ = true;
    int cap_ = 0, valid_ = 0;
    std::vector<std::vector<uint16_t>> chunks16_;
    std::vector<std::vector<float>>    chunks32_;
};

}  // namespace luna
