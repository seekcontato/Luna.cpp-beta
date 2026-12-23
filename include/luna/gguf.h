#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <variant>
#include <memory>

namespace luna {

enum class GgufType : uint32_t {
    U8=0,I8=1,U16=2,I16=3,U32=4,I32=5,F32=6,
    Bool=7,String=8,Array=9,U64=10,I64=11,F64=12
};

enum class GgmlType : uint32_t {
    F32=0,F16=1,Q4_0=2,Q4_1=3,
    // Q4_2=4 e Q4_3=5 existiram no ggml antigo e foram REMOVIDOS:
    // nenhum arquivo GGUF válido os usa. Eles ficam no enum para o
    // parser reconhecer o número e recusar com diagnóstico claro
    // (em vez de "tipo desconhecido").
    Q4_2=4,Q4_3=5,
    Q5_0=6,Q5_1=7,
    Q8_0=8,Q8_1=9,Q2_K=10,Q3_K=11,Q4_K=12,
    Q5_K=13,Q6_K=14,Q8_K=15,
    IQ2_XXS=16,IQ2_XS=17,IQ3_XXS=18,IQ1_S=19,IQ4_NL=20,
    IQ3_S=21,IQ2_S=22,IQ4_XS=23,
    I8=24,I16=25,I32=26,I64=27,F64=28,IQ1_M=29,BF16=30,
    // Q4_0_4_4=31, Q4_0_4_8=32, Q4_0_8_8=33: reordenações de bloco
    // específicas de GPU; o ggml removeu o suporte a elas em GGUF.
    Q4_0_4_4=31,Q4_0_4_8=32,Q4_0_8_8=33,
    TQ1_0=34,TQ2_0=35,
    // 36, 37 e 38 não são atribuídos no ggml atual.
    MXFP4=39,NVFP4=40,Q1_0=41,Q2_0=42,F8_E4M3=43,
    COUNT=44
};

struct GgufString { std::string value; };
struct GgufArray;
using GgufValue = std::variant<
    uint8_t,int8_t,uint16_t,int16_t,uint32_t,int32_t,
    float,bool,GgufString,
    std::shared_ptr<GgufArray>,
    uint64_t,int64_t,double>;

struct GgufArray {
    GgufType type;
    std::vector<GgufValue> items;
};

struct TensorInfo {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    dims[4] = {1,1,1,1};
    GgmlType    type = GgmlType::F32;
    uint64_t    offset = 0;
    const void* data = nullptr;
    size_t      n_elements = 0;
    size_t      n_bytes = 0;
};

class GgufFile {
public:
    bool load(const std::string& path);
    void close();
    ~GgufFile() { close(); }

    const TensorInfo* tensor(const std::string& name) const;
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::unordered_map<std::string, GgufValue>& metadata() const { return meta_; }
    const std::string& arch() const { return arch_; }
    size_t file_size() const { return mmap_size_; }

    int64_t     get_int  (const std::string& k, int64_t def = 0) const;
    float       get_float(const std::string& k, float   def = 0.f) const;
    std::string get_str  (const std::string& k, const std::string& def = "") const;

private:
    uint8_t* mmap_base_ = nullptr;
    size_t   mmap_size_ = 0;
    int      fd_ = -1;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, GgufValue> meta_;
    std::string arch_;

    GgufValue   read_value(GgufType t, const uint8_t*& p, const uint8_t* end);
    std::string read_string(const uint8_t*& p, const uint8_t* end);
};

// fp16 <-> fp32
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign << 31;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r; std::memcpy(&r, &f, 4);
    return r;
}

// float32 -> float16 com arredondamento IEEE (par mais próximo), subnormais, inf e NaN.
// (A versão anterior truncava a mantissa: errava ~50% dos valores, sempre pra baixo.)
inline uint16_t fp32_to_fp16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = x & 0x80000000u;
    x ^= sign;                                   // |f|
    uint32_t o;
    if (x >= 0x47800000u) {                      // >= 65536, inf ou NaN
        o = (x > 0x7F800000u) ? 0x7E00u : 0x7C00u;
    } else if (x < 0x38800000u) {                // resultado subnormal (ou zero)
        float t; std::memcpy(&t, &x, 4);
        const uint32_t magic = 126u << 23;       // 0.5f
        float m; std::memcpy(&m, &magic, 4);
        t += m;
        uint32_t u; std::memcpy(&u, &t, 4);
        o = u - magic;
    } else {                                     // normal: arredonda p/ o par mais próximo
        const uint32_t odd = (x >> 13) & 1u;
        x += ((15u - 127u) << 23) + 0xFFFu;
        x += odd;
        o = x >> 13;
    }
    return (uint16_t)(o | (sign >> 16));
}

}
