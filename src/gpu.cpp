// GPU (Vulkan compute) — luna-lite 1.6.2.
//
// Arquitetura em duas camadas:
//  - Esta parte (sempre compilada): decisão (LUNA_GPU), sonda com cache,
//    referência em CPU da matemática do shader, reempacotamento Q4_K,
//    cache de pesos e o despachante gpu_matmul()/gpu_matmul_multi().
//    Sem GPU, tudo aqui devolve false e o chamador usa a CPU — o
//    comportamento antigo não muda.
//  - A parte Vulkan (#ifdef LUNA_VULKAN, no fim do arquivo): abre o
//    libvulkan.so com dlopen em tempo de execução (nunca linkado, para
//    o binário continuar subindo sem Vulkan instalado), cria instância
//    + dispositivo + pipeline de compute e roda o shader
//    shaders/gemv.comp (SPIR-V embutido, gerado no build).
//
// O que mudou na 1.6.2 (ver MELHORIAS.md §19 — pesquisa sobre o
// Mali-G52): o shader com tiling da 1.6.1 foi JOGADO FORA. Na Mali não
// há memória compartilhada dedicada (`shared` é RAM do sistema), então
// o tile 32x8 com 256 threads destruía a ocupação. O shader novo é
// uma thread por linha, sem shared, sem barreira, workgroup de 64, com
// pesos Q4_K reempacotados para cargas uvec4 e ativações em FP16.
// E o host não faz mais 1 submit+wait POR matmul: matmuls que
// compartilham a mesma entrada (Q/K/V, gate/up) vão num único command
// buffer com um único submit (gpu_matmul_multi).
//
// Sem LUNA_VULKAN, o arquivo inteiro vira stub: gpu_probe() diz que o
// build não tem Vulkan e gpu_matmul() sempre devolve false.
#include "luna/gpu.h"
#include "luna/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef LUNA_VULKAN
#include "gpu_spirv.h"       // gerado no build: kGemvSpv[] (shaders/gemv.comp, x F32)
#include "gemv_f16_spirv.h"  // gerado no build: kGemvF16Spv[] (x FP16)
#endif

#ifndef _WIN32
#include <dlfcn.h>
#else
#include <windows.h>
#endif

namespace luna {

namespace {

// Matmul mínimo para valer o despacho para a GPU (em MACs = n_in*n_out*lote).
// Padrão da 1.6.1: 8M (na 1.6.0 era 1M — baixo demais: o Mali-G52
// perdia para a CPU até em GEMM de lote 14 no bench do Qwen2.5-0.5B).
// Ajustável em tempo de execução por LUNA_GPU_MIN_MACS (em MACs).
constexpr int64_t kMinGpuMacsDefault = 8 * 1024 * 1024;

// LUNA_GPU_GEMV=1 reativa o offload de GEMV (lote 1). Padrão: desligado.
bool gemv_offload_ligado() {
    const char* e = std::getenv("LUNA_GPU_GEMV");
    if (!e || !*e) return false;
    std::string v(e);
    for (char& c : v) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return v == "1" || v == "on" || v == "sim" || v == "true";
}

// ---------------------------------------------------------------------------
// LUNA_GPU
// ---------------------------------------------------------------------------
GpuMode ler_modo() {
    const char* e = std::getenv("LUNA_GPU");
    if (!e || !*e) return GpuMode::Auto;
    std::string v(e);
    for (char& c : v) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (v == "0" || v == "off" || v == "nao" || v == "não" || v == "false") return GpuMode::Off;
    if (v == "1" || v == "on" || v == "sim" || v == "true") return GpuMode::Required;
    return GpuMode::Auto;
}

bool cache_ligado() {
    const char* e = std::getenv("LUNA_GPU_CACHE");
    return !(e && std::string(e) == "0");
}

// ---------------------------------------------------------------------------
// fp16 -> fp32 (para a referência Q4_K; igual ao h2f do fastmm.cpp)
// ---------------------------------------------------------------------------
float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            man &= 0x3FF;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 112) << 23) | (man << 13);
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

// gsm do Q4_K (igual ao gsm_k4 de src/quant.cpp).
void gsm_ref(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Impressão digital barata de um tensor (para a chave do cache):
// FNV-1a dos primeiros/últimos 256 bytes + tamanho.
uint64_t fingerprint(const void* data, size_t bytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const uint8_t* q, size_t n) {
        for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ULL; }
    };
    size_t head = std::min<size_t>(bytes, 256);
    mix(p, head);
    if (bytes > 256) mix(p + bytes - 256, 256);
    mix((const uint8_t*)&bytes, sizeof(bytes));
    return h;
}

// Contadores de overhead do caminho Vulkan (ver gpu.h: GpuStats).
// A camada Vulkan atualiza estes contadores; a API pública os lê.
GpuStats g_stats;
std::mutex g_stats_mu;

void stats_add(std::function<void(GpuStats&)> f) {
    std::lock_guard<std::mutex> lk(g_stats_mu);
    f(g_stats);
}

} // namespace

// ---------------------------------------------------------------------------
// Referência em CPU da matemática do shader (F32 e Q4_K)
// ---------------------------------------------------------------------------
bool gpu_reference_gemm(float* o, const float* x, const void* wdata,
                        GgmlType type, int n_in, int n_out, int batch) {
    if (!o || !x || !wdata || n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    if (type == GgmlType::F32) {
        const float* w = (const float*)wdata;
        for (int b = 0; b < batch; ++b) {
            const float* xb = x + (size_t)b * n_in;
            for (int i = 0; i < n_out; ++i) {
                const float* row = w + (size_t)i * n_in;
                double acc = 0.0;
                for (int j = 0; j < n_in; ++j) acc += (double)row[j] * xb[j];
                o[(size_t)b * n_out + i] = (float)acc;
            }
        }
        return true;
    }
    if (type == GgmlType::Q4_K) {
        // Bloco: d(fp16) + dmin(fp16) + scales[12] + qs[128] = 144 bytes.
        const size_t bpr = ggml_row_bytes(type, n_in);
        const uint8_t* base = (const uint8_t*)wdata;
        for (int b = 0; b < batch; ++b) {
            const float* xb = x + (size_t)b * n_in;
            for (int i = 0; i < n_out; ++i) {
                const uint8_t* row = base + (size_t)i * bpr;
                double acc = 0.0;
                int nblocos = (n_in + 255) / 256;
                for (int k = 0; k < nblocos; ++k) {
                    const uint8_t* blk = row + (size_t)k * 144;
                    uint16_t dh, dmh;
                    std::memcpy(&dh, blk, 2);
                    std::memcpy(&dmh, blk + 2, 2);
                    float d = h2f(dh), dmin = h2f(dmh);
                    const uint8_t* sc = blk + 4;
                    const uint8_t* qs = blk + 16;
                    for (int g = 0; g < 4; ++g) {
                        uint8_t s0, m0, s1, m1;
                        gsm_ref(2 * g, sc, &s0, &m0);
                        gsm_ref(2 * g + 1, sc, &s1, &m1);
                        float d1 = d * s0, mm1 = dmin * m0;
                        float d2 = d * s1, mm2 = dmin * m1;
                        for (int l = 0; l < 32; ++l) {
                            int j0 = k * 256 + g * 64 + l;
                            int j1 = j0 + 32;
                            uint8_t qb = qs[g * 32 + l];
                            if (j0 < n_in) acc += (double)xb[j0] * (d1 * (qb & 0xF) - mm1);
                            if (j1 < n_in) acc += (double)xb[j1] * (d2 * (qb >> 4) - mm2);
                        }
                    }
                }
                o[(size_t)b * n_out + i] = (float)acc;
            }
        }
        return true;
    }
    return false;
}

// Limiar atual de offload em MACs (padrão 8M; LUNA_GPU_MIN_MACS muda
// em tempo de execução — lido a cada chamada para poder testar no
// Termux sem rebuildar).
int64_t gpu_min_macs() {
    const char* e = std::getenv("LUNA_GPU_MIN_MACS");
    if (e && *e) {
        char* fim = nullptr;
        long long v = std::strtoll(e, &fim, 10);
        if (fim != e && v > 0) return (int64_t)v;
    }
    return kMinGpuMacsDefault;
}

bool gpu_prefill_offload_ligado() {
    const char* e = std::getenv("LUNA_GPU_PREFILL");
    if (!e || !*e) return true;
    std::string v(e);
    for (char& c : v) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return !(v == "0" || v == "off" || v == "nao" || v == "não" || v == "false");
}

bool gpu_would_offload(GgmlType type, int n_in, int n_out, int batch) {
    if (type != GgmlType::F32 && type != GgmlType::Q4_K) return false;
    if (n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    // GEMV (lote 1 = decode, um token por vez) fica na CPU: no Mali-G52
    // o shader perdeu de 8,04 tok/s (CPU) para 1,78 tok/s (GPU) no bench
    // da 1.6.0. Salvo LUNA_GPU_GEMV=1, para experimentar.
    if (batch < 2 && !gemv_offload_ligado()) return false;
    // Prefill na GPU pode ser desligado (LUNA_GPU_PREFILL=0): no
    // Mali-G52 o prefill em lote na GPU também perdeu para a CPU
    // (4,73 vs 13,03 tok/s na 1.6.1) — até o teste no celular provar
    // o contrário, o usuário pode forçar o prefill na CPU.
    if (batch >= 2 && !gpu_prefill_offload_ligado()) return false;
    int64_t macs = (int64_t)n_in * n_out * batch;
    return macs >= gpu_min_macs();
}

bool gpu_would_offload_multi(int64_t total_macs, int batch) {
    if (total_macs <= 0 || batch <= 0) return false;
    // Mesmos portões do matmul único, mas o limiar vale para o total
    // do grupo: o custo de um submit é amortizado pelo grupo inteiro,
    // então o K/V pequeno vai junto com o Q grande no mesmo submit.
    if (batch < 2 && !gemv_offload_ligado()) return false;
    if (batch >= 2 && !gpu_prefill_offload_ligado()) return false;
    return total_macs >= gpu_min_macs();
}

// ---------------------------------------------------------------------------
// Reempacotamento Q4_K para GPU (1.6.2).
//
// Layout por linha (ngroups = ceil(n_in/32), ngp = ngroups par):
//   [escalas: ngp FP16][mins: ngp FP16][nibbles: ngroups*16 B]
//   (preenchido com zeros até o múltiplo de 16 bytes).
// Um grupo = 32 pesos consecutivos do bloco Q4_K: escala = d*sc e
// min = dmin*mn (o par sc/mn é o gsm do par j = 2*g+half, como em
// gsm_k4); os nibbles do grupo são 16 bytes seguidos, byte k =
// (peso[2k+1] << 4) | peso[2k]. Grupos além de n_in ficam zerados
// (a entrada x é preenchida com zeros até n_in_pad, então não
// contribuem). A escala em FP16 arredonda ~5e-4 relativo — a
// referência reempacotada é testada contra a direta com tolerância.
// ---------------------------------------------------------------------------
size_t gpu_repacked_q4k_row_bytes(int n_in) {
    if (n_in <= 0) return 0;
    int ngroups = (n_in + 31) / 32;
    int ngp = (ngroups + 1) & ~1;
    size_t bytes = (size_t)ngp * 4 + (size_t)ngroups * 16;
    return (bytes + 15) & ~(size_t)15;
}

bool gpu_repack_q4k(const void* src, size_t src_row_bytes, int n_in, int n_out,
                    std::vector<uint8_t>& dst) {
    if (!src || src_row_bytes == 0 || n_in <= 0 || n_out <= 0) return false;
    const int ngroups = (n_in + 31) / 32;
    const int ngp = (ngroups + 1) & ~1;
    const size_t rbytes = gpu_repacked_q4k_row_bytes(n_in);
    dst.assign((size_t)n_out * rbytes, 0);
    const uint8_t* base = (const uint8_t*)src;
    const int nblocos = (n_in + 255) / 256;
    for (int i = 0; i < n_out; ++i) {
        uint8_t* row = dst.data() + (size_t)i * rbytes;
        uint16_t* scales = (uint16_t*)row;                    // ngp FP16
        uint16_t* mins = (uint16_t*)(row + (size_t)ngp * 2);  // ngp FP16
        uint8_t* nib = row + (size_t)ngp * 4;                 // ngroups*16 B
        const uint8_t* srow = base + (size_t)i * src_row_bytes;
        for (int kb = 0; kb < nblocos; ++kb) {
            const uint8_t* blk = srow + (size_t)kb * 144;
            uint16_t dh, dmh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&dmh, blk + 2, 2);
            const float d = h2f(dh), dmin = h2f(dmh);
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + 16;
            for (int g = 0; g < 4; ++g) {
                for (int half = 0; half < 2; ++half) {
                    const int grp = kb * 8 + g * 2 + half;
                    if (grp >= ngroups) continue;
                    uint8_t s = 0, m = 0;
                    gsm_ref(2 * g + half, sc, &s, &m);
                    if (grp * 32 < n_in) {
                        scales[grp] = fp32_to_fp16(d * (float)s);
                        mins[grp] = fp32_to_fp16(dmin * (float)m);
                        for (int k = 0; k < 16; ++k) {
                            const uint8_t b0 = qs[g * 32 + 2 * k];
                            const uint8_t b1 = qs[g * 32 + 2 * k + 1];
                            const uint8_t lo = half ? (uint8_t)(b0 >> 4) : (uint8_t)(b0 & 0xF);
                            const uint8_t hi = half ? (uint8_t)(b1 >> 4) : (uint8_t)(b1 & 0xF);
                            nib[(size_t)grp * 16 + k] = (uint8_t)((hi << 4) | lo);
                        }
                    }
                    // Grupo além de n_in: fica zerado (dst já é zero).
                }
            }
        }
    }
    return true;
}

// Referência em CPU lida do layout reempacotado (mesma matemática do
// shader gemv.comp, modo Q4_K). Soma em double como a referência
// direta; a diferença vem só do arredondamento FP16 das escalas/mins.
bool gpu_reference_gemm_repacked(float* o, const float* x, const void* repacked,
                                 int n_in, int n_out, int batch) {
    if (!o || !x || !repacked || n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    const int ngroups = (n_in + 31) / 32;
    const size_t rbytes = gpu_repacked_q4k_row_bytes(n_in);
    const uint8_t* base = (const uint8_t*)repacked;
    for (int b = 0; b < batch; ++b) {
        const float* xb = x + (size_t)b * n_in;
        for (int i = 0; i < n_out; ++i) {
            const uint8_t* row = base + (size_t)i * rbytes;
            const uint16_t* scales = (const uint16_t*)row;
            const uint16_t* mins = (const uint16_t*)(row + (size_t)((ngroups + 1) & ~1) * 2);
            const uint8_t* nib = row + (size_t)((ngroups + 1) & ~1) * 4;
            double acc = 0.0;
            for (int g = 0; g < ngroups; ++g) {
                const float sc = h2f(scales[g]), mn = h2f(mins[g]);
                for (int k = 0; k < 16; ++k) {
                    const uint8_t byte_ = nib[(size_t)g * 16 + k];
                    const int j0 = g * 32 + 2 * k, j1 = j0 + 1;
                    if (j0 < n_in) acc += (double)xb[j0] * (sc * (byte_ & 0xF) - mn);
                    if (j1 < n_in) acc += (double)xb[j1] * (sc * (byte_ >> 4) - mn);
                }
            }
            o[(size_t)b * n_out + i] = (float)acc;
        }
    }
    return true;
}
bool gpu_built_with_vulkan() {
#ifdef LUNA_VULKAN
    return true;
#else
    return false;
#endif
}

GpuMode gpu_mode() {
    static const GpuMode m = ler_modo();
    return m;
}

bool gpu_maybe_available() {
    return gpu_mode() != GpuMode::Off && gpu_built_with_vulkan();
}

} // namespace luna

namespace luna {

// ===========================================================================
// Camada Vulkan (só quando LUNA_VULKAN=ON; o resto do arquivo não sabe que
// ela existe). O libvulkan.so é aberto com dlopen — nunca linkado — para
// o binário subir normalmente num aparelho sem Vulkan instalado.
// ===========================================================================
#ifdef LUNA_VULKAN
#include <vulkan/vulkan.h>

namespace {

// Lista de funções Vulkan carregadas em tempo de execução.
// Instância: via vkGetInstanceProcAddr; dispositivo: via vkGetDeviceProcAddr.
#define LUNA_VK_INST_FUNCS \
    X(vkDestroyInstance); \
    X(vkEnumeratePhysicalDevices); \
    X(vkGetPhysicalDeviceProperties); \
    X(vkGetPhysicalDeviceQueueFamilyProperties); \
    X(vkGetPhysicalDeviceMemoryProperties); \
    X(vkCreateDevice); \
    X(vkGetDeviceProcAddr);

#define LUNA_VK_DEV_FUNCS \
    X(vkDestroyDevice); \
    X(vkGetDeviceQueue); \
    X(vkCreateBuffer); \
    X(vkDestroyBuffer); \
    X(vkGetBufferMemoryRequirements); \
    X(vkAllocateMemory); \
    X(vkFreeMemory); \
    X(vkBindBufferMemory); \
    X(vkMapMemory); \
    X(vkUnmapMemory); \
    X(vkFlushMappedMemoryRanges); \
    X(vkInvalidateMappedMemoryRanges); \
    X(vkCreateDescriptorSetLayout); \
    X(vkDestroyDescriptorSetLayout); \
    X(vkCreatePipelineLayout); \
    X(vkDestroyPipelineLayout); \
    X(vkCreateShaderModule); \
    X(vkDestroyShaderModule); \
    X(vkCreateComputePipelines); \
    X(vkDestroyPipeline); \
    X(vkCreateDescriptorPool); \
    X(vkDestroyDescriptorPool); \
    X(vkAllocateDescriptorSets); \
    X(vkUpdateDescriptorSets); \
    X(vkCreateCommandPool); \
    X(vkDestroyCommandPool); \
    X(vkAllocateCommandBuffers); \
    X(vkBeginCommandBuffer); \
    X(vkEndCommandBuffer); \
    X(vkCmdBindPipeline); \
    X(vkCmdBindDescriptorSets); \
    X(vkCmdPushConstants); \
    X(vkCmdDispatch); \
    X(vkCreateQueryPool); \
    X(vkDestroyQueryPool); \
    X(vkGetQueryPoolResults); \
    X(vkCmdResetQueryPool); \
    X(vkCmdWriteTimestamp); \
    X(vkQueueSubmit); \
    X(vkCreateFence); \
    X(vkDestroyFence); \
    X(vkWaitForFences); \
    X(vkResetFences); \
    X(vkResetCommandPool);

struct VkCtx {
#define X(fn) PFN_##fn fn = nullptr;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;  // global: carrega antes da instância
    LUNA_VK_INST_FUNCS
    LUNA_VK_DEV_FUNCS
#undef X

    void* lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    // Opcionais (podem não existir num loader Vulkan 1.0): carregadas
    // à parte, sem falhar o init quando ausentes.
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures vkGetPhysicalDeviceFeatures = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2 = nullptr;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    // Dois pipelines do MESMO shader (shaders/gemv.comp): um com a
    // entrada x em FP16 empacotado (unpackHalf2x16, núcleo do GLSL) e
    // um com x em F32 (fallback, se a criação do FP16 falhar). O
    // layout de descritores é o mesmo nos dois (3 storage buffers).
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool use_f16_x = false;
    bool want_f16_x = true;  // LUNA_GPU_F16_X=0 força x em F32 (diagnóstico)
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    // Um descriptor set por item do grupo (máx. 8 itens): cada set é
    // atualizado e ligado para o seu item. NÃO se pode reutilizar um
    // único set para vários dispatches no mesmo command buffer — as
    // atualizações no host aconteceriam todas antes do submit e o
    // primeiro dispatch leria o conteúdo do último item.
    static constexpr int kMaxItems = 8;
    VkDescriptorSet sets[kMaxItems]{};
    // Timestamp queries (2) para medir o tempo de GPU dos dispatches
    // de um submit (kernel_us no diagnóstico). Sem timestampValidBits,
    // a medição é desligada e kernel_us fica em 0.
    VkQueryPool qpool = VK_NULL_HANDLE;
    bool qpool_ok = false;
    double ts_period_ns = 0.0;

    // Scratch de entrada/saída (cresce conforme a necessidade).
    VkBuffer x_buf = VK_NULL_HANDLE;
    VkDeviceMemory x_mem = VK_NULL_HANDLE;
    void* x_map = nullptr;
    size_t x_cap = 0;
    bool x_coh = false;
    VkBuffer o_buf = VK_NULL_HANDLE;
    VkDeviceMemory o_mem = VK_NULL_HANDLE;
    void* o_map = nullptr;
    size_t o_cap = 0;
    bool o_coh = false;

    // Cache de pesos: um VkBuffer por tensor (a chave é o ponteiro dos
    // dados + tamanho + impressão digital do conteúdo, para o caso de
    // um mmap novo reutilizar o mesmo endereço com outro conteúdo).
    struct Entry { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void* mapped = nullptr; size_t bytes = 0; };
    struct Key {
        const void* ptr = nullptr;
        size_t bytes = 0;
        uint64_t fp = 0;
        bool operator==(const Key& o) const { return ptr == o.ptr && bytes == o.bytes && fp == o.fp; }
    };
    struct KeyHash {
        size_t operator()(Key const& k) const noexcept {
            size_t h = std::hash<const void*>{}(k.ptr);
            h ^= std::hash<size_t>{}(k.bytes + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
            h ^= std::hash<uint64_t>{}(k.fp + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
            return h;
        }
    };
    std::unordered_map<Key, Entry, KeyHash> cache;
    size_t cache_bytes = 0;

    // Estado da sonda (para o `luna gpu`).
    int state = 0;  // 0 = não tentado, 1 = ok, -1 = falhou
    bool loader_found = false;
    int device_count = 0;
    std::string dev_name, dev_driver, dev_api, fail_reason;
    std::string last_err;
    bool dev_shader_float16 = false;
    uint32_t dev_subgroup_size = 0;
    uint32_t ts_valid_bits = 0;  // bits válidos de timestamp da fila de compute

    bool fail(const std::string& msg) {
        last_err = msg;
        fail_reason = msg;
        return false;
    }

    bool open_loader() {
#ifndef _WIN32
        static const char* nomes[] = {"libvulkan.so.1", "libvulkan.so",
                                      "/system/lib64/libvulkan.so",
                                      "/system/lib/libvulkan.so", nullptr};
        for (int i = 0; nomes[i]; ++i) {
            lib = dlopen(nomes[i], RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) return fail("nao achei libvulkan.so (nem no sistema nem no Termux — instale o pacote vulkan-loader)");
        vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
#else
        lib = (void*)LoadLibraryA("vulkan-1.dll");
        if (!lib) return fail("nao achei vulkan-1.dll");
        vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress((HMODULE)lib, "vkGetInstanceProcAddr");
#endif
        if (!vkGetInstanceProcAddr) return fail("libvulkan.so sem vkGetInstanceProcAddr");
        loader_found = true;
        return true;
    }

    bool load_inst_funcs() {
#define X(fn) do { fn = (PFN_##fn)vkGetInstanceProcAddr(inst, #fn); if (!fn) return fail("sem " #fn " no loader Vulkan"); } while (0)
        LUNA_VK_INST_FUNCS
#undef X
        return true;
    }

    bool load_dev_funcs() {
#define X(fn) do { fn = (PFN_##fn)vkGetDeviceProcAddr(dev, #fn); if (!fn) return fail("sem " #fn " no dispositivo Vulkan"); } while (0)
        LUNA_VK_DEV_FUNCS
#undef X
        return true;
    }

    bool find_mem_type(uint32_t bits, VkMemoryPropertyFlags want, uint32_t& out) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & want) == want) {
                out = i;
                return true;
            }
        }
        return false;
    }

    // Cria um buffer mapeável na CPU e devolve o ponteiro mapeado.
    // prefer_device_local (pesos): tenta primeiro um tipo de memória
    // DEVICE_LOCAL (na memória unificada do Mali é a mesma RAM, mas o
    // tipo device-local é o caminho rápido da GPU; o tipo só
    // HOST_VISIBLE|HOST_COHERENT da 1.6.0 pode ser lido sem cache pela
    // GPU). O scratch de entrada/saída continua host-coerente.
    bool make_buffer(size_t bytes, VkBuffer& buf, VkDeviceMemory& mem, void*& mapped, bool& coh,
                     bool prefer_device_local = false) {
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        mapped = nullptr;
        coh = false;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) return fail("vkCreateBuffer falhou");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        uint32_t type = 0;
        static const VkMemoryPropertyFlags kPrefsPeso[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        };
        static const VkMemoryPropertyFlags kPrefsScratch[] = {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        };
        const VkMemoryPropertyFlags* prefs = prefer_device_local ? kPrefsPeso : kPrefsScratch;
        const size_t nprefs = prefer_device_local ? 4 : 2;
        bool ok = false;
        for (size_t i = 0; i < nprefs && !ok; ++i) {
            if (find_mem_type(req.memoryTypeBits, prefs[i], type)) {
                coh = (prefs[i] & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                ok = true;
            }
        }
        if (!ok) {
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            return fail("dispositivo Vulkan sem memoria mapeavel na CPU");
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            return fail("vkAllocateMemory falhou (RAM da GPU cheia?)");
        }
        if (vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            return fail("vkBindBufferMemory falhou");
        }
        if (vkMapMemory(dev, mem, 0, bytes, 0, &mapped) != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            return fail("vkMapMemory falhou");
        }
        return true;
    }

    void free_buffer(VkBuffer buf, VkDeviceMemory mem) {
        if (buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, buf, nullptr);
        if (mem != VK_NULL_HANDLE) vkFreeMemory(dev, mem, nullptr);
    }

    void flush(VkDeviceMemory mem, size_t bytes) {
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = mem;
        r.offset = 0;
        r.size = bytes;
        vkFlushMappedMemoryRanges(dev, 1, &r);
    }

    void invalidate(VkDeviceMemory mem, size_t bytes) {
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = mem;
        r.offset = 0;
        r.size = bytes;
        vkInvalidateMappedMemoryRanges(dev, 1, &r);
    }

    bool init() {
        if (state == 1) return true;
        if (state == -1) return false;
        if (!open_loader()) { state = -1; return false; }
        // vkCreateInstance é global: carrega antes de existir instância.
        vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(nullptr, "vkCreateInstance");
        if (!vkCreateInstance) {
            state = -1;
            return fail("sem vkCreateInstance no loader Vulkan");
        }

        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "luna-lite";
        ai.applicationVersion = VK_MAKE_VERSION(1, 6, 2);
        ai.pEngineName = "luna-lite";
        ai.engineVersion = VK_MAKE_VERSION(1, 6, 2);
        // API 1.1 (a Mali-G52 é 1.1): as structs de subgroup e de
        // features 1.2 só são preenchidas quando a versão pedida é
        // >= 1.1. Se o loader for 1.0, tenta de novo com 1.0.
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
            ai.apiVersion = VK_API_VERSION_1_0;
            if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
                state = -1;
                return fail("vkCreateInstance falhou (sem driver Vulkan neste aparelho)");
            }
        }
        // O resto das funções de instância só existe depois dela criada.
        if (!load_inst_funcs()) { state = -1; return false; }
        // Opcionais: subgroup e features (Vulkan 1.1+).
        vkGetPhysicalDeviceProperties2 =
            (PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2");
        vkGetPhysicalDeviceFeatures =
            (PFN_vkGetPhysicalDeviceFeatures)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures");
        vkGetPhysicalDeviceFeatures2 =
            (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2");

        uint32_t ndev = 0;
        if (vkEnumeratePhysicalDevices(inst, &ndev, nullptr) != VK_SUCCESS || ndev == 0) {
            state = -1;
            return fail("nenhum dispositivo Vulkan encontrado (vkEnumeratePhysicalDevices vazio)");
        }
        device_count = (int)ndev;
        std::vector<VkPhysicalDevice> devs(ndev);
        if (vkEnumeratePhysicalDevices(inst, &ndev, devs.data()) != VK_SUCCESS) {
            state = -1;
            return fail("vkEnumeratePhysicalDevices falhou");
        }
        auto score = [](VkPhysicalDeviceType t) {
            switch (t) {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 100;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 80;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 40;
                case VK_PHYSICAL_DEVICE_TYPE_CPU: return 20;
                default: return 10;
            }
        };
        int best = -1, best_score = -1;
        uint32_t best_qfam = 0;
        for (uint32_t d = 0; d < ndev; ++d) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(devs[d], &props);
            uint32_t nfam = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nfam, nullptr);
            std::vector<VkQueueFamilyProperties> fams(nfam);
            vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nfam, fams.data());
            for (uint32_t f = 0; f < nfam; ++f) {
                if ((fams[f].queueFlags & VK_QUEUE_COMPUTE_BIT) && fams[f].queueCount > 0) {
                    int s = score(props.deviceType);
                    if (s > best_score) {
                        best_score = s; best = (int)d; best_qfam = f;
                        ts_valid_bits = fams[f].timestampValidBits;
                    }
                    break;
                }
            }
        }
        if (best < 0) {
            state = -1;
            return fail("dispositivo(s) Vulkan sem fila de compute");
        }
        phys = devs[best];
        qfam = best_qfam;
        {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys, &props);
            dev_name = props.deviceName;
            ts_period_ns = (double)props.limits.timestampPeriod;
            char b1[32], b2[32];
            std::snprintf(b1, sizeof(b1), "%u.%u.%u",
                          VK_VERSION_MAJOR(props.apiVersion),
                          VK_VERSION_MINOR(props.apiVersion),
                          VK_VERSION_PATCH(props.apiVersion));
            dev_api = b1;
            std::snprintf(b2, sizeof(b2), "%u.%u.%u",
                          VK_VERSION_MAJOR(props.driverVersion),
                          VK_VERSION_MINOR(props.driverVersion),
                          VK_VERSION_PATCH(props.driverVersion));
            dev_driver = b2;
            // Subgroup (para o relatório) e shaderFloat16 (informativo:
            // o shader novo usa unpackHalf2x16, núcleo do GLSL, e não
            // precisa da feature — mas o dado ajuda a diagnosticar).
            // shaderFloat16 vive em VkPhysicalDeviceShaderFloat16Int8-
            // Features (Vulkan 1.2 / KHR): consulta via Features2 com
            // pNext; se o driver não conhecer a struct, fica false.
            if (vkGetPhysicalDeviceProperties2) {
                VkPhysicalDeviceSubgroupProperties sub{};
                sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
                VkPhysicalDeviceProperties2 props2{};
                props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.pNext = &sub;
                vkGetPhysicalDeviceProperties2(phys, &props2);
                dev_subgroup_size = sub.subgroupSize;
            }
            if (vkGetPhysicalDeviceFeatures2) {
                VkPhysicalDeviceShaderFloat16Int8Features f16{};
                f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
                VkPhysicalDeviceFeatures2 feats2{};
                feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                feats2.pNext = &f16;
                vkGetPhysicalDeviceFeatures2(phys, &feats2);
                dev_shader_float16 = f16.shaderFloat16 != 0;
            }
        }
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateDevice falhou");
        }
        vkGetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)vkGetInstanceProcAddr(inst, "vkGetDeviceProcAddr");
        if (!vkGetDeviceProcAddr) {
            state = -1;
            return fail("sem vkGetDeviceProcAddr no loader Vulkan");
        }
        if (!load_dev_funcs()) { state = -1; return false; }
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = qfam;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(dev, &pci, nullptr, &pool) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateCommandPool falhou");
        }
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS) {
            state = -1;
            return fail("vkAllocateCommandBuffers falhou");
        }
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateFence falhou");
        }

        VkDescriptorSetLayoutBinding bindings[3]{};
        for (int i = 0; i < 3; ++i) {
            bindings[i].binding = (uint32_t)i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsci{};
        dsci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsci.bindingCount = 3;
        dsci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(dev, &dsci, nullptr, &set_layout) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateDescriptorSetLayout falhou");
        }
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 28;  // modo, n_in, n_out, lote, b0, bcnt, row_bytes
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &set_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreatePipelineLayout falhou");
        }
        // Pipeline da entrada FP16 primeiro (unpackHalf2x16); se a
        // criação falhar, cai para a variante F32. Sem nenhuma das
        // duas, a GPU não sobe.
        auto cria_pipeline = [&](const uint32_t* spv, size_t nwords) -> VkPipeline {
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = nwords * sizeof(uint32_t);
            smci.pCode = spv;
            VkShaderModule mod = VK_NULL_HANDLE;
            if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
            VkPipelineShaderStageCreateInfo stage{};
            stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = mod;
            stage.pName = "main";
            VkComputePipelineCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage = stage;
            cpci.layout = pipe_layout;
            VkPipeline pipe = VK_NULL_HANDLE;
            VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
            vkDestroyShaderModule(dev, mod, nullptr);
            return r == VK_SUCCESS ? pipe : VK_NULL_HANDLE;
        };
        // Pipeline da entrada FP16 primeiro (unpackHalf2x16); se a
        // criação falhar (ou LUNA_GPU_F16_X=0), cai para a variante
        // F32. Sem nenhuma das duas, a GPU não sobe.
        {
            const char* e = std::getenv("LUNA_GPU_F16_X");
            if (e && std::string(e) == "0") want_f16_x = false;
        }
        pipeline = want_f16_x ? cria_pipeline(kGemvF16Spv, kGemvF16SpvSize) : VK_NULL_HANDLE;
        use_f16_x = pipeline != VK_NULL_HANDLE;
        if (!use_f16_x) {
            pipeline = cria_pipeline(kGemvSpv, kGemvSpvSize);
            if (pipeline == VK_NULL_HANDLE) {
                state = -1;
                return fail("vkCreateComputePipelines falhou (nenhuma variante do shader)");
            }
        }

        VkDescriptorPoolSize dps{};
        dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 3 * kMaxItems;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kMaxItems;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateDescriptorPool falhou");
        }
        {
            VkDescriptorSetLayout layouts[kMaxItems];
            for (int i = 0; i < kMaxItems; ++i) layouts[i] = set_layout;
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = dpool;
            dsai.descriptorSetCount = kMaxItems;
            dsai.pSetLayouts = layouts;
            if (vkAllocateDescriptorSets(dev, &dsai, sets) != VK_SUCCESS) {
                state = -1;
                return fail("vkAllocateDescriptorSets falhou");
            }
        }
        // Query pool de timestamps (2) para medir o tempo de GPU.
        if (ts_valid_bits > 0) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2;
            if (vkCreateQueryPool(dev, &qpci, nullptr, &qpool) == VK_SUCCESS) qpool_ok = true;
        }

        state = 1;
        return true;
    }

    bool ensure_x(size_t xb) {
        if (xb > x_cap) {
            free_buffer(x_buf, x_mem);
            x_buf = VK_NULL_HANDLE; x_mem = VK_NULL_HANDLE; x_map = nullptr; x_cap = 0;
            if (!make_buffer(xb, x_buf, x_mem, x_map, x_coh)) return false;
            x_cap = xb;
        }
        return true;
    }

    bool ensure_o(size_t ob) {
        if (ob > o_cap) {
            free_buffer(o_buf, o_mem);
            o_buf = VK_NULL_HANDLE; o_mem = VK_NULL_HANDLE; o_map = nullptr; o_cap = 0;
            if (!make_buffer(ob, o_buf, o_mem, o_map, o_coh)) return false;
            o_cap = ob;
        }
        return true;
    }

    // Um item já preparado para rodar: buffer de pesos na GPU (do
    // cache ou recém-criado) + stride que o shader usa.
    struct ItemPrep {
        uint32_t modo = 0;      // 0 = F32, 1 = Q4_K reempacotado
        uint32_t n_out = 0;
        uint32_t row_bytes = 0;  // stride da linha no buffer da GPU
        VkBuffer wbuf = VK_NULL_HANDLE;
        VkDeviceMemory wmem = VK_NULL_HANDLE;
        bool cached = false;
        float* o = nullptr;      // saída no host
        size_t o_offset = 0;     // offset no o_buf
    };

    // Sobe os pesos de um item para a GPU (ou reutiliza o cache).
    // Q4_K é reempacotado uma vez aqui (gpu_repack_q4k); F32 vai
    // como está. Em erro devolve false sem tocar na saída do item.
    bool prep_peso(const TensorInfo& t, int n_in, int n_out, uint64_t fp,
                   bool use_cache, ItemPrep& pr) {
        pr = ItemPrep{};
        size_t wbytes_native = 0;
        std::vector<uint8_t> repacked;  // só Q4_K (vive até o memcpy)
        const void* wdata = t.data;
        size_t wbytes = 0;
        if (t.type == GgmlType::F32) {
            pr.modo = 0;
            pr.row_bytes = (uint32_t)n_in * 4;
            wbytes_native = (size_t)n_in * 4 * (size_t)n_out;
            wbytes = wbytes_native;
        } else if (t.type == GgmlType::Q4_K) {
            pr.modo = 1;
            pr.row_bytes = (uint32_t)gpu_repacked_q4k_row_bytes(n_in);
            wbytes_native = ggml_row_bytes(t.type, n_in) * (size_t)n_out;
            wbytes = (size_t)pr.row_bytes * (size_t)n_out;
            if (!gpu_repack_q4k(t.data, ggml_row_bytes(t.type, n_in), n_in, n_out, repacked))
                return false;
            wdata = repacked.data();
        } else {
            return false;
        }
        pr.n_out = (uint32_t)n_out;
        Key key{t.data, wbytes_native, fp};
        auto it = cache.find(key);
        if (use_cache && it != cache.end()) {
            pr.wbuf = it->second.buf;
            pr.wmem = it->second.mem;
            pr.cached = true;
            return true;
        }
        // Pesos: memória device-local quando o aparelho oferece
        // (caminho rápido da GPU; na memória unificada é a mesma RAM).
        void* wmap = nullptr;
        bool wcoh = false;
        if (!make_buffer(wbytes, pr.wbuf, pr.wmem, wmap, wcoh, true)) return false;
        std::memcpy(wmap, wdata, wbytes);
        if (!wcoh) flush(pr.wmem, wbytes);
        if (use_cache) {
            cache[key] = Entry{pr.wbuf, pr.wmem, wmap, wbytes};
            cache_bytes += wbytes;
            pr.cached = true;
        }
        return true;
    }

    void cleanup_prep(ItemPrep* prep, int n) {
        for (int i = 0; i < n; ++i)
            if (!prep[i].cached && prep[i].wbuf != VK_NULL_HANDLE)
                free_buffer(prep[i].wbuf, prep[i].wmem);
    }

    // Motor multi-item (1.6.2): todos os itens compartilham a mesma
    // entrada x e vão num ÚNICO command buffer, com UM vkQueueSubmit
    // + UM fence. As saídas só são copiadas de volta depois do wait —
    // se qualquer passo falhar antes, nenhuma saída é tocada e o
    // chamador refaz tudo na CPU.
    bool gemm_multi(const float* x, int n_in, int batch,
                    const GpuMatmulItem* items, int n_items,
                    bool use_cache, const uint64_t* fps) {
        if (state != 1 && !init()) return false;
        if (!x || n_in <= 0 || batch <= 0 || !items || n_items <= 0 || n_items > kMaxItems) return false;
        for (int i = 0; i < n_items; ++i)
            if (!items[i].t || !items[i].t->data || !items[i].o || items[i].n_out <= 0) return false;

        // 1) Prepara os pesos de todos os itens (cache ou upload).
        ItemPrep prep[kMaxItems];
        size_t o_total = 0;
        bool has_q4k = false;
        for (int i = 0; i < n_items; ++i) {
            if (!prep_peso(*items[i].t, n_in, items[i].n_out, fps[i], use_cache, prep[i])) {
                cleanup_prep(prep, i);
                return false;
            }
            // prep_peso zera o ItemPrep: a saída é setada DEPOIS dele.
            prep[i].o = items[i].o;
            if (prep[i].modo == 1) has_q4k = true;
            prep[i].o_offset = o_total;
            o_total += (size_t)batch * (size_t)items[i].n_out * sizeof(float);
        }

        // 2) Entrada: n_in preenchido com zeros (múltiplo de 32 com
        // Q4_K, de 4 com F32) e conversão para FP16 quando o pipeline
        // FP16 subiu (metade do tráfego de ativações, 2x a taxa de
        // FP16 no Bifrost); senão, F32 como antes.
        const int n_in_pad = has_q4k ? ((n_in + 31) / 32) * 32 : ((n_in + 3) / 4) * 4;
        const size_t xb = use_f16_x ? (size_t)batch * (size_t)n_in_pad * 2
                                    : (size_t)batch * (size_t)n_in_pad * 4;
        if (!ensure_x(xb) || !ensure_o(o_total)) {
            cleanup_prep(prep, n_items);
            return false;
        }
        if (use_f16_x) {
            uint16_t* dst = (uint16_t*)x_map;
            for (int b = 0; b < batch; ++b)
                for (int j = 0; j < n_in_pad; ++j)
                    dst[(size_t)b * n_in_pad + j] =
                        fp32_to_fp16(j < n_in ? x[(size_t)b * n_in + j] : 0.0f);
        } else {
            float* dst = (float*)x_map;
            for (int b = 0; b < batch; ++b) {
                std::memcpy(dst + (size_t)b * n_in_pad, x + (size_t)b * n_in,
                            (size_t)n_in * sizeof(float));
                if (n_in_pad > n_in)
                    std::memset(dst + (size_t)b * n_in_pad + n_in, 0,
                                (size_t)(n_in_pad - n_in) * sizeof(float));
            }
        }
        if (!x_coh) flush(x_mem, xb);

        // 3) Um command buffer para o grupo inteiro.
        vkResetCommandPool(dev, pool, 0);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) {
            cleanup_prep(prep, n_items);
            return fail("vkBeginCommandBuffer falhou");
        }
        if (qpool_ok) {
            vkCmdResetQueryPool(cmd, qpool, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        int n_dispatch = 0;
        for (int i = 0; i < n_items; ++i) {
            VkDescriptorBufferInfo bi[3]{};
            bi[0].buffer = prep[i].wbuf; bi[0].offset = 0; bi[0].range = VK_WHOLE_SIZE;
            bi[1].buffer = x_buf; bi[1].offset = 0; bi[1].range = VK_WHOLE_SIZE;
            bi[2].buffer = o_buf; bi[2].offset = prep[i].o_offset; bi[2].range = VK_WHOLE_SIZE;
            VkWriteDescriptorSet wr[3]{};
            for (int k = 0; k < 3; ++k) {
                wr[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr[k].dstSet = sets[i];
                wr[k].dstBinding = (uint32_t)k;
                wr[k].descriptorCount = 1;
                wr[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                wr[k].pBufferInfo = &bi[k];
            }
            vkUpdateDescriptorSets(dev, 3, wr, 0, nullptr);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &sets[i], 0, nullptr);
            // Lote em chunks de 8 (8 acumuladores em registradores no
            // shader); cada chunk é um dispatch no mesmo submit.
            for (int b0 = 0; b0 < batch; b0 += 8) {
                const uint32_t bcnt = (uint32_t)std::min(8, batch - b0);
                const uint32_t pc[7] = {prep[i].modo, (uint32_t)n_in_pad, prep[i].n_out,
                                        (uint32_t)batch, (uint32_t)b0, bcnt, prep[i].row_bytes};
                vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                const uint32_t groups = (prep[i].n_out + 63) / 64;
                vkCmdDispatch(cmd, groups, 1, 1);
                ++n_dispatch;
            }
        }
        if (qpool_ok) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            cleanup_prep(prep, n_items);
            return fail("vkEndCommandBuffer falhou");
        }
        auto t0 = std::chrono::steady_clock::now();
        vkResetFences(dev, 1, &fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) {
            cleanup_prep(prep, n_items);
            return fail("vkQueueSubmit falhou");
        }
        if (vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
            cleanup_prep(prep, n_items);
            return fail("GPU nao respondeu em 5 s (timeout do fence)");
        }
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t wait_us =
            (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        uint64_t kernel_us = 0;
        if (qpool_ok) {
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                ts[1] >= ts[0])
                kernel_us = (uint64_t)((double)(ts[1] - ts[0]) * ts_period_ns / 1000.0);
        }
        if (!o_coh) invalidate(o_mem, o_total);
        for (int i = 0; i < n_items; ++i)
            std::memcpy(prep[i].o, (const uint8_t*)o_map + prep[i].o_offset,
                        (size_t)batch * (size_t)prep[i].n_out * sizeof(float));
        stats_add([&](GpuStats& s) {
            s.multi_calls += 1;
            s.matmuls_done += (uint64_t)n_items;
            s.dispatches += (uint64_t)n_dispatch;
            s.submits += 1;
            s.waits += 1;
            s.desc_updates += (uint64_t)3 * n_items;
            s.readback_bytes += o_total;
            s.submit_wait_us += wait_us;
            s.kernel_us += kernel_us;
        });
        cleanup_prep(prep, n_items);
        return true;
    }

    void cache_clear() {
        for (auto& kv : cache) free_buffer(kv.second.buf, kv.second.mem);
        cache.clear();
        cache_bytes = 0;
    }
};

static VkCtx& vk_ctx() {
    static VkCtx c;
    return c;
}

// Garante o contexto pronto (ou devolve false com o motivo em err).
bool vk_ensure(std::string& err) {
    VkCtx& c = vk_ctx();
    if (c.init()) return true;
    err = c.fail_reason;
    return false;
}

GpuDeviceInfo vk_probe_info() {
    VkCtx& c = vk_ctx();
    GpuDeviceInfo info;
    info.built_with_vulkan = true;
    std::string err;
    if (!vk_ensure(err)) {
        info.available = false;
        info.loader_found = c.loader_found;
        info.device_count = c.device_count;
        info.reason = err.empty() ? "GPU indisponivel (motivo desconhecido)" : err;
        return info;
    }
    info.available = true;
    info.loader_found = true;
    info.device_count = c.device_count;
    info.name = c.dev_name;
    info.driver = c.dev_driver;
    info.api = c.dev_api;
    info.shader_float16 = c.dev_shader_float16;
    info.subgroup_size = c.dev_subgroup_size;
    return info;
}

bool vk_gemm_multi(const float* x, int n_in, int batch,
                   const GpuMatmulItem* items, int n_items,
                   bool use_cache, const uint64_t* fps) {
    VkCtx& c = vk_ctx();
    return c.gemm_multi(x, n_in, batch, items, n_items, use_cache, fps);
}

bool vk_use_f16_x() {
    VkCtx& c = vk_ctx();
    return c.state == 1 && c.use_f16_x;
}

void vk_cache_clear() { vk_ctx().cache_clear(); }
size_t vk_cache_entries() { return vk_ctx().cache.size(); }
size_t vk_cache_bytes() { return vk_ctx().cache_bytes; }

} // namespace

#else // sem LUNA_VULKAN: stubs — tudo devolve "não tem GPU"

namespace {

bool vk_ensure(std::string& err) {
    err = "este binario foi compilado sem Vulkan (compile com -DLUNA_VULKAN=ON; no Termux: pkg install vulkan-headers vulkan-loader-android shaderc)";
    return false;
}

GpuDeviceInfo vk_probe_info() {
    GpuDeviceInfo info;
    info.built_with_vulkan = false;
    info.available = false;
    info.reason = "este binario foi compilado sem Vulkan (compile com -DLUNA_VULKAN=ON; no Termux: pkg install vulkan-headers vulkan-loader-android shaderc)";
    return info;
}

bool vk_gemm_multi(const float*, int, int, const GpuMatmulItem*, int, bool, const uint64_t*) {
    return false;
}

bool vk_use_f16_x() { return false; }

void vk_cache_clear() {}
size_t vk_cache_entries() { return 0; }
size_t vk_cache_bytes() { return 0; }

} // namespace

#endif // LUNA_VULKAN

// ---------------------------------------------------------------------------
// API pública
// ---------------------------------------------------------------------------
namespace {

// Trava única da GPU: o contexto Vulkan é usado por uma chamada por vez
// (os backends já chamam o matmul de uma thread só por vez).
std::mutex gpu_mu;
bool warned_required = false;

void avisar_exigida_uma_vez(const std::string& motivo) {
    if (warned_required) return;
    warned_required = true;
    std::fprintf(stderr,
                 "[gpu] GPU exigida por LUNA_GPU=1, mas indisponivel (%s) — caindo para CPU.\n",
                 motivo.c_str());
}

} // namespace

GpuDeviceInfo gpu_probe() {
    static GpuDeviceInfo info;
    static std::once_flag once;
    std::call_once(once, [] { info = vk_probe_info(); });
    return info;
}

bool gpu_matmul(float* o, const float* x, const TensorInfo& t,
                int n_in, int n_out, int batch) {
    if (!o || !x || !t.data || n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    if (gpu_mode() == GpuMode::Off) return false;
    if (!gpu_built_with_vulkan()) return false;
    // Política de offload da 1.6.2 (gpu_would_offload): GEMV e matmul
    // pequeno ficam na CPU antes mesmo de inicializar a GPU.
    if (!gpu_would_offload(t.type, n_in, n_out, batch)) return false;
    if (t.type != GgmlType::F32 && t.type != GgmlType::Q4_K) return false;

    std::lock_guard<std::mutex> lk(gpu_mu);
    std::string err;
    if (!vk_ensure(err)) {
        if (gpu_mode() == GpuMode::Required) avisar_exigida_uma_vez(err);
        return false;
    }
    size_t wbytes = (t.type == GgmlType::F32)
                        ? (size_t)n_in * 4 * (size_t)n_out
                        : ggml_row_bytes(t.type, n_in) * (size_t)n_out;
    uint64_t fp = fingerprint(t.data, wbytes);
    GpuMatmulItem item{o, &t, n_out};
    stats_add([](GpuStats& s) { s.matmul_calls += 1; });
    return vk_gemm_multi(x, n_in, batch, &item, 1, cache_ligado(), &fp);
}

bool gpu_matmul_multi(const float* x, int n_in, int batch,
                      const GpuMatmulItem* items, int n_items) {
    if (!x || n_in <= 0 || batch <= 0 || !items || n_items <= 0 || n_items > 8) return false;
    if (gpu_mode() == GpuMode::Off) return false;
    if (!gpu_built_with_vulkan()) return false;
    int64_t total_macs = 0;
    for (int i = 0; i < n_items; ++i) {
        if (!items[i].t || !items[i].t->data || !items[i].o || items[i].n_out <= 0) return false;
        if (items[i].t->type != GgmlType::F32 && items[i].t->type != GgmlType::Q4_K) return false;
        total_macs += (int64_t)n_in * items[i].n_out * batch;
    }
    // Política do grupo: o total de MACs passa do limiar (o custo de
    // um submit é amortizado pelo grupo inteiro).
    if (!gpu_would_offload_multi(total_macs, batch)) return false;

    std::lock_guard<std::mutex> lk(gpu_mu);
    std::string err;
    if (!vk_ensure(err)) {
        if (gpu_mode() == GpuMode::Required) avisar_exigida_uma_vez(err);
        return false;
    }
    uint64_t fps[8];
    for (int i = 0; i < n_items; ++i) {
        const TensorInfo& t = *items[i].t;
        size_t wbytes = (t.type == GgmlType::F32)
                            ? (size_t)n_in * 4 * (size_t)items[i].n_out
                            : ggml_row_bytes(t.type, n_in) * (size_t)items[i].n_out;
        fps[i] = fingerprint(t.data, wbytes);
    }
    return vk_gemm_multi(x, n_in, batch, items, n_items, cache_ligado(), fps);
}

GpuStats gpu_stats() {
    std::lock_guard<std::mutex> lk(g_stats_mu);
    return g_stats;
}

void gpu_stats_reset() {
    std::lock_guard<std::mutex> lk(g_stats_mu);
    g_stats = GpuStats{};
}

std::string gpu_diag() {
    GpuStats s = gpu_stats();
    std::string o;
    o += "diagnostico GPU   : " + std::to_string(s.matmul_calls) + " matmul + " +
         std::to_string(s.multi_calls) + " grupos (" + std::to_string(s.matmuls_done) +
         " matmuls) | " + std::to_string(s.dispatches) + " dispatches | " +
         std::to_string(s.submits) + " submits | " + std::to_string(s.waits) + " waits | " +
         std::to_string(s.desc_updates) + " updates de descritores\n";
    o += "                    tempo de host em submit+wait: " + std::to_string(s.submit_wait_us / 1000) +
         " ms | tempo de GPU (timestamp queries): " + std::to_string(s.kernel_us / 1000) +
         " ms | readback: " + std::to_string(s.readback_bytes / 1024) + " KB\n";
    return o;
}

void gpu_cache_clear() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    vk_cache_clear();
}

size_t gpu_cache_entries() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    return vk_cache_entries();
}

size_t gpu_cache_bytes() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    return vk_cache_bytes();
}

std::string gpu_report() {
    GpuDeviceInfo d = gpu_probe();
    std::string o;
    o += "=== GPU (Vulkan compute) ===\n";
    o += std::string("build com Vulkan : ") + (d.built_with_vulkan ? "sim (-DLUNA_VULKAN=ON)" : "nao (compile com -DLUNA_VULKAN=ON)") + "\n";
    const char* modo = "?";
    switch (gpu_mode()) {
        case GpuMode::Auto: modo = "auto (usa se houver, CPU se nao houver)"; break;
        case GpuMode::Off: modo = "desligado (LUNA_GPU=0)"; break;
        case GpuMode::Required: modo = "exigido (LUNA_GPU=1)"; break;
    }
    o += std::string("modo (LUNA_GPU)  : ") + modo + "\n";
    o += std::string("loader Vulkan    : ") + (d.loader_found ? "achado (libvulkan.so)" : "nao achado") + "\n";
    o += "dispositivos     : " + std::to_string(d.device_count) + "\n";
    if (d.available) {
        o += "dispositivo      : " + d.name + "\n";
        o += "driver           : " + d.driver + " | API Vulkan " + d.api + "\n";
        o += "disponivel       : sim\n";
        o += "subgroup         : " + std::to_string(d.subgroup_size) + " threads\n";
        o += std::string("shaderFloat16    : ") + (d.shader_float16 ? "sim" : "nao") + "\n";
    } else {
        o += "disponivel       : nao\n";
        o += "motivo           : " + d.reason + "\n";
    }
    o += "offload          : matmul F32 e Q4_K reempacotado (lote>=2, >= " +
         std::to_string(gpu_min_macs() / (1024 * 1024)) +
         "M MACs; GEMV/lote 1 na CPU, salvo LUNA_GPU_GEMV=1; prefill na CPU com LUNA_GPU_PREFILL=0; pesos em cache na GPU)\n";
    o += std::string("entrada x        : ") +
         (d.available ? (vk_use_f16_x() ? "FP16 empacotado (unpackHalf2x16)" : "F32 (LUNA_GPU_F16_X=0 ou pipeline FP16 indisponivel)") : "—") + "\n";
    o += "grupos           : Q/K/V e gate/up num unico submit (1.6.2) — antes: 1 submit por matmul\n";
    o += "cache de pesos   : " + std::to_string(gpu_cache_entries()) + " tensor(es), " +
         std::to_string(gpu_cache_bytes() / (1024 * 1024)) + " MB\n";
    o += "fallback         : automatico para CPU quando a GPU nao esta disponivel\n";
    o += gpu_diag();
    return o;
}

} // namespace luna
