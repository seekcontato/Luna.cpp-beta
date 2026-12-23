#pragma once
#include "luna/gguf.h"
#include <cstdint>
#include <string>
#include <vector>

namespace luna {

// ---------------------------------------------------------------------------
// GPU (Vulkan compute) — luna-lite 1.6.0.
//
// Ideia: o matmul é o gargalo da inferência. Na CPU ele já tem caminho
// rápido (dotprod/AVX2, ver fastmm.cpp); na GPU o mesmo matmul roda num
// compute shader Vulkan (shaders/gemv.comp), com os pesos quantizados
// (Q4_K reempacotado) ou F32, sem dequantizar a matriz inteira na CPU
// a cada token.
//
// Regras de segurança (não negociáveis):
// - A GPU é OPCIONAL. Sem Vulkan no build, sem driver, sem dispositivo,
//   ou com qualquer erro, tudo cai para a CPU em silêncio e o luna
//   continua funcionando exatamente como antes. Nada aqui pode quebrar
//   o uso atual.
// - LUNA_GPU=0 desliga a GPU; LUNA_GPU=1 exige a GPU (avisa uma vez em
//   stderr se ela não existir, mas ainda cai para a CPU — nunca trava
//   a geração); sem a variável (ou qualquer outro valor) é "auto".
// - O build sem Vulkan (padrão) continua compilando em qualquer lugar,
//   sem headers de Vulkan: o loader (libvulkan.so) é aberto com dlopen
//   em tempo de execução, nunca linkado. Ver CMakeLists.txt (LUNA_VULKAN).
// ---------------------------------------------------------------------------

// O que o `luna gpu` mostra.
struct GpuDeviceInfo {
    bool built_with_vulkan = false;  // este binário foi compilado com -DLUNA_VULKAN=ON?
    bool loader_found = false;       // achou libvulkan.so (dlopen)?
    bool available = false;          // há dispositivo Vulkan com fila de compute?
    int device_count = 0;
    std::string name;                // ex: "Mali-G52 MC2"
    std::string driver;              // versão do driver
    std::string api;                 // versão da API Vulkan do dispositivo
    std::string reason;              // por que NÃO está disponível (pt-BR)
    bool shader_float16 = false;     // o dispositivo tem shaderFloat16?
    uint32_t subgroup_size = 0;      // tamanho do subgroup (0 = desconhecido)
};

// Sonda a GPU (com cache: a sonda real roda uma vez só por processo).
// Não derruba nada: sem GPU, devolve available=false com o motivo.
GpuDeviceInfo gpu_probe();

// true quando este binário foi compilado com suporte a Vulkan.
bool gpu_built_with_vulkan();

// Modo pedido por LUNA_GPU (lido uma vez por processo).
//   "0", "off", "nao" -> desligado
//   "1", "on", "sim"  -> exigido (avisa se não houver GPU, mas não trava)
//   resto / ausente   -> auto (usa se houver, CPU se não houver)
enum class GpuMode { Auto, Off, Required };
GpuMode gpu_mode();

// true quando a GPU pode ser tentada neste processo
// (modo != Off e build com Vulkan). Não garante dispositivo.
bool gpu_maybe_available();

// Tenta o matmul na GPU: o[b*n_out + i] = linha_i(W) . x[b]
// (W vem do TensorInfo; x e o são float, layout por lote como o
// matmul_batch do Qwen2/Qwen3). Devolve true quando a GPU fez o
// trabalho; false em QUALQUER outro caso (sem GPU, tipo sem suporte,
// matmul pequeno demais, erro de Vulkan...) — o chamador SEMPRE cai
// para o caminho de CPU quando recebe false. Nunca escreve lixo em o
// quando devolve false (só escreve quando devolve true).
// Tipos com offload na 1.6.2: F32 e Q4_K (reempacotado, ver abaixo).
// O resto volta para a CPU.
// Política de offload (1.6.2 — ver gpu_would_offload): só GEMM com
// lote >= 2 e >= 8M MACs (ajustável por LUNA_GPU_MIN_MACS), salvo
// LUNA_GPU_PREFILL=0 (prefill sempre na CPU). GEMV (lote 1, o decode)
// fica na CPU, salvo LUNA_GPU_GEMV=1 — no Mali-G52 o shader de GEMV
// perdeu feio para a CPU com NEON (bench 1.6.0: decode 1,78 tok/s na
// GPU contra 8,04 tok/s na CPU).
bool gpu_matmul(float* o, const float* x, const TensorInfo& t,
                int n_in, int n_out, int batch);

// Um item de um grupo de matmuls que compartilham a MESMA entrada x
// (ex.: Q, K e V no mesmo hidden state; gate e up no mesmo). O grupo
// inteiro é despachado num único command buffer, com um único
// vkQueueSubmit + um único fence — é a correção da 1.6.2 para o
// problema da 1.6.0/1.6.1 (um submit+wait POR matmul, ~169 por token
// no decode do Qwen2.5-0.5B). Todos os itens precisam ter o mesmo
// n_in e o mesmo lote; os pesos podem ter tipos diferentes entre si
// (F32 ou Q4_K), desde que cada um passe na política do grupo.
struct GpuMatmulItem {
    float* o = nullptr;            // saída (lote * n_out floats)
    const TensorInfo* t = nullptr; // pesos
    int n_out = 0;
};

// Tenta o grupo inteiro na GPU (um submit só). Devolve true quando a
// GPU fez TODOS os itens; false em qualquer outro caso — e, neste
// caso, NÃO escreve em nenhuma saída (o chamador refaz tudo na CPU).
// A política do grupo usa o total de MACs do grupo (ver
// gpu_would_offload_multi), não o de cada item: o K/V pequeno vai
// junto com o Q grande no mesmo submit.
bool gpu_matmul_multi(const float* x, int n_in, int batch,
                      const GpuMatmulItem* items, int n_items);

// Decisão pura de offload (sem tocar na GPU): true quando este matmul
// vale a pena mandar para a GPU. Testável sem dispositivo.
bool gpu_would_offload(GgmlType type, int n_in, int n_out, int batch);

// Decisão pura para um GRUPO (gpu_matmul_multi): total_macs é a soma
// dos MACs de todos os itens do grupo. O grupo só vai para a GPU
// quando o total passa do limiar — o custo de um submit é amortizado
// pelo grupo inteiro.
bool gpu_would_offload_multi(int64_t total_macs, int batch);

// Prefill na GPU ligado? LUNA_GPU_PREFILL=0 desliga (prefill sempre
// na CPU); qualquer outro valor / ausente = ligado (auto).
bool gpu_prefill_offload_ligado();

// Limiar atual de offload em MACs (padrão 8M; LUNA_GPU_MIN_MACS muda).
int64_t gpu_min_macs();

// Referência em CPU da MESMA matemática do shader (F32 e Q4_K,
// escrita direto do layout do bloco, sem chamar dequant_q4_K).
// Serve para os testes unitários e para o `luna gpu bench` comparar
// GPU vs CPU. Devolve false para tipo sem suporte.
bool gpu_reference_gemm(float* o, const float* x, const void* wdata,
                        GgmlType type, int n_in, int n_out, int batch);

// Mesma matemática, lida do layout REEMPACOTADO da 1.6.2 (ver
// gpu_repack_q4k): escalas/min em FP16 e nibbles em blocos contíguos
// de 32 pesos. Serve para validar o reempacotamento sem precisar de
// GPU: tem que bater com gpu_reference_gemm dentro da tolerância do
// arredondamento FP16 das escalas.
bool gpu_reference_gemm_repacked(float* o, const float* x, const void* repacked,
                                 int n_in, int n_out, int batch);

// ---------------------------------------------------------------------------
// Reempacotamento Q4_K para GPU (1.6.2) — feito uma vez no carregamento.
//
// O layout nativo do Q4_K (bloco de 144 B / 256 pesos, escalas de 6
// bits espalhadas, nibbles baixo/alto separados) é caro de dequantizar
// no shader: stride não alinhado para cargas vetorizadas e bit-twiddling
// por sub-bloco no loop quente. O layout reempacotado, por linha:
//   [escalas: ngroups FP16][mins: ngroups FP16][nibbles: ngroups*16 B]
// onde ngroups = ceil(n_in/32) (um grupo = 32 pesos consecutivos) e
// escala = d*sc (FP16), min = dmin*mn (FP16). Os nibbles de um grupo
// são 16 bytes seguidos: byte k = (peso[2k+1] << 4) | peso[2k] —
// carregáveis com uma única carga uvec4 (128 bits). A linha é
// preenchida com zeros até o múltiplo de 16 bytes.
// gpu_repacked_q4k_row_bytes() devolve o stride da linha reempacotada.
// gpu_repack_q4k() devolve false para argumentos inválidos.
// ---------------------------------------------------------------------------
size_t gpu_repacked_q4k_row_bytes(int n_in);
bool gpu_repack_q4k(const void* src, size_t src_row_bytes, int n_in, int n_out,
                    std::vector<uint8_t>& dst);

// ---------------------------------------------------------------------------
// Diagnóstico de overhead (1.6.2) — contadores do caminho Vulkan.
// Antes da 1.6.2 cada matmul fazia 1 submit + 1 wait + 1 fence + 1
// update de descritores + 1 readback (~169 submits por token no decode
// do Qwen2.5-0.5B). Estes contadores existem para medir o antes/depois
// — `luna gpu` e `luna gpu bench` os mostram. kernel_us é medido com
// timestamp queries ao redor dos dispatches; submit_wait_us é o tempo
// de host dentro de vkQueueSubmit + vkWaitForFences.
// ---------------------------------------------------------------------------
struct GpuStats {
    uint64_t matmul_calls = 0;     // gpu_matmul() que chegou ao Vulkan
    uint64_t multi_calls = 0;      // gpu_matmul_multi() que chegou ao Vulkan
    uint64_t matmuls_done = 0;     // matmuls executados na GPU (soma dos grupos)
    uint64_t dispatches = 0;       // vkCmdDispatch registrados
    uint64_t submits = 0;          // vkQueueSubmit
    uint64_t waits = 0;            // vkWaitForFences
    uint64_t desc_updates = 0;     // vkUpdateDescriptorSets
    uint64_t readback_bytes = 0;   // bytes copiados de volta para a CPU
    uint64_t submit_wait_us = 0;   // tempo de host em submit+wait
    uint64_t kernel_us = 0;        // tempo de GPU (timestamp queries)
};
GpuStats gpu_stats();
void gpu_stats_reset();
std::string gpu_diag();

// Limpa o cache de pesos da GPU (chamado ao carregar outro modelo).
void gpu_cache_clear();

// Estatísticas do cache (para o `luna gpu`): entradas e bytes.
size_t gpu_cache_entries();
size_t gpu_cache_bytes();

// Relatório em pt-BR para o comando `luna gpu`.
std::string gpu_report();

} // namespace luna
