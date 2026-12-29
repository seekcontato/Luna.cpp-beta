#pragma once
#include "luna/engine.h"
#include "luna/vision.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace luna {
namespace visao {

// -----------------------------------------------------------------------------
// Sinais de visao por plugin/camera (fatia "enxergar na ligacao").
//
// Um aplicativo externo (plugin de captura de tela, camera do
// navegador, outro app no aparelho) conecta na porta local do serve e
// manda frames como imagem (JPEG/PNG/PPM/BMP, binario ou base64). O
// frame mais recente de cada fonte fica guardado como SINAL; no
// proximo turno do chat/ligacao ele e codificado pelo encoder
// SigLIP2+projetor LFM2 (mmproj) e os embeddings entram no contexto
// do modelo (engine: SinalVisualPendente).
//
// Honestidade de rota: sem modelo VL (LFM2/LFM3) + mmproj compativel,
// o sinal e RECUSADO com o motivo — nunca vira descricao inventada,
// nunca entra como texto fingindo que o modelo viu.
// -----------------------------------------------------------------------------

// Limites do sinal (frame de camera/tela nao precisa ser foto cheia;
// o encoder reduz pra <=256 tokens/vista de qualquer jeito).
inline constexpr size_t kMaxFrameBytes = 2u << 20;   // 2 MiB por frame
inline constexpr int kMaxFrameLado = 4096;           // px por lado
inline constexpr long long kSinalValidadeS = 120;    // frame expira
inline constexpr long long kIntervaloMinMs = 1000;   // rate por fonte
// Tetos de fontes distintas: rotacionar nome de fonte nao pode
// estourar memoria (guarda: kMaxFontes frames de ate 2 MiB;
// limitador: kMaxFontesTaxa carimbos, entradas velhas saem).
inline constexpr size_t kMaxFontes = 8;
inline constexpr size_t kMaxFontesTaxa = 64;

struct FrameSinal {
    std::string id;
    std::string fonte;      // quem mandou (plugin/camera), saneado
    std::string formato;    // jpeg|png|ppm|bmp (pelo conteudo)
    int w = 0, h = 0;
    std::vector<uint8_t> bytes;
    long long recebido_em = 0;  // unix s
    std::string aviso;  // ex: JPEG parcial (parte cinza), rotulado na rota
    bool vazio() const { return bytes.empty(); }
};

// Base64 (com ou sem prefixo data:image/...;base64,) -> bytes.
// false = texto invalido (caractere fora do alfabeto, padding errado).
bool base64_decode(const std::string& texto, std::vector<uint8_t>& out);

// Formato pelo conteudo (magic bytes), "" se nao reconhecer.
std::string detectar_formato(const std::vector<uint8_t>& bytes);

// Nome de fonte seguro p/ rotulo/log: [a-z0-9._-], minusculo, <=40.
// Vazio vira "plugin".
std::string sanear_fonte(const std::string& fonte);

// Valida um frame recebido: tamanho, formato e decodificacao real
// (pixels). Preenche formato/w/h. false + erro pt-BR se recusar.
bool validar_frame(FrameSinal& frame, std::string& erro);

// Rate limit simples por fonte: no maximo 1 frame aceito por
// intervalo (conferido ANTES do decode no serve). Relogio
// injetavel p/ teste (ms monotonico). Teto de fontes distintas:
// fonte nova com a tabela cheia de fontes ativas = recusada.
class LimitadorTaxa {
public:
    explicit LimitadorTaxa(long long intervalo_ms = kIntervaloMinMs)
        : intervalo_ms_(intervalo_ms) {}
    // true = pode aceitar agora (e registra). false = cedo demais.
    bool permitir(const std::string& fonte, long long agora_ms);
    void limpar() { ultimo_.clear(); }
private:
    long long intervalo_ms_;
    std::map<std::string, long long> ultimo_;
};

// Guarda o frame mais recente POR FONTE (frame novo substitui o
// velho da mesma fonte: sinal e "o que esta na tela agora", nao
// fila), com teto de kMaxFontes fontes: fonte nova com a guarda
// cheia expulsa o frame mais velho (expirados saem primeiro).
// consumir() devolve o mais recente de qualquer fonte e limpa tudo
// (um turno enxerga uma imagem; frame velho nao vaza pro turno
// seguinte). Expira depois de kSinalValidadeS.
class GuardaSinais {
public:
    void guardar(FrameSinal frame);
    // Mais recente nao expirado, ou vazio. Limpa a guarda.
    FrameSinal consumir(long long agora_unix);
    // Espia sem consumir (status): mais recente nao expirado ou vazio.
    FrameSinal espiar(long long agora_unix) const;
    void limpar() { por_fonte_.clear(); }
    size_t fontes() const { return por_fonte_.size(); }
private:
    std::map<std::string, FrameSinal> por_fonte_;
};

// O modelo carregado consegue enxergar? Precisa de backend com
// forward_embd (LFM2/LFM3) + caminho do mmproj. Devolve "" se sim,
// senao o motivo pt-BR (p/ recusar o sinal com erro claro).
std::string motivo_sem_visao(const ChatState& S,
                             const std::string& mmproj_path);

// Teto de tokens de imagem que vale a pena codificar p/ uma janela
// de `budget` tokens: sobra p/ sistema+pergunta+marcadores (~128) e
// p/ a reserva da resposta (mesma conta do engine, teto 104 com
// imagem). Tiling acima do teto vira overview (<=256 tokens) em
// codificar_frame: ver a imagem menor vale mais que descartar a
// imagem inteira por nao caber. Puro, p/ teste.
inline int teto_tokens_imagem(int budget, int max_tokens) {
    int reserve = std::min(max_tokens, budget / 4) + 8;
    if (reserve > 104) reserve = 104;
    int teto = budget - reserve - 128;
    return teto < 64 ? 64 : teto;
}

// Codifica um frame validado em embeddings prontos p/ o engine
// (SinalVisualPendente), usando mmproj + encoder SigLIP2/LFM2 —
// mesmo pipeline do `luna describe` (tiling incluido). Carrega o
// mmproj a cada chamada (mmap; o encoder aponta p/ ele), entao nao
// segura RAM entre turnos. false + erro pt-BR se nao der.
bool codificar_frame(const ChatState& S, const std::string& mmproj_path,
                     const FrameSinal& frame, SinalVisualPendente& out,
                     std::string& erro);

}  // namespace visao
}  // namespace luna
