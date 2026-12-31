#pragma once
#include "luna/engine.h"
#include "luna/projetor_universal.h"
#include "luna/vision.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

// Encoder visual proprio da Luna (arquivo GGUF "luna-encoder",
// frente separada): se o header existir neste build, a rota
// universal aceita --encoder-visao/--encoder por ele; sem ele, a
// dependencia fica declarada aqui e a rota cai no mmproj PORTADOR
// (encode_cru da torre SigLIP2 do mmproj), rotulado — nunca finge
// que leu o arquivo do encoder proprio.
//
// API esperada (a da frente do encoder, namespace luna):
//   bool load_encoder_visual(const std::string& path,
//                            MmprojInfo& out, std::string& err);
//     valida o luna-encoder e devolve MmprojInfo pronto p/
//     preprocess_image(_tiled)/tile_config_for (projector_type
//     "lfm2", llm_family vazio: quem amarra modelo e o .lproj).
//   bool VisionEncoder::load_torre(GgufFile& g,
//                                  const MmprojInfo& info,
//                                  std::string& err);
//     carrega so a torre v.* p/ encode_cru (sem projetor mm.*).
// As duas pecas vem juntas da frente do encoder; o integrador cola
// header+load_torre e esta rota passa a usar o arquivo proprio sem
// mudar flag nem rotulo.
#if defined(__has_include)
#  if __has_include("luna/encoder_visual.h")
#    include "luna/encoder_visual.h"
#    define LUNA_TEM_ENCODER_VISUAL 1
#  endif
#endif
#ifndef LUNA_TEM_ENCODER_VISUAL
#  define LUNA_TEM_ENCODER_VISUAL 0
#endif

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

// ---------------------------------------------------------------------
// Rota do projetor visual (projetor global): --projetor
// auto|mmproj|universal|desligado.
//
//   auto       prefere o mmproj NATIVO compativel com o modelo
//              carregado (familia + hidden + encoder implementado);
//              sem ele, usa o projetor UNIVERSAL da Luna (.lproj
//              treinado/destilado/transplantado) sobre encode_cru.
//   mmproj     so a rota nativa; sem mmproj compativel, recusa.
//   universal  so .lproj + encoder (proprio luna-encoder ou mmproj
//              portador da torre); sem .lproj utilizavel, recusa.
//   desligado  visao recusada sempre, com o motivo.
//
// A decisao e tomada ANTES do frame (avaliar_projetor): o serve
// recusa o sinal com 503 + motivo em vez de guardar frame que nunca
// vai ser visto. Familias injetaveis (forward_embd no backend):
// qwen2, llama, qwen3, lfm2, lfm3 — validacao local enquanto a
// ficha de arquiteturas da outra frente nao entra no base.
// ---------------------------------------------------------------------
enum class ModoProjetor { Auto, Mmproj, Universal, Desligado };

// "auto|mmproj|universal|desligado" (minusculo). false = valor fora
// da lista (quem chama recusa a flag com o uso, nao chuta modo).
bool parse_modo_projetor(const std::string& texto, ModoProjetor& out);
const char* nome_modo_projetor(ModoProjetor modo);

// Familia do modelo aceita injecao de embedding visual neste build?
// (registro local: qwen2/llama/qwen3/lfm2/lfm3.)
bool familia_injetavel(const std::string& arch);

// IDs de amarracao do .lproj:
//   encoder_id = "siglip2-<embedding_length>x<scale^2>"
//                (ex: torre 768, unshuffle x2 -> "siglip2-768x4",
//                d_in do projetor = 768*4 = 3072)
//   modelo_id  = "<familia>-h<hidden>" (ex: "qwen2-h896") ou o
//                nome do modelo (general.name / nome do arquivo).
std::string encoder_id_siglip2(int embedding_length, int scale_factor);
std::string modelo_id_familia(const std::string& arch, int hidden);

struct ConfigProjetor {
    ModoProjetor modo = ModoProjetor::Auto;
    // Arquivos explicitos (flag do usuario). Explicito invalido =
    // recusa nomeando o arquivo, sem fallback silencioso (excecao:
    // encoder proprio sem suporte neste build cai no mmproj
    // portador, rotulado na rota).
    std::string mmproj_path;
    bool mmproj_explicito = false;
    std::string lproj_path;
    bool lproj_explicito = false;
    std::string encoder_path;  // luna-encoder (--encoder-visao/--encoder)
    bool encoder_explicito = false;
    // Descoberta automatica (pastas de modelo): candidatos crus.
    // Ambiguo nao chuta: so entra candidato UNICO que valida
    // (compatibilidade/amarracao conferidas de verdade); dois
    // validos = recusa pedindo a flag explicita.
    std::vector<std::string> candidatos_mmproj;
    std::vector<std::string> candidatos_lproj;
    std::vector<std::string> candidatos_encoder;
};

// Decisao da rota, pronta p/ status/503/codificacao. Copiar e barato
// (o .lproj carregado vai em shared_ptr: cache nao duplica pesos).
struct DecisaoProjetor {
    bool pronta = false;
    ModoProjetor modo = ModoProjetor::Auto;
    std::string efetivo;  // "mmproj" | "universal" | "desligado" | ""
    std::string mmproj_path;   // nativo ou portador ("" se nenhum)
    std::string lproj_path;
    std::string encoder_path;  // luna-encoder usado ("" = portador)
    std::string encoder_id;    // amarrado/validado
    std::string modelo_id;     // familia-h<hidden> do modelo atual
    std::string rota;          // rotulo p/ turno/status (rota_visual)
    std::string motivo;        // recusa pt-BR quando !pronta (503)
    bool id_nao_amarrado = false;  // .lproj explicito sem IDs
    // Material p/ codificar sem reler arquivo:
    MmprojInfo mmproj_info;
    bool tem_mmproj_info = false;
    std::shared_ptr<const ProjetorUniversal> projetor;  // rota universal
};

// Avalia a rota p/ o modelo carregado em S. Nao codifica imagem:
// valida familia/backend, mmproj (validade+compat+encoder
// implementado), .lproj (estado utilizavel, d_in/d_out, IDs) e
// encoder. pronta=false sempre traz motivo pt-BR acionavel.
DecisaoProjetor avaliar_projetor(const ChatState& S,
                                 const ConfigProjetor& cfg);

// Descoberta automatica nas pastas dadas (sem recursao, so nome de
// arquivo, sem ler cabecalho): *mmproj*.gguf e *.lproj entram em
// candidatos_* da cfg (caminhos explicitos nao sao tocados).
// Duplicado pelo mesmo caminho canonico conta uma vez.
void descobrir_candidatos(const std::vector<std::string>& pastas,
                          ConfigProjetor& cfg);

// Cache da avaliacao (decisao + .lproj carregado), max. 8 entradas
// LRU. Chave: modo + modelo (path+size+mtime) + cada arquivo
// explicito/candidato (path+size+mtime). Arquivo trocado no disco
// muda a chave e reavalia — decisao velha nao sobrevive a troca.
class CacheAvaliacaoProjetor {
public:
    static constexpr size_t kMaxEntradas = 8;
    DecisaoProjetor avaliar(const ChatState& S, const ConfigProjetor& cfg);
    size_t tamanho() const { return entradas_.size(); }
    void limpar() { entradas_.clear(); }
private:
    struct Entrada {
        std::string chave;
        DecisaoProjetor decisao;
    };
    std::vector<Entrada> entradas_;  // frente = mais recente
};

// Avaliacao pelo cache global (o mesmo de codificar_frame): serve
// status/503 e codificacao enxergam a MESMA decisao sem reler
// arquivo a cada frame. Seguro p/ threads.
DecisaoProjetor avaliar_projetor_cache(const ChatState& S,
                                       const ConfigProjetor& cfg);

// O modelo carregado consegue enxergar? Precisa de backend com
// forward_embd (LFM2/LFM3) + caminho do mmproj. Devolve "" se sim,
// senao o motivo pt-BR (p/ recusar o sinal com erro claro).
// (Compat: equivale a avaliar_projetor com modo mmproj explicito.)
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
// (SinalVisualPendente) pela rota decidida em avaliar_projetor
// (cache global da avaliacao: decisao + .lproj nao sao relidos a
// cada frame; o mmproj e recarregado por mmap a cada chamada, o
// encoder aponta p/ ele, entao nao segura RAM entre turnos).
// Rota nao pronta = false + motivo (o mesmo do 503). Tiling que
// nao cabe na janela vira overview rotulado, nunca descarte cego.
bool codificar_frame(const ChatState& S, const ConfigProjetor& cfg,
                     const FrameSinal& frame, SinalVisualPendente& out,
                     std::string& erro);
// Compat: rota mmproj explicita (assinatura antiga).
bool codificar_frame(const ChatState& S, const std::string& mmproj_path,
                     const FrameSinal& frame, SinalVisualPendente& out,
                     std::string& erro);

// Mesma codificacao a partir de pixels ja decodificados e de uma
// decisao ja avaliada (describe: foto de arquivo, teto de tokens
// da janela dele). teto_tokens <= 0 = sem teto (tiling inteiro).
bool codificar_pixels(const ChatState& S, const DecisaoProjetor& decisao,
                      const ImagePixels& px, int teto_tokens,
                      SinalVisualPendente& out, std::string& erro);

}  // namespace visao
}  // namespace luna
