#pragma once
#include "luna/gguf.h"
#include "luna/backend.h"
#include "luna/sampler.h"
#include "luna/grammar.h"
#include <memory>
#include <string>
#include <vector>
#include <atomic>
#include <functional>

namespace luna {

// Um turno da conversa (pergunta + resposta), guardado só em memória.
struct Turn { std::string user, assistant; };

// Quem o modelo é, lido do próprio arquivo GGUF (nada digitado à mão).
struct ModelIdentity {
    std::string name;       // general.name, ou o nome do arquivo
    std::string file;
    std::string arch;
    std::string quant;      // tipo de quantização dominante
    std::string size_label; // general.size_label do GGUF (ex: "0.6B"), se existir
    double      params = 0; // nº de parâmetros (soma dos tensores)
    int         ctx_train = 0;   // contexto de treino declarado no GGUF (0 = não declarado)
    int         ctx_max = 0;     // limite do backend (tamanho do KV cache alocado)
    int         vocab = 0;
};

// Sinal visual pendente (plugin/camera): embeddings de imagem ja
// codificados pelo encoder SigLIP2+projetor LFM2 (vision.h), prontos
// p/ injetar no proximo turno do chat/ligacao no lugar do <image>.
// Quem codifica e o serve (visao_sinal.h); o engine so injeta e
// rotula a rota em visual_rota/visual_nota. Sem sinal, nada muda.
struct SinalVisualPendente {
    bool ativo = false;
    std::vector<float> emb;        // [n_tokens * hidden]
    int hidden = 0;
    std::vector<int> view_tokens;  // tokens por vista (tiles+thumbnail)
    std::vector<int> view_row, view_col;  // 1-based; 0,0 = thumbnail
    std::vector<char> view_thumb;
    bool tiled = false;
    std::string fonte;             // ex: "camera-navegador", "plugin-tela"
    std::string rota;              // ex: "visao:siglip2+lfm2(mmproj)"
    int n_tokens() const {
        return hidden > 0 ? (int)(emb.size() / (size_t)hidden) : 0;
    }
    void limpar() { *this = SinalVisualPendente{}; }
};

struct ChatState {
    GgufFile gguf;
    std::unique_ptr<IArchBackend> backend;
    SamplingParams sampling;
    int max_tokens = 200;

    std::vector<int32_t> tokens_seen; // tokens atualmente dentro da janela do modelo
    int cached_pos = 0;
    bool initialized = false;
    int sys_tokens = 0;

    std::string   model_path;
    ModelIdentity identity;

    // ---- conversa (só em memória; nada persiste em disco) ----
    std::vector<Turn> history;           // turnos desta execução (todas as ramificações)
    size_t            active_from = 0;   // history[active_from..] está dentro da janela
    int               ctx_budget = 0;    // 0 = padrão (min(2048, limite do backend))
    bool              think = false;     // Qwen3: deixa o modelo "pensar" (lento); padrao: desligado

    // ---- ramificações (1.8.4; só em memória, nada persiste em disco) ----
    // Quando a janela enche, em vez de descartar os turnos antigos o luna
    // abre uma nova ramificação que herda um resumo de tudo o que veio
    // antes + os últimos turnos inteiros. Para o usuário é uma conversa só.
    int         branch = 1;              // ramificação atual (1, 2, 3, ...)
    std::string branch_summary;          // resumo herdado da(s) ramificação(ões) anterior(es)
    size_t      branch_from = 0;         // history[branch_from..] pertence à ramificação atual
    std::vector<size_t>      branch_starts{0};   // history[i] onde começa cada ramificação
    std::vector<std::string> branch_summaries{""}; // resumo herdado por cada ramificação ("" na 1)
    std::string branch_note;             // marca da última troca ("", se não trocou)

    // ---- gramática restritiva (GBNF simples / modo JSON) ----
    // Ligada, cada resposta inteira tem que casar com a gramática: os
    // logits dos tokens que quebrariam o formato viram -inf antes do
    // sampler, e o EOS só sai com a gramática completa. Desligada
    // (padrão), nada muda. json_mode usa a gramática JSON interna;
    // grammar_text é GBNF do usuário (--grammar). Os dois juntos: erro.
    bool json_mode = false;
    std::string grammar_text;
    // Aviso do último turno com gramática ("", se completou limpo):
    // cortada por max_tokens/janela, beco sem saída, limite estourado.
    std::string grammar_note;
    // Cache das peças decodificadas do vocabulário p/ a máscara
    // (construído na 1ª resposta com gramática, por tamanho de vocab).
    std::vector<std::string> grammar_pieces;
    std::vector<char> grammar_special;
    IndiceVocab grammar_index;
    int grammar_vocab = 0;

    // ---- sinal visual (plugins/camera, fatia visao na ligacao) ----
    SinalVisualPendente visual_pendente;
    std::string visual_rota;  // rota do ultimo turno ("" = sem imagem)
    std::string visual_nota;  // aviso honesto (sinal descartado etc.)
    // Falha de codificacao do frame ANTES do turno (serve: sem VL,
    // sem mmproj, encoder falhou). Quem preenche e o serve; o
    // chat_reply consome e responde a recusa honesta em vez de gerar
    // texto cego que pode fingir que viu a imagem.
    std::string visual_falha_pendente;

    // ---- memoria tipo Obsidian (app guarda, modelo nao salva) ----
    // Sinal minimo montado pelo aplicativo a partir das notas locais
    // (memoria_notas.h), injetado antes da pergunta do turno. Quem
    // preenche e o serve/CLI; vazio = sem memoria neste turno.
    std::string memoria_sinal;
    std::string memoria_rota;  // ex: "memoria:app-notas fatos=3 notas=1"
    // Ultimo sinal ja presente no KV vivo (bloco system). Sinal
    // identico no turno seguinte nao entra de novo: repetir o bloco
    // a cada turno enchia a janela e empilhava instrucoes velhas
    // (ex: nome antigo) atras do bloco novo. Recompor a janela
    // (rebuild/reset/cancelar/stateless) limpa isto, porque o KV
    // recomposto nao contem sinal nenhum (historico guarda so a
    // pergunta original).
    std::string memoria_sinal_no_kv;
};

// Checagem de RAM + carrega o modelo + lê a identidade dele.
bool load_model_smart(ChatState& S, const std::string& path, bool verbose);

ModelIdentity make_identity(GgufFile& g, const IArchBackend& b, const std::string& path);
std::string   identity_report(const ChatState& S);   // texto multi-linha p/ exibir

// Janela de contexto efetiva, em tokens (nunca passa do KV cache do backend).
int context_budget(const ChatState& S);

// Texto do prompt de sistema — exposto para os testes verificarem o texto
// exato. Padrão: o modelo se apresenta pelo próprio nome (metadados),
// rodando no Luna (motor/projeto, não o nome dele); papéis humano/
// assistente explícitos. LUNA_SYS_PROMPT troca (full = padrão + detalhes).
std::string system_prompt_text(const ChatState& S);

// Prepara a janela: system prompt (universal) + os turnos mais recentes da
// conversa que cabem.
void chat_init(ChatState& S, bool verbose);

// Callback chamado a cada token (texto + latência real daquele token).
using TokenCallback = std::function<void(const std::string& piece, int n_so_far, double dt_ms)>;

// Gera a resposta do turno a partir da pergunta e do histórico da conversa
// (só em memória; nada é gravado em disco). Se a janela encheu, abre uma
// nova ramificação (resumo + últimos turnos herdados) em vez de descartar
// os turnos antigos. Depois: grava o turno no histórico.
// `cancelar` (ligacao de voz/barge-in): flag atomica conferida antes da
// geracao e apos cada on_token; ligada, para no proximo token, guarda o
// parcial falado no historico e marca a janela p/ recompor (o turno nao
// fechou com <|im_end|>, entao o KV nao serve p/ continuar direto).
std::string chat_reply(ChatState& S, const std::string& user_msg,
                        bool stream_stdout, bool live_stats,
                        const TokenCallback& on_token = nullptr,
                        const std::atomic<bool>* cancelar = nullptr);

// Troca de ramificação (1.8.4): recompõe a janela e, se há turnos da
// ramificação atual fora dela, resume-os e abre uma nova ramificação.
// Devolve true se abriu. `incoming` = tokens da mensagem que vai entrar.
bool maybe_branch(ChatState& S, int incoming, bool verbose);

// Força a troca de ramificação agora (mesma regra; se tudo cabe na
// janela, não faz nada e devolve false).
bool force_branch(ChatState& S, bool verbose);

// Lista as ramificações (nº, turnos, resumo herdado) — texto p/ exibir.
std::string branches_report(const ChatState& S);

// Esquece a conversa atual (janela + histórico em memória).
void reset_conversation(ChatState& S);

// Desfaz o ultimo turno (regenerar): tira pergunta+resposta do
// historico e marca a janela p/ recompor, p/ a resposta anterior
// (ex: invertida) nao envenenar a nova geracao da mesma pergunta.
// So desfaz se a ultima pergunta guardada for `pergunta_esperada`.
// Devolve true se desfez.
bool desfazer_ultimo_turno(ChatState& S,
                           const std::string& pergunta_esperada);

// ---- geracao stateless (fatia serve / API estilo OpenAI) ----
// Gera a partir das mensagens do pedido, SEM ler nem gravar o historico/
// ramificacoes da conversa (web/CLI). O KV e um so: depois da chamada a
// janela da conversa e marcada p/ recompor (initialized=false) — o
// historico fica intacto, so o cache recompoe no proximo turno web.
// system do cliente manda; sem system, entra o universal (sys_text).
// tool: resultado entra delimitado como dado (<tool_response>), nao instrucao.
struct PromptMessage {
    std::string role;     // system|developer|user|assistant|tool
    std::string content;
};
struct StatelessResult {
    bool ok = false;
    std::string erro;            // ex: contexto estourado (com numeros)
    std::string text;
    std::string finish_reason;   // "stop" | "length"
    int prompt_tokens = 0;       // contagem REAL do prompt renderizado
    int completion_tokens = 0;   // tokens gerados (sem o token de parada)
};
StatelessResult generate_stateless(ChatState& S,
                                   const std::vector<PromptMessage>& messages,
                                   const SamplingParams& sampling,
                                   int max_tokens,
                                   const std::vector<std::string>& stop_seqs);

bool save_text_to_file(const std::string& path, const std::string& text);

}
