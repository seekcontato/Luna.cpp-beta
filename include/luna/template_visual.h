#pragma once
// Template visual por familia (frente projetor global).
//
// O engine injeta embeddings de imagem (forward_embd) DENTRO do turno
// do usuario. Onde eles entram — e cercados por quais marcadores —
// depende da familia do modelo de texto, nao do encoder/projetor:
// e o formato que o modelo foi treinado a ler. Antes desta frente o
// engine so sabia o formato do LFM (ChatML + <|image_start|>) e
// recusava llama3/[INST]/plain; um projetor treinado p/ Qwen receberia
// marcadores de LFM, que o Qwen nunca viu.
//
// Regras (honestidade de rota):
//  - Qwen (qwen2/qwen3, ChatML): <|vision_start|> embeddings
//    <|vision_end|>, o par oficial do Qwen-VL. Os <|image_pad|> do
//    template textual NAO entram: as posicoes deles sao os proprios
//    embeddings injetados.
//  - LFM (lfm2/lfm3): formato oficial ja existente, intacto —
//    <|image_start|>, marcador por vista no tiling
//    (<|img_row_R_col_C|> / <|img_thumbnail|>), <|image_end|>.
//  - Llama 3 (llama + headers): <|image|> (marcador do Llama 3.2
//    Vision) seguido dos embeddings, dentro do turno user.
//  - [INST] e plain/llama/spm: nao existe marcador de imagem
//    treinado nesses formatos. Os embeddings entram CRUS dentro da
//    instrucao/texto e a rota e rotulada "(cru,sem-marcador)" —
//    nunca fingindo um formato oficial que nao existe. So faz
//    sentido com projetor treinado p/ entrar assim.
//  - Familia/template desconhecido ou desencontrado (ex: arch llama
//    com ChatML, qwen com headers llama3, gpt2): RECUSA com motivo.
//    Chutar o marcador de outra familia e responder como se tivesse
//    visto no formato certo seria fingir visao.
//  - Marcador exigido ausente do vocab: quem chama (engine) recusa
//    tambem, nomeando o marcador — nao injeta cru em silencio
//    rotulando como formato oficial.
//
// Este header e puro (sem backend/tokenizer): resolve arch +
// chat_template -> plano do turno visual (abertura, marcadores,
// fechamento). O engine monta os ids e injeta.
#include "luna/backend.h"  // arch_family(): fonte unica da familia
#include <string>

namespace luna {

enum class FamiliaVisual {
    QwenChatML,
    LfmOficial,
    Llama3,
    Inst,
    Plain,
    Desconhecido,
};

struct TemplateVisual {
    bool ok = false;
    FamiliaVisual familia = FamiliaVisual::Desconhecido;
    // Nome curto p/ rota/log: "qwen-chatml", "lfm-oficial",
    // "llama3-image", "inst", "inst-nobos", "plain-cru",
    // "llama-cru", "spm-cru". Vazio quando recusa.
    std::string nome;
    // Abertura do turno do usuario, antes da imagem (sem o bloco
    // system do sinal de memoria, que o engine poe antes disto).
    std::string pre;
    // Marcadores que cercam os embeddings ("" = sem marcador).
    // Llama3 so tem o de inicio (<|image|>); [INST]/plain nao tem.
    std::string marcador_inicio;
    std::string marcador_fim;
    // LFM com tiling: marcador proprio por vista, entre inicio/fim.
    bool marcadores_por_vista = false;
    // Sem marcador treinado: embeddings crus, rota rotulada.
    bool cru = false;
    // Motivo pt-BR quando ok=false (vai p/ visual_nota/recusa).
    std::string motivo_recusa;

    // Fechamento do turno: pergunta + fim do turno + abertura do
    // assistente, no formato da familia. think_vazio: Qwen3 com
    // pensamento desligado abre <think> vazio (template oficial
    // com enable_thinking=false); ignorado nas outras familias.
    std::string pos(const std::string& user_msg, bool think_vazio) const {
        switch (familia) {
            case FamiliaVisual::QwenChatML:
            case FamiliaVisual::LfmOficial: {
                std::string p = user_msg +
                    "<|im_end|>\n<|im_start|>assistant\n";
                if (think_vazio && familia == FamiliaVisual::QwenChatML)
                    p += "<think>\n\n</think>\n\n";
                return p;
            }
            case FamiliaVisual::Llama3:
                return user_msg +
                    "<|eot_id|><|start_header_id|>assistant"
                    "<|end_header_id|>\n\n";
            case FamiliaVisual::Inst:
                return user_msg + " [/INST]";
            case FamiliaVisual::Plain:
                return user_msg;
            case FamiliaVisual::Desconhecido:
                return user_msg;
        }
        return user_msg;
    }

    // Marcador da vista no tiling LFM ("" fora do LFM).
    std::string marcador_vista(bool thumbnail, int row, int col) const {
        if (familia != FamiliaVisual::LfmOficial) return "";
        if (thumbnail) return "<|img_thumbnail|>";
        return "<|img_row_" + std::to_string(row) + "_col_" +
               std::to_string(col) + "|>";
    }

    // Rotulo da rota: nome + aviso quando cru.
    std::string rotulo() const {
        if (!ok) return "sem-template-visual";
        return cru ? nome + "(cru,sem-marcador)" : nome;
    }
};

// Resolve o plano visual. `arch` e a general.architecture do GGUF
// (familia via arch_family: "qwen2.5" -> qwen2); `chat_tmpl` e o
// chat_template() do backend ("chatml", "lfm2", "llama3", "inst",
// "inst-nobos", "plain", "llama", "spm", ...). `primeiro_turno`:
// historico vazio — no [INST] o sys_text ja deixou a instrucao
// aberta (sistema dentro), entao a imagem entra sem reabrir.
inline TemplateVisual resolver_template_visual(const std::string& arch,
                                               const std::string& chat_tmpl,
                                               bool primeiro_turno) {
    TemplateVisual t;
    const std::string fam = arch_family(arch);
    auto recusa = [&](const std::string& motivo) {
        t.ok = false;
        t.familia = FamiliaVisual::Desconhecido;
        t.nome.clear();
        t.motivo_recusa = motivo;
        return t;
    };

    // Qwen ChatML: marcadores oficiais de visao do Qwen-VL.
    if ((fam == "qwen2" || fam == "qwen3") && chat_tmpl == "chatml") {
        t.ok = true;
        t.familia = FamiliaVisual::QwenChatML;
        t.nome = "qwen-chatml";
        t.pre = "<|im_start|>user\n";
        t.marcador_inicio = "<|vision_start|>";
        t.marcador_fim = "<|vision_end|>";
        return t;
    }
    // LFM oficial: o formato que ja rodava (describe + ligacao).
    if ((fam == "lfm2" && chat_tmpl == "lfm2") ||
        (fam == "lfm3" && chat_tmpl == "lfm3")) {
        t.ok = true;
        t.familia = FamiliaVisual::LfmOficial;
        t.nome = "lfm-oficial";
        t.pre = "<|im_start|>user\n";
        t.marcador_inicio = "<|image_start|>";
        t.marcador_fim = "<|image_end|>";
        t.marcadores_por_vista = true;
        return t;
    }
    // Llama 3 Instruct: <|image|> do Llama 3.2 Vision no turno user.
    if (fam == "llama" && chat_tmpl == "llama3") {
        t.ok = true;
        t.familia = FamiliaVisual::Llama3;
        t.nome = "llama3-image";
        t.pre = "<|start_header_id|>user<|end_header_id|>\n\n";
        t.marcador_inicio = "<|image|>";
        return t;
    }
    // [INST] (Llama 2-Chat/Mistral): sem marcador de imagem
    // treinado — cru dentro da instrucao, rotulado.
    if (fam == "llama" &&
        (chat_tmpl == "inst" || chat_tmpl == "inst-nobos")) {
        t.ok = true;
        t.familia = FamiliaVisual::Inst;
        t.nome = chat_tmpl;
        t.cru = true;
        // Primeiro turno: o [INST] ja esta aberto pelo sys_text.
        t.pre = primeiro_turno
            ? ""
            : (chat_tmpl == "inst" ? "<s>[INST] " : "[INST] ");
        return t;
    }
    // Texto puro (base llama/spm/plain): cru, rotulado. GPT-2 fica
    // fora: soma posicao no embedding e o backend nao injeta.
    if (fam == "llama" &&
        (chat_tmpl == "plain" || chat_tmpl == "llama" ||
         chat_tmpl == "spm")) {
        t.ok = true;
        t.familia = FamiliaVisual::Plain;
        t.nome = chat_tmpl + "-cru";
        t.cru = true;
        t.pre = "";
        return t;
    }
    return recusa(
        "sinal visual descartado: sem template visual conhecido p/ "
        "arch '" + (arch.empty() ? std::string("(vazia)") : arch) +
        "' com template '" +
        (chat_tmpl.empty() ? std::string("(vazio)") : chat_tmpl) +
        "' (conhecidos: qwen2/qwen3 chatml, lfm2/lfm3 oficial, "
        "llama3 <|image|>, [INST] e plain crus rotulados); nao "
        "chuto marcador de outra familia");
}

}  // namespace luna
