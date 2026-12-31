// teste_template_visual.cpp — template visual por familia (11 checks).
// Puro: resolve arch+chat_template -> plano do turno (abertura,
// marcadores, fechamento, rotulo/recusa). Nao prova visao real nem
// injecao: a injecao no engine e o teste de unidade
// (teste_template_visual_engine em teste_unidade.cpp).
#include "luna/template_visual.h"
#include <cstdio>
#include <string>
using namespace luna;

static int falhas = 0, total = 0;
static void check(bool ok, const char* nome) {
    ++total;
    std::printf("%s %s\n", ok ? "[ok]  " : "[FALHA]", nome);
    if (!ok) ++falhas;
}
static bool contem(const std::string& s, const std::string& p) {
    return s.find(p) != std::string::npos;
}

int main() {
    // 1) Qwen2 ChatML: vision_start/end oficiais, turno ChatML.
    {
        auto t = resolver_template_visual("qwen2", "chatml", true);
        check(t.ok && t.nome == "qwen-chatml" && !t.cru &&
              t.pre == "<|im_start|>user\n" &&
              t.marcador_inicio == "<|vision_start|>" &&
              t.marcador_fim == "<|vision_end|>" &&
              !t.marcadores_por_vista &&
              t.pos("o que e isso?", false) ==
                  "o que e isso?<|im_end|>\n<|im_start|>assistant\n",
              "qwen2 chatml: <|vision_start|>..embeddings..<|vision_end|>");
    }
    // 2) Qwen3 (e sub-versao qwen2.5 -> familia qwen2): mesmo par;
    //    think desligado abre <think> vazio no fechamento.
    {
        auto t3 = resolver_template_visual("qwen3", "chatml", false);
        auto t25 = resolver_template_visual("qwen2.5", "chatml", true);
        check(t3.ok && t25.ok && t25.nome == "qwen-chatml" &&
              contem(t3.pos("oi", true), "<think>\n\n</think>\n\n") &&
              !contem(t3.pos("oi", false), "<think>"),
              "qwen3/qwen2.5 chatml: vision markers + think vazio so qwen");
    }
    // 3) LFM2 oficial: image_start/end + marcador por vista (tiling).
    {
        auto t = resolver_template_visual("lfm2", "lfm2", true);
        check(t.ok && t.nome == "lfm-oficial" && !t.cru &&
              t.pre == "<|im_start|>user\n" &&
              t.marcador_inicio == "<|image_start|>" &&
              t.marcador_fim == "<|image_end|>" &&
              t.marcadores_por_vista &&
              t.marcador_vista(false, 2, 3) == "<|img_row_2_col_3|>" &&
              t.marcador_vista(true, 0, 0) == "<|img_thumbnail|>" &&
              t.pos("descreva", true) ==
                  "descreva<|im_end|>\n<|im_start|>assistant\n",
              "lfm2 oficial: image_start + tiles/thumbnail + image_end");
    }
    // 4) LFM3: mesmo formato oficial (sem tiling, so inicio/fim).
    {
        auto t = resolver_template_visual("lfm3", "lfm3", false);
        check(t.ok && t.nome == "lfm-oficial" &&
              t.marcador_inicio == "<|image_start|>" &&
              t.marcador_fim == "<|image_end|>" &&
              t.marcador_vista(false, 1, 1) == "<|img_row_1_col_1|>",
              "lfm3 oficial: mesmo par de marcadores do lfm2");
    }
    // 5) Llama 3: <|image|> no turno user com headers, fecha eot.
    {
        auto t = resolver_template_visual("llama", "llama3", true);
        check(t.ok && t.nome == "llama3-image" && !t.cru &&
              t.pre == "<|start_header_id|>user<|end_header_id|>\n\n" &&
              t.marcador_inicio == "<|image|>" &&
              t.marcador_fim.empty() &&
              t.pos("o que ve?", false) ==
                  "o que ve?<|eot_id|><|start_header_id|>assistant"
                  "<|end_header_id|>\n\n",
              "llama3: <|image|> + embeddings nos headers");
    }
    // 6) [INST] primeiro turno: instrucao ja aberta pelo sistema,
    //    embeddings crus dentro dela, fecha [/INST].
    {
        auto t = resolver_template_visual("llama", "inst", true);
        check(t.ok && t.nome == "inst" && t.cru && t.pre.empty() &&
              t.marcador_inicio.empty() && t.marcador_fim.empty() &&
              t.pos("o que ve?", false) == "o que ve? [/INST]" &&
              t.rotulo() == "inst(cru,sem-marcador)",
              "[INST] 1o turno: cru na instrucao aberta, rotulado");
    }
    // 7) [INST] turno seguinte reabre (<s> so no inst com BOS).
    {
        auto a = resolver_template_visual("llama", "inst", false);
        auto b = resolver_template_visual("llama", "inst-nobos", false);
        auto b1 = resolver_template_visual("llama", "inst-nobos", true);
        check(a.ok && a.pre == "<s>[INST] " && b.ok &&
              b.pre == "[INST] " && b.nome == "inst-nobos" &&
              b1.pre.empty() && a.cru && b.cru,
              "[INST] seguinte: reabre instrucao (inst/inst-nobos)");
    }
    // 8) Plain/llama/spm: cru no texto, rotulo diz que e cru.
    {
        auto p = resolver_template_visual("llama", "plain", true);
        auto l = resolver_template_visual("llama", "llama", true);
        auto s = resolver_template_visual("llama", "spm", false);
        check(p.ok && l.ok && s.ok && p.cru && l.cru && s.cru &&
              p.pre.empty() && p.pos("oi", false) == "oi" &&
              p.rotulo() == "plain-cru(cru,sem-marcador)" &&
              l.nome == "llama-cru" && s.nome == "spm-cru",
              "plain/llama/spm: embeddings crus rotulados");
    }
    // 9) Desconhecido recusa: arch sem template visual conhecido.
    {
        auto g = resolver_template_visual("gemma3", "chatml", true);
        auto v = resolver_template_visual("", "chatml", true);
        auto q = resolver_template_visual("qwen2vl", "chatml", true);
        check(!g.ok && !v.ok && !q.ok &&
              contem(g.motivo_recusa, "sem template visual conhecido") &&
              contem(g.motivo_recusa, "gemma3") &&
              g.rotulo() == "sem-template-visual",
              "desconhecido (gemma/vazio/qwen2vl) recusa com motivo");
    }
    // 10) Desencontro familia x template recusa (nada de chutar o
    //     marcador de outra familia); gpt2 fora (sem injecao).
    {
        auto a = resolver_template_visual("llama", "chatml", true);
        auto b = resolver_template_visual("qwen2", "llama3", true);
        auto c = resolver_template_visual("lfm2", "chatml", true);
        auto d = resolver_template_visual("gpt2", "gpt2", true);
        auto e = resolver_template_visual("qwen3", "", true);
        check(!a.ok && !b.ok && !c.ok && !d.ok && !e.ok &&
              contem(a.motivo_recusa, "nao chuto marcador"),
              "desencontro familia/template e gpt2 recusam");
    }
    // 11) Rotulos distintos por familia (rota nao mistura formato).
    {
        std::string r[] = {
            resolver_template_visual("qwen2", "chatml", true).rotulo(),
            resolver_template_visual("lfm2", "lfm2", true).rotulo(),
            resolver_template_visual("llama", "llama3", true).rotulo(),
            resolver_template_visual("llama", "inst", true).rotulo(),
            resolver_template_visual("llama", "plain", true).rotulo(),
        };
        bool distintos = true;
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                if (r[i] == r[j]) distintos = false;
        check(distintos && r[0] == "qwen-chatml" &&
              r[1] == "lfm-oficial" && r[2] == "llama3-image",
              "rotulos de rota distintos por familia");
    }

    std::printf("\ntemplate visual: %d/%d\n", total - falhas, total);
    return falhas ? 1 : 0;
}
