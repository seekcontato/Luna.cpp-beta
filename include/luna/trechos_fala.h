// luna/trechos_fala.h — quebra texto longo em trechos p/ o TTS neural.
//
// Por que: o Piper/VITS recebe hoje o texto inteiro numa sequencia so
// de fonemas; em texto longo a prosodia degrada (corrida, sem pausa
// entre frases, risco de estourar o que o modelo viu no treino).
// Quebrar por frase e sintetizar trecho a trecho, colando com silencio
// curto, da pausa natural e mantem cada sequencia curta.
//
// Regras:
//  - corta em . ! ? (respeitando abreviatura "Sr."/"Dr."/"etc.",
//    decimal "3,14", milhar "1.000" e reticencias "...");
//  - frase maior que o teto corta em ; : e depois em virgula/conjuncao;
//  - frases curtas vizinhas sao juntadas ate ~metade do teto, p/ nao
//    picotar ("Oi. Tudo bem?" vira um trecho so);
//  - cada trecho carrega a pausa (ms) que vem DEPOIS dele.
#pragma once

#include <string>
#include <vector>

namespace luna::tts {

struct TrechoFala {
    std::string texto;    // com a pontuacao final (o Piper usa ? ! . ,)
    int pausa_ms_depois = 0;
};

// Teto padrao: ~180 caracteres (~30 palavras) por sequencia do VITS.
std::vector<TrechoFala> dividir_em_trechos(const std::string& texto,
                                           size_t max_caracteres = 180);

}  // namespace luna::tts
