// luna/fonemas_piper.h — fonemizador pt-BR leve p/ voz Piper/VITS, sem espeak-ng.
//
// Porte fiel (C++ puro) do prototipo validado na VM em
// frentes-tts/fonemas/fonemizar.py (integracao TTS neural, 2026-12-23):
// texto -> IPA no estilo espeak-ng pt-br -> ids via fonemas_para_ids()
// (luna/tts_neural.h, casamento mais longo p/ ditongos "aɪ"/"oʊ" do
// Piper >= 1.5). Convencoes que importam (medidas, nao chute):
//  - ˈ imediatamente ANTES DA VOGAL tonica (ɡˈatʊ, dʒˈiɐ), como o espeak;
//    com ˈ antes do ataque o Whisper ouvia "odato/media" na voz faber.
//  - r forte = x, g = ɡ (U+0261), ditongo com ɪ/ʊ, o final atono = ʊ,
//    vogal nasal = vogal + til combinante MANTENDO a coda nasal assimilada
//    (vento = vˈẽntʊ), l de coda mantido antes de consoante.
// HONESTO: nao e o espeak-ng. Regra grafema->fonema + tabelinha de
// excecoes; erra em x lexical, e/o abertos sem acento, hiato x ditongo e
// nomes estrangeiros fora da tabelinha.
// Frente tts-qualidade (2026-12-23, proposta nao integrada): nomes
// proprios na tabelinha (Sergio = sˈɛɾʒiʊ), glide i/u atono antes de
// vogal final (historia/serie/radio), siglas soletradas (IA/CPF/GGUF),
// dinheiro/hora/data/ordinal/telefone expandidos na ordem certa,
// girias de chat (vc/tbm/obg), pontuacao repetida colapsada e
// "luna.cpp" falado "luna ponto ce-pe-pe".
#pragma once

#include <string>

namespace luna::tts {

// Texto pt-BR -> IPA estilo espeak pt-br (UTF-8), pronto p/
// fonemas_para_ids(). Numeros/abreviaturas expandidos; pontuacao vira
// fonema de pausa (.,?!;: tem id proprio no phoneme_id_map do Piper).
std::string texto_para_ipa_piper(const std::string& texto);

}  // namespace luna::tts
