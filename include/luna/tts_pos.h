// luna/tts_pos.h — pós-processamento de áudio de fala (formante ou neural).
//
// Por que existe (medido na frente TTS, 2026-12-23, sobre o formante atual):
//  1) A normalização antiga é só por PICO (0,85 exato em toda frase). O
//     volume percebido (RMS) varia com o conteúdo: "oi" RMS 0,350 contra
//     0,106 de "Olá, eu sou a Luna." — 3,3x de diferença entre frases.
//  2) Vogal sustentada sai com offset DC (média +365..+472 em int16,
//     ~1,2% do fundo de escala): a cascata de ressonadores excitada por
//     trem de pulsos não tem passa-altas. DC rouba headroom e dá "tum"
//     em alto-falante pequeno.
// Correção: bloqueador DC (passa-altas de 1 polo) + ganho para RMS ATIVO
// alvo (janelas de 20 ms acima do limiar; pausas não contam), sempre
// limitado pelo teto de pico. Silêncio/ruído de fundo NÃO é amplificado:
// sem janela ativa, o ganho é 1. Sem clipping por construção (ganho
// limitado + clamp de segurança contado na medição).
#pragma once

#include "luna/tts.h"

namespace luna::tts {

struct MedicaoAudio {
    double rms = 0.0;        // RMS total, 0..1 (fundo de escala = 1)
    double rms_ativo = 0.0;  // RMS só das janelas de 20 ms com fala
    double pico = 0.0;       // |amostra| máxima, 0..1
    double dc = 0.0;         // média das amostras (offset DC), -1..1
    int amostras_clipadas = 0;  // |v| >= 32767
};

MedicaoAudio medir_audio(const AudioFala& audio);

struct OpcoesPosProcessamento {
    // RMS ativo alvo. 0,25 fica um pouco acima do volume atual da frase
    // longa medida (0,222, limitada pelo teto de pico) e abaixo das frases
    // curtas/vogais que hoje estouram (0,35-0,40), que descem até aqui.
    double rms_ativo_alvo = 0.25;
    double pico_maximo = 0.89;     // teto duro de pico (headroom p/ WAV/MP3)
    double corte_dc_hz = 70.0;     // passa-altas: abaixo da F0 mínima (60-115)
    double ganho_maximo = 4.0;     // nunca levanta mais que +12 dB
    double ganho_minimo = 0.2;     // nunca abaixa mais que ~-14 dB
};

struct ResultadoPosProcessamento {
    MedicaoAudio antes;
    MedicaoAudio depois;
    double ganho_aplicado = 1.0;
    bool mexeu = false;  // false = silêncio/sem fala: áudio intacto
};

// Aplica DC-block + loudness no lugar. Determinístico, O(n), sem alocação
// além de um buffer float do tamanho do áudio.
ResultadoPosProcessamento pos_processar_fala(
    AudioFala& audio, const OpcoesPosProcessamento& opcoes = {});

}  // namespace luna::tts
