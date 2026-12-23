// luna/ligacao.h — nucleo da ligacao de voz em tempo real (serve).
//
// Desenho (ver RELATORIO-LIGACAO.md): sem WebSocket. O cliente abre uma
// sessao, manda o microfone em chunks pequenos por POST (PCM16 16 kHz
// cru, ou WAV parcial crescente), le os eventos por SSE (GET chunked:
// parcial/final/token/frase/audio/done) e interrompe com POST cancelar
// (barge-in). Este arquivo e a logica pura e testavel disso — buffer do
// turno, VAD de endpoint, agenda do Whisper parcial, corte incremental
// em frases p/ o TTS, filas limitadas e cancelamento por geracao.
// Sockets, Whisper, LLM e Piper ficam no httpserver.cpp, que usa estas
// pecas; nada aqui conhece modelo nem rede.
//
// Cancelamento: cada turno tem uma geracao (inteiro crescente) e uma
// flag atomica propria. Cancelar liga a flag do turno atual E sobe a
// geracao: trabalho velho (parcial rodando, frase na fila, TTS entre
// frases) confere a geracao que capturou e descarta o resultado, mesmo
// que um turno novo ja tenha comecado na mesma sessao. A flag atomica e
// a que o engine confere dentro do loop de tokens (chat_reply).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace luna::ligacao {

// Limites duros da ligacao (A32: memoria e CPU sao o teto, nao a rede).
// Um turno de fala de 60 s a 16 kHz float = 3,84 MB; com a copia da
// janela parcial e o WAV de saida em base64, uma sessao fica bem abaixo
// de ~16 MB. Duas sessoes no maximo; o processamento (Whisper/LLM/TTS)
// continua serializado pelos mutexes globais do serve.
struct Limites {
    static constexpr int kTaxaHz = 16000;
    static constexpr double kMaxSegundosTurno = 60.0;
    static constexpr size_t kMaxAmostrasTurno =
        (size_t)(kTaxaHz * kMaxSegundosTurno);          // 960 mil
    static constexpr size_t kMaxChunkBytes = 256 * 1024;  // ~8 s de PCM16
    static constexpr size_t kMaxSessoes = 2;
    static constexpr double kTtlOciosaS = 120.0;  // sem audio/evento: expira
    // Whisper parcial: so com audio novo suficiente, um por vez, janela
    // deslizante (o encoder paga pela janela, nao pelo turno inteiro).
    static constexpr double kParcialMinAudioS = 2.0;
    static constexpr double kParcialAudioNovoS = 1.6;
    static constexpr double kParcialJanelaS = 12.0;
    // Endpoint por energia: silencio continuo apos fala sugere fim.
    static constexpr double kEndpointSilencioS = 0.7;
    static constexpr double kEndpointFalaMinS = 0.8;
    static constexpr float kVadRmsDb = -45.0f;  // acima: conta como fala
    // Frases p/ TTS e filas.
    static constexpr size_t kFraseMaxCaracteres = 180;
    static constexpr size_t kFilaFrasesMax = 8;
    static constexpr size_t kFilaEventosMax = 64;
    static constexpr size_t kFilaEventosBytesMax = 6u << 20;  // audio b64
    static constexpr int kMaxTokensVoz = 48;  // padrao falado: 1-2 frases
};

enum class EstadoSessao { Ouvindo, Processando, Encerrada };

struct AckAudio {
    bool ok = false;
    std::string erro;
    size_t amostras = 0;          // total do turno apos o chunk
    double segundos = 0.0;
    bool endpoint_sugerido = false;  // silencio apos fala (ou teto 60 s)
    bool teto_atingido = false;
};

// Fila de frases p/ o trabalhador de TTS: limitada, com geracao por
// item e despertar imediato no cancelamento. Produtor e o on_token do
// LLM; consumidor sintetiza uma frase por vez (Piper) e publica o audio.
class FilaFrases {
public:
    struct Item {
        std::string texto;
        uint64_t geracao = 0;
        int seq = 0;
    };
    // false = fila cheia ou fechada/cancelada (quem produz decide: no
    // serve, fila cheia cancela o turno com erro — nunca cresce sem teto).
    bool empurrar(Item item);
    // Espera ate timeout; false = nada (timeout) ou fechada e vazia.
    bool tirar(Item& out, std::chrono::milliseconds timeout);
    void fechar();    // fim normal: consumidor drena o que restou
    void cancelar();  // barge-in: descarta tudo e acorda o consumidor
    size_t tamanho() const;
    bool fechada_e_vazia() const;  // fim normal drenado (TTS pode sair)

private:
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<Item> fila_;
    bool fechada_ = false;
    bool cancelada_ = false;
};

// Cortador incremental de frases: recebe os pedacos do stream do LLM e
// solta uma frase assim que ela fecha (pontuacao confirmada pelo espaco
// seguinte, paragrafo, ou teto de caracteres cortando em ; : , espaco).
// Nao corta abreviatura ("Sr."), decimal ("3,14"/"3.14"), milhar
// ("1.000") nem reticencias no meio. O texto sai limpo de markdown
// simples (*, `, #, >) porque vai ser FALADO, nao exibido — o token
// cru continua indo ao cliente no evento token.
class CortadorFrases {
public:
    std::vector<std::string> alimentar(const std::string& pedaco);
    std::vector<std::string> finalizar();  // resto no fim da geracao
    void limpar() { buf_.clear(); emitidas_ = 0; }

private:
    std::string buf_;
    int emitidas_ = 0;  // a 1a frase corta mais cedo (audio logo)
};

// Limpeza p/ fala (markdown simples fora, espacos colapsados).
std::string limpar_para_fala(const std::string& texto);

// Base64 padrao (WAV da frase dentro do evento SSE).
std::string base64(const std::string& bytes);

// Uma sessao de ligacao: buffer do turno atual + estado + filas.
// Thread-safe: POST audio, trabalhador parcial, trabalhador do turno e
// o GET de eventos mexem nela ao mesmo tempo.
class SessaoVoz {
public:
    explicit SessaoVoz(std::string id);
    const std::string& id() const { return id_; }
    EstadoSessao estado() const;
    uint64_t geracao() const { return geracao_.load(); }
    // Flag do turno atual p/ o engine conferir token a token.
    std::shared_ptr<std::atomic<bool>> flag_cancelar() const;
    bool cancelado(uint64_t geracao) const {
        return geracao != geracao_.load();
    }
    double ociosa_s() const;
    void tocar();  // marca atividade (TTL)

    // --- entrada de audio (estado Ouvindo) ---
    // PCM16 little-endian mono 16 kHz cru; byte impar final fica de
    // sobra p/ o proximo chunk (chunk pode partir uma amostra).
    AckAudio adicionar_pcm16(const std::string& bytes);
    // WAV parcial crescente: o cliente reenvia o arquivo inteiro ate
    // aqui (cabecalho pode declarar mais dados do que ja chegaram —
    // le so o que existe). Substitui o buffer; WAV menor que o ja
    // recebido e recusado. PCM16 mono/estereo, 8-48 kHz (reamostra).
    AckAudio substituir_wav(const std::string& bytes);
    size_t amostras() const;
    double segundos() const;
    bool endpoint_sugerido() const;

    // --- Whisper parcial ---
    // true (e marca em voo) se vale rodar um parcial agora: audio
    // minimo, audio novo suficiente, nenhum parcial em voo e o recuo
    // adaptativo respeitado (parcial que demorou D segundos so repete
    // depois de D — no A32 o Whisper base pode ter RTF > 1 e parcial
    // empilhado so atrasaria o final). Quem chama roda fora da trava
    // e devolve com parcial_concluido().
    bool reservar_parcial();
    // Janela deslizante p/ o parcial: ultimos kParcialJanelaS.
    // inicio_s = onde a janela comeca no turno (p/ rotular o texto).
    std::vector<float> janela_parcial(double& inicio_s) const;
    // Geracao do turno em que o parcial foi reservado: conclusao de
    // turno velho (pos barge-in) e ignorada, nao mexe no turno novo.
    void parcial_concluido(uint64_t geracao, double duracao_s);
    void parcial_cancelado(uint64_t geracao);  // nao rodou: libera a vaga

    // --- turno ---
    // Fecha a entrada e entrega o audio final; estado Processando.
    // Devolve a geracao do turno (conferir antes de publicar qualquer
    // resultado). Buffer vazio = erro em `erro`.
    uint64_t fechar_turno(std::vector<float>& audio_final, std::string& erro);
    // Turno digitado dentro da ligacao (fallback se o STT falhar, e
    // teste sem microfone): mesmo caminho LLM->frases->TTS, sem Whisper.
    uint64_t fechar_turno_texto(std::string& erro);
    // Barge-in/cancelar: liga a flag, sobe a geracao, limpa buffer e
    // filas de frase, volta a Ouvindo pronto p/ o proximo turno.
    void cancelar();
    // Fim normal do turno: volta a Ouvindo com buffer limpo.
    void turno_concluido(uint64_t geracao);
    void encerrar();
    // Compartilhada: o trabalhador de TTS captura a fila do turno dele;
    // cancelar troca a da sessao sem invalidar a que ele esta drenando.
    std::shared_ptr<FilaFrases> fila_frases() {
        std::lock_guard<std::mutex> lk(m_);
        return fila_frases_;
    }

    // --- eventos SSE (JSON ja montado por quem publica) ---
    // false = fila cheia (cliente nao esta lendo): quem publica deve
    // cancelar a sessao em vez de acumular audio em memoria.
    bool publicar_evento(std::string json);
    // Espera um evento; false = timeout (heartbeat) ou encerrada vazia.
    bool esperar_evento(std::string& json, std::chrono::milliseconds timeout);
    bool encerrada() const { return estado() == EstadoSessao::Encerrada; }
    // Parcial custa CPU (Whisper base: RTF pode passar de 1); cliente
    // pode desligar na criacao da sessao e ficar so com o final.
    void definir_parcial(bool ligado) { parcial_ligado_.store(ligado); }
    bool parcial_ligado() const { return parcial_ligado_.load(); }

private:
    AckAudio ack_locked(bool ok, const std::string& erro);
    void atualizar_vad_locked(const float* amostras, size_t n);
    void novo_turno_locked();

    std::string id_;
    mutable std::mutex m_;
    std::condition_variable cv_eventos_;
    EstadoSessao estado_ = EstadoSessao::Ouvindo;
    std::vector<float> buffer_;        // turno atual, 16 kHz mono
    int sobra_byte_ = -1;              // byte impar esperando o par
    double fala_s_ = 0.0;              // fala detectada no turno
    double silencio_s_ = 0.0;          // silencio continuo apos fala
    size_t parcial_ate_amostra_ = 0;   // fim do audio do ultimo parcial
    bool parcial_em_voo_ = false;
    double parcial_recuo_s_ = 0.0;     // duracao do ultimo parcial
    std::chrono::steady_clock::time_point parcial_ultimo_fim_{};
    bool parcial_ja_rodou_ = false;
    std::deque<std::string> eventos_;
    size_t eventos_bytes_ = 0;
    std::shared_ptr<FilaFrases> fila_frases_{std::make_shared<FilaFrases>()};
    std::atomic<uint64_t> geracao_{1};
    std::shared_ptr<std::atomic<bool>> flag_cancelar_{
        std::make_shared<std::atomic<bool>>(false)};
    std::atomic<long long> ultima_atividade_ms_{0};
    std::atomic<bool> parcial_ligado_{true};
};

}  // namespace luna::ligacao
