// ligacao.cpp — ver include/luna/ligacao.h.
#include "luna/ligacao.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <set>

namespace luna::ligacao {
namespace {

bool espaco(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool digito(char c) { return c >= '0' && c <= '9'; }

std::string aparar(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && espaco(s[a])) ++a;
    while (b > a && espaco(s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string palavra_antes(const std::string& s, size_t pos) {
    size_t b = pos;
    while (b > 0 && (std::isalpha((unsigned char)s[b - 1]) ||
                     (unsigned char)s[b - 1] >= 0x80))
        --b;
    std::string w = s.substr(b, pos - b);
    for (auto& c : w) c = (char)std::tolower((unsigned char)c);
    return w;
}

bool abreviatura(const std::string& w) {
    static const std::set<std::string> kAbrev = {
        "sr", "sra", "dr", "dra", "etc", "av", "prof", "obs", "ex",
        "pág", "pag", "cap", "min", "seg", "hs", "nº", "art"};
    return kAbrev.count(w) > 0;
}

long long agora_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

uint16_t le_u16(const std::string& b, size_t p) {
    return (uint16_t)((unsigned char)b[p] | ((unsigned char)b[p + 1] << 8));
}
uint32_t le_u32(const std::string& b, size_t p) {
    return (uint32_t)(unsigned char)b[p] |
           ((uint32_t)(unsigned char)b[p + 1] << 8) |
           ((uint32_t)(unsigned char)b[p + 2] << 16) |
           ((uint32_t)(unsigned char)b[p + 3] << 24);
}

}  // namespace

// ---------------------------------------------------------------- FilaFrases
bool FilaFrases::empurrar(Item item) {
    {
        std::lock_guard<std::mutex> lk(m_);
        if (fechada_ || cancelada_) return false;
        if (fila_.size() >= Limites::kFilaFrasesMax) return false;
        fila_.push_back(std::move(item));
    }
    cv_.notify_one();
    return true;
}

bool FilaFrases::tirar(Item& out, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(m_);
    if (!cv_.wait_for(lk, timeout,
                      [&] { return !fila_.empty() || fechada_ || cancelada_; }))
        return false;
    if (cancelada_ || fila_.empty()) return false;
    out = std::move(fila_.front());
    fila_.pop_front();
    return true;
}

void FilaFrases::fechar() {
    {
        std::lock_guard<std::mutex> lk(m_);
        fechada_ = true;
    }
    cv_.notify_all();
}

void FilaFrases::cancelar() {
    {
        std::lock_guard<std::mutex> lk(m_);
        cancelada_ = true;
        fila_.clear();
    }
    cv_.notify_all();
}

bool FilaFrases::fechada_e_vazia() const {
    std::lock_guard<std::mutex> lk(m_);
    return (fechada_ || cancelada_) && fila_.empty();
}

size_t FilaFrases::tamanho() const {
    std::lock_guard<std::mutex> lk(m_);
    return fila_.size();
}

// ------------------------------------------------------------ CortadorFrases
std::string limpar_para_fala(const std::string& texto) {
    std::string out;
    bool espaco_pendente = false;
    for (size_t i = 0; i < texto.size(); ++i) {
        char c = texto[i];
        if (c == '*' || c == '`' || c == '#') continue;  // markdown
        if (c == '>' && (out.empty() || espaco_pendente)) continue;
        if (espaco(c)) {
            espaco_pendente = !out.empty();
            continue;
        }
        if (espaco_pendente) { out += ' '; espaco_pendente = false; }
        out += c;
    }
    return aparar(out);
}

std::vector<std::string> CortadorFrases::alimentar(const std::string& pedaco) {
    buf_ += pedaco;
    std::vector<std::string> prontas;
    while (true) {
        // Paragrafo fecha frase mesmo sem pontuacao.
        size_t corte = std::string::npos;  // fim (exclusivo) da frase
        size_t consome = 0;                // bytes removidos do buffer
        for (size_t i = 0; i < buf_.size(); ++i) {
            char c = buf_[i];
            if (c == '\n' && i + 1 < buf_.size() && buf_[i + 1] == '\n') {
                corte = i; consome = i + 2; break;
            }
            if (c != '.' && c != '!' && c != '?') continue;
            if (c == '.' && i + 1 < buf_.size() && buf_[i + 1] == '.')
                continue;  // reticencias: so o ultimo ponto
            if (c == '.' && i > 0 && digito(buf_[i - 1]) &&
                i + 1 < buf_.size() && digito(buf_[i + 1]))
                continue;  // 1.000 / 3.14
            if (c == '.' && abreviatura(palavra_antes(buf_, i))) continue;
            if (c == '.' && palavra_antes(buf_, i).size() == 1) continue;
            size_t fim = i + 1;
            while (fim < buf_.size() &&
                   (buf_[fim] == '"' || buf_[fim] == '\'' || buf_[fim] == ')'))
                ++fim;
            // Sem o caractere seguinte ainda nao da p/ confirmar o fim
            // (o proximo token pode ser "5" de "3.5" ou outra letra):
            // espera. E o preco de nao falar frase cortada errada.
            if (fim >= buf_.size()) break;
            if (!espaco(buf_[fim])) continue;
            corte = fim; consome = fim; break;
        }
        if (corte == std::string::npos) {
            // Primeira frase: corta numa virgula/ponto-e-virgula a partir
            // de ~70 caracteres p/ o Piper comecar a falar enquanto o
            // LLM ainda gera o resto (latencia ate o 1o audio).
            size_t teto_efetivo = emitidas_ == 0
                                      ? 70
                                      : Limites::kFraseMaxCaracteres;
            if (buf_.size() <= teto_efetivo) break;
            // Frase longa sem fechar: corta em ; : , ou espaco perto do
            // teto p/ o TTS nao esperar a resposta inteira.
            size_t teto = teto_efetivo;
            size_t p = std::string::npos;
            for (char alvo : {';', ':', ','}) {
                size_t q = buf_.rfind(alvo, teto);
                if (q != std::string::npos && q > teto / 3) { p = q + 1; break; }
            }
            if (p == std::string::npos) {
                size_t q = buf_.rfind(' ', teto);
                p = (q == std::string::npos || q == 0) ? teto : q;
            }
            corte = p; consome = p;
        }
        std::string frase = limpar_para_fala(buf_.substr(0, corte));
        buf_.erase(0, consome);
        // Espacos iniciais do resto nao sao frase.
        size_t a = 0;
        while (a < buf_.size() && (buf_[a] == ' ' || buf_[a] == '\t')) ++a;
        if (a) buf_.erase(0, a);
        if (!frase.empty()) { prontas.push_back(frase); ++emitidas_; }
        if (buf_.empty()) break;
    }
    return prontas;
}

std::vector<std::string> CortadorFrases::finalizar() {
    std::vector<std::string> out;
    std::string resto = limpar_para_fala(buf_);
    buf_.clear();
    // Resto ainda pode passar do teto (geracao cortada no meio de uma
    // frase gigante): fatia em espacos p/ o Piper receber trechos sãos.
    while (resto.size() > Limites::kFraseMaxCaracteres) {
        size_t q = resto.rfind(' ', Limites::kFraseMaxCaracteres);
        if (q == std::string::npos || q == 0) q = Limites::kFraseMaxCaracteres;
        out.push_back(aparar(resto.substr(0, q)));
        resto = aparar(resto.substr(q));
    }
    if (!resto.empty()) out.push_back(resto);
    return out;
}

std::string base64(const std::string& bytes) {
    static const char* kTab =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    for (size_t i = 0; i < bytes.size(); i += 3) {
        size_t resto = bytes.size() - i;
        uint32_t v = (uint32_t)(unsigned char)bytes[i] << 16;
        if (resto > 1) v |= (uint32_t)(unsigned char)bytes[i + 1] << 8;
        if (resto > 2) v |= (uint32_t)(unsigned char)bytes[i + 2];
        out += kTab[(v >> 18) & 63];
        out += kTab[(v >> 12) & 63];
        out += resto > 1 ? kTab[(v >> 6) & 63] : '=';
        out += resto > 2 ? kTab[v & 63] : '=';
    }
    return out;
}

// --------------------------------------------------------------- SessaoVoz
SessaoVoz::SessaoVoz(std::string id) : id_(std::move(id)) { tocar(); }

void SessaoVoz::tocar() { ultima_atividade_ms_.store(agora_ms()); }

double SessaoVoz::ociosa_s() const {
    return (agora_ms() - ultima_atividade_ms_.load()) / 1000.0;
}

EstadoSessao SessaoVoz::estado() const {
    std::lock_guard<std::mutex> lk(m_);
    return estado_;
}

std::shared_ptr<std::atomic<bool>> SessaoVoz::flag_cancelar() const {
    std::lock_guard<std::mutex> lk(m_);
    return flag_cancelar_;
}

size_t SessaoVoz::amostras() const {
    std::lock_guard<std::mutex> lk(m_);
    return buffer_.size();
}

double SessaoVoz::segundos() const {
    return (double)amostras() / Limites::kTaxaHz;
}

bool SessaoVoz::endpoint_sugerido() const {
    std::lock_guard<std::mutex> lk(m_);
    if (buffer_.size() >= Limites::kMaxAmostrasTurno) return true;
    return fala_s_ >= Limites::kEndpointFalaMinS &&
           silencio_s_ >= Limites::kEndpointSilencioS;
}

AckAudio SessaoVoz::ack_locked(bool ok, const std::string& erro) {
    AckAudio a;
    a.ok = ok;
    a.erro = erro;
    a.amostras = buffer_.size();
    a.segundos = (double)buffer_.size() / Limites::kTaxaHz;
    a.teto_atingido = buffer_.size() >= Limites::kMaxAmostrasTurno;
    a.endpoint_sugerido =
        a.teto_atingido ||
        (fala_s_ >= Limites::kEndpointFalaMinS &&
         silencio_s_ >= Limites::kEndpointSilencioS);
    return a;
}

// VAD por energia em janelas de 20 ms sobre o trecho novo. Limiar fixo
// e honesto: ambiente barulhento pede calibracao; quem decide o fim e
// o cliente (endpoint_sugerido) ou o teto de 60 s.
void SessaoVoz::atualizar_vad_locked(const float* amostras, size_t n) {
    const size_t janela = Limites::kTaxaHz / 50;  // 20 ms
    for (size_t ini = 0; ini < n; ini += janela) {
        size_t fim = std::min(n, ini + janela);
        double soma = 0.0;
        for (size_t i = ini; i < fim; ++i) soma += (double)amostras[i] * amostras[i];
        double rms = std::sqrt(soma / (double)(fim - ini));
        double db = rms > 1e-9 ? 20.0 * std::log10(rms) : -200.0;
        double dur = (double)(fim - ini) / Limites::kTaxaHz;
        if (db >= Limites::kVadRmsDb) {
            fala_s_ += dur;
            silencio_s_ = 0.0;
        } else if (fala_s_ > 0.0) {
            silencio_s_ += dur;
        }
    }
}

AckAudio SessaoVoz::adicionar_pcm16(const std::string& bytes) {
    tocar();
    if (bytes.size() > Limites::kMaxChunkBytes) {
        std::lock_guard<std::mutex> lk(m_);
        return ack_locked(false, "chunk maior que 256 KB; mande pedacos menores");
    }
    std::lock_guard<std::mutex> lk(m_);
    if (estado_ != EstadoSessao::Ouvindo)
        return ack_locked(false, "sessao nao esta ouvindo (turno em processo ou encerrada)");
    std::string dados;
    if (sobra_byte_ >= 0) {
        dados += (char)sobra_byte_;
        sobra_byte_ = -1;
    }
    dados += bytes;
    if (dados.size() % 2 == 1) {
        sobra_byte_ = (unsigned char)dados.back();
        dados.pop_back();
    }
    size_t novas = dados.size() / 2;
    size_t espaco = Limites::kMaxAmostrasTurno - buffer_.size();
    size_t aceitas = std::min(novas, espaco);
    size_t base = buffer_.size();
    buffer_.resize(base + aceitas);
    for (size_t i = 0; i < aceitas; ++i) {
        int16_t v = (int16_t)le_u16(dados, i * 2);
        buffer_[base + i] = v / 32768.0f;
    }
    atualizar_vad_locked(buffer_.data() + base, aceitas);
    AckAudio a = ack_locked(true, "");
    if (aceitas < novas) a.teto_atingido = true;  // excedente descartado
    return a;
}

AckAudio SessaoVoz::substituir_wav(const std::string& bytes) {
    tocar();
    // Parser tolerante de WAV crescente: RIFF/fmt/data PCM16, o chunk
    // data pode declarar mais bytes do que ja chegaram (gravador ainda
    // escrevendo) — vale o que existe. Nao substitui o decode_wav_pcm16
    // estrito da rota antiga; aqui o arquivo esta, por desenho, incompleto.
    auto falha = [&](const std::string& erro) {
        std::lock_guard<std::mutex> lk(m_);
        return ack_locked(false, erro);
    };
    if (bytes.size() < 44 || bytes.compare(0, 4, "RIFF") != 0 ||
        bytes.compare(8, 4, "WAVE") != 0)
        return falha("nao e WAV RIFF/WAVE");
    int formato = 0, canais = 0, taxa = 0, bits = 0;
    size_t data_ini = std::string::npos, data_len = 0;
    for (size_t p = 12; p + 8 <= bytes.size();) {
        std::string nome = bytes.substr(p, 4);
        uint32_t tam = le_u32(bytes, p + 4);
        size_t corpo = p + 8;
        if (nome == "fmt " && corpo + 16 <= bytes.size()) {
            formato = le_u16(bytes, corpo);
            canais = le_u16(bytes, corpo + 2);
            taxa = (int)le_u32(bytes, corpo + 4);
            bits = le_u16(bytes, corpo + 14);
            if (formato == 0xFFFE && corpo + 26 <= bytes.size())
                formato = le_u16(bytes, corpo + 24);  // SubFormat PCM
        } else if (nome == "data") {
            data_ini = corpo;
            data_len = std::min<size_t>(tam, bytes.size() - corpo);
            break;  // data e o ultimo que importa; pode estar crescendo
        }
        if (tam > bytes.size()) break;  // chunk truncado: para aqui
        p = corpo + tam + (tam % 2);
    }
    if (data_ini == std::string::npos) return falha("WAV sem chunk data (ainda)");
    if (formato != 1 || bits != 16)
        return falha("WAV precisa ser PCM 16 bits");
    if (canais < 1 || canais > 2) return falha("WAV precisa ser mono ou estereo");
    if (taxa < 8000 || taxa > 48000) return falha("taxa do WAV fora de 8-48 kHz");

    size_t quadros = data_len / (2u * (size_t)canais);
    std::vector<float> mono(quadros);
    for (size_t i = 0; i < quadros; ++i) {
        double soma = 0.0;
        for (int c = 0; c < canais; ++c)
            soma += (int16_t)le_u16(bytes, data_ini + (i * canais + c) * 2);
        mono[i] = (float)(soma / canais / 32768.0);
    }
    std::vector<float> alvo;
    if (taxa == Limites::kTaxaHz) {
        alvo = std::move(mono);
    } else {  // reamostragem linear (mesma honestidade do audio.cpp)
        size_t n = (size_t)std::llround((double)mono.size() *
                                        Limites::kTaxaHz / taxa);
        alvo.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double pos = (double)i * taxa / Limites::kTaxaHz;
            size_t i0 = (size_t)pos;
            double frac = pos - (double)i0;
            float a = mono[std::min(i0, mono.size() - 1)];
            float b = mono[std::min(i0 + 1, mono.size() - 1)];
            alvo[i] = (float)(a + (b - a) * frac);
        }
    }
    if (alvo.size() > Limites::kMaxAmostrasTurno)
        alvo.resize(Limites::kMaxAmostrasTurno);

    std::lock_guard<std::mutex> lk(m_);
    if (estado_ != EstadoSessao::Ouvindo)
        return ack_locked(false, "sessao nao esta ouvindo (turno em processo ou encerrada)");
    if (alvo.size() < buffer_.size())
        return ack_locked(false, "WAV menor que o audio ja recebido neste turno");
    // VAD so sobre o trecho novo (o resto ja foi contado).
    size_t base = buffer_.size();
    buffer_ = std::move(alvo);
    sobra_byte_ = -1;
    if (buffer_.size() > base)
        atualizar_vad_locked(buffer_.data() + base, buffer_.size() - base);
    return ack_locked(true, "");
}

bool SessaoVoz::reservar_parcial() {
    std::lock_guard<std::mutex> lk(m_);
    if (estado_ != EstadoSessao::Ouvindo || parcial_em_voo_) return false;
    double total_s = (double)buffer_.size() / Limites::kTaxaHz;
    double novo_s = (double)(buffer_.size() - parcial_ate_amostra_) /
                    Limites::kTaxaHz;
    if (total_s < Limites::kParcialMinAudioS ||
        novo_s < Limites::kParcialAudioNovoS)
        return false;
    if (parcial_ja_rodou_) {
        double desde = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() -
                           parcial_ultimo_fim_)
                           .count();
        // Recuo adaptativo: parcial que levou D so repete apos D
        // (teto de 8 s p/ nao calar de vez num aparelho lento).
        if (desde < std::min(parcial_recuo_s_, 8.0)) return false;
    }
    parcial_em_voo_ = true;
    parcial_ate_amostra_ = buffer_.size();
    return true;
}

std::vector<float> SessaoVoz::janela_parcial(double& inicio_s) const {
    std::lock_guard<std::mutex> lk(m_);
    size_t janela = (size_t)(Limites::kParcialJanelaS * Limites::kTaxaHz);
    size_t ini = buffer_.size() > janela ? buffer_.size() - janela : 0;
    inicio_s = (double)ini / Limites::kTaxaHz;
    return std::vector<float>(buffer_.begin() + (long)ini, buffer_.end());
}

void SessaoVoz::parcial_concluido(uint64_t geracao, double duracao_s) {
    if (geracao != geracao_.load()) return;
    std::lock_guard<std::mutex> lk(m_);
    parcial_em_voo_ = false;
    parcial_ja_rodou_ = true;
    parcial_recuo_s_ = duracao_s;
    parcial_ultimo_fim_ = std::chrono::steady_clock::now();
}

void SessaoVoz::parcial_cancelado(uint64_t geracao) {
    if (geracao != geracao_.load()) return;
    std::lock_guard<std::mutex> lk(m_);
    parcial_em_voo_ = false;
    // Nao consumiu o audio novo: o proximo chunk tenta de novo.
    parcial_ate_amostra_ = 0;
}

void SessaoVoz::novo_turno_locked() {
    buffer_.clear();
    sobra_byte_ = -1;
    fala_s_ = 0.0;
    silencio_s_ = 0.0;
    parcial_ate_amostra_ = 0;
    parcial_em_voo_ = false;
    parcial_ja_rodou_ = false;
    parcial_recuo_s_ = 0.0;
    flag_cancelar_ = std::make_shared<std::atomic<bool>>(false);
}

uint64_t SessaoVoz::fechar_turno(std::vector<float>& audio_final,
                                 std::string& erro) {
    tocar();
    std::lock_guard<std::mutex> lk(m_);
    if (estado_ != EstadoSessao::Ouvindo) {
        erro = "sessao nao esta ouvindo";
        return 0;
    }
    if (buffer_.size() < (size_t)(Limites::kTaxaHz * 0.3)) {
        erro = "audio curto demais (minimo 0,3 s)";
        return 0;
    }
    estado_ = EstadoSessao::Processando;
    audio_final = buffer_;
    return geracao_.load();
}

uint64_t SessaoVoz::fechar_turno_texto(std::string& erro) {
    tocar();
    std::lock_guard<std::mutex> lk(m_);
    if (estado_ != EstadoSessao::Ouvindo) {
        erro = "sessao nao esta ouvindo";
        return 0;
    }
    estado_ = EstadoSessao::Processando;
    buffer_.clear();
    sobra_byte_ = -1;
    return geracao_.load();
}

void SessaoVoz::cancelar() {
    tocar();
    fila_frases()->cancelar();
    std::lock_guard<std::mutex> lk(m_);
    flag_cancelar_->store(true);
    geracao_.fetch_add(1);
    if (estado_ != EstadoSessao::Encerrada) estado_ = EstadoSessao::Ouvindo;
    novo_turno_locked();
    // Fila de frases nova p/ o proximo turno (a velha ficou cancelada
    // p/ acordar quem esperava nela).
    fila_frases_ = std::make_shared<FilaFrases>();
}

void SessaoVoz::turno_concluido(uint64_t geracao) {
    std::lock_guard<std::mutex> lk(m_);
    if (geracao != geracao_.load()) return;  // turno velho: nao mexe
    if (estado_ == EstadoSessao::Processando)
        estado_ = EstadoSessao::Ouvindo;
    novo_turno_locked();
    fila_frases_ = std::make_shared<FilaFrases>();
}

void SessaoVoz::encerrar() {
    cancelar();
    {
        std::lock_guard<std::mutex> lk(m_);
        estado_ = EstadoSessao::Encerrada;
    }
    cv_eventos_.notify_all();
}

bool SessaoVoz::publicar_evento(std::string json) {
    {
        std::lock_guard<std::mutex> lk(m_);
        if (estado_ == EstadoSessao::Encerrada) return false;
        if (eventos_.size() >= Limites::kFilaEventosMax ||
            eventos_bytes_ + json.size() > Limites::kFilaEventosBytesMax)
            return false;
        eventos_bytes_ += json.size();
        eventos_.push_back(std::move(json));
    }
    cv_eventos_.notify_one();
    return true;
}

bool SessaoVoz::esperar_evento(std::string& json,
                               std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(m_);
    if (!cv_eventos_.wait_for(lk, timeout, [&] {
            return !eventos_.empty() ||
                   estado_ == EstadoSessao::Encerrada;
        }))
        return false;
    if (eventos_.empty()) return false;  // encerrada e drenada
    json = std::move(eventos_.front());
    eventos_bytes_ -= json.size();
    eventos_.pop_front();
    return true;
}

}  // namespace luna::ligacao
