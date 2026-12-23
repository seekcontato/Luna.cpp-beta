// teste_ligacao.cpp — nucleo da ligacao de voz (sem modelo, sem rede).
// Rodar um de cada vez, como os outros harnesses de audio.
#include "luna/ligacao.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace luna::ligacao;

static int g_checks = 0, g_falhas = 0;
#define CHECA(cond, msg)                                       \
    do {                                                       \
        ++g_checks;                                            \
        if (!(cond)) {                                         \
            ++g_falhas;                                        \
            std::printf("FALHOU %s:%d %s\n", __FILE__,         \
                        __LINE__, msg);                        \
        }                                                      \
    } while (0)

// PCM16 de um tom/silencio: amplitude constante (0 = silencio digital).
static std::string pcm(double segundos, float amplitude) {
    size_t n = (size_t)(segundos * Limites::kTaxaHz);
    std::string out;
    out.resize(n * 2);
    int16_t v = (int16_t)(amplitude * 32767);
    for (size_t i = 0; i < n; ++i) {
        out[i * 2] = (char)(v & 0xff);
        out[i * 2 + 1] = (char)((v >> 8) & 0xff);
    }
    return out;
}

// WAV PCM16 mono com data declarado maior que o presente (crescente).
static std::string wav_crescente(const std::string& dados_pcm, int taxa,
                                 uint32_t data_declarado) {
    std::string out = "RIFF";
    auto u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) out += (char)((v >> (8 * i)) & 0xff);
    };
    auto u16 = [&](uint16_t v) {
        out += (char)(v & 0xff);
        out += (char)((v >> 8) & 0xff);
    };
    u32(36 + data_declarado);
    out += "WAVEfmt ";
    u32(16); u16(1); u16(1); u32(taxa); u32(taxa * 2); u16(2); u16(16);
    out += "data";
    u32(data_declarado);
    out += dados_pcm;
    return out;
}

int main() {
    // ---- PCM em chunks, inclusive partindo uma amostra no meio ----
    {
        SessaoVoz s("t1");
        auto a1 = s.adicionar_pcm16(pcm(0.5, 0.5f));
        CHECA(a1.ok && a1.amostras == 8000, "chunk 0,5 s entra");
        std::string impar = pcm(0.1, 0.5f);
        impar.pop_back();  // parte a ultima amostra
        auto a2 = s.adicionar_pcm16(impar);
        CHECA(a2.ok && a2.amostras == 8000 + 1599, "byte impar fica de sobra");
        auto a3 = s.adicionar_pcm16(std::string(1, '\0'));
        CHECA(a3.ok && a3.amostras == 9600, "sobra completa a amostra");
        auto grande = s.adicionar_pcm16(
            std::string(Limites::kMaxChunkBytes + 2, '\0'));
        CHECA(!grande.ok, "chunk acima do teto e recusado");
    }
    // ---- teto de 60 s do turno ----
    {
        SessaoVoz s("t2");
        AckAudio ack;
        for (int i = 0; i < 9; ++i) ack = s.adicionar_pcm16(pcm(8, 0.0f));
        CHECA(ack.ok && ack.teto_atingido && ack.endpoint_sugerido,
              "teto de 60 s sugere endpoint");
        CHECA(s.amostras() == Limites::kMaxAmostrasTurno,
              "buffer nao passa do teto");
    }
    // ---- VAD: fala + silencio sugere endpoint; silencio so nao ----
    {
        SessaoVoz s("t3");
        auto a = s.adicionar_pcm16(pcm(1.0, 0.0f));
        CHECA(a.ok && !a.endpoint_sugerido, "silencio inicial nao e endpoint");
        a = s.adicionar_pcm16(pcm(1.0, 0.5f));
        CHECA(!a.endpoint_sugerido, "falando nao e endpoint");
        a = s.adicionar_pcm16(pcm(0.4, 0.0f));
        CHECA(!a.endpoint_sugerido, "pausa curta nao corta");
        a = s.adicionar_pcm16(pcm(0.5, 0.0f));
        CHECA(a.endpoint_sugerido, "silencio apos fala sugere endpoint");
    }
    // ---- WAV parcial crescente ----
    {
        SessaoVoz s("t4");
        // Declara 10 s de data, entrega 1 s: vale o que existe.
        auto a = s.substituir_wav(wav_crescente(pcm(1.0, 0.5f), 16000,
                                                16000 * 2 * 10));
        CHECA(a.ok && a.amostras == 16000, "WAV crescente le o presente");
        a = s.substituir_wav(wav_crescente(pcm(2.0, 0.5f), 16000,
                                           16000 * 2 * 10));
        CHECA(a.ok && a.amostras == 32000, "WAV maior substitui");
        a = s.substituir_wav(wav_crescente(pcm(1.0, 0.5f), 16000, 32000));
        CHECA(!a.ok, "WAV menor que o recebido e recusado");
        a = s.substituir_wav("nao e wav");
        CHECA(!a.ok, "lixo nao e WAV");
        // 8 kHz reamostra p/ 16 kHz.
        SessaoVoz s8("t4b");
        std::string pcm8;
        pcm8.resize(8000 * 2, '\0');
        a = s8.substituir_wav(wav_crescente(pcm8, 8000, 16000));
        CHECA(a.ok && a.amostras == 16000, "WAV 8 kHz vira 16 kHz");
    }
    // ---- agenda do parcial: minimo, audio novo, um por vez, recuo ----
    {
        SessaoVoz s("t5");
        s.adicionar_pcm16(pcm(1.0, 0.5f));
        CHECA(!s.reservar_parcial(), "parcial exige audio minimo");
        s.adicionar_pcm16(pcm(1.5, 0.5f));
        CHECA(s.reservar_parcial(), "parcial com 2,5 s reserva");
        CHECA(!s.reservar_parcial(), "um parcial por vez");
        double inicio = -1;
        auto janela = s.janela_parcial(inicio);
        CHECA(janela.size() == 40000 && inicio == 0.0, "janela do parcial");
        s.parcial_concluido(s.geracao(), 3.0);  // demorou 3 s (RTF > 1)
        s.adicionar_pcm16(pcm(2.0, 0.5f));
        CHECA(!s.reservar_parcial(),
              "recuo adaptativo: parcial lento nao repete ja");
        // Conclusao de geracao velha nao mexe no turno novo.
        uint64_t velha = s.geracao();
        s.cancelar();
        s.adicionar_pcm16(pcm(2.5, 0.5f));
        s.parcial_concluido(velha, 9.0);
        CHECA(s.reservar_parcial(), "turno novo nao herda recuo do velho");
        s.parcial_cancelado(s.geracao());
        CHECA(s.reservar_parcial(), "parcial cancelado libera a vaga");
    }
    // ---- janela deslizante do parcial (12 s) ----
    {
        SessaoVoz s("t6");
        for (int i = 0; i < 3; ++i) s.adicionar_pcm16(pcm(8, 0.5f));
        double inicio = 0;
        auto janela = s.janela_parcial(inicio);
        CHECA(janela.size() == (size_t)(12 * 16000) && inicio == 12.0,
              "janela desliza p/ os ultimos 12 s");
    }
    // ---- fechar turno / cancelar / geracao ----
    {
        SessaoVoz s("t7");
        std::vector<float> audio;
        std::string erro;
        CHECA(s.fechar_turno(audio, erro) == 0, "turno vazio nao fecha");
        s.adicionar_pcm16(pcm(1.0, 0.5f));
        uint64_t ger = s.fechar_turno(audio, erro);
        CHECA(ger != 0 && audio.size() == 16000, "fecha e entrega o audio");
        CHECA(!s.adicionar_pcm16(pcm(0.5, 0.5f)).ok,
              "processando nao aceita audio");
        auto flag = s.flag_cancelar();
        s.cancelar();  // barge-in
        CHECA(flag->load(), "cancelar liga a flag do turno");
        CHECA(s.cancelado(ger), "geracao velha marcada cancelada");
        CHECA(s.estado() == EstadoSessao::Ouvindo && s.amostras() == 0,
              "apos cancelar, pronto p/ novo turno");
        CHECA(s.adicionar_pcm16(pcm(1.0, 0.5f)).ok,
              "novo turno aceita audio");
        // turno_concluido de geracao velha nao limpa o turno novo.
        s.turno_concluido(ger);
        CHECA(s.amostras() == 16000, "conclusao velha nao mexe no novo");
    }
    // ---- cortador de frases incremental ----
    {
        CortadorFrases c;
        CHECA(c.alimentar("Oi, tudo").empty(), "sem fechar, nao solta");
        auto f = c.alimentar(" bem? Eu estou");
        CHECA(f.size() == 1 && f[0] == "Oi, tudo bem?",
              "frase fecha com a confirmacao do espaco");
        f = c.alimentar(" bem. O Sr. Silva pagou 3,14 reais... depois saiu");
        CHECA(f.size() == 2 && f[0] == "Eu estou bem." &&
                  f[1] == "O Sr. Silva pagou 3,14 reais...",
              "abreviatura/decimal nao cortam; reticencias fecham frase");
        f = c.finalizar();
        CHECA(f.size() == 1 && f[0] == "depois saiu",
              "resto sai no finalizar");
        CortadorFrases c2;
        f = c2.alimentar("**Negrito** e `codigo` aqui.\n\nOutro paragrafo sem ponto");
        CHECA(f.size() == 1 && f[0] == "Negrito e codigo aqui.",
              "markdown fora do texto falado");
        f = c2.finalizar();
        CHECA(f.size() == 1 && f[0] == "Outro paragrafo sem ponto",
              "paragrafo fecha frase");
        CortadorFrases c1a;
        f = c1a.alimentar(
            "Claro, eu posso te ajudar com isso agora mesmo, e depois a "
            "gente ve o resto com calma");
        CHECA(f.size() == 1 && f[0].size() <= 80,
              "primeira frase corta cedo na virgula p/ audio logo");
        CortadorFrases c3;
        std::string longa(300, 'a');
        longa.insert(150, ", ");
        f = c3.alimentar(longa);
        CHECA(!f.empty() && f[0].size() <= Limites::kFraseMaxCaracteres,
              "frase longa corta no teto p/ o TTS nao esperar");
    }
    // ---- fila de frases: teto, cancelar acorda, fechar drena ----
    {
        FilaFrases fila;
        for (size_t i = 0; i < Limites::kFilaFrasesMax; ++i)
            CHECA(fila.empurrar({"frase", 1, (int)i}), "fila aceita ate o teto");
        CHECA(!fila.empurrar({"extra", 1, 99}), "fila cheia recusa");
        FilaFrases::Item item;
        CHECA(fila.tirar(item, std::chrono::milliseconds(10)) &&
                  item.seq == 0,
              "fila e FIFO");
        fila.cancelar();
        CHECA(!fila.tirar(item, std::chrono::milliseconds(10)),
              "cancelar descarta e acorda");
        FilaFrases fila2;
        fila2.empurrar({"oi", 1, 1});
        fila2.fechar();
        CHECA(fila2.tirar(item, std::chrono::milliseconds(10)),
              "fechar ainda drena");
        CHECA(fila2.fechada_e_vazia(), "fechada e vazia apos drenar");
    }
    // ---- eventos: teto e ordem ----
    {
        SessaoVoz s("t8");
        CHECA(s.publicar_evento("{\"a\":1}"), "evento entra");
        std::string json;
        CHECA(s.esperar_evento(json, std::chrono::milliseconds(10)) &&
                  json == "{\"a\":1}",
              "evento sai na ordem");
        bool encheu = false;
        for (int i = 0; i < 200; ++i)
            if (!s.publicar_evento(std::string(200000, 'x'))) encheu = true;
        CHECA(encheu, "fila de eventos tem teto de bytes");
    }
    // ---- base64 ----
    CHECA(base64("") == "" && base64("f") == "Zg==" &&
              base64("fo") == "Zm8=" && base64("foo") == "Zm9v",
          "base64 padrao");

    std::printf("%d checks, %d falhas\n", g_checks, g_falhas);
    return g_falhas ? 1 : 0;
}
