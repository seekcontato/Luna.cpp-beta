// teste_tts.cpp — testes da frente C (TTS formante pt-BR).
// Cobertura pedida: WAV válido, duração, não-silêncio + regras grafema->fonema,
// determinismo, sem clipping, pausa de pontuação, números, texto vazio.
#include "luna/tts.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int passaram = 0, falharam = 0;
#define CHECA(cond, nome)                                                     \
    do {                                                                      \
        if (cond) { ++passaram; std::printf("ok   %s\n", nome); }             \
        else { ++falharam; std::printf("FALHOU %s (linha %d)\n", nome, __LINE__); } \
    } while (0)

static double rms(const luna::tts::AudioFala& a) {
    if (a.amostras.empty()) return 0.0;
    double s = 0;
    for (int16_t v : a.amostras) s += static_cast<double>(v) * v;
    return std::sqrt(s / a.amostras.size()) / 32768.0;
}

static int pico(const luna::tts::AudioFala& a) {
    int p = 0;
    for (int16_t v : a.amostras) p = std::max(p, std::abs(static_cast<int>(v)));
    return p;
}

static bool contem(const std::string& s, const char* trecho) {
    return s.find(trecho) != std::string::npos;
}

int main() {
    using namespace luna::tts;

    // ---- grafema -> fonema (regras pt-BR)
    CHECA(texto_para_fonemas("casa") == "ˈkazɐ", "g2p casa -> kazɐ (s intervocalico = z, a final = ɐ)");
    CHECA(texto_para_fonemas("coração") == "koɾɐˈsãw", "g2p coracao: ao final tonico");
    CHECA(texto_para_fonemas("manhã") == "mɐˈɲã", "g2p manha: a til final tonico");
    CHECA(texto_para_fonemas("chave") == "ˈʃavi", "g2p chave -> ʃavi (ch, e final = i)");
    CHECA(texto_para_fonemas("gato") == "ˈgatu", "g2p gato -> gatu (o final = u)");
    CHECA(texto_para_fonemas("gente") == "ˈʒẽtʃi" ||
          contem(texto_para_fonemas("gente"), "ʒẽ"),
          "g2p gente: g+e = ʒ, en nasaliza");
    CHECA(contem(texto_para_fonemas("filho"), "ʎ"), "g2p filho: lh = ʎ");
    CHECA(contem(texto_para_fonemas("manhã"), "ɲ"), "g2p manha: nh = ɲ");
    CHECA(contem(texto_para_fonemas("carro"), "ʁ"), "g2p carro: rr = ʁ");
    CHECA(contem(texto_para_fonemas("coração"), "ãw"), "g2p coracao: ao = ãw");
    CHECA(contem(texto_para_fonemas("sol"), "w"), "g2p sol: l final = w");
    CHECA(contem(texto_para_fonemas("queijo"), "k"), "g2p queijo: qu+e = k (u mudo)");
    CHECA(contem(texto_para_fonemas("computador"), "ˈdoɾ"),
          "g2p computador: tonica final");
    CHECA(contem(texto_para_fonemas("3 gatos"), "ˈtɾejs") ||
          contem(texto_para_fonemas("3 gatos"), "tɾ"),
          "g2p numero 3 expandido (tres)");

    // ---- sintese basica: duracao, nao-silencio, sem clipping
    auto ola = sintetizar_fala("Olá, eu sou a Luna.");
    CHECA(!ola.amostras.empty(), "sintese gera amostras");
    CHECA(ola.taxa_amostragem == 22050, "taxa padrao 22050 Hz");
    CHECA(ola.duracao_segundos() > 0.7 && ola.duracao_segundos() < 3.0,
          "duracao plausivel p/ frase curta");
    CHECA(rms(ola) > 0.03, "nao-silencio: RMS acima do limiar");
    CHECA(pico(ola) > 10000, "nao-silencio: pico audivel");
    CHECA(pico(ola) <= 32767, "sem clipping alem do int16");

    // duracao cresce com o texto
    auto curta = sintetizar_fala("oi");
    auto longa = sintetizar_fala(
        "Olá, eu sou a Luna e consigo falar em português brasileiro "
        "usando apenas código próprio, sem nenhum modelo externo.");
    CHECA(longa.duracao_segundos() > curta.duracao_segundos() * 4,
          "texto maior = audio mais longo");
    CHECA(curta.duracao_segundos() > 0.05 && curta.duracao_segundos() < 1.0,
          "palavra curta = audio curto");

    // velocidade e tom afetam a saida
    OpcoesFala rapida; rapida.velocidade = 2.0f;
    auto veloz = sintetizar_fala("Olá, eu sou a Luna.", rapida);
    CHECA(veloz.duracao_segundos() < ola.duracao_segundos() * 0.7,
          "velocidade 2x encurta o audio");
    OpcoesFala fem; fem.tom_hz = 200.0f;
    auto voz_fem = sintetizar_fala("Olá, eu sou a Luna.", fem);
    CHECA(voz_fem.amostras != ola.amostras, "tom diferente = audio diferente");
    CHECA(rms(voz_fem) > 0.03, "voz feminina tambem nao e silencio");

    // pausa de pontuacao alonga
    auto sem_pausa = sintetizar_fala("um dois tres");
    auto com_pausa = sintetizar_fala("um. dois. tres.");
    CHECA(com_pausa.duracao_segundos() > sem_pausa.duracao_segundos() + 0.3,
          "pontos finais viram pausa");

    // determinismo
    auto de_novo = sintetizar_fala("Olá, eu sou a Luna.");
    CHECA(de_novo.amostras == ola.amostras, "deterministico: mesmo texto, mesmo audio");

    // texto vazio / so pontuacao: sem amostras, sem crash
    CHECA(sintetizar_fala("").amostras.empty(), "texto vazio -> sem audio");
    CHECA(sintetizar_fala("...").amostras.empty(), "so pontuacao -> sem audio");
    CHECA(!sintetizar_fala("Você tem 25 anos e 3 gatos?").amostras.empty(),
          "acentos + numeros + pergunta sintetizam");

    // ---- WAV valido (cabecalho RIFF/fmt/data conferido byte a byte)
    const char* caminho = "teste_tts_saida.wav";
    std::string erro;
    CHECA(escrever_wav(caminho, ola, &erro), "escrever_wav ok");
    std::ifstream in(caminho, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    auto u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint8_t>(bytes[off]) |
               (static_cast<uint32_t>(static_cast<uint8_t>(bytes[off + 1])) << 8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(bytes[off + 2])) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(bytes[off + 3])) << 24);
    };
    auto u16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>(static_cast<uint8_t>(bytes[off]) |
               (static_cast<uint16_t>(static_cast<uint8_t>(bytes[off + 1])) << 8));
    };
    CHECA(bytes.size() == 44 + ola.amostras.size() * 2, "wav: tamanho = 44 + dados");
    CHECA(std::memcmp(bytes.data(), "RIFF", 4) == 0, "wav: magic RIFF");
    CHECA(u32(4) == bytes.size() - 8, "wav: tamanho RIFF confere");
    CHECA(std::memcmp(bytes.data() + 8, "WAVE", 4) == 0, "wav: magic WAVE");
    CHECA(std::memcmp(bytes.data() + 12, "fmt ", 4) == 0, "wav: chunk fmt");
    CHECA(u16(20) == 1 && u16(22) == 1, "wav: PCM mono");
    CHECA(u32(24) == 22050, "wav: taxa 22050 no cabecalho");
    CHECA(u16(34) == 16, "wav: 16 bits");
    CHECA(std::memcmp(bytes.data() + 36, "data", 4) == 0, "wav: chunk data");
    CHECA(u32(40) == ola.amostras.size() * 2, "wav: tamanho data confere");
    std::remove(caminho);

    // caminho invalido nao crasha
    CHECA(!escrever_wav("/pasta/que/nao/existe/x.wav", ola, &erro) && !erro.empty(),
          "wav em pasta inexistente: erro legivel");

    std::printf("\n%d passaram, %d falharam\n", passaram, falharam);
    return falharam == 0 ? 0 : 1;
}
