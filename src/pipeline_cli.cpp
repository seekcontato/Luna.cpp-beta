// pipeline_cli.cpp — `luna pipeline`: texto -> imagem -> texto -> áudio
// (Frente D, integrada; ver include/luna/pipeline.h). Chama o próprio
// binário (`describe`/`run`, ou --luna <outro>) como subprocesso sem
// shell, ou stubs honestos e rotulados quando não há modelo. Áudio:
// TTS formante interno por padrão (voz robótica, rotulado), --tts-bin
// externo, ou --stub-tons (tons, não é voz).
#include "luna/pipeline.h"
#include "luna/tts.h"

#include <chrono>
#include <filesystem>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace luna_pipeline {
namespace {

struct Opcoes {
    std::string imagem, pergunta;
    std::string pergunta_descricao = "descreva a imagem em português, com detalhes do que aparece nela";
    std::string luna = "luna";
    std::string modelo_vl, mmproj, modelo_texto;
    std::string descricao_manual, descricao_arquivo;
    std::string resposta_manual;
    bool stub = false, sem_resposta = false;
    std::string tts_bin;
    bool tts_fallback_stub = false;
    bool tts_formante = false;  // força o TTS formante interno (frente C)
    bool stub_tons = false;     // força o stub de tons (não é voz)
    std::string saida = "resposta.wav";
    std::string dir = ".";
    std::string manifesto;          // vazio = <dir>/manifesto.json
    bool sem_manifesto = false;
    std::string texto_direto;       // pula imagem/descrição/resposta
    int max_tokens = 0;
    std::string temp;
    int timeout_seg = 900;
};

void uso(const char* prog) {
    std::fprintf(stderr,
        "uso: %s pipeline --imagem <foto> \"pergunta\" [opções]\n"
        "     %s pipeline --texto-direto \"texto\" [opções]   (só texto -> áudio)\n"
        "\n"
        "Etapa 1, descrição da imagem (texto):\n"
        "  --modelo-vl <gguf> --mmproj <gguf>   rota real: luna describe (SigLIP2+LFM)\n"
        "  --descricao \"texto\" | --descricao-arquivo <arq>   rota manual\n"
        "  --stub                               rota stub (só cabeçalho; não vê a foto)\n"
        "  --pergunta-descricao \"texto\"         o que pedir ao modelo de visão\n"
        "Etapa 2, resposta (texto):\n"
        "  --modelo-texto <gguf>                rota real: luna run (padrão: o modelo-vl)\n"
        "  --resposta \"texto\"                   rota manual\n"
        "  --sem-resposta                       a descrição vira a resposta\n"
        "  --stub                               rota stub (template rotulado, sem modelo)\n"
        "Etapa 3, áudio WAV:\n"
        "  (padrão) TTS formante interno pt-BR (voz robótica, sem modelo)\n"
        "  --tts-formante                       força o formante interno\n"
        "  --tts-bin <binário>                  rota externa: bin <texto.txt> <saida.wav>\n"
        "  --tts-fallback-stub                  se o TTS falhar, usa o stub rotulado\n"
        "  --stub-tons                          tons por palavra — NÃO é voz nem fala\n"
        "  (com --stub total e sem --tts-*: o áudio também é stub de tons;\n"
        "   com modelo/manual na resposta, --stub não contamina o áudio)\n"
        "Geral:\n"
        "  --luna <binário>   luna dos subprocessos (padrão: este mesmo binário)\n"
        "  --saida <arq.wav>  padrão: resposta.wav\n"
        "  --dir <pasta>      intermediários descricao.txt/resposta.txt/manifesto.json\n"
        "  --manifesto <arq> | --sem-manifesto\n"
        "  --max N --temp F   repassados ao luna describe/run\n"
        "  --timeout SEG      por subprocesso (padrão 900; 0 = sem limite)\n"
        "\n"
        "Sem modelo e sem --stub, para com erro claro em vez de fingir.\n"
        "Códigos de saída: 0 ok, 2 uso, 3 imagem, 4 descrição, 5 resposta, 6 áudio.\n",
        prog, prog);
}

double ms_desde(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
}

std::string juntar(const std::string& dir, const std::string& nome) {
    if (dir.empty() || dir == ".") return nome;
    return dir.back() == '/' ? dir + nome : dir + "/" + nome;
}

void registrar(std::vector<Etapa>& etapas, const Etapa& e) {
    etapas.push_back(e);
    std::fprintf(stderr, "[pipeline] etapa %-9s rota=%-22s %s (%.0f ms) %s\n",
                 e.nome.c_str(), e.rota.c_str(), e.ok ? "ok  " : "FALHOU",
                 e.ms, e.detalhe.c_str());
}

bool gravar_manifesto(const Opcoes& o, const std::vector<Etapa>& etapas,
                      const std::string& pergunta, bool sucesso) {
    if (o.sem_manifesto) return true;
    std::string caminho = o.manifesto.empty() ? juntar(o.dir, "manifesto.json")
                                              : o.manifesto;
    std::string j = "{\n  \"ferramenta\": \"luna pipeline (frente D integrada a trabalho-beta)\",\n";
    j += "  \"sucesso\": " + std::string(sucesso ? "true" : "false") + ",\n";
    j += "  \"pergunta\": \"" + json_escapar(pergunta) + "\",\n";
    j += "  \"imagem\": \"" + json_escapar(o.imagem) + "\",\n";
    j += "  \"saida_wav\": \"" + json_escapar(o.saida) + "\",\n";
    j += "  \"etapas\": [\n";
    for (size_t i = 0; i < etapas.size(); ++i) {
        const Etapa& e = etapas[i];
        char ms[32];
        std::snprintf(ms, sizeof(ms), "%.1f", e.ms);
        j += "    {\"nome\": \"" + json_escapar(e.nome) + "\", \"rota\": \"" +
             json_escapar(e.rota) + "\", \"ok\": " + (e.ok ? "true" : "false") +
             ", \"ms\": " + ms + ", \"bytes_saida\": " +
             std::to_string(e.bytes_saida) + ", \"fnv1a64\": \"" + e.fnv1a64 +
             "\", \"modelo\": \"" + json_escapar(e.modelo) +
             "\", \"detalhe\": \"" + json_escapar(e.detalhe) + "\"}" +
             (i + 1 < etapas.size() ? ",\n" : "\n");
    }
    j += "  ]\n}\n";
    if (!escrever_arquivo_texto(caminho, j)) {
        std::fprintf(stderr, "[pipeline] aviso: não consegui escrever o manifesto '%s'\n",
                     caminho.c_str());
        return false;
    }
    std::fprintf(stderr, "[pipeline] manifesto: %s\n", caminho.c_str());
    return true;
}

}  // namespace

int cmd_pipeline(int argc, char** argv) {
    Opcoes o;
    o.luna = argv[0];  // subprocessos describe/run: este mesmo binário
    for (int i = 2; i < argc; ++i) {  // argv[1] == "pipeline"
        std::string a = argv[i];
        auto valor = [&](const char* nome, std::string& destino) -> bool {
            if (a == nome && i + 1 < argc) { destino = argv[++i]; return true; }
            std::string pre = std::string(nome) + "=";
            if (a.rfind(pre, 0) == 0) { destino = a.substr(pre.size()); return true; }
            return false;
        };
        std::string v;
        if (valor("--imagem", o.imagem) || valor("--pergunta-descricao", o.pergunta_descricao) ||
            valor("--luna", o.luna) || valor("--modelo-vl", o.modelo_vl) ||
            valor("--mmproj", o.mmproj) || valor("--modelo-texto", o.modelo_texto) ||
            valor("--descricao", o.descricao_manual) ||
            valor("--descricao-arquivo", o.descricao_arquivo) ||
            valor("--resposta", o.resposta_manual) || valor("--tts-bin", o.tts_bin) ||
            valor("--saida", o.saida) || valor("--dir", o.dir) ||
            valor("--manifesto", o.manifesto) || valor("--texto-direto", o.texto_direto) ||
            valor("--temp", o.temp))
            continue;
        if (valor("--max", v)) { o.max_tokens = std::atoi(v.c_str()); continue; }
        if (valor("--timeout", v)) { o.timeout_seg = std::atoi(v.c_str()); continue; }
        if (a == "--stub") { o.stub = true; continue; }
        if (a == "--sem-resposta") { o.sem_resposta = true; continue; }
        if (a == "--tts-fallback-stub") { o.tts_fallback_stub = true; continue; }
        if (a == "--tts-formante") { o.tts_formante = true; continue; }
        if (a == "--stub-tons") { o.stub_tons = true; continue; }
        if (a == "--sem-manifesto") { o.sem_manifesto = true; continue; }
        if (a == "--ajuda" || a == "-h" || a == "--help") { uso(argv[0]); return 0; }
        if (!a.empty() && a[0] != '-' && o.pergunta.empty()) { o.pergunta = a; continue; }
        std::fprintf(stderr, "argumento não reconhecido: %s\n", a.c_str());
        uso(argv[0]);
        return 2;
    }
    bool direto = !o.texto_direto.empty();
    if (!direto && o.imagem.empty()) {
        std::fprintf(stderr, "falta --imagem <foto> (ou --texto-direto \"texto\")\n");
        uso(argv[0]);
        return 2;
    }
    if (!direto && o.pergunta.empty())
        o.pergunta = "o que aparece nesta imagem?";
    if (o.modelo_texto.empty()) o.modelo_texto = o.modelo_vl;

    // --dir e criado ja no inicio: sem isso o manifesto (inclusive o de
    // erro, que e quando ele mais importa) se perdia em silencio.
    {
        std::error_code ec;
        if (!o.dir.empty() && o.dir != ".")
            std::filesystem::create_directories(o.dir, ec);
        std::string man = o.manifesto.empty() ? juntar(o.dir, "manifesto.json")
                                              : o.manifesto;
        std::filesystem::path pai = std::filesystem::path(man).parent_path();
        if (!pai.empty()) std::filesystem::create_directories(pai, ec);
        std::filesystem::path pai_saida =
            std::filesystem::path(o.saida).parent_path();
        if (!pai_saida.empty()) std::filesystem::create_directories(pai_saida, ec);
    }

    std::vector<Etapa> etapas;
    std::string descricao, resposta;
    auto falhar = [&](int codigo) {
        gravar_manifesto(o, etapas, direto ? o.texto_direto : o.pergunta, false);
        return codigo;
    };

    if (direto) {
        Etapa e; e.nome = "entrada"; e.rota = "texto-direto"; e.ok = true;
        e.detalhe = "imagem/descrição/resposta puladas a pedido; texto vai direto ao áudio";
        e.bytes_saida = o.texto_direto.size();
        e.fnv1a64 = fnv1a64_hex(o.texto_direto);
        registrar(etapas, e);
        resposta = o.texto_direto;
    } else {
        // ---- etapa 0: entrada (imagem existe? cabeçalho) ----
        auto t0 = std::chrono::steady_clock::now();
        CabecalhoImagem cab = ler_cabecalho_imagem(o.imagem);
        Etapa e0; e0.nome = "entrada"; e0.rota = "cabecalho-local";
        e0.ms = ms_desde(t0);
        if (!cab.existe) {
            e0.ok = false;
            e0.detalhe = "imagem não encontrada ou vazia: " + o.imagem;
            registrar(etapas, e0);
            return falhar(3);
        }
        e0.bytes_saida = cab.bytes;
        { std::string bytes_img;
          if (ler_arquivo_texto(o.imagem, bytes_img))
              e0.fnv1a64 = fnv1a64_hex(bytes_img); }
        e0.detalhe = cab.formato + " " +
                     (cab.largura > 0 ? std::to_string(cab.largura) + "x" +
                                            std::to_string(cab.altura)
                                      : std::string("dimensões não lidas do cabeçalho")) +
                     ", " + std::to_string(cab.bytes) + " bytes (só cabeçalho, sem pixels)" +
                     (cab.aviso.empty() ? "" : " | AVISO: " + cab.aviso);
        // Rota real de visao + imagem que ela nao decodifica: para na
        // entrada, antes de carregar modelo (falha tarde era o furo).
        if (!cab.aviso.empty() && !o.modelo_vl.empty() && !o.mmproj.empty()) {
            e0.ok = false;
            registrar(etapas, e0);
            std::fprintf(stderr, "[pipeline] %s\n", cab.aviso.c_str());
            return falhar(3);
        }
        e0.ok = true;
        if (!cab.aviso.empty())
            std::fprintf(stderr, "[pipeline] aviso: %s\n", cab.aviso.c_str());
        registrar(etapas, e0);

        // ---- etapa 1: descrição imagem -> texto ----
        t0 = std::chrono::steady_clock::now();
        Etapa e1; e1.nome = "descricao";
        if (!o.modelo_vl.empty() && !o.mmproj.empty()) {
            e1.rota = "luna-describe";
            std::vector<std::string> av = {o.luna, "describe", "-m", o.modelo_vl,
                                           "--mmproj", o.mmproj, "--image", o.imagem,
                                           o.pergunta_descricao};
            if (o.max_tokens > 0) { av.push_back("--max"); av.push_back(std::to_string(o.max_tokens)); }
            if (!o.temp.empty()) { av.push_back("--temp"); av.push_back(o.temp); }
            ResultadoProcesso rp = executar_sem_shell(av, o.timeout_seg);
            e1.ms = ms_desde(t0);
            if (!rp.iniciou || rp.codigo != 0) {
                e1.ok = false;
                e1.detalhe = "luna describe falhou (código " + std::to_string(rp.codigo) +
                             ")" + (rp.motivo.empty() ? "" : ": " + rp.motivo) +
                             (rp.erro.empty() ? "" : " | stderr: " + aparar(rp.erro).substr(0, 300));
                registrar(etapas, e1);
                return falhar(4);
            }
            descricao = extrair_descricao_describe(rp.saida);
            if (descricao.empty()) {
                e1.ok = false;
                e1.detalhe = "luna describe saiu 0 mas sem a linha 'visao: ... tokens de "
                             "imagem em' ou com descrição vazia — contrato de saída mudou "
                             "ou o modelo não gerou texto; não vou inventar descrição";
                registrar(etapas, e1);
                return falhar(4);
            }
            e1.ok = true;
            e1.modelo = o.modelo_vl + " + mmproj " + o.mmproj;
            e1.detalhe = "modelo VL via SigLIP2+LFM (qualidade depende dos pesos reais)";
        } else if (!o.descricao_manual.empty() || !o.descricao_arquivo.empty()) {
            e1.rota = "manual";
            descricao = o.descricao_manual;
            if (!o.descricao_arquivo.empty() &&
                !ler_arquivo_texto(o.descricao_arquivo, descricao)) {
                e1.ms = ms_desde(t0); e1.ok = false;
                e1.detalhe = "não consegui ler --descricao-arquivo '" + o.descricao_arquivo + "'";
                registrar(etapas, e1);
                return falhar(4);
            }
            descricao = aparar(descricao);
            e1.ms = ms_desde(t0);
            if (descricao.empty()) {
                e1.ok = false; e1.detalhe = "descrição manual vazia";
                registrar(etapas, e1);
                return falhar(4);
            }
            e1.ok = true;
            e1.detalhe = "descrição fornecida por quem chamou; nenhum modelo de visão rodou";
        } else if (o.stub) {
            e1.rota = "stub-cabecalho";
            descricao = "[stub de descrição — nenhum modelo de visão rodou] Não vi o "
                        "conteúdo da imagem. Só li o cabeçalho do arquivo: formato " +
                        cab.formato +
                        (cab.largura > 0 ? ", " + std::to_string(cab.largura) + "x" +
                                               std::to_string(cab.altura) + " pixels"
                                         : ", dimensões não lidas") +
                        ", " + std::to_string(cab.bytes) +
                        " bytes. Para descrição de verdade: --modelo-vl + --mmproj "
                        "(luna describe).";
            e1.ms = ms_desde(t0);
            e1.ok = true;
            e1.detalhe = "stub honesto: não descreve conteúdo, só o cabeçalho";
        } else {
            e1.rota = "nenhuma";
            e1.ms = ms_desde(t0);
            e1.ok = false;
            e1.detalhe = "sem rota de descrição: passe --modelo-vl + --mmproj (real), "
                         "--descricao (manual) ou --stub (só cabeçalho). Não finjo que vi a foto.";
            registrar(etapas, e1);
            return falhar(4);
        }
        e1.bytes_saida = descricao.size();
        e1.fnv1a64 = fnv1a64_hex(descricao);
        registrar(etapas, e1);
        escrever_arquivo_texto(juntar(o.dir, "descricao.txt"), descricao + "\n");
        std::printf("[descricao rota=%s]\n%s\n\n", e1.rota.c_str(), descricao.c_str());

        // ---- etapa 2: resposta texto -> texto ----
        t0 = std::chrono::steady_clock::now();
        Etapa e2; e2.nome = "resposta";
        if (o.sem_resposta) {
            e2.rota = "passagem-direta";
            resposta = descricao;
            e2.ok = true;
            e2.detalhe = "a descrição vira a resposta, sem etapa de linguagem";
        } else if (!o.resposta_manual.empty()) {
            e2.rota = "manual";
            resposta = aparar(o.resposta_manual);
            e2.ok = !resposta.empty();
            e2.detalhe = "resposta fornecida por quem chamou; nenhum modelo rodou";
        } else if (!o.modelo_texto.empty()) {
            e2.rota = "luna-run";
            std::string prompt =
                "Descrição da imagem (etapa de visão, rota " + e1.rota + "):\n" +
                descricao + "\n\nPergunta do usuário: " + o.pergunta +
                "\nResponda em português, só com base na descrição acima; se a "
                "descrição não bastar para responder, diga que não dá pra saber "
                "pela descrição.";
            std::string arq_resp = juntar(o.dir, "resposta-modelo.txt");
            std::vector<std::string> av = {o.luna, "run", o.modelo_texto, prompt,
                                           "--out", arq_resp};
            if (o.max_tokens > 0) { av.push_back("--max"); av.push_back(std::to_string(o.max_tokens)); }
            if (!o.temp.empty()) { av.push_back("--temp"); av.push_back(o.temp); }
            ResultadoProcesso rp = executar_sem_shell(av, o.timeout_seg);
            if (!rp.iniciou || rp.codigo != 0) {
                e2.ms = ms_desde(t0); e2.ok = false;
                e2.detalhe = "luna run falhou (código " + std::to_string(rp.codigo) + ")" +
                             (rp.motivo.empty() ? "" : ": " + rp.motivo) +
                             (rp.erro.empty() ? "" : " | stderr: " + aparar(rp.erro).substr(0, 300));
                registrar(etapas, e2);
                return falhar(5);
            }
            if (!ler_arquivo_texto(arq_resp, resposta) || aparar(resposta).empty()) {
                e2.ms = ms_desde(t0); e2.ok = false;
                e2.detalhe = "luna run saiu 0 mas a resposta veio vazia";
                registrar(etapas, e2);
                return falhar(5);
            }
            resposta = aparar(resposta);
            e2.ok = true;
            e2.modelo = o.modelo_texto;
            e2.detalhe = "modelo de linguagem via luna run --out (qualidade depende dos pesos)";
        } else if (o.stub) {
            e2.rota = "stub-template";
            resposta = "[stub de resposta — nenhum modelo de linguagem rodou] "
                       "Pergunta: " + o.pergunta +
                       " Descrição recebida (rota " + e1.rota + "): " + descricao +
                       " Sem modelo, isto não é uma resposta de verdade; só prova o "
                       "encadeamento até o áudio.";
            e2.ok = true;
            e2.detalhe = "template rotulado; não é resposta de modelo";
        } else {
            e2.rota = "nenhuma";
            e2.ms = ms_desde(t0); e2.ok = false;
            e2.detalhe = "sem rota de resposta: passe --modelo-texto (real), --resposta "
                         "(manual), --sem-resposta ou --stub.";
            registrar(etapas, e2);
            return falhar(5);
        }
        e2.ms = ms_desde(t0);
        e2.bytes_saida = resposta.size();
        e2.fnv1a64 = fnv1a64_hex(resposta);
        registrar(etapas, e2);
        escrever_arquivo_texto(juntar(o.dir, "resposta.txt"), resposta + "\n");
        std::printf("[resposta rota=%s]\n%s\n\n", e2.rota.c_str(), resposta.c_str());
    }

    // ---- etapa 3: áudio texto -> WAV ----
    auto t0 = std::chrono::steady_clock::now();
    Etapa e3; e3.nome = "audio";
    std::string arq_texto = juntar(o.dir, "resposta.txt");
    escrever_arquivo_texto(arq_texto, resposta + "\n");
    bool audio_ok = false;
    if (!o.tts_bin.empty()) {
        e3.rota = "tts-externo"; e3.modelo = o.tts_bin;
        ResultadoProcesso rp = executar_sem_shell({o.tts_bin, arq_texto, o.saida},
                                                  o.timeout_seg);
        InfoWav info = validar_wav(o.saida);
        if (rp.iniciou && rp.codigo == 0 && info.valido) {
            audio_ok = true;
            e3.detalhe = "TTS externo '" + o.tts_bin + "' gerou WAV PCM " +
                         std::to_string(info.taxa_hz) + " Hz, " +
                         std::to_string(info.canais) + " canal(is), " +
                         std::to_string(info.duracao_seg) + " s";
            e3.bytes_saida = 44 + info.amostras * 2 * (uint64_t)info.canais;
        } else {
            std::string motivo = !rp.iniciou || rp.codigo != 0
                ? "TTS externo falhou (código " + std::to_string(rp.codigo) + ")" +
                      (rp.motivo.empty() ? "" : ": " + rp.motivo)
                : "TTS externo saiu 0 mas o WAV é inválido: " + info.motivo;
            if (!o.tts_fallback_stub) {
                e3.ms = ms_desde(t0); e3.ok = false; e3.detalhe = motivo +
                    " — sem fallback silencioso (use --tts-fallback-stub se quiser o stub)";
                registrar(etapas, e3);
                return falhar(6);
            }
            std::fprintf(stderr, "[pipeline] %s; caindo para o stub ROTULADO\n",
                         motivo.c_str());
            e3.rota = "stub-tons-fallback";
            e3.detalhe = motivo + "; fallback explícito para stub de tons";
        }
    }
    // Rota padrão integrada (frente C): TTS formante interno, sem modelo.
    // Com --stub (descrição/resposta stub) o áudio continua stub de tons,
    // a menos que --tts-formante peça a voz robótica explicitamente.
    // --stub vale p/ descricao/resposta; se a resposta veio de modelo
    // real ou manual, o audio NAO vira tons so por causa do --stub.
    bool resposta_real = !o.modelo_texto.empty() || !o.resposta_manual.empty() ||
                         o.sem_resposta || direto;
    bool quer_formante = o.tts_bin.empty() && !o.stub_tons &&
                         (o.tts_formante || !o.stub || resposta_real);
    if (!audio_ok && quer_formante) {
        e3.rota = "tts-formante-interno"; e3.modelo = "formante interno (sem modelo)";
        luna::tts::SintetizadorFormante motor;
        auto audio = motor.sintetizar(resposta, luna::tts::OpcoesFala{});
        std::string erro;
        if (!audio.amostras.empty() &&
            luna::tts::escrever_wav(o.saida, audio, &erro)) {
            InfoWav info = validar_wav(o.saida);
            if (info.valido) {
                audio_ok = true;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "TTS formante pt-BR interno (%s, voz robótica, "
                              "sem modelo): PCM16 mono %d Hz, %.2f s, pico %.2f",
                              motor.nome(), info.taxa_hz, info.duracao_seg,
                              info.pico);
                e3.detalhe = buf;
                e3.bytes_saida = 44 + info.amostras * 2;
            } else {
                erro = "WAV do formante inválido: " + info.motivo;
            }
        }
        if (!audio_ok) {
            std::string motivo = "TTS formante interno falhou: " +
                (erro.empty() ? std::string("nada para falar (texto sem letras?)")
                              : erro);
            if (!o.tts_fallback_stub) {
                e3.ms = ms_desde(t0); e3.ok = false; e3.detalhe = motivo +
                    " — sem fallback silencioso (use --tts-fallback-stub se quiser o stub)";
                registrar(etapas, e3);
                return falhar(6);
            }
            std::fprintf(stderr, "[pipeline] %s; caindo para o stub ROTULADO\n",
                         motivo.c_str());
            e3.rota = "stub-tons-fallback";
            e3.detalhe = motivo + "; fallback explícito para stub de tons";
        }
    }
    if (!audio_ok) {
        if (e3.rota.empty()) e3.rota = "stub-tons";
        InfoWav info;
        bool truncado = false;
        std::string motivo;
        if (!escrever_wav_stub_tons(resposta, o.saida, info, truncado, motivo)) {
            e3.ms = ms_desde(t0); e3.ok = false;
            e3.detalhe = "stub de áudio falhou: " + motivo;
            registrar(etapas, e3);
            return falhar(6);
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "tons por palavra (NÃO é voz/fala): PCM16 mono %d Hz, %.2f s, pico %.2f%s",
                      info.taxa_hz, info.duracao_seg, info.pico,
                      truncado ? ", texto TRUNCADO no teto do stub" : "");
        e3.detalhe = (e3.detalhe.empty() ? "" : e3.detalhe + " | ") + buf;
        e3.bytes_saida = 44 + info.amostras * 2;
        audio_ok = true;
    }
    e3.ms = ms_desde(t0);
    e3.ok = audio_ok;
    std::string wav_bytes;
    if (ler_arquivo_texto(o.saida, wav_bytes)) e3.fnv1a64 = fnv1a64_hex(wav_bytes);
    registrar(etapas, e3);
    std::printf("[audio rota=%s] %s\n", e3.rota.c_str(), o.saida.c_str());
    gravar_manifesto(o, etapas, direto ? o.texto_direto : o.pergunta, true);
    return 0;
}

}  // namespace luna_pipeline
