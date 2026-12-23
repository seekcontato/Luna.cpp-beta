#pragma once
// ---------------------------------------------------------------------------
// Frente D — pipeline texto -> imagem -> texto -> áudio (Luna.cpp-beta).
//
// Encadeia, com cada etapa ROTULADA pela rota que a produziu:
//   0) entrada: pergunta (texto) + imagem (arquivo)
//   1) descrição da imagem (texto)
//        rota real : `luna describe -m <modelo-vl> --mmproj <arq> --image <foto>`
//                    (encoder SigLIP2 + projetor LFM2, include/luna/vision.h)
//        rota manual: descrição fornecida por quem chama (--descricao)
//        rota stub : NÃO vê a imagem; só lê o cabeçalho do arquivo
//                    (formato/dimensões) e diz isso no texto. Nunca inventa
//                    conteúdo da foto.
//   2) resposta (texto)
//        rota real : `luna run <modelo> "<prompt>" --out <arq>`
//        rota manual: resposta fornecida (--resposta)
//        rota passagem: a própria descrição vira a resposta (--sem-resposta)
//        rota stub : template rotulado dizendo que nenhum modelo rodou.
//   3) áudio WAV
//        rota formante (padrão integrada): TTS formante pt-BR interno
//                    (luna/tts.h, frente C) — voz robótica, sem modelo.
//        rota externa: binário TTS plugável, chamado SEM shell como
//                    `tts-bin <texto.txt> <saida.wav>`; o WAV dele é validado.
//        rota stub-tons: tons senoidais por palavra. NÃO é voz, NÃO é fala:
//                    só prova o encadeamento até um WAV válido e audível.
//                    É o áudio quando --stub/--stub-tons, ou fallback
//                    explícito (--tts-fallback-stub) de um TTS que falhou.
//
// Sem modelo e sem --stub, o pipeline PARA com erro claro em vez de fingir.
// Subprocessos são executados com fork/exec e argv separado (sem shell):
// pergunta com aspas, $() ou ; chega literal ao luna, sem injeção.
// ---------------------------------------------------------------------------
#include <cstdint>
#include <string>
#include <vector>

namespace luna_pipeline {

// Uma etapa executada (ou que falhou), para o manifesto e para o relatório.
struct Etapa {
    std::string nome;     // "entrada" | "descricao" | "resposta" | "audio"
    std::string rota;     // quem produziu: "luna-describe", "stub-cabecalho", ...
    bool ok = false;
    double ms = 0.0;
    std::string detalhe;  // pt-BR, honesto sobre limites
    uint64_t bytes_saida = 0;
    std::string fnv1a64;  // hash não-criptográfico da saída (hex), "" se não há
    std::string modelo;   // modelo/binário que rodou nesta etapa ("" = nenhum)
};

struct CabecalhoImagem {
    bool existe = false;
    uint64_t bytes = 0;
    std::string formato = "desconhecido";  // PPM/PNG/JPEG/BMP/WebP/desconhecido
    int largura = 0, altura = 0;           // 0 = não deu pra ler do cabeçalho
    // Aviso pt-BR quando a visao nao decodifica (JPEG progressivo, WebP,
    // corrompido): avisar na entrada, nao depois de carregar o modelo.
    std::string aviso;
};

// Só o cabeçalho (não decodifica pixels, não descreve conteúdo).
CabecalhoImagem ler_cabecalho_imagem(const std::string& caminho);

struct ResultadoProcesso {
    bool iniciou = false;   // fork/exec funcionou
    int codigo = -1;        // código de saída (128+sinal se morreu por sinal)
    bool timeout = false;
    std::string saida;      // stdout capturado
    std::string erro;       // stderr capturado
    std::string motivo;     // pt-BR quando nem iniciou / deu timeout
};

// Executa argv[0] com argv separados, SEM shell, capturando stdout/stderr.
// timeout_seg <= 0 = sem limite. Em timeout, mata o processo (SIGKILL).
ResultadoProcesso executar_sem_shell(const std::vector<std::string>& argv,
                                     int timeout_seg);

// O `luna describe` atual imprime, no stdout, o relatório do mmproj, a linha
// "imagem: ..." e a linha "visao: N tokens de imagem em ..." ANTES do texto
// gerado (src/main.cpp, cmd_describe). A descrição é o que vem depois dessa
// linha. Sem a linha, devolve "" (o chamador trata como falha de contrato,
// não como descrição vazia silenciosa).
std::string extrair_descricao_describe(const std::string& stdout_describe);

// WAV PCM16 mono. validar_wav lê RIFF/fmt/data e devolve os fatos medidos.
struct InfoWav {
    bool valido = false;
    int canais = 0, taxa_hz = 0, bits = 0;
    uint64_t amostras = 0;      // por canal
    double duracao_seg = 0.0;
    double pico = 0.0;          // 0..1
    std::string motivo;         // pt-BR quando inválido
};
InfoWav validar_wav(const std::string& caminho);

// Stub de áudio: um tom por palavra (altura/duração derivadas da palavra),
// pausa maior em pontuação. Rotulado como stub em todo lugar; não é TTS.
// Devolve false com motivo em pt-BR. `truncado` = texto cortado no teto.
bool escrever_wav_stub_tons(const std::string& texto, const std::string& caminho,
                            InfoWav& info, bool& truncado, std::string& motivo);

std::string fnv1a64_hex(const std::string& dados);
std::string json_escapar(const std::string& s);
bool ler_arquivo_texto(const std::string& caminho, std::string& out);
bool escrever_arquivo_texto(const std::string& caminho, const std::string& dados);
std::string aparar(const std::string& s);  // trim de espaços/quebras nas pontas

// CLI `luna pipeline ...` (src/pipeline_cli.cpp). argc/argv do processo
// inteiro: argv[1] == "pipeline". Por padrão chama o próprio binário
// (argv[0]) nos subprocessos describe/run; --luna troca o caminho.
int cmd_pipeline(int argc, char** argv);

}  // namespace luna_pipeline
