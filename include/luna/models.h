#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace luna {

struct ModelEntry {
    std::string path;      // caminho completo
    std::string filename;  // só o nome do arquivo (sem diretório)
    uint64_t    size_mb = 0;
    std::string arch;      // lido do header GGUF (leitura rápida, só metadata)
    bool        load_ok = true;  // false = arquivo .gguf inválido/corrompido
};

// Varre um diretório (não recursivo) atrás de arquivos .gguf e lê a
// arquitetura de cada um (leitura rápida: GgufFile::load usa mmap, então
// isso não lê o arquivo inteiro pra disco, só os metadados do início).
std::vector<ModelEntry> discover_models(const std::string& dir);

// Um arquivo .gguf com arquitetura "clip" é um projetor de visão
// (mmproj), não um modelo de linguagem: ele nunca pode ser rodado
// com run/chat/auto/describe -m. O scan continua listando mmproj,
// marcado como projetor — só a RESOLUÇÃO e a ESCOLHA de modelo
// ignoram o mmproj. Arquivo quebrado (arch "?") continua sendo
// candidato a modelo: ele falha depois, com o erro de carga.
bool is_runnable_model(const ModelEntry& m);

// Um GGUF de transcrição (arch whisper/parakeet/... — ver
// luna/transcricao.h) ouve áudio, não gera texto: como o mmproj, ele
// aparece no scan marcado, mas nunca é escolhido como modelo de
// linguagem em run/chat/auto/describe -m. Quem resolve STT por nome
// parcial é o `luna transcrever -m <nome>` (ResolveKind::Stt).
bool is_stt_model(const ModelEntry& m);

// O que a resolução por nome parcial pode devolver:
enum class ResolveKind {
    Runnable,  // só modelos de linguagem (padrão: run/chat/auto/describe -m)
    Mmproj,    // só projetores de visão (describe --mmproj, luna mmproj)
    Stt,       // só modelos de transcrição (transcrever -m <nome-parcial>)
    Any        // qualquer .gguf (listagem/diagnóstico)
};

// Tenta resolver uma "query" do usuário pra um caminho de arquivo real:
//   1. Se já for um caminho existente, devolve ele direto.
//   2. Senão, procura em `search_dirs` por um .gguf cujo nome contenha a
//      query (comparação sem diferenciar maiúsculas/minúsculas).
// Só entram os arquivos do `kind` pedido (padrão: só modelos rodáveis —
// um mmproj nunca resolve como modelo, mesmo que o nome bata nele).
// O mesmo arquivo alcançado por dois caminhos (symlink, bind mount,
// pasta repetida em $LUNA_MODELS_DIR) conta UMA vez: a desduplicação é
// pela identidade do arquivo no disco (dispositivo + inode), não só
// pelo caminho escrito — no Termux, ~/storage/shared/Modelos é um link
// para /storage/emulated/0/Modelos, e sem isso o mesmo .gguf aparecia
// 2x na resolução.
// Se achar exatamente 1, devolve o caminho em `out_path` e retorna true.
// Se achar 0 ou mais de 1, retorna false e preenche `candidates` com o
// que encontrou (vazio = achou nada; >1 = ambíguo, mostra as opções).
bool resolve_model_path(const std::string& query,
                         const std::vector<std::string>& search_dirs,
                         std::string& out_path,
                         std::vector<ModelEntry>& candidates,
                         ResolveKind kind = ResolveKind::Runnable);

// ---- busca de modelos (scan) ----
// Pastas onde o luna procura .gguf por padrão, na ordem:
//   $LUNA_MODELS_DIR (se definida), ./models, ./Modelos, pasta atual,
//   ~/models, ~/Modelos, ~/.luna/models, ~/Download,
//   ~/storage/downloads (Termux), ~/storage/shared/Modelos (Termux),
//   /sdcard/Download, /storage/emulated/0/Download e
//   /storage/emulated/0/Modelos (pasta "Modelos" do Android).
// Pastas que não existem são ignoradas na busca (mas aparecem na
// mensagem de "onde colocar os modelos" do CLI).
std::vector<std::string> default_model_dirs();

// Varre `roots` recursivamente (até `max_depth` níveis abaixo de cada
// raiz; 0 = só a raiz) atrás de .gguf, sem seguir links simbólicos e
// sem entrar em pastas que claramente não guardam modelos (.git,
// node_modules, .cache, Android, DCIM, Pictures, Music...). No máximo
// 1000 arquivos: passado disso, para de varrer e devolve o que achou.
// Arquivos .gguf inválidos/corrompidos entram na lista com load_ok=false
// e arch="?" — aparecem marcados, nunca derrubam a busca.
std::vector<ModelEntry> scan_models(const std::vector<std::string>& roots,
                                    int max_depth = 3);

// Igual a scan_models(default_model_dirs()).
std::vector<ModelEntry> scan_models_default();

// Escolhe um modelo da lista a partir do que o usuário digitou:
//   - número ("1", "2"...) = posição na lista de modelos RODÁVEIS
//     (1 = primeiro); mmproj (arch clip) são ignorados antes de numerar,
//     então o número bate com o que o `run`/`chat`/`auto` mostra na lista
//     de escolha (o `scan` continua listando mmproj, mas a escolha não);
//   - senão, nome parcial (sem diferenciar maiúsculas/minúsculas):
//     exatamente 1 bateu -> devolve o caminho; mais de 1 -> preenche
//     `candidates` e retorna false; nenhum -> retorna false.
//     Nomes parciais também ignoram mmproj: "LFM2.5-VL-450M" resolve
//     para o LLM mesmo com o mmproj do mesmo modelo na lista.
// Retorna true quando resolveu para um único modelo.
bool select_model_by_input(const std::vector<ModelEntry>& models,
                           const std::string& input,
                           std::string& out_path,
                           std::vector<ModelEntry>& candidates);

}
