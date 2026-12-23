#pragma once

#include <string>

namespace luna {

// Chave de API do servidor da luna.
//
// A chave em texto puro tem o formato "luna-" + 43 caracteres
// base64url (32 bytes aleatórios seguros, 256 bits de entropia) e
// só existe no momento em que é gerada: quem chama mostra a chave
// uma única vez para o usuário e nunca a grava nem a loga.
//
// Em disco fica SOMENTE o hash SHA-256 da chave (64 caracteres hex),
// no arquivo <dir>/api_key.hash, com permissão 0600 (só o dono lê).
// Se esse arquivo vazar, ele não serve para autenticar: a verificação
// compara o hash da chave apresentada com o hash guardado, em tempo
// constante.
//
// O parâmetro dir é o diretório de estado (normalmente ~/.luna).
// Se dir estiver vazio, usa $HOME/.luna.

// Gera uma chave nova, grava só o hash em <dir>/api_key.hash (0600,
// escrita atômica; cria o diretório se não existir) e devolve a
// chave em texto puro para ser mostrada uma única vez. Gerar de novo
// invalida a chave anterior. Devolve string vazia se não conseguir
// gerar aleatoriedade segura ou gravar o arquivo.
std::string apikey_gerar_e_salvar(const std::string& dir);

// true se a chave apresentada confere com o hash guardado em dir.
// Comparação em tempo constante. false se não houver chave gravada,
// se o arquivo estiver corrompido ou se a chave estiver vazia/errada.
bool apikey_verificar(const std::string& dir, const std::string& chave);

// true se existe uma chave válida gravada em dir (hash bem formado).
bool apikey_existe(const std::string& dir);

// Versão mascarada para exibição/log, ex.: "luna-********a1b2"
// (prefixo + últimos 4 caracteres). Nunca devolve a chave inteira.
// Chave fora do formato luna-... é mascarada por completo;
// chave vazia devolve string vazia.
std::string apikey_mascara(const std::string& chave);

}  // namespace luna
