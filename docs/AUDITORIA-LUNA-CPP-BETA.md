# Auditoria estática do Luna.cpp-beta

**Conclusão:** o projeto já lê GGUF para arquiteturas implementadas, mas não oferece suporte genérico a pesos `.bin` ou `.pt` em runtime. Antes de ampliar formatos ou remover código, é necessário corrigir uma leitura potencialmente fora dos limites no decoder de imagens e validar os riscos de exposição do servidor.

Auditoria estática do checkout `5e57914` (`main`), em 26 de dezembro de 2026. A inspeção inicial não alterou arquivos nem executou build/testes. Depois da auditoria, a correção prioritária e um teste regressivo foram aplicados em branch de trabalho e passaram pela suíte unitária com ASan/UBSan.

## Fatos verificados

- O parser em `src/gguf.cpp` trata GGUF v2/v3. A execução depende de um backend compatível registrado em `src/factory.cpp`; aceitar o container não significa executar qualquer arquitetura ou tensor armazenado nele. [1] [2]
- O caminho de Whisper carrega um layout legacy com magic `ggml` a partir de `.bin`. A detecção também reconhece `ggmf`, mas o parser de Whisper não carrega esse layout. Portanto, “`.bin`” não identifica suporte genérico a modelos LLM. [3]
- Não há loader C++ runtime para `.pt`/`.pth`. `tools/exportar_minigpt_para_gguf.py` é um conversor offline limitado a um checkpoint MiniGPT específico e exporta GGUF F32. [4]
- O projeto usa C++20/CMake e pode ser compilado no Termux. Não é um aplicativo Android Gradle/NDK. O servidor embutido fornece uma interface web. [5] [6]
- O CMake define seis executáveis de teste quando `LUNA_BUILD_TESTS=ON`, mas não registra testes com CTest. Alguns testes usam caminhos fixos em `/tmp` e operações de remoção; devem rodar em ambiente isolado. [5] [7]
- A documentação contém afirmações inconsistentes ou desatualizadas sobre visão, quantização, lote de prefill e testes. `shaders/gemm.comp` é apenas um candidato a remoção até que suas referências sejam verificadas. [8] [9]

## Riscos condicionais

- **Decoder de imagem — corrigido nesta tarefa:** na versão auditada, `decode_image` aceitava arquivos com três bytes e lia `bytes[3]` ao testar PNG. A detecção agora compara a assinatura completa de oito bytes após conferir o tamanho. Um teste regressivo com prefixo truncado de três bytes passou sem alerta de ASan/UBSan. [10]
- **Servidor HTTP exposto à rede:** o servidor pode bindar em `0.0.0.0` sem chave. Algumas rotas `/v1/*` não validam `Host`/`Origin` nessa condição, e uma rota legada aceita `Origin` ausente. Há risco potencial de DNS rebinding, mas ele não foi demonstrado dinamicamente. O servidor também não usa TLS. [11]
- **ARM32:** `src/simd.cpp` usa intrínsecos NEON cuja compatibilidade com ARM32 é incerta. A hipótese veio de inspeção estática, sem compilação ARM32. [12]
- **Backend LFM3:** o backend assume nomes, metadados e layout de tensores sem validação com um GGUF real representativo. O backend Qwen2 tem uma validação descrita como não estrita. [13] [14]
- **PNG:** além da leitura fora dos limites, faltam limites agregados e testes suficientes para tamanho de entrada, quantidade de pixels, expansão de dados e índices de PLTE. [10]

## Verificações pendentes

1. **Concluído:** a detecção PNG exige a assinatura completa e há teste para arquivo de três bytes.
2. **Concluído para `luna_testes`:** build e suíte unitária foram executados em `/tmp/luna-cpp-beta-audit-build` com ASan/UBSan. O processo terminou com código 0 e exibiu “todos os testes passaram”. Os outros alvos de teste ainda não foram executados.
3. Testar limites e entradas malformadas de PNG, inclusive dados expandidos e PLTE.
4. Testar o servidor com Host/Origin ausentes ou divergentes, framing HTTP e configurações com e sem chave, em ambiente local controlado.
5. Compilar separadamente para Termux ARM64. Confirmar se ARM32 é requisito; se for, compilar e testar essa arquitetura antes de declarar suporte.
6. Validar LFM3 com arquivos GGUF reais e testar rejeição de metadados/tensores incompatíveis.
7. Atualizar a documentação contraditória e registrar os testes em CTest sem remover interfaces existentes.
8. Conferir referências a `shaders/gemm.comp` antes de qualquer exclusão. Não remover backends, quantizadores, parser, fixtures ou conversores sem substituto e testes de regressão.

## Requisitos futuros registrados

- A visualização deve ser opcional, com um controle para alternar entre a mansão e um ambiente cósmico tridimensional. A navegação desejada inclui escalas como galáxia, sistema solar e planeta, com zoom entre elas. A IA poderá propor ou criar elementos do ambiente. Nada disso foi implementado nesta auditoria.
- O diagnóstico do telefone deve informar temperatura e bateria quando o sistema disponibilizar esses dados. Deve alertar a pessoa e permitir pausar ou descarregar o modelo ao atingir limites configurados. O suporte de telemetria no Termux pode variar. A proteção térmica e energética continua sob responsabilidade do Android; o aplicativo não deve alegar consciência nem tentar desligar o telefone.
- Para suporte a `.bin`, falta especificar um formato concreto além do Whisper legacy já existente. Para `.pt`/`.pth`, falta decidir entre conversão offline de modelos delimitados e execução direta. A extensão, sozinha, não define uma implementação segura ou interoperável.

## Referências

[1]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/gguf.cpp "Parser GGUF"
[2]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/factory.cpp "Registro de backends"
[3]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/whisper.cpp "Parser e runtime Whisper"
[4]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/tools/exportar_minigpt_para_gguf.py "Conversor MiniGPT para GGUF"
[5]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/CMakeLists.txt "Configuração CMake"
[6]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/httpserver.cpp "Servidor HTTP e interface web"
[7]: https://github.com/seekcontato/Luna.cpp-beta/tree/5e57914/tests "Testes do projeto"
[8]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/README.md "README do projeto"
[9]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/docs/GUIA-TERMUX.md "Guia Termux"
[10]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/vision.cpp#L452-L458 "Detecção de formato de imagem"
[11]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/httpserver.cpp "Validação e configuração HTTP"
[12]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/simd.cpp "Implementações SIMD"
[13]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/src/backends/lfm3/lfm3_backend.cpp "Backend LFM3"
[14]: https://github.com/seekcontato/Luna.cpp-beta/blob/5e57914/include/luna/qwen2.h "Validação Qwen2"
