# Headers do onnxruntime (reserva)

Headers oficiais da API C/C++ do onnxruntime **1.32.0** (Microsoft, licença
MIT — ver `LICENSE` nesta pasta), copiados do tarball oficial
`onnxruntime-linux-x64-1.32.0` só como **reserva de compilação**.

Motivo: no Termux, `pkg install onnxruntime` pode entregar só a biblioteca
(ex.: dentro do pacote Python, em
`$PREFIX/lib/python*/site-packages/onnxruntime/capi/`), sem os headers em
`$PREFIX/include`. Sem header, o CMake recusava ligar a voz neural mesmo com
a biblioteca instalada no aparelho.

O CMake prefere sempre os headers do sistema/`ONNXRUNTIME_ROOT`; estes aqui
só entram se nenhum header for encontrado. A biblioteca continua sendo a do
sistema — nenhum binário do onnxruntime vem neste repositório.
