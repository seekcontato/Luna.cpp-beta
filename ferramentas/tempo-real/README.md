# Tempo real de voz — FERRAMENTA EXPERIMENTAL (não é tempo real fluido)

Protótipo do coordenador de voz por frases (VAD, cortador de frases,
fila TTS com barge-in por época). **Não** é conversa fluida tipo
ligação: hoje o Luna responde por arquivo e o Whisper base leva
segundos por frase; a estimativa honesta até o 1º áudio no A32 é de
~5 a 15 segundos depois de parar de falar (não medido no aparelho).

- `coordenador.py` — protótipo (Python, só biblioteca padrão). Sem
  comando real configurado usa **mock declarado** (`"rota": "mock"`
  no JSON); mock nunca passa por modelo.
- `testes.py` — testes da lógica (VAD/frases/fila/barge-in).
- `COMANDOS-A32.md` — comandos um por bloco pra medir captura e
  latência no Galaxy A32 antes de qualquer promessa.

Microfone real não está ligado aqui: captura contínua no Termux
(PulseAudio) é hipótese a verificar no aparelho; push-to-talk por
arquivo é o caminho viável hoje.
