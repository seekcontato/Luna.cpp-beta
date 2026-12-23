# Comandos pro A32 — conversa push-to-talk por frases

Um comando por bloco, pra copiar fácil. Pressupõe: Luna.cpp-beta
clonado e compilado (com onnxruntime, do jeito que o Piper já
funcionou), arquivos `conversa_voz.py` já integrados em
`ferramentas/tempo-real/`, app Termux:API instalado com permissão de
microfone, e fone de ouvido (o alto-falante interno está quebrado).
Nada aqui publica nem apaga nada.

## 1. Pré-requisitos (só se faltar algum)

```bash
pkg install termux-api ffmpeg python
```

## 2. Confere os nomes dos seus modelos

```bash
ls ~/Modelos
```

Ajusta os nomes nos comandos abaixo se forem diferentes
(Whisper `ggml-base-q5_1.bin`, voz `pt_BR-faber-medium.onnx` e o
GGUF de linguagem que você usa no chat).

## 3. Entra na pasta do Luna beta

```bash
cd ~/Luna.cpp-beta
```

Se a pasta tiver outro nome no seu aparelho, usa o nome dela.

## 4. Teste de 1 turno com arquivo (antes do microfone)

Grava 5 segundos de teste:

```bash
termux-microphone-record -f ~/teste-voz.m4a -l 5
```

Fala uma frase curta, tipo "qual é a capital do Brasil?". Depois:

```bash
python3 ferramentas/tempo-real/conversa_voz.py arquivo ~/teste-voz.m4a --modelo-llm ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --modelo-whisper ~/Modelos/ggml-base-q5_1.bin --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx --relatorio ~/relatorio-voz.json
```

Ela transcreve, responde e fala a resposta frase a frase. Os tempos
de cada etapa aparecem na tela — são os números reais do A32 que
faltam pra fechar a estimativa. Manda essa saída de volta.

## 5. Conversa push-to-talk (o uso de verdade)

```bash
python3 ferramentas/tempo-real/conversa_voz.py conversa --modelo-llm ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --modelo-whisper ~/Modelos/ggml-base-q5_1.bin --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx --relatorio ~/relatorio-voz.json
```

Como usar: Enter, fala, Enter pra parar. Ela pensa e responde
falando frase a frase. Enquanto ela fala, Enter interrompe a fala.
Ctrl+C sai. O modelo carrega uma vez só, a conversa mantém o
histórico entre os turnos.

## 6. Se algo falhar, me manda isto

```bash
cat ~/relatorio-voz.json
```

E a mensagem de erro da tela. Erros esperados e honestos: sem
permissão de microfone a gravação não gera arquivo; sem ffmpeg o
m4a não converte; build sem onnxruntime recusa o motor neural
(nunca troca pra voz robô sem avisar — pra aceitar a robô rotulada,
usa `--motor formante`).
