# Luna beta — guia do usuário no Termux (Galaxy A32)

Guia simples e completo da Luna beta: instalar, compilar, baixar os
modelos, conversar, transcrever voz, falar com voz neural, usar o
agente, o pipeline de imagem e o servidor/API.

**Como usar este guia:** copie **um comando por bloco**, cole no Termux,
aperte Enter e espere terminar antes de colar o próximo. Se um passo der
erro, pare aí e copie a mensagem de erro inteira — não continue com os
comandos seguintes.

## O que a Luna beta faz — e o que ainda não faz

Faz, medido/testado:

- **Conversa** com modelo de texto `.gguf` pequeno, 100% no celular,
  sem internet (famílias qwen2/qwen2.5, qwen3, lfm2, lfm3, llama, gpt2).
- **Transcreve** voz em português de um arquivo WAV, com o Whisper
  base multilíngue (funcionando no A32).
- **Fala** com voz neural em português (Piper `pt_BR-faber-medium`,
  funcionando no A32) e também com a voz formante interna, sem baixar
  nada (robótica).
- **Agente** local que lê uma pasta dedicada sua (listar, ler, buscar,
  hora, notas) — só leitura, e escrita de nota só com a sua aprovação.
- **Pipeline de imagem**: foto → descrição → resposta → áudio WAV.
- **Servidor web/API**: chat no navegador e API estilo OpenAI
  (`/v1/chat/completions`) na rede local.

Ainda **não** faz (não prometa isso pra ninguém):

- **Conversa por voz em tempo real** (falar e ela responder na hora,
  como ligação) ainda não existe. Hoje é por arquivo: grava o WAV,
  transcreve, conversa por texto, gera o WAV da resposta.
- O **modelo pequeno de 0.5B erra ferramenta no agente** às vezes
  (já escolheu `listar` em vez de `ler`). A ferramenta em si é segura
  e testada; quem chama é o gargalo. Modelo maior deve chamar melhor.
- A GPU do A32 (Mali-G52) **perde pra CPU** neste aparelho. Use CPU,
  que é o padrão. Não precisa compilar com Vulkan.
- A conversa vive **só na memória**: fechou o programa, apagou.
  Não há memória de longo prazo nesta versão.

Antes de começar: celular carregando (compilar e rodar modelo gasta
bateria), feche apps pesados pra sobrar RAM.

---

## 1. Instalar as ferramentas no Termux

Atualiza a lista de pacotes:

```
pkg update
```

Atualiza os pacotes já instalados (se perguntar, responda `y` e Enter):

```
pkg upgrade
```

Instala compilador e ferramentas (o Termux usa **Clang**, é o certo aqui):

```
pkg install cmake clang make git curl
```

Confere se o CMake instalou (tem que mostrar a versão, sem erro):

```
cmake --version
```

Libera o acesso às pastas do celular (só na primeira vez; aceite a
permissão que o Android pedir):

```
termux-setup-storage
```

Confere se a pasta de downloads apareceu:

```
ls ~/storage/downloads
```

---

## 2. Baixar (ou atualizar) o código da Luna beta

Se você **ainda não tem** a pasta da beta no celular, baixe assim:

```
git clone https://github.com/seekcontato/Luna.cpp-beta.git ~/Luna.cpp-beta
```

Entre na pasta (maiúscula e minúscula importam):

```
cd ~/Luna.cpp-beta
```

Se você **já tem** a pasta, só atualize (depois de entrar nela com o
comando acima):

```
git pull
```

> Se a sua pasta tiver outro nome, veja com `ls ~` e entre com o nome
> exato que aparecer. Todos os comandos abaixo assumem que você está
> dentro da pasta da Luna beta.

---

## 3. Compilar

### 3.1 Compilação normal (conversa, transcrição, agente, serve, pipeline)

Configura a compilação:

```
cmake -B build -DCMAKE_BUILD_TYPE=Release
```

Compila (demora alguns minutos na primeira vez; o celular esquenta,
é normal):

```
cmake --build build -j4
```

Confere se o programa nasceu:

```
./build/luna --version
```

Ele responde `luna-lite 1.8.5` — é assim mesmo: a beta é a estável
1.8.5 mais as novidades, e o número da versão ainda não foi trocado.

Ver todos os comandos e opções:

```
./build/luna --help
```

### 3.2 Compilação com voz neural (Piper)

A voz neural precisa de uma biblioteca extra, o **onnxruntime**.
Instala ela:

```
pkg install onnxruntime
```

Reconfigura a compilação ligando a voz neural:

```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_TTS_ONNXRUNTIME=ON
```

Compila de novo:

```
cmake --build build -j4
```

Pronto: esse mesmo binário faz tudo (conversa, transcrição, agente,
serve, pipeline **e** voz neural). Sem essa flag, tudo funciona igual,
menos a voz neural — o comando `falar --motor neural` recusa com o
motivo, sem inventar áudio.

> Se o CMake reclamar que não achou o onnxruntime, veja o erro comum
> nº 3 no fim do guia.

---

## 4. Baixar os modelos

Cria a pasta de modelos (uma vez só):

```
mkdir -p ~/Modelos
```

São três modelos, um pra cada coisa. Baixe só os que for usar.

| Pra quê | Modelo | Tamanho |
|---|---|---|
| Conversar (texto) | Qwen2.5-0.5B-Instruct Q4_K_M (`.gguf`) | 379,4 MB |
| Transcrever voz | Whisper base multilíngue q5_1 (`.bin`) | 56,9 MiB |
| Falar (voz neural) | Piper `pt_BR-faber-medium` (`.onnx` + `.onnx.json`) | 60,3 MiB + arquivo pequeno |

### 4.1 Modelo de texto (conversar)

Baixa o Qwen2.5-0.5B (fonte: Hugging Face, `bartowski/Qwen2.5-0.5B-Instruct-GGUF`):

```
curl -L --fail -o ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
```

Confere o tamanho (tem que dar perto de 379 MB):

```
ls -lh ~/Modelos
```

Confere se o arquivo veio inteiro (o código tem que ser
`6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`):

```
sha256sum ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
```

### 4.2 Modelo de transcrição (Whisper)

Baixa o Whisper base multilíngue (fonte oficial do whisper.cpp no
Hugging Face). **Não** baixe versão `.en` (só inglês) nem GGUF de
terceiros — a Luna lê o `.bin` oficial e recusa o resto com o motivo:

```
curl -L --fail -o ~/Modelos/ggml-base-q5_1.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin
```

Confere se veio inteiro (o código tem que ser
`422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898`):

```
sha256sum ~/Modelos/ggml-base-q5_1.bin
```

### 4.3 Voz neural (Piper)

Baixa a voz (fonte oficial das vozes Piper no Hugging Face, licença
CC0). São **dois** arquivos, e os dois precisam ficar na mesma pasta:

```
curl -L --fail -o ~/Modelos/pt_BR-faber-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx
```

```
curl -L --fail -o ~/Modelos/pt_BR-faber-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx.json
```

Confere os três modelos na pasta:

```
ls -lh ~/Modelos
```

---

## 5. Conversar

Procura os modelos que a Luna enxerga no celular (só arquivos `.gguf`,
só nas pastas de modelo — ela não varre o celular inteiro):

```
./build/luna scan
```

Uma pergunta, uma resposta (pode usar só um pedaço do nome do modelo):

```
./build/luna run qwen2.5 "explica o que é recursão em uma frase"
```

Conversa contínua, com histórico (sai com `/exit`):

```
./build/luna chat -m qwen2.5
```

Dentro do chat: `/exit` sai, `/clear` apaga a conversa, `/temp 0.9`
muda a criatividade, `/max 100` limita o tamanho da resposta,
`/quem` mostra a ficha do modelo, `/help` lista tudo.

Sem saber o nome do modelo, deixe ela listar e escolha pelo número:

```
./build/luna chat
```

Conferir se um modelo é compatível antes de rodar (também mostra a
RAM livre do aparelho):

```
./build/luna inspect qwen2.5
```

Validar o arquivo inteiro (arquitetura, tokenizer em português,
quantização):

```
./build/luna validate ~/Modelos/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
```

Medir a velocidade no seu aparelho:

```
./build/luna bench qwen2.5
```

Dica de velocidade: em celular, usar todos os núcleos pode ficar mais
lento (núcleo rápido esperando o lento, e calor). O padrão já é 4.
Pra testar outro número, rode o bench assim e compare:

```
LUNA_THREADS=2 ./build/luna bench qwen2.5
```

Limites honestos da conversa: modelo de 0.5B é pequeno — responde em
português e ajuda no básico, mas erra fato, conta e raciocínio longo.
Modelo maior responde melhor, mas demora mais e usa mais RAM; no A32,
prefira os pequenos (0.5B–1.5B em Q4_K_M).

---

## 6. Transcrever voz (áudio → texto)

A Luna transcreve arquivo **WAV**. MP3/OGG/M4A ela recusa — converta
antes (passo abaixo).

Confere se o modelo Whisper está bom:

```
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin --inspecionar
```

Transcreve um WAV em português (troque o caminho pelo seu áudio):

```
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin ~/storage/downloads/audio.wav --idioma pt
```

Só o texto, sem os tempos:

```
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin ~/storage/downloads/audio.wav --idioma pt --sem-tempos
```

Se o seu áudio não for WAV (gravador do celular costuma gerar `.m4a`),
instala o conversor uma vez:

```
pkg install ffmpeg
```

E converte pra WAV mono 16 kHz (o formato que o Whisper gosta):

```
ffmpeg -i ~/storage/downloads/audio.m4a -ar 16000 -ac 1 ~/storage/downloads/audio.wav
```

Limites honestos da transcrição:

- O modelo **base** é pequeno: português funciona, mas erra mais que
  modelos maiores em áudio difícil, com ruído ou várias pessoas.
- Silêncio ou ruído pode virar `[MÚSICA DE FUNDO]` — é alucinação
  conhecida do Whisper, não é a Luna inventando.
- Demora: transcrever leva um tempo (não é instantâneo nem tempo real).

---

## 7. Falar (texto → áudio)

### 7.1 Voz neural (a boa)

Precisa da compilação com `-DLUNA_TTS_ONNXRUNTIME=ON` (seção 3.2) e
da voz baixada (seção 4.3). Gera o áudio:

```
./build/luna falar --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx "Hoje está fazendo um dia muito bonito." neural.wav
```

A saída mostra a rota usada (`rota piper-vits-onnx`) — é assim que
você sabe que foi a voz neural de verdade.

Pra ouvir, precisa do app **Termux:API** instalado no celular e do
pacote dele no Termux (uma vez só):

```
pkg install termux-api
```

Toca o áudio:

```
termux-media-player play neural.wav
```

Limites honestos da voz neural: ela é inteligível e soa como fala,
mas erra algumas palavras difíceis e nomes próprios (o nome "Sergio",
por exemplo, sai estranho). Texto muito longo de uma vez pode sair
pior — prefira frases curtas.

### 7.2 Voz formante (sem baixar nada, robótica)

Sem modelo nenhum, a Luna já fala com a voz interna dela:

```
./build/luna falar "Olá, eu sou a Luna." ola.wav
```

```
termux-media-player play ola.wav
```

Essa voz é **robótica e ruidosa** (família do eSpeak). Serve pra
testar e pra emergência, não é a voz bonita. Se você ouvir chiado e
voz de robô, não é defeito: é essa rota. A rota boa é a neural (7.1).

---

## 8. Agente (a Luna lê uma pasta sua)

O agente deixa o modelo usar ferramentas **só de leitura** numa pasta
dedicada: listar arquivos, ler arquivo, buscar palavra, ver a hora e
ler notas. Sem shell, sem internet, sem apagar nada. Ele **não sai
da pasta** que você apontar.

Cria a pasta dedicada do agente (uma vez só):

```
mkdir -p ~/luna-agente
```

> Use sempre uma pasta dedicada assim. **Não** aponte o agente pra
> sua casa inteira (`~`) nem pra raiz (`/` — ela recusa). Arquivo
> oculto/sensível (`.ssh`, `.env`, senha, token) ela nem lista.

Testa a ferramenta sem modelo (rápido, pra ver se a pasta está certa):

```
./build/luna ferramenta listar --pasta ~/luna-agente
```

```
./build/luna ferramenta hora --pasta ~/luna-agente
```

Agora o agente de verdade, com o modelo:

```
./build/luna agente -m qwen2.5 --pasta ~/luna-agente "quais arquivos tem aqui?"
```

### Notas com a sua aprovação

O agente pode guardar notas em `luna-notas.txt` dentro da pasta, mas
**só grava se você aprovar na tela**: ele mostra a proposta exata e
pergunta `Aprovar? [s/N]`. Só `s` ou `sim` grava; Enter, `n` ou
qualquer outra coisa recusa e nada toca o disco.

Testa sem modelo:

```
./build/luna ferramenta lembrar "meu gato se chama Breg" --pasta ~/luna-agente
```

```
./build/luna ferramenta notas --pasta ~/luna-agente
```

```
./build/luna ferramenta esquecer Breg --pasta ~/luna-agente
```

Limite honesto: com o modelo de 0.5B o agente **erra a ferramenta
às vezes** e a resposta final pode ser fraca. A parte segura (não sair
da pasta, não escrever sem aprovação) funciona; o acerto depende do
tamanho do modelo.

---

## 9. Pipeline de imagem (foto → descrição → resposta → áudio)

O pipeline junta tudo: descreve a foto com modelo de visão, responde
a pergunta e gera o áudio da resposta, mostrando a rota de cada etapa
(e gravando um `manifesto.json` com o que foi feito).

Pra rota real precisa do **par de visão**: modelo VL + projetor
`mmproj` do mesmo modelo. O par leve pro A32 é o **LFM2.5-VL-450M**
(218 MB) + **mmproj-LFM2.5-VL-450m** (98 MB). Modelo VL sem o mmproj
certo roda só texto e não vê a foto.

Roda o pipeline (troque os caminhos pelos seus):

```
./build/luna pipeline --imagem ~/storage/downloads/foto.jpg "o que tem na foto?" --modelo-vl ~/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf --mmproj ~/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf
```

Só descrever a foto, sem pipeline:

```
./build/luna describe -m LFM2.5-VL-450M --mmproj ~/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf --image ~/storage/downloads/foto.jpg "descreva a imagem em português"
```

Só texto → áudio pelo pipeline (sem foto):

```
./build/luna pipeline --texto-direto "bom dia" --saida bom-dia.wav
```

Limites honestos do pipeline:

- O áudio do pipeline hoje é a **voz formante** (robótica). A voz
  neural ainda não entrou no pipeline — pra voz boa, pegue o texto da
  resposta e use o `falar --motor neural` da seção 7.1.
- Foto precisa ser PNG, JPEG comum (o da câmera), PPM ou BMP.
  JPEG progressivo é recusado.
- Sem modelo e sem `--stub`, ele para com erro claro em vez de fingir
  que viu a foto. O `--stub` só testa o encanamento (não vê a foto,
  o áudio é tom, não é voz).

---

## 10. Servidor web e API (serve)

Sobe o chat no navegador (roda na CPU, no próprio celular):

```
./build/luna serve -m qwen2.5 --port 8080
```

Abre no navegador do celular: `http://localhost:8080`

De outro aparelho na mesma rede Wi-Fi também abre, usando o IP do
celular no lugar de `localhost` (ex.: `http://192.168.0.10:8080`).

> ⚠️ **Sem senha por padrão**: qualquer pessoa na mesma rede local pode
> abrir a página e usar o modelo. Só rode em rede que você confia.
> Nunca abra isso pra internet (sem port-forward).

Para parar o servidor: `Ctrl+C` no Termux.

### API estilo OpenAI

O mesmo servidor responde a API compatível com a da OpenAI, pra ligar
outro programa nela. Lista os modelos:

```
curl -s http://localhost:8080/v1/models
```

Manda uma conversa (rode num **outro** Termux/sessão, com o servidor
rodando na primeira):

```
curl -s http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"","messages":[{"role":"user","content":"oi"}]}'
```

### Agente pela rede (só leitura, com chave)

O agente por rede vem **desligado**. Pra ligar, ele exige uma chave
sua e a pasta dedicada — sem chave, ele recusa subir. Define a chave
(troque por uma frase longa só sua):

```
export LUNA_SERVE_API_KEY=troque-esta-chave-longa
```

Sobe o servidor com o agente de leitura:

```
./build/luna serve -m qwen2.5 --agente --pasta ~/luna-agente
```

Com o agente ligado, ele só aceita conexão do próprio celular
(`127.0.0.1`) por padrão — é de propósito. Pela rede ele continua
**só leitura**: `lembrar`/`esquecer` são recusados, porque quem pede
pela rede não pode se aprovar.

Limites honestos do serve: um pedido de geração por vez, sem TLS
(HTTPS), sem vários usuários. Chave e conteúdo trafegam em claro na
rede local — por isso só rede confiável, nunca internet.

---

## 11. Erros comuns (já vistos de verdade) e solução

### 1. "Não achei o modelo" — arquivo em Downloads com nome trocado

Anexo baixado pelo chat/navegador cai em **Downloads renomeado** pro
nome de exibição (ex.: `Modelo Multimodal v0.zip`,
`ggml-base-q5_1 (1).bin`), não com o nome que o comando espera.

Veja o nome real que está lá:

```
ls ~/storage/downloads
```

E mova/renomeie pro lugar certo, com o nome exato (ajuste o nome da
esquerda pro que apareceu na lista; aspas por causa dos espaços):

```
mv ~/storage/downloads/"ggml-base-q5_1 (1).bin" ~/Modelos/ggml-base-q5_1.bin
```

Vale pra qualquer modelo: o comando só acha o arquivo se o caminho e
o nome baterem. Pra modelo de texto, o `./build/luna scan` mostra o
que ela enxerga e com que nome.

### 2. Voz ruidosa, de robô, chiando — é a formante, não a neural

Se a voz saiu robótica, você ouviu a **voz formante** (o padrão sem
flags). Ela é assim mesmo — e é tão robótica que o próprio Whisper
ouve ela como `[Música]`, não como fala.

Pra voz boa, confira as três coisas: compilou com
`-DLUNA_TTS_ONNXRUNTIME=ON` (seção 3.2), baixou os **dois** arquivos
da voz (seção 4.3) e chamou com `--motor neural --modelo-tts`
(seção 7.1). A saída tem que mostrar `rota piper-vits-onnx`. Se
mostrar `rota formante-ptbr`, caiu na robótica.

### 3. CMake não acha o onnxruntime

Erro típico ao configurar com a voz neural: o CMake diz que não achou
a biblioteca do onnxruntime. Quase sempre é porque o pacote não foi
instalado ainda. Instala e reconfigura:

```
pkg install onnxruntime
```

```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_TTS_ONNXRUNTIME=ON
```

Se mesmo assim não achar, veja onde a biblioteca está:

```
find $PREFIX -name "libonnxruntime*" 2>/dev/null
```

Se não aparecer nada, o pacote não instalou — repita o
`pkg install onnxruntime` e leia o erro dele. (A Luna já procura nos
lugares esquisitos do Termux, inclusive dentro do Python, e traz os
headers embutidos; o que ela não faz é inventar a biblioteca.)

### 4. Erro de compilação que só acontece no celular (Clang × GCC)

Já aconteceu: código que compilava no PC com GCC **quebrou no Termux
com Clang** (ex.: `src/agente.cpp`, erro ao ligar referência a valor
temporário). O Clang do Termux é mais rigoroso em alguns pontos.

Solução: **não tente consertar na mão**. Atualize o código e
recompile — a correção vai no repositório:

```
git pull
```

```
cmake --build build -j4
```

Se o erro continuar depois do `git pull`, copie a mensagem inteira
(arquivo, linha e o texto do erro) e mande na conversa. É esse texto
que permite corrigir.

O contrário também existe: no PC com GCC, o caminho rápido `dotprod`
pode reclamar de `target specific option mismatch`. No Termux/Clang
isso funciona; é problema só de compilar fora do celular.

### 5. Transcrição recusa o modelo ou o áudio

- **GGUF de Whisper de terceiros**: recusado de propósito (layout não
  padronizado). Use o `.bin` oficial da seção 4.2.
- **Áudio MP3/OGG/M4A**: recusado. Converta pra WAV com o `ffmpeg`
  (seção 6).
- **Saiu `[MÚSICA DE FUNDO]`**: silêncio/ruído/voz robótica. Grave
  fala de verdade, perto do microfone, e tente de novo.

### 6. O agente escolheu a ferramenta errada

Com o 0.5B isso acontece (limite conhecido, seção 8). Não é defeito
da sua pasta. Pra conferir a ferramenta sem o modelo no meio, use
`./build/luna ferramenta listar --pasta ~/luna-agente`. Modelo de
texto maior tende a acertar mais.

### 7. Lento demais ou travando

- Feche outros apps (RAM) e deixe no carregador (calor derruba a
  velocidade).
- Modelo grande demais pro A32 fica lento ou nem cabe. Prefira
  0.5B–1.5B em Q4_K_M; o `inspect` mostra a RAM livre antes de rodar.
- Teste `LUNA_THREADS=2` ou `3` no `bench` (seção 5) — às vezes menos
  núcleos é mais rápido neste aparelho.
- Não ligue a GPU esperando milagre: no Mali-G52 ela perde pra CPU.

### 8. O servidor não abre / "endereço já em uso"

Provavelmente já tem um `serve` rodando numa outra sessão do Termux.
Pare ele com `Ctrl+C` na sessão dele, ou suba em outra porta:

```
./build/luna serve -m qwen2.5 --port 8081
```

E abra `http://localhost:8081` no navegador.

---

## 12. Resumo de bolso

Conversar:

```
./build/luna chat -m qwen2.5
```

Transcrever:

```
./build/luna transcrever -m ~/Modelos/ggml-base-q5_1.bin ~/storage/downloads/audio.wav --idioma pt
```

Falar com voz neural:

```
./build/luna falar --motor neural --modelo-tts ~/Modelos/pt_BR-faber-medium.onnx "Olá, eu sou a Luna." ola.wav
```

Ouvir:

```
termux-media-player play ola.wav
```

Agente na pasta dedicada:

```
./build/luna agente -m qwen2.5 --pasta ~/luna-agente "quais arquivos tem aqui?"
```

Servidor no navegador:

```
./build/luna serve -m qwen2.5 --port 8080
```

Atualizar tudo (código novo) e recompilar com voz neural:

```
git pull
```

```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_TTS_ONNXRUNTIME=ON
```

```
cmake --build build -j4
```
