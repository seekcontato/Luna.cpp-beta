# Projetor universal — primeira fatia

Regra do Sergio: Luna é o projeto/motor; o modelo se apresenta com o próprio
nome. Projetor preso a um modelo só (mmproj específico) é o que ele rejeita:
a Luna deve ler a arquitetura do GGUF, como já lê o modelo, e montar/adaptar
o projetor visual para aquele modelo.

## Verdade honesta (5 frentes + supervisor)

Ler a arquitetura entrega dimensão (n_embd de `token_embd.weight`), família e
template — montar a MLP na medida é trivial e barato (3072→896→896 = 3,56M
params). O que a leitura **não** entrega é o significado: o espaço de
embeddings de cada LLM tem base arbitrária, e sem alinhamento aprendido
(pares imagem–texto, destilação ou transplante de projetor treinado do mesmo
par) o vetor injetado tem a forma certa e sentido nenhum. Projetor universal
sem treino **não enxerga**; fingir o contrário é proibido nesta casa.

Portanto: universal no encanamento (qualquer backend injeta, dimensão
adaptável, arquivo próprio com proveniência), treinado/calibrado por par
encoder+modelo para enxergar. O mmproj existente continua como fallback
nativo compatível e como professor/transplante.

## O que entrou nesta fatia

- `include/luna/projetor_universal.h`: MLP/LN dimensão adaptável
  (d_in do encoder × d_out do modelo), formato `.lproj` v1 com CRC,
  proveniência (encoder/modelo/método), estados de confiança — não treinado
  e calibrado-só-escala **recusam** forward; só destilado/treinado-pares/
  transplantado liberam, com portão ≥32 pares, ≥16 validação, cosseno ≥0,50.
  Treinadores locais: ridge dual fechado (pares) e MLP Adam (destilação),
  calibração estatística de escala (rotulada sem semântica).
- `VisionEncoder::encode_cru()`: features pós pixel-unshuffle sem o projetor
  do mmproj (`feature_dim()` = E·scale²); `encode()` atual = cru + MLP do
  mmproj, comportamento preservado.
- `forward_embd` em Qwen2/Llama e Qwen3 (antes só LFM2/LFM3): injeção de
  embedding visual em qualquer um desses backends. GPT2 fora (soma posição).
- Teste novo `luna_testes_projetor` no CMake.

## Testes medidos na VM

- Projetor: **18/18** (sintéticos rotulados: mecânica, recusa, ridge
  cosseno held-out −0,016→1,000, destilação −0,002→0,906, roundtrip .lproj
  exato, CRC, mismatch recusado). Sintético não prova visão real.
- Visão sinal: **54/54** (regressão).
- Equivalência real Qwen2.5-0.5B: `forward_embd(token_embd[id])` ≡
  `forward(id)`, max|diff logits| = 0,00000000.

## O que falta (decisão/próxima fatia)

1. Ligar na rota: `--projetor auto|mmproj|universal|desligado`, fallback
   mmproj nativo primeiro, rota rotulada, 503 honesto (desenho pronto).
2. Encoder próprio fora do mmproj (hoje os pesos SigLIP2 moram no arquivo
   mmproj; universal de verdade precisa da torre como arquivo próprio).
3. Treinar o primeiro projetor para um alvo (ex. Qwen2.5-0.5B h896) com
   pares imagem–legenda fora do celular e medir held-out com controle
   imagem-embaralhada/sem-imagem antes de chamar de visão. Critério de
   morte pré-registrado: sensibilidade à imagem clara ou conclui-se
   "não enxerga sem treino" e migra para calibração/rota texto.
4. Ligar na rota e treinar o primeiro projetor (itens 1–3) antes de chamar de visão.
