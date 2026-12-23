// Testes unitários da lógica pura do cliente de ligação (VAD, fila de
// fala, divisor de frases, WAV/reamostragem). Rodar: node --test testes-ligacao.js
// Não testam navegador/microfone/Piper de verdade — isso é teste no A32.
'use strict';
const test = require('node:test');
const assert = require('node:assert');
const L = require('./ligacao.js');

// Alimenta o VAD com quadros de 20 ms no nível dado, por durMs.
function alimentar(vad, nivel, durMs) {
  const eventos = [];
  for (let t = 0; t < durMs; t += 20) eventos.push(...vad.feedFrame(nivel, 20));
  return eventos;
}

test('VAD: silêncio não dispara e fala fecha após ~700 ms de silêncio', () => {
  const vad = new L.Vad({ endpointMs: 700 });
  assert.deepStrictEqual(alimentar(vad, 0.002, 1000), []);
  const inicio = alimentar(vad, 0.08, 1000);
  assert.strictEqual(inicio.length, 1);
  assert.strictEqual(inicio[0].tipo, 'inicio');
  // 680 ms de silêncio ainda não fecha; aos 700 fecha.
  assert.deepStrictEqual(alimentar(vad, 0.002, 680), []);
  const fim = alimentar(vad, 0.002, 20);
  assert.strictEqual(fim.length, 1);
  assert.strictEqual(fim[0].tipo, 'fim');
  assert.strictEqual(fim[0].motivo, 'silencio');
  assert.ok(fim[0].falaMs >= 900 && fim[0].falaMs <= 1100, 'falaMs=' + fim[0].falaMs);
});

test('VAD: histerese — nível entre limiares não encerra a fala', () => {
  const vad = new L.Vad({ endpointMs: 700 });
  alimentar(vad, 0.002, 500);               // piso de ruído baixo
  alimentar(vad, 0.08, 500);                // entra em fala
  const lim = vad.limiares();
  const meio = (lim.entrada + lim.saida) / 2;
  assert.ok(meio < lim.entrada && meio > lim.saida);
  // 2 s nesse nível intermediário: nem fecha (acima da saída)...
  assert.deepStrictEqual(alimentar(vad, meio, 2000), []);
  // ...e em silêncio esse mesmo nível não abre fala nova.
  alimentar(vad, 0.001, 700);               // fecha
  assert.deepStrictEqual(alimentar(vad, meio, 1000), []);
});

test('VAD: clique curto é descartado, não vira turno', () => {
  const vad = new L.Vad({ endpointMs: 700 });
  alimentar(vad, 0.002, 500);
  const ev = [...alimentar(vad, 0.09, 100), ...alimentar(vad, 0.001, 700)];
  assert.strictEqual(ev.filter(e => e.tipo === 'fim').length, 0);
  assert.strictEqual(ev.filter(e => e.tipo === 'descartado').length, 1);
});

test('VAD: piso de ruído sobe em ambiente barulhento e limiar acompanha', () => {
  const vad = new L.Vad({});
  const antes = vad.limiares().entrada;
  alimentar(vad, 0.02, 20000); // ventilador constante por 20 s
  const depois = vad.limiares().entrada;
  assert.ok(depois > antes * 2, antes + ' -> ' + depois);
  // Voz bem acima do fundo ainda entra.
  const ev = alimentar(vad, 0.15, 200);
  assert.strictEqual(ev.filter(e => e.tipo === 'inicio').length, 1);
});

test('VAD: ganho de barge-in exige voz mais forte durante a reprodução', () => {
  const vad = new L.Vad({});
  alimentar(vad, 0.002, 500);
  vad.ganhoLimiar = 1.7; vad.onsetMs = 140;
  // Eco residual moderado (acima do limiar normal, abaixo do de barge):
  assert.deepStrictEqual(alimentar(vad, 0.016, 500), []);
  // Voz de verdade, sustentada, interrompe:
  const ev = alimentar(vad, 0.08, 200);
  assert.strictEqual(ev.filter(e => e.tipo === 'inicio').length, 1);
});

test('VAD: teto de fala força o fim', () => {
  const vad = new L.Vad({ maxFalaMs: 2000 });
  alimentar(vad, 0.002, 200);
  const ev = alimentar(vad, 0.08, 3000);
  const fim = ev.find(e => e.tipo === 'fim');
  assert.ok(fim && fim.motivo === 'maximo');
});

test('FilaFala: agenda frases coladas, sem gap, mesmo chegando atrasada', () => {
  let agora = 10;
  const inicios = [];
  const fila = new L.FilaFala({ agora: () => agora });
  const item = dur => ({
    duracaoSeg: dur,
    tocar: (quando, aoTerminar) => { inicios.push(quando); return { parar() {}, fim: aoTerminar }; }
  });
  fila.enfileirar(item(2));            // toca 10.03 -> 12.03
  agora = 11; fila.enfileirar(item(1)); // chega durante: agenda 12.03
  agora = 11.5; fila.enfileirar(item(3));
  assert.deepStrictEqual(inicios.map(x => +x.toFixed(2)), [10.03, 12.03, 13.03]);
});

test('FilaFala: pararTudo para atual+agendados e invalida geração velha', () => {
  let parados = 0, esvaziou = 0;
  const fila = new L.FilaFala({ agora: () => 0, aoEsvaziar: () => esvaziou++ });
  const gen = fila.geracao;
  const item = () => ({
    duracaoSeg: 5,
    tocar: () => ({ parar: () => parados++ })
  });
  fila.enfileirar(item(), gen);
  fila.enfileirar(item(), gen);
  fila.pararTudo();
  assert.strictEqual(parados, 2);
  assert.ok(fila.vazia());
  // Item do turno interrompido chegando depois não entra:
  assert.strictEqual(fila.enfileirar(item(), gen), false);
  assert.ok(fila.vazia());
  // Item da geração nova entra:
  assert.strictEqual(fila.enfileirar(item(), fila.geracao), true);
});

test('FilaFala: aoEsvaziar só quando o último termina', () => {
  let esvaziou = 0;
  const fins = [];
  const fila = new L.FilaFala({ agora: () => 0, aoEsvaziar: () => esvaziou++ });
  const item = () => ({
    duracaoSeg: 1,
    tocar: (q, aoTerminar) => { fins.push(aoTerminar); return { parar() {} }; }
  });
  fila.enfileirar(item()); fila.enfileirar(item());
  fins[0](); assert.strictEqual(esvaziou, 0);
  fins[1](); assert.strictEqual(esvaziou, 1);
});

test('extrairFrases: corta em frase completa e guarda o resto do stream', () => {
  let r = L.extrairFrases('Olá, tudo bem com você? Eu estou', false);
  assert.deepStrictEqual(r.frases, ['Olá, tudo bem com você?']);
  assert.strictEqual(r.resto, 'Eu estou');
  r = L.extrairFrases(r.resto + ' bem também, obrigado por perguntar.', false);
  assert.deepStrictEqual(r.frases, []); // ponto no fim pode colar com mais texto
  r = L.extrairFrases(r.resto, true);
  assert.deepStrictEqual(r.frases, ['Eu estou bem também, obrigado por perguntar.']);
});

test('extrairFrases: não corta decimal nem junta frase curta demais', () => {
  let r = L.extrairFrases('O valor é 3.14 reais no total. ', false);
  assert.deepStrictEqual(r.frases, ['O valor é 3.14 reais no total.']);
  r = L.extrairFrases('Oi. Tudo bem com você hoje? ', false);
  assert.deepStrictEqual(r.frases, ['Oi. Tudo bem com você hoje?']);
});

test('limparParaFala: tira markdown e bloco de código', () => {
  assert.strictEqual(
    L.limparParaFala('**Oi** `código` ```js\nvar x=1;\n``` fim'),
    'Oi código fim');
});

test('reamostrar 48k->16k mantém duração e nível; WAV tem cabeçalho certo', () => {
  const entrada = new Float32Array(48000).fill(0.5);
  const saida = L.reamostrar(entrada, 48000, 16000);
  assert.strictEqual(saida.length, 16000);
  assert.ok(Math.abs(saida[100] - 0.5) < 1e-6);
  const wav = L.wavPcm16Bytes(saida, 16000);
  assert.strictEqual(String.fromCharCode(...wav.slice(0, 4)), 'RIFF');
  assert.strictEqual(wav.length, 44 + 16000 * 2);
  const v = new DataView(wav.buffer);
  assert.strictEqual(v.getUint32(24, true), 16000);
  assert.strictEqual(v.getInt16(44, true), 16383); // 0.5 * 32767
});

test('rms: silêncio 0, constante = valor', () => {
  assert.strictEqual(L.rms(new Float32Array(100)), 0);
  assert.ok(Math.abs(L.rms(new Float32Array(100).fill(0.3)) - 0.3) < 1e-6);
});
