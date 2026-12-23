// ligacao.js — cliente de ligação (tempo real) do luna-lite no navegador.
//
// NÃO é push-to-talk: ao ligar, o microfone fica aberto o tempo todo,
// um VAD de energia adaptativo detecta início/fim de fala, a frase vai
// pro Whisper (/api/voz/transcrever), a resposta vem em streaming
// (/api/generate, NDJSON), cada frase completa vai pro Piper
// (/api/voz/falar) e toca numa fila sem gap. Se a pessoa falar por cima
// (barge-in), o áudio para na hora e os fetch em voo são abortados.
//
// Este arquivo é a fonte única: o patch do httpserver.cpp embute este
// mesmo texto na página (ver gerar-patch.py). A lógica pura (VAD, fila,
// divisor de frases, WAV, reamostragem) não depende de DOM e é testada
// em Node (testes-ligacao.js); a parte de navegador fica no fim e só
// roda se houver window/document.
//
// Protocolo: usa as rotas que já existem. Duas rotas NOVAS são apenas
// PROPOSTAS (ver PROTOCOLO.md) e o cliente funciona sem elas:
//   POST /api/ligacao/transcrever-parcial  (WAV parcial -> {texto})
//   POST /api/ligacao/cancelar             ({sessao, turno})
// Sem a primeira, a parcial cai pra rota legada com intervalo maior;
// sem a segunda, o cancelamento é só abortar o fetch (o servidor pode
// continuar gerando até o próximo token falhar ao enviar — limite
// conhecido do handle_generate atual).
(function (global) {
  'use strict';

  // ------------------------------------------------------------------
  // Utilidades puras
  // ------------------------------------------------------------------

  function rms(amostras) {
    if (!amostras.length) return 0;
    let soma = 0;
    for (let i = 0; i < amostras.length; i++) soma += amostras[i] * amostras[i];
    return Math.sqrt(soma / amostras.length);
  }

  // Reamostra pra taxa alvo. Na descida (ex.: 48k -> 16k) usa média da
  // janela (filtro caixa simples) em vez de só pegar 1 amostra a cada 3:
  // menos aliasing pro Whisper, custo desprezível.
  function reamostrar(amostras, taxaOrigem, taxaAlvo) {
    if (taxaOrigem === taxaAlvo) return Float32Array.from(amostras);
    const n = Math.floor(amostras.length * taxaAlvo / taxaOrigem);
    const saida = new Float32Array(n);
    const passo = taxaOrigem / taxaAlvo;
    for (let i = 0; i < n; i++) {
      const ini = i * passo;
      if (passo > 1) {
        const fim = Math.min(amostras.length, ini + passo);
        let soma = 0, conta = 0;
        for (let j = Math.floor(ini); j < fim; j++) { soma += amostras[j]; conta++; }
        saida[i] = conta ? soma / conta : 0;
      } else {
        const j = Math.floor(ini), f = ini - j;
        const a = amostras[j] || 0, b = amostras[j + 1] !== undefined ? amostras[j + 1] : a;
        saida[i] = a * (1 - f) + b * f;
      }
    }
    return saida;
  }

  // WAV PCM16 mono (mesmo formato que /api/voz/transcrever já aceita).
  function wavPcm16Bytes(amostras, taxa) {
    const buf = new ArrayBuffer(44 + amostras.length * 2);
    const v = new DataView(buf);
    const txt = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
    txt(0, 'RIFF'); v.setUint32(4, 36 + amostras.length * 2, true); txt(8, 'WAVE');
    txt(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
    v.setUint16(22, 1, true); v.setUint32(24, taxa, true);
    v.setUint32(28, taxa * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    txt(36, 'data'); v.setUint32(40, amostras.length * 2, true);
    for (let i = 0; i < amostras.length; i++) {
      const s = Math.max(-1, Math.min(1, amostras[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 32768 : s * 32767, true);
    }
    return new Uint8Array(buf);
  }

  function limparParaFala(texto) {
    return texto
      .replace(/```[\s\S]*?```/g, ' ')          // bloco de código não se lê em voz alta
      .replace(/`([^`]*)`/g, '$1')
      .replace(/[*_#>|]/g, '')
      .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')  // link markdown -> só o texto
      .replace(/\s+/g, ' ')
      .trim();
  }

  // Extrai frases completas de um buffer que cresce (stream do LLM).
  // Frase curta demais ("Oi.") espera a próxima pra não picar o Piper
  // em pedidos minúsculos — a menos que seja o fim (final=true).
  // Não corta decimal (3.14) nem reticências no meio.
  function extrairFrases(buffer, final) {
    const frases = [];
    let resto = buffer;
    const MIN = 14;   // caracteres mínimos pra valer um pedido de TTS
    const MAX = 320;  // acima disso corta na vírgula/espaço mais perto
    function acharCorte(desde) {
      for (let i = desde; i < resto.length; i++) {
        const c = resto[i];
        if (c === '\n') return i + 1;
        if (c === '.' || c === '!' || c === '?' || c === '…') {
          const antes = resto[i - 1] || '', depois = resto[i + 1];
          if (c === '.' && /\d/.test(antes) && depois !== undefined && /\d/.test(depois)) continue;
          if (depois === '.') continue; // reticências: espera o último ponto
          if (depois === undefined && !final) return -1; // pode vir mais texto colado
          if (depois !== undefined && !/\s/.test(depois)) continue;
          return i + 1;
        }
      }
      return -1;
    }
    while (true) {
      let corte = acharCorte(0);
      // Frase curta demais ("Oi.") junta com a seguinte num pedido só.
      while (corte > 0 && !final && resto.slice(0, corte).trim().length < MIN) {
        const proximo = acharCorte(corte);
        if (proximo < 0) { corte = -1; break; }
        corte = proximo;
      }
      if (corte < 0 && resto.length > MAX) {
        const janela = resto.slice(0, MAX);
        corte = Math.max(janela.lastIndexOf(', '), janela.lastIndexOf('; '),
                         janela.lastIndexOf(' '));
        if (corte > 40) corte += 1; else corte = -1;
      }
      if (corte < 0) break;
      const frase = resto.slice(0, corte).trim();
      if (frase) frases.push(frase);
      resto = resto.slice(corte).replace(/^\s+/, '');
      if (!resto) break;
    }
    if (final && resto.trim()) { frases.push(resto.trim()); resto = ''; }
    return { frases: frases, resto: resto };
  }

  // ------------------------------------------------------------------
  // VAD de energia adaptativo, com histerese.
  //
  // Alimente com feedFrame(rmsDoQuadro, duracaoMs). Devolve eventos:
  //   {tipo:'inicio'}                    fala confirmada (após onsetMs)
  //   {tipo:'fim', falaMs, motivo}       silêncio >= endpointMs (ou teto)
  //   {tipo:'descartado', falaMs}        ruído curto demais p/ ser fala
  //
  // Piso de ruído: EMA assimétrica só fora de fala — desce rápido,
  // sobe devagar, pra uma fala que começa não virar "ruído de fundo".
  // Limiar de entrada > limiar de saída (histerese): entre os dois, o
  // estado não muda, então a voz não picota nas sílabas fracas.
  // ganhoLimiar > 1 durante a reprodução (barge-in): o vazamento do
  // alto-falante no mic precisa ser mais forte pra interromper, mesmo
  // com echoCancellation ligado (que nem todo aparelho honra).
  // ------------------------------------------------------------------
  function Vad(opcoes) {
    const o = opcoes || {};
    this.endpointMs = o.endpointMs || 700;      // silêncio que fecha a frase (600–800)
    this.onsetMs = o.onsetMs || 60;             // voz contínua p/ confirmar início
    this.minFalaMs = o.minFalaMs || 250;        // abaixo disso é clique/ruído
    this.maxFalaMs = o.maxFalaMs || 30000;      // teto de uma frase
    this.fatorEntrada = o.fatorEntrada || 3.0;  // x piso de ruído
    this.fatorSaida = o.fatorSaida || 1.8;
    this.minEntrada = o.minEntrada || 0.012;    // RMS mínimo absoluto (sala quieta)
    this.minSaida = o.minSaida || 0.007;
    this.ganhoLimiar = 1;                       // >1 enquanto a Luna fala
    this.pisoRuido = o.pisoInicial || 0.004;
    this.estado = 'silencio';                   // silencio | candidato | fala
    this._minNivel = Infinity; this._maxNivel = 0; this._somaNivel = 0; this._quadrosFala = 0;
    this.candidatoMs = 0;
    this.falaMs = 0;
    this.silencioMs = 0;
  }
  Vad.prototype.limiares = function () {
    const entrada = Math.max(this.minEntrada, this.pisoRuido * this.fatorEntrada) * this.ganhoLimiar;
    let saida = Math.max(this.minSaida, this.pisoRuido * this.fatorSaida) * this.ganhoLimiar;
    if (saida >= entrada) saida = entrada * 0.6; // histerese garantida
    return { entrada: entrada, saida: saida };
  };
  Vad.prototype.feedFrame = function (nivel, durMs) {
    const eventos = [];
    const lim = this.limiares();
    if (this.estado === 'silencio' || this.estado === 'candidato') {
      // Aprende o fundo só quando não é voz provável.
      if (nivel < lim.entrada) {
        const alfa = nivel < this.pisoRuido ? 0.30 : 0.01;
        this.pisoRuido += alfa * (nivel - this.pisoRuido);
        if (this.pisoRuido < 0.0005) this.pisoRuido = 0.0005;
      }
      if (nivel >= lim.entrada) {
        this.estado = 'candidato';
        this.candidatoMs += durMs;
        if (this.candidatoMs >= this.onsetMs) {
          this.estado = 'fala';
          this._minNivel = Infinity; this._maxNivel = 0;
          this._somaNivel = 0; this._quadrosFala = 0;
          this.falaMs = this.candidatoMs;
          this.silencioMs = 0;
          eventos.push({ tipo: 'inicio' });
        }
      } else {
        this.estado = 'silencio';
        this.candidatoMs = 0;
      }
    } else { // fala
      this.falaMs += durMs;
      if (nivel < this._minNivel) this._minNivel = nivel;
      if (nivel > this._maxNivel) this._maxNivel = nivel;
      this._somaNivel += nivel; this._quadrosFala++;
      // Ruído estacionário (ventilador, TV longe): nível quase constante
      // por segundos, sem as pausas/variação da voz. Vira piso de ruído
      // em vez de "fala" eterna até o teto. Voz contínua e alta não cai
      // aqui (média alta ou variação grande).
      if (this.falaMs > 2500 && this._quadrosFala > 0) {
        const media = this._somaNivel / this._quadrosFala;
        if (media < 0.045 && this._maxNivel < this._minNivel * 1.5 + 0.002) {
          this.pisoRuido = media;
          const ev = this._fechar('ruido-estacionario');
          ev.tipo = 'descartado';
          eventos.push(ev);
          return eventos;
        }
      }
      if (nivel >= lim.saida) this.silencioMs = 0;
      else this.silencioMs += durMs;
      if (this.falaMs >= this.maxFalaMs) {
        eventos.push(this._fechar('maximo'));
      } else if (this.silencioMs >= this.endpointMs) {
        eventos.push(this._fechar('silencio'));
      }
    }
    return eventos;
  };
  Vad.prototype._fechar = function (motivo) {
    const falaUtil = this.falaMs - this.silencioMs;
    this.estado = 'silencio';
    this.candidatoMs = 0; this.falaMs = 0; this.silencioMs = 0;
    if (falaUtil < this.minFalaMs) return { tipo: 'descartado', falaMs: falaUtil };
    return { tipo: 'fim', falaMs: falaUtil, motivo: motivo };
  };
  Vad.prototype.reiniciar = function () {
    this.estado = 'silencio'; this.candidatoMs = 0; this.falaMs = 0; this.silencioMs = 0;
  };

  // ------------------------------------------------------------------
  // Fila de fala sem gap.
  //
  // Quem chama entrega itens {duracaoSeg, tocar(quandoSeg) -> handle},
  // onde handle tem parar() e pode chamar item.aoTerminar. A fila
  // agenda cada item exatamente no fim do anterior (relógio do
  // AudioContext no navegador; relógio falso nos testes), então frases
  // do Piper tocam coladas mesmo que o TTS da próxima chegue durante a
  // reprodução da atual. pararTudo() para o que toca E o que já estava
  // agendado, e invalida a geração: item atrasado de um turno
  // interrompido nunca entra.
  // ------------------------------------------------------------------
  function FilaFala(opcoes) {
    const o = opcoes || {};
    this.agora = o.agora || function () { return 0; };
    this.aoEsvaziar = o.aoEsvaziar || function () {};
    this.aoComecar = o.aoComecar || function () {};
    this.proximoInicio = 0;
    this.ativos = [];      // handles agendados/tocando
    this.geracao = 0;
    this.tocando = false;
  }
  FilaFala.prototype.enfileirar = function (item, geracao) {
    if (geracao !== undefined && geracao !== this.geracao) return false;
    const inicio = Math.max(this.agora() + 0.03, this.proximoInicio);
    this.proximoInicio = inicio + item.duracaoSeg;
    const self = this;
    let handle = null;
    const registro = { parar: function () { if (handle && handle.parar) handle.parar(); } };
    this.ativos.push(registro);
    if (!this.tocando) { this.tocando = true; this.aoComecar(); }
    handle = item.tocar(inicio, function () { self._terminou(registro); });
    return true;
  };
  FilaFala.prototype._terminou = function (registro) {
    const i = this.ativos.indexOf(registro);
    if (i >= 0) this.ativos.splice(i, 1);
    if (!this.ativos.length && this.tocando) {
      this.tocando = false;
      this.proximoInicio = 0;
      this.aoEsvaziar();
    }
  };
  FilaFala.prototype.pararTudo = function () {
    this.geracao++;
    const ativos = this.ativos;
    this.ativos = [];
    this.tocando = false;
    this.proximoInicio = 0;
    ativos.forEach(function (r) { try { r.parar(); } catch (e) {} });
  };
  FilaFala.prototype.vazia = function () { return !this.ativos.length; };

  const puro = {
    rms: rms, reamostrar: reamostrar, wavPcm16Bytes: wavPcm16Bytes,
    limparParaFala: limparParaFala, extrairFrases: extrairFrases,
    Vad: Vad, FilaFala: FilaFala
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = puro;
  global.LunaLigacaoPuro = puro;

  // ------------------------------------------------------------------
  // Parte de navegador (não roda em Node)
  // ------------------------------------------------------------------
  if (typeof window === 'undefined' || typeof document === 'undefined') return;

  const TAXA_WHISPER = 16000;
  const PRE_ROLL_MS = 300;          // áudio guardado antes do VAD confirmar
  const PARCIAL_APOS_MS = 900;      // 1ª parcial depois de ~0,9 s de fala
  const PARCIAL_INTERVALO_MS = 4000;   // parcial custa Whisper cheio (RTF>1 medido): espacada e desligada por padrao
  const PARCIAL_INTERVALO_LEGADO_MS = 3000; // rota legada: Whisper cheio, pesa no A32
  const PARCIAL_MAX_MS = 12000;     // parcial de fala maior que isso não compensa

  // Worklet inline via Blob: sem arquivo extra pro servidor servir.
  // Posta quadros de 128 amostras; o VAD agrupa por tempo.
  const WORKLET_CODIGO =
    'class LunaMic extends AudioWorkletProcessor {' +
    '  process(entradas) {' +
    '    const canal = entradas[0] && entradas[0][0];' +
    '    if (canal && canal.length) this.port.postMessage(new Float32Array(canal));' +
    '    return true;' +
    '  }' +
    '}' +
    'registerProcessor("luna-mic", LunaMic);';

  function criarLigacao(deps) {
    deps = deps || {};
    const fetchApi = deps.fetchApi || function (u, o) { return fetch(u, o); };
    const mostrarStatus = deps.mostrarStatus || function () {};
    const aoMudarEstado = deps.aoMudarEstado || function () {};
    const aoTranscricao = deps.aoTranscricao || function () {}; // (texto, parcial)
    const aoResposta = deps.aoResposta || function () {};       // (texto, fim)
    // Ligacao = resposta falada curta: temp 0.5, teto 48 tokens
    // (1-2 frases). Chat de texto mantem os campos da pagina.
    const parametros = deps.parametros || function () { return { temp: 0.5, max_tokens: 48 }; };

    let ligada = false;
    let estado = 'desligado'; // desligado | ouvindo | pensando | falando
    let stream = null, ctx = null, fonte = null, noMic = null, ganhoZero = null;
    let vad = new Vad({ endpointMs: deps.endpointMs || 700 });
    let fila = null;
    let wakeLock = null;

    // Anel de pré-roll + frase atual (amostras na taxa do contexto).
    let preRoll = [];        // [{amostras, ms}]
    let preRollMs = 0;
    let frase = null;        // {quadros:[], ms, inicioEm} enquanto fala
    let relogioMs = 0;       // tempo de áudio acumulado (não depende de timer)

    // Turno atual: geração invalida qualquer resultado atrasado.
    let geracao = 0;
    let turno = 0;
    const sessao = 'lig-' + Math.random().toString(36).slice(2, 10);
    let abortos = [];        // AbortController do turno
    let llmTerminou = true, ttsPendentes = 0;
    let cadeiaTts = Promise.resolve(); // serializa pedidos ao Piper (ordem!)
    let parcial = { emVoo: false, ultimoMs: 0, modo: 'proposto', ctrl: null, avisou: false };
    let parcialLigada = deps.parcial !== false;

    function setEstado(novo, detalhe) {
      estado = novo;
      aoMudarEstado(novo, detalhe || '');
    }
    function novoAbort() {
      const c = new AbortController();
      abortos.push(c);
      return c;
    }
    function abortarTurno() {
      abortos.forEach(function (c) { try { c.abort(); } catch (e) {} });
      abortos = [];
      if (parcial.ctrl) { try { parcial.ctrl.abort(); } catch (e) {} parcial.ctrl = null; }
      parcial.emVoo = false;
    }

    // ---- captura ----
    function aoQuadro(amostras) {
      if (!ligada || !ctx) return;
      const durMs = amostras.length * 1000 / ctx.sampleRate;
      relogioMs += durMs;
      // VAD em quadros de ~20 ms: acumula até juntar o bastante.
      aoQuadro._buf = aoQuadro._buf || [];
      aoQuadro._ms = (aoQuadro._ms || 0) + durMs;
      aoQuadro._buf.push(amostras);
      if (frase) { frase.quadros.push(amostras); frase.ms += durMs; }
      else {
        preRoll.push({ amostras: amostras, ms: durMs });
        preRollMs += durMs;
        while (preRollMs > PRE_ROLL_MS && preRoll.length > 1) {
          preRollMs -= preRoll.shift().ms;
        }
      }
      if (aoQuadro._ms < 20) return;
      let total = 0;
      aoQuadro._buf.forEach(function (q) { total += q.length; });
      const junto = new Float32Array(total);
      let off = 0;
      aoQuadro._buf.forEach(function (q) { junto.set(q, off); off += q.length; });
      const ms = aoQuadro._ms;
      aoQuadro._buf = []; aoQuadro._ms = 0;

      const eventos = vad.feedFrame(rms(junto), ms);
      eventos.forEach(function (ev) {
        if (ev.tipo === 'inicio') aoInicioFala();
        else if (ev.tipo === 'fim') aoFimFala(ev);
        else if (ev.tipo === 'descartado') { frase = null; }
      });
      if (frase && estado === 'ouvindo') talvezParcial();
    }

    function aoInicioFala() {
      // Barge-in: voz confirmada enquanto pensa/fala corta tudo já.
      // O onset mais longo + limiar maior nesse estado (ver setEstado
      // de reprodução) evitam que o eco da própria Luna interrompa.
      if (estado === 'pensando' || estado === 'falando') interromper('barge-in');
      frase = { quadros: preRoll.map(function (p) { return p.amostras; }),
                ms: preRollMs, inicioRelogio: relogioMs };
      preRoll = []; preRollMs = 0;
      parcial.ultimoMs = 0;
      setEstado('ouvindo', 'ouvindo você…');
    }

    function montarWav16k(quadros, cortarFimMs) {
      let total = 0;
      quadros.forEach(function (q) { total += q.length; });
      let tudo = new Float32Array(total);
      let off = 0;
      quadros.forEach(function (q) { tudo.set(q, off); off += q.length; });
      if (cortarFimMs > 0 && ctx) {
        const cortar = Math.floor(cortarFimMs * ctx.sampleRate / 1000);
        if (cortar < tudo.length) tudo = tudo.slice(0, tudo.length - cortar);
      }
      const alvo = reamostrar(tudo, ctx.sampleRate, TAXA_WHISPER);
      return new Blob([wavPcm16Bytes(alvo, TAXA_WHISPER)], { type: 'audio/wav' });
    }

    function talvezParcial() {
      if (!parcialLigada || !frase || parcial.emVoo) return;
      const falaMs = frase.ms - PRE_ROLL_MS;
      if (falaMs < PARCIAL_APOS_MS || falaMs > PARCIAL_MAX_MS) return;
      const intervalo = parcial.modo === 'proposto'
        ? PARCIAL_INTERVALO_MS : PARCIAL_INTERVALO_LEGADO_MS;
      if (falaMs - parcial.ultimoMs < intervalo && parcial.ultimoMs > 0) return;
      parcial.ultimoMs = falaMs;
      parcial.emVoo = true;
      const gen = geracao;
      const ctrl = new AbortController();
      parcial.ctrl = ctrl;
      const url = parcial.modo === 'proposto'
        ? '/api/ligacao/transcrever-parcial' : '/api/voz/transcrever';
      fetchApi(url, {
        method: 'POST',
        headers: { 'Content-Type': 'audio/wav',
                   'X-Luna-Sessao': sessao, 'X-Luna-Turno': String(turno + 1),
                   'X-Luna-Parcial': '1' },
        body: montarWav16k(frase.quadros.slice(), 0),
        signal: ctrl.signal
      }).then(function (r) {
        if (r.status === 404 || r.status === 501) {
          // Servidor sem a rota proposta: parcial pela rota legada,
          // mais espaçada. Avisa uma vez só.
          if (parcial.modo === 'proposto') {
            parcial.modo = 'legado';
            if (!parcial.avisou) {
              parcial.avisou = true;
              mostrarStatus('servidor sem transcrição parcial: usando a rota ' +
                            'comum, mais espaçada (pesa mais no aparelho)');
            }
          }
          return null;
        }
        return r.ok ? r.json() : null;
      }).then(function (d) {
        if (d && d.texto && gen === geracao && frase) aoTranscricao(d.texto, true);
      }).catch(function () { /* parcial é best-effort; a final manda */ })
        .then(function () { parcial.emVoo = false; parcial.ctrl = null; });
    }

    function aoFimFala(ev) {
      const quadros = frase ? frase.quadros : [];
      frase = null;
      if (parcial.ctrl) { try { parcial.ctrl.abort(); } catch (e) {} }
      // Corta o silêncio do endpoint, deixando 200 ms de respiro.
      const cortar = Math.max(0, vad.endpointMs - 200);
      turno++;
      const gen = ++geracao;
      abortos = [];
      setEstado('pensando', 'transcrevendo…');
      const ctrl = novoAbort();
      fetchApi('/api/voz/transcrever', {
        method: 'POST',
        headers: { 'Content-Type': 'audio/wav',
                   'X-Luna-Sessao': sessao, 'X-Luna-Turno': String(turno) },
        body: montarWav16k(quadros, cortar),
        signal: ctrl.signal
      }).then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (d) {
          return { ok: r.ok, status: r.status, d: d };
        });
      }).then(function (res) {
        if (gen !== geracao || !ligada) return;
        const texto = (res.d.texto || '').trim();
        if (!res.ok) {
          mostrarStatus('transcrição: ' + (res.d.error || res.status), true);
          voltarAOuvir();
          return;
        }
        if (!texto) { voltarAOuvir(); return; } // ruído que o VAD deixou passar
        aoTranscricao(texto, false);
        gerarResposta(texto, gen);
      }).catch(function (e) {
        if (gen !== geracao || !ligada) return;
        if (e && e.name === 'AbortError') return; // barge-in já cuidou
        mostrarStatus('erro de rede na transcrição: ' + e, true);
        voltarAOuvir();
      });
    }

    // ---- resposta: LLM em streaming -> frases -> Piper -> fila ----
    function gerarResposta(texto, gen) {
      setEstado('pensando', 'pensando…');
      llmTerminou = false;
      const p = parametros();
      const ctrl = novoAbort();
      let acumulado = '', resto = '', consumido = 0;
      fetchApi('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json',
                   'X-Luna-Sessao': sessao, 'X-Luna-Turno': String(turno) },
        body: JSON.stringify({ prompt: texto, temp: p.temp, max_tokens: p.max_tokens }),
        signal: ctrl.signal
      }).then(function (resp) {
        if (!resp.ok || !resp.body) {
          return resp.json().catch(function () { return {}; }).then(function (d) {
            throw new Error(d.error || ('HTTP ' + resp.status));
          });
        }
        const leitor = resp.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        function passo() {
          return leitor.read().then(function (res) {
            if (gen !== geracao) { try { leitor.cancel(); } catch (e) {} return; }
            if (res.done) { fimDoLlm(); return; }
            buf += dec.decode(res.value, { stream: true });
            let nl;
            while ((nl = buf.indexOf('\n')) >= 0) {
              const linha = buf.slice(0, nl); buf = buf.slice(nl + 1);
              if (!linha.trim()) continue;
              let ev; try { ev = JSON.parse(linha); } catch (e) { continue; }
              if (ev.type === 'token') {
                acumulado += ev.text;
                aoResposta(acumulado, false);
                resto += ev.text;
                const ex = extrairFrases(resto, false);
                resto = ex.resto;
                ex.frases.forEach(function (f) { pedirFala(f, gen); });
              } else if (ev.type === 'done') {
                if (ev.text && ev.text.length > acumulado.length) {
                  resto += ev.text.slice(acumulado.length);
                  acumulado = ev.text;
                }
                aoResposta(acumulado, true);
              } else if (ev.error) {
                mostrarStatus('geração: ' + ev.error, true);
              }
            }
            return passo();
          });
        }
        function fimDoLlm() {
          const ex = extrairFrases(resto, true);
          ex.frases.forEach(function (f) { pedirFala(f, gen); });
          llmTerminou = true;
          talvezVoltarAOuvir(gen);
        }
        return passo();
      }).catch(function (e) {
        if (gen !== geracao || !ligada) return;
        llmTerminou = true;
        if (!(e && e.name === 'AbortError')) {
          mostrarStatus('erro na resposta: ' + (e.message || e), true);
        }
        talvezVoltarAOuvir(gen);
      });
    }

    function pedirFala(fraseTexto, gen) {
      const limpo = limparParaFala(fraseTexto);
      if (!limpo) return;
      ttsPendentes++;
      // Serializa os pedidos: o Piper do servidor já é serializado por
      // mutex, mas a ORDEM de aquisição não é garantida — a fila de
      // promessas garante frase 1 antes da 2, e a reprodução da 1
      // acontece enquanto a 2 sintetiza.
      cadeiaTts = cadeiaTts.then(function () {
        if (gen !== geracao || !ligada) return;
        const ctrl = novoAbort();
        return fetchApi('/api/voz/falar', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json',
                     'X-Luna-Sessao': sessao, 'X-Luna-Turno': String(turno) },
          body: JSON.stringify({ texto: limpo.slice(0, 600) }),
          signal: ctrl.signal
        }).then(function (r) {
          if (!r.ok) {
            return r.json().catch(function () { return {}; }).then(function (d) {
              mostrarStatus('voz: ' + (d.error || r.status), true);
            });
          }
          const rota = r.headers.get('X-Luna-Rota') || '';
          if (rota.indexOf('formante') >= 0 && !pedirFala._avisouFormante) {
            pedirFala._avisouFormante = true;
            mostrarStatus('voz formante (robô): Piper não achado/compilado neste build');
          }
          return r.arrayBuffer();
        }).then(function (bytes) {
          if (!bytes || gen !== geracao || !ligada || !ctx) return;
          return ctx.decodeAudioData(bytes).then(function (buffer) {
            if (gen !== geracao || !ligada) return;
            fila.enfileirar({
              duracaoSeg: buffer.duration,
              tocar: function (quando, aoTerminar) {
                const fonteAudio = ctx.createBufferSource();
                fonteAudio.buffer = buffer;
                fonteAudio.connect(ctx.destination);
                fonteAudio.onended = aoTerminar;
                fonteAudio.start(quando);
                return { parar: function () {
                  fonteAudio.onended = null;
                  try { fonteAudio.stop(); } catch (e) {}
                } };
              }
            }, fila.geracao);
          });
        }).catch(function (e) {
          if (gen === geracao && !(e && e.name === 'AbortError')) {
            mostrarStatus('erro de rede na voz: ' + e, true);
          }
        });
      }).then(function () {
        if (gen === geracao) ttsPendentes--; // turno velho não mexe no novo
        talvezVoltarAOuvir(gen);
      });
    }

    function talvezVoltarAOuvir(gen) {
      if (gen !== geracao || !ligada) return;
      if (llmTerminou && ttsPendentes <= 0 && fila && fila.vazia()) voltarAOuvir();
    }
    function voltarAOuvir() {
      if (!ligada) return;
      vad.ganhoLimiar = 1;
      vad.onsetMs = 60;
      setEstado('ouvindo', 'ouvindo… pode falar');
    }

    function interromper(motivo) {
      geracao++;                 // invalida LLM/TTS/parcial atrasados
      abortarTurno();
      if (fila) fila.pararTudo();
      llmTerminou = true;
      ttsPendentes = 0;
      cadeiaTts = Promise.resolve();
      // Avisa o servidor (rota proposta; 404 é ignorado em silêncio).
      // Sem ela, abortar o fetch é tudo que o cliente pode fazer.
      try {
        fetchApi('/api/ligacao/cancelar', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sessao: sessao, turno: turno, motivo: motivo })
        }).catch(function () {});
      } catch (e) {}
      vad.ganhoLimiar = 1;
      vad.onsetMs = 60;
    }

    // ---- ligar / desligar ----
    function ligar() {
      if (ligada) return Promise.resolve(true);
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        mostrarStatus('microfone não liberado neste endereço: abra http://127.0.0.1:' +
          location.port + ' no próprio aparelho (IP da rede em http não libera)', true);
        return Promise.resolve(false);
      }
      // Eco/ruído/ganho do próprio navegador: é o que permite ouvir
      // enquanto a Luna fala (barge-in) sem ela se interromper sozinha.
      // Nem todo aparelho honra — por isso o VAD também sobe o limiar
      // durante a reprodução.
      return navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1
        }
      }).then(function (s) {
        stream = s;
        // Um contexto só pra mic e reprodução: o cancelador de eco do
        // navegador precisa conhecer o que está saindo no alto-falante.
        ctx = new (window.AudioContext || window.webkitAudioContext)();
        if (ctx.resume) ctx.resume().catch(function () {});
        fila = new FilaFala({
          agora: function () { return ctx.currentTime; },
          aoComecar: function () {
            vad.ganhoLimiar = 1.7;   // eco residual não interrompe
            vad.onsetMs = 140;       // barge-in pede voz um pouco mais firme
            setEstado('falando', 'falando… (fale por cima pra interromper)');
          },
          aoEsvaziar: function () {
            vad.ganhoLimiar = 1; vad.onsetMs = 60; // silêncio: limiar normal
            if (estado === 'falando' && !(llmTerminou && ttsPendentes <= 0)) {
              setEstado('pensando', 'pensando…');
            }
            talvezVoltarAOuvir(geracao);
          }
        });
        fonte = ctx.createMediaStreamSource(stream);
        const track = stream.getAudioTracks()[0];
        const ajustes = track && track.getSettings ? track.getSettings() : {};
        if (ajustes.echoCancellation === false) {
          mostrarStatus('aviso: este aparelho não ligou o cancelamento de eco; ' +
                        'use fone ou a Luna pode se ouvir');
        }
        ligada = true;
        vad.reiniciar();
        preRoll = []; preRollMs = 0; frase = null;
        setEstado('ouvindo', 'ouvindo… pode falar');
        if (navigator.wakeLock && navigator.wakeLock.request) {
          navigator.wakeLock.request('screen').then(function (w) { wakeLock = w; })
            .catch(function () {});
        }
        return montarCaptura().then(function () { return true; });
      }).catch(function (e) {
        mostrarStatus('sem permissão de microfone: ' + e, true);
        desligar();
        return false;
      });
    }

    function montarCaptura() {
      // AudioWorklet (thread de áudio, sem travar com a página) com
      // queda pro ScriptProcessor onde não houver (Safari antigo etc.).
      function viaScriptProcessor() {
        noMic = ctx.createScriptProcessor(2048, 1, 1);
        noMic.onaudioprocess = function (e) {
          aoQuadro(new Float32Array(e.inputBuffer.getChannelData(0)));
        };
        ganhoZero = ctx.createGain();
        ganhoZero.gain.value = 0; // não devolve o mic pro alto-falante
        fonte.connect(noMic);
        noMic.connect(ganhoZero);
        ganhoZero.connect(ctx.destination);
      }
      if (!ctx.audioWorklet || !window.AudioWorkletNode) {
        viaScriptProcessor();
        return Promise.resolve();
      }
      const url = URL.createObjectURL(new Blob([WORKLET_CODIGO],
                                                 { type: 'application/javascript' }));
      return ctx.audioWorklet.addModule(url).then(function () {
        URL.revokeObjectURL(url);
        noMic = new AudioWorkletNode(ctx, 'luna-mic', {
          numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1
        });
        noMic.port.onmessage = function (e) { aoQuadro(e.data); };
        fonte.connect(noMic);
      }).catch(function () {
        URL.revokeObjectURL(url);
        viaScriptProcessor();
      });
    }

    function desligar() {
      const estava = ligada;
      if (estava) {
        // Desligar no meio do turno tambem cancela no servidor.
        try {
          fetchApi('/api/ligacao/cancelar', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessao: sessao, turno: turno, motivo: 'desligar' })
          }).catch(function () {});
        } catch (e) {}
      }
      ligada = false;
      geracao++;
      abortarTurno();
      if (fila) fila.pararTudo();
      if (noMic) { try { noMic.disconnect(); } catch (e) {} noMic = null; }
      if (fonte) { try { fonte.disconnect(); } catch (e) {} fonte = null; }
      if (ganhoZero) { try { ganhoZero.disconnect(); } catch (e) {} ganhoZero = null; }
      if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
      if (ctx) { const c = ctx; ctx = null; c.close().catch(function () {}); }
      if (wakeLock) { wakeLock.release().catch(function () {}); wakeLock = null; }
      frase = null; preRoll = []; preRollMs = 0;
      if (estava) setEstado('desligado', '');
    }

    return {
      ligar: ligar,
      desligar: desligar,
      alternar: function () { return ligada ? (desligar(), Promise.resolve(false)) : ligar(); },
      estaLigada: function () { return ligada; },
      estado: function () { return estado; },
      setParcial: function (on) { parcialLigada = !!on; },
      setEndpointMs: function (ms) {
        vad.endpointMs = Math.min(1200, Math.max(400, ms | 0));
      }
    };
  }

  global.LunaLigacao = { criar: criarLigacao };
})(typeof window !== 'undefined' ? window : globalThis);
