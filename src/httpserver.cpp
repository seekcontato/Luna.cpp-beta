#include "luna/httpserver.h"
#include "luna/engine.h"
#include "luna/models.h"
#include "luna/jsonlite.h"
#include "luna/quant.h"
#include "luna/webui.h"
#include "luna/apikey.h"
#include "luna/api_openai.h"
#include "luna/custo_tokens.h"
#include <ctime>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <mutex>
#include <chrono>

#if defined(_WIN32)
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "ws2_32.lib")
  using sock_t = SOCKET;
  #define LUNA_INVALID_SOCK INVALID_SOCKET
  #define LUNA_CLOSESOCK closesocket
#else
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <arpa/inet.h>
  #include <unistd.h>
  using sock_t = int;
  #define LUNA_INVALID_SOCK (-1)
  #define LUNA_CLOSESOCK close
#endif

namespace luna {

// -----------------------------------------------------------------------------
// Página de chat embutida — HTML/CSS/JS puro, sem nenhuma dependência
// externa (nem CDN), então funciona mesmo sem internet (só a rede local
// entre o navegador e onde o luna-lite está rodando). Dá pra abrir do PC
// que está rodando o servidor, ou de outro aparelho na mesma rede (ex:
// celular acessando o servidor rodando no PC, ou vice-versa).
// -----------------------------------------------------------------------------
static const char* HTML_PAGE = R"HTML(<!DOCTYPE html>
<html lang="pt-BR" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>luna-lite — chat</title>
<style>
  :root, [data-theme="dark"] {
    --bg: #0f1115; --panel: #171a21; --text: #e8e8ea; --muted: #8a8f98;
    --accent: #4f8cff; --accent-text: #fff;
    --bubble-user: #2a3142; --bubble-ai: #1b1f28;
    --border: #262b36; --input: #0f1115;
    --code-bg: #0b0d11; --code-border: #2a2f3a; --code-text: #d6deeb;
    --danger: #e5484d;
  }
  [data-theme="light"] {
    --bg: #f5f6f8; --panel: #ffffff; --text: #1a1d23; --muted: #6b7280;
    --accent: #2f6fed; --accent-text: #fff;
    --bubble-user: #e6edff; --bubble-ai: #f1f2f4;
    --border: #e3e5e9; --input: #ffffff;
    --code-bg: #1e2430; --code-border: #2a2f3a; --code-text: #d6deeb;
    --danger: #d92d20;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: -apple-system, system-ui, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column;
    padding-top: env(safe-area-inset-top, 0px);
    padding-bottom: env(safe-area-inset-bottom, 0px);
  }
  header {
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); gap: 8px;
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .brand .moon { font-size: 20px; }
  .brand h1 { font-size: 15px; margin: 0; font-weight: 600; line-height: 1.2; }
  .brand .model { font-size: 12px; color: var(--muted); display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 62vw; }
  button { border: none; border-radius: 10px; padding: 0 14px; min-height: 38px; background: var(--accent); color: var(--accent-text); font-size: 14px; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--border); font-weight: 500; padding: 0 10px; min-height: 32px; font-size: 13px; }
  button.danger { background: var(--danger); }
  button.iconbtn { background: transparent; color: var(--text); border: 1px solid var(--border); min-width: 38px; padding: 0 8px; font-size: 16px; }
  #controls {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding: 8px 12px 0; font-size: 13px; color: var(--muted);
  }
  #controls label { display: flex; align-items: center; gap: 6px; }
  select, input[type="number"], input[type="text"] {
    background: var(--input); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 8px; font-size: 13.5px; font-family: inherit;
  }
  select { max-width: 52vw; }
  input[type="number"] { width: 70px; }
  input[type="text"] { width: 130px; }
  #status { margin: 8px 12px 0; padding: 8px 10px; border-radius: 8px; font-size: 13px; background: var(--bubble-ai); border: 1px solid var(--border); }
  #status.error { border-color: var(--danger); color: var(--danger); }
  #log { flex: 1; overflow-y: auto; padding: 16px 12px; display: flex; flex-direction: column; gap: 10px; }
  .msg { max-width: 88%; padding: 10px 13px; border-radius: 12px; line-height: 1.5; font-size: 14.5px; word-wrap: break-word; overflow-wrap: break-word; }
  .user { align-self: flex-end; background: var(--bubble-user); border-bottom-right-radius: 3px; white-space: pre-wrap; }
  .ai { align-self: flex-start; background: var(--bubble-ai); border: 1px solid var(--border); border-bottom-left-radius: 3px; }
  .ai .body p { margin: 0 0 8px; }
  .ai .body p:last-child { margin-bottom: 0; }
  .ai .body code { background: var(--code-bg); color: var(--code-text); padding: 1px 5px; border-radius: 5px; font-size: 13px; font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
  .codeblock { margin: 8px 0; border: 1px solid var(--code-border); border-radius: 8px; overflow: hidden; }
  .codeblock .codehead { display: flex; justify-content: space-between; align-items: center; background: var(--code-bg); padding: 4px 8px; font-size: 12px; color: var(--muted); }
  .codeblock .codehead button { min-height: 24px; padding: 0 8px; font-size: 12px; border-radius: 6px; }
  .codeblock pre { margin: 0; padding: 10px; background: var(--code-bg); overflow-x: auto; }
  .codeblock pre code { background: none; padding: 0; font-size: 13px; line-height: 1.45; }
  .actions { display: flex; gap: 6px; margin-top: 8px; }
  .actions button { min-height: 26px; padding: 0 9px; font-size: 12px; border-radius: 7px; background: transparent; color: var(--muted); border: 1px solid var(--border); font-weight: 500; }
  .stats { font-size: 11px; color: var(--muted); margin-top: 6px; }
  .branch-note { font-size: 12px; color: var(--muted); text-align: center; margin: 10px 0 2px; }
  .typing { display: inline-flex; gap: 4px; padding: 6px 2px; }
  .typing span { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); animation: blink 1.2s infinite; }
  .typing span:nth-child(2) { animation-delay: .2s; }
  .typing span:nth-child(3) { animation-delay: .4s; }
  @keyframes blink { 0%, 80%, 100% { opacity: .25; } 40% { opacity: 1; } }
  #bar { display: flex; gap: 8px; padding: 10px 12px; border-top: 1px solid var(--border); background: var(--panel); }
  #prompt { flex: 1; resize: none; border-radius: 10px; border: 1px solid var(--border); background: var(--input); color: var(--text); padding: 10px 12px; font-size: 14.5px; font-family: inherit; max-height: 140px; }
  footer { padding: 6px 12px calc(8px + env(safe-area-inset-bottom, 0px)); font-size: 11.5px; color: var(--muted); text-align: center; background: var(--panel); border-top: 1px solid var(--border); }
  .hidden { display: none !important; }
  @media (min-width: 700px) { .msg { max-width: 75%; } #log { padding: 16px 24px; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="moon">&#x1F319;</span>
    <div>
      <h1>luna-lite</h1>
      <span class="model" id="modelName">carregando...</span>
    </div>
  </div>
  <button class="iconbtn" id="themeBtn" onclick="toggleTheme()" title="Alternar tema claro/escuro">&#x2600;&#xFE0F;</button>
</header>
<div id="controls">
  <label>Modelo
    <select id="modelSelect" onchange="switchModel()"><option value="">carregando modelos...</option></select>
  </label>
  <label>Temperatura <input id="tempInput" type="number" min="0" max="2" step="0.1" value="0.7"></label>
  <label>M&aacute;x. tokens <input id="maxInput" type="number" min="1" max="4096" step="1" value="200"></label>
  <button class="ghost" onclick="clearChat()">nova conversa</button>
  <button class="ghost" onclick="regenerate()">regenerar &uacute;ltima</button>
  <button class="ghost" onclick="saveLast()">salvar &uacute;ltima</button>
</div>
<div id="status" class="hidden"></div>
<div id="log"></div>
<div id="bar">
  <textarea id="prompt" rows="1" placeholder="Pergunta..."></textarea>
  <button id="stopBtn" class="danger hidden" onclick="stopGeneration()">Parar</button>
  <button id="send" onclick="send()">Enviar</button>
</div>
<footer>&#x26A0;&#xFE0F; Servidor sem autentica&ccedil;&atilde;o &mdash; qualquer pessoa na mesma rede pode usar. S&oacute; use na sua rede local.</footer>
<script>
let lastReply = "";
let lastUserPrompt = "";
let abortCtrl = null;
let generating = false;
let statusTimer = null;

function showStatus(msg, isError) {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className = isError ? 'error' : '';
  el.classList.remove('hidden');
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => el.classList.add('hidden'), 8000);
}

function fmtParams(p) { return p >= 1e9 ? (p/1e9).toFixed(1) + 'B' : Math.round(p/1e6) + 'M'; }

// ---- tema claro/escuro (escuro por padrão; escolha salva no navegador) ----
function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  document.getElementById('themeBtn').innerHTML = t === 'dark' ? '&#x2600;&#xFE0F;' : '&#x1F319;';
  try { localStorage.setItem('luna-theme', t); } catch (e) {}
}
function toggleTheme() {
  applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
}
try {
  const saved = localStorage.getItem('luna-theme');
  if (saved === 'light' || saved === 'dark') applyTheme(saved); else applyTheme('dark');
} catch (e) { applyTheme('dark'); }

// ---- escape + markdown mínimo (o escape vem SEMPRE antes da formatação) ----
// Todo texto do usuário e do modelo passa por escapeHtml antes de virar
// HTML. Sem isso, uma mensagem com <script> viraria tag de verdade na
// página. O markdown só formata o texto JÁ escapado.
function escapeHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function renderInline(escaped) {
  let s = escaped.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*\n])\*([^*]+)\*/g, '$1<em>$2</em>');
  return s;
}
function renderMarkdown(raw) {
  // Blocos de código cercados por ``` (primeira linha pode ser a linguagem).
  const chunks = raw.split('```');
  const out = [];
  for (let i = 0; i < chunks.length; i++) {
    if (i % 2 === 1) {
      let code = chunks[i].replace(/^\n/, '');
      let lang = '';
      const nl = code.indexOf('\n');
      if (nl > 0 && /^[a-zA-Z0-9_+-]{1,20}$/.test(code.slice(0, nl).trim())) {
        lang = code.slice(0, nl).trim();
        code = code.slice(nl + 1);
      }
      out.push('<div class="codeblock"><div class="codehead"><span>' + escapeHtml(lang || 'código') +
        '</span><button onclick="copyCode(this)">copiar</button></div><pre><code>' +
        escapeHtml(code.replace(/\n$/, '')) + '</code></pre></div>');
    } else {
      out.push(renderInline(escapeHtml(chunks[i])).replace(/\n/g, '<br>'));
    }
  }
  return out.join('');
}

function copyText(text, btn) {
  const done = () => { if (btn) { const old = btn.textContent; btn.textContent = 'copiado!'; setTimeout(() => btn.textContent = old, 1200); } };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
  } else fallbackCopy(text, done);
}
function fallbackCopy(text, done) {
  const ta = document.createElement('textarea');
  ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
  document.body.appendChild(ta); ta.select();
  try { document.execCommand('copy'); } catch (e) {}
  document.body.removeChild(ta); done();
}
function copyCode(btn) {
  const code = btn.closest('.codeblock').querySelector('code').textContent;
  copyText(code, btn);
}

function scrollLog() {
  const log = document.getElementById('log');
  log.scrollTop = log.scrollHeight;
}

function addMsg(role, rawText) {
  const log = document.getElementById('log');
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'ai');
  if (role === 'user') {
    div.textContent = rawText;  // texto do usuário: sempre como texto, nunca HTML
  } else {
    div.dataset.raw = rawText;
    const body = document.createElement('div');
    body.className = 'body';
    body.innerHTML = renderMarkdown(rawText);
    div.appendChild(body);
    const actions = document.createElement('div');
    actions.className = 'actions';
    const copyBtn = document.createElement('button');
    copyBtn.textContent = 'copiar resposta';
    copyBtn.onclick = () => copyText(div.dataset.raw, copyBtn);
    actions.appendChild(copyBtn);
    div.appendChild(actions);
  }
  log.appendChild(div);
  scrollLog();
  return div;
}

function refreshIdentity() {
  fetch('/api/identity').then(r => r.json()).then(d => {
    const el = document.getElementById('modelName');
    if (!d.loaded) { el.textContent = '(nenhum modelo)'; return; }
    el.textContent = d.name + ' | ' + d.arch + ' ~' + fmtParams(d.params) + ' ' + d.quant +
      ' | janela ' + d.ctx_active + ' | ' + d.turns + ' turnos (só em memória)' +
      (d.branch > 1 ? ' | ramificação ' + d.branch : '');
  }).catch(() => {});
}

function loadModels() {
  fetch('/api/models').then(r => r.json()).then(d => {
    const sel = document.getElementById('modelSelect');
    sel.innerHTML = '';
    const runnable = (d.models || []).filter(m => m.runnable !== false && m.ok !== false);
    if (!runnable.length) {
      const o = document.createElement('option');
      o.value = ''; o.textContent = '(nenhum modelo encontrado)';
      sel.appendChild(o); return;
    }
    runnable.forEach(m => {
      const o = document.createElement('option');
      o.value = m.filename;
      o.textContent = m.filename + ' (' + m.arch + ', ' + m.size_mb + ' MB)';
      if (d.loaded && d.loaded.endsWith('/' + m.filename)) o.selected = true;
      sel.appendChild(o);
    });
  }).catch(() => {
    const sel = document.getElementById('modelSelect');
    sel.innerHTML = '<option value="">(erro ao listar modelos)</option>';
  });
}

function loadHistory() {
  fetch('/api/history').then(r => r.json()).then(d => {
    (d.turns || []).forEach(t => {
      addMsg('user', t.u);
      const div = addMsg('ai', t.a);
      const st = document.createElement('div');
      st.className = 'stats';
      div.appendChild(st);
      lastReply = t.a; lastUserPrompt = t.u;
    });
  }).catch(() => {});
}
refreshIdentity();
loadModels();
loadHistory();

function setGenerating(on) {
  generating = on;
  document.getElementById('send').disabled = on;
  document.getElementById('stopBtn').classList.toggle('hidden', !on);
  document.getElementById('modelSelect').disabled = on;
}

function clearChat() {
  if (generating) return;
  fetch('/api/reset', {method: 'POST'}).then(r => r.json()).then(d => {
    if (d.ok) { document.getElementById('log').innerHTML = ''; lastReply = ''; lastUserPrompt = ''; }
    else showStatus(d.error || 'não consegui limpar', true);
  }).catch(() => showStatus('erro de rede ao limpar', true));
}

async function switchModel() {
  if (generating) return;
  const sel = document.getElementById('modelSelect');
  const name = sel.value;
  if (!name) return;
  sel.disabled = true;
  showStatus('trocando de modelo para ' + name + '... (a conversa atual é limpa)');
  try {
    const r = await fetch('/api/model', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: name})});
    const d = await r.json();
    if (d.ok) {
      document.getElementById('log').innerHTML = ''; lastReply = ''; lastUserPrompt = '';
      refreshIdentity();
      showStatus('modelo trocado: ' + d.name + ' (' + d.arch + ')');
    } else {
      showStatus('não trocou: ' + (d.error || r.status), true);
      loadModels(); // volta a seleção para o modelo carregado
    }
  } catch (e) { showStatus('erro de rede ao trocar de modelo', true); }
  sel.disabled = false;
}

async function saveLast() {
  if (!lastReply) { showStatus('nada pra salvar ainda', true); return; }
  const name = prompt('salvar como (dentro de outputs/):', 'resposta.txt');
  if (!name) return;
  const r = await fetch('/api/save', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: lastReply, filename: name})
  });
  const d = await r.json();
  showStatus(d.ok ? ('salvo em ' + d.path) : ('erro: ' + d.error), !d.ok);
}

function stopGeneration() {
  if (abortCtrl) abortCtrl.abort();
}

async function regenerate() {
  if (generating || !lastUserPrompt) { if (!lastUserPrompt) showStatus('nada pra regenerar ainda', true); return; }
  const log = document.getElementById('log');
  const ais = log.querySelectorAll('.msg.ai');
  if (ais.length) ais[ais.length - 1].remove();
  await send(lastUserPrompt, true);
}

async function send(promptOverride, skipUserBubble) {
  const box = document.getElementById('prompt');
  const text = (promptOverride !== undefined ? promptOverride : box.value).trim();
  if (!text || generating) return;
  if (promptOverride === undefined) box.value = '';
  lastUserPrompt = text;
  if (!skipUserBubble) addMsg('user', text);

  const log = document.getElementById('log');
  const aiDiv = document.createElement('div');
  aiDiv.className = 'msg ai';
  const body = document.createElement('div');
  body.className = 'body';
  const typing = document.createElement('div');
  typing.className = 'typing';
  typing.innerHTML = '<span></span><span></span><span></span>';
  body.appendChild(typing);
  aiDiv.appendChild(body);
  const statSpan = document.createElement('div');
  statSpan.className = 'stats';
  statSpan.textContent = 'digitando...';
  aiDiv.appendChild(statSpan);
  log.appendChild(aiDiv);
  scrollLog();

  const temp = Math.min(2, Math.max(0, parseFloat(document.getElementById('tempInput').value) || 0.7));
  const maxTok = Math.min(4096, Math.max(1, parseInt(document.getElementById('maxInput').value) || 200));

  abortCtrl = new AbortController();
  setGenerating(true);
  let accumulated = '';
  let gotToken = false;
  let aborted = false;

  try {
    const resp = await fetch('/api/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt: text, temp: temp, max_tokens: maxTok}),
      signal: abortCtrl.signal
    });

    if (!resp.ok || !resp.body) {
      const d = await resp.json().catch(() => ({error: 'resposta inválida'}));
      body.textContent = '[erro] ' + (d.error || resp.status);
      statSpan.textContent = '';
      setGenerating(false); box.focus(); return;
    }

    // Lê o stream de linhas JSON (ndjson) conforme elas chegam — cada
    // chunk pode trazer uma linha inteira, um pedaço de linha, ou várias
    // linhas de uma vez, então bufferiza e processa por "\n".
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        let ev;
        try { ev = JSON.parse(line); } catch (e) { continue; }

        if (ev.type === 'token') {
          if (!gotToken) { gotToken = true; body.innerHTML = ''; }
          accumulated += ev.text;
          body.textContent = accumulated;  // durante o stream: texto puro
          statSpan.textContent = ev.n + ' tok | último: ' + ev.dt_ms.toFixed(0) + 'ms | ' + ev.tok_per_s.toFixed(1) + ' tok/s';
          aiDiv.scrollIntoView({block: 'nearest'});
        } else if (ev.type === 'done') {
          lastReply = ev.text;
          aiDiv.dataset.raw = ev.text;
          body.innerHTML = renderMarkdown(ev.text);  // fim: texto escapado + markdown
          statSpan.textContent = ev.tokens + ' tokens em ' + ev.elapsed_s.toFixed(1) + 's (' + ev.tok_per_s.toFixed(1) + ' tok/s média)' +
                                  (ev.saved_to ? ' — salvo em ' + ev.saved_to : '');
          if (ev.branch_note) {
            const m = document.createElement('div');
            m.className = 'branch-note';
            m.textContent = '[' + ev.branch_note + ']';
            aiDiv.parentNode.insertBefore(m, aiDiv);
          }
          const actions = document.createElement('div');
          actions.className = 'actions';
          const copyBtn = document.createElement('button');
          copyBtn.textContent = 'copiar resposta';
          copyBtn.onclick = () => copyText(aiDiv.dataset.raw, copyBtn);
          actions.appendChild(copyBtn);
          aiDiv.appendChild(actions);
        } else if (ev.error) {
          body.textContent = '[erro] ' + ev.error;
          statSpan.textContent = '';
        }
      }
    }
  } catch (e) {
    aborted = (e && e.name === 'AbortError');
    if (aborted) {
      statSpan.textContent = accumulated ? '(interrompido)' : '(interrompido antes do primeiro token)';
      if (accumulated) { body.innerHTML = renderMarkdown(accumulated); aiDiv.dataset.raw = accumulated; lastReply = accumulated; }
      else body.textContent = '';
    } else {
      body.textContent = accumulated || ('[erro de rede] ' + e);
      statSpan.textContent = '';
    }
  }
  setGenerating(false);
  box.focus();
  refreshIdentity();
}

const promptBox = document.getElementById('prompt');
promptBox.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
promptBox.addEventListener('input', () => {
  promptBox.style.height = 'auto';
  promptBox.style.height = Math.min(140, promptBox.scrollHeight) + 'px';
});
</script>
</body>
</html>
)HTML";

// -----------------------------------------------------------------------------
// JSON minimalista — só o suficiente pro schema fixo que essa API usa.
// Não é um parser JSON genérico de propósito (evita puxar dependência
// externa só pra isso).
// -----------------------------------------------------------------------------
static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                else out += c;
        }
    }
    return out;
}

// (leitura de strings JSON: usa luna::json::get_string, que trata \u)

static bool json_get_bool(const std::string& body, const std::string& key, bool& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p);
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (body.compare(p, 4, "true") == 0) { out = true; return true; }
    if (body.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

// -----------------------------------------------------------------------------
// HTTP mínimo: lê a request line + headers, acha Content-Length, lê o
// corpo. Suporta só GET e POST, que é tudo que essa API precisa.
// -----------------------------------------------------------------------------
struct HttpRequest {
    std::string method, path, body, auth;
};

static bool recv_all(sock_t fd, std::string& buf, size_t want_at_least) {
    char tmp[4096];
    while (buf.size() < want_at_least) {
#if defined(_WIN32)
        int n = recv(fd, tmp, sizeof(tmp), 0);
#else
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return buf.size() > 0;
        buf.append(tmp, (size_t)n);
    }
    return true;
}

static bool read_request(sock_t fd, HttpRequest& req) {
    std::string buf;
    char tmp[4096];
    size_t header_end = std::string::npos;
    // lê até achar o fim dos headers (\r\n\r\n), com um teto de segurança
    while (header_end == std::string::npos && buf.size() < (1 << 20)) {
#if defined(_WIN32)
        int n = recv(fd, tmp, sizeof(tmp), 0);
#else
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        header_end = buf.find("\r\n\r\n");
    }
    if (header_end == std::string::npos) return false;

    std::string headers = buf.substr(0, header_end);
    std::string rest = buf.substr(header_end + 4);

    size_t line_end = headers.find("\r\n");
    std::string request_line = headers.substr(0, line_end);
    size_t sp1 = request_line.find(' ');
    size_t sp2 = request_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = request_line.substr(0, sp1);
    req.path = request_line.substr(sp1 + 1, sp2 - sp1 - 1);

    size_t content_length = 0;
    static constexpr size_t kMaxBody = 4u << 20;  // 4 MB: prompt + JSON
    size_t p = 0;
    while (p < headers.size()) {
        size_t nl = headers.find("\r\n", p);
        if (nl == std::string::npos) nl = headers.size();
        std::string line = headers.substr(p, nl - p);
        std::string lower = line;
        for (auto& c : lower) c = (char)std::tolower((unsigned char)c);
        if (lower.rfind("authorization:", 0) == 0) {
            std::string v = line.substr(14);
            size_t b = v.find_first_not_of(" \t");
            if (b != std::string::npos) v = v.substr(b);
            if (v.rfind("Bearer ", 0) == 0) v = v.substr(7);
            req.auth = v;
        }
        if (lower.rfind("x-api-key:", 0) == 0) {
            std::string v = line.substr(10);
            size_t b = v.find_first_not_of(" \t");
            if (b != std::string::npos) req.auth = v.substr(b);
        }
        if (lower.rfind("content-length:", 0) == 0) {
            long long v = std::atoll(line.c_str() + 15);
            if (v < 0) return false;
            content_length = (size_t)v;
            if (content_length > kMaxBody) return false;  // 413 seria o ideal; fechar já basta aqui
        }
        p = nl + 2;
    }

    req.body = rest;
    if (req.body.size() < content_length) {
        recv_all(fd, req.body, content_length);
    }
    return true;
}

static void send_response(sock_t fd, int status, const char* status_text,
                           const std::string& content_type, const std::string& body) {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n";
    resp += "Content-Type: " + content_type + "\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    resp += "Connection: close\r\n";
    resp += "Access-Control-Allow-Origin: *\r\n";
    resp += "\r\n";
    resp += body;
#if defined(_WIN32)
    send(fd, resp.data(), (int)resp.size(), 0);
#else
    send(fd, resp.data(), resp.size(), 0);
#endif
}

static bool send_raw(sock_t fd, const std::string& data) {
    // send() pode enviar só parte dos bytes: sem o loop, respostas
    // grandes (stream de tokens) saíam cortadas no meio, sem erro.
    size_t sent = 0;
    while (sent < data.size()) {
#if defined(_WIN32)
        int n = send(fd, data.data() + sent, (int)(data.size() - sent), 0);
        if (n <= 0) return false;
#else
        ssize_t n = send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) return false;
#endif
        sent += (size_t)n;
    }
    return true;
}

// Nome de arquivo seguro dentro de outputs/: só letras, dígitos,
// '-', '_' e '.', sem "..", sem barras e com teto de tamanho. Antes,
// só as barras eram removidas — ".." passava e "outputs/.." era
// tentado (falhava, mas por acidente, não por validação).
static std::string sanitize_filename(const std::string& name) {
    std::string base;
    for (char c : name) {
        unsigned char u = (unsigned char)c;
        if ((u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9') ||
            c == '-' || c == '_' || c == '.')
            base += c;
    }
    while (!base.empty() && base.front() == '.') base.erase(base.begin());
    if (base.empty() || base == "..") base = "resposta.txt";
    if (base.size() > 128) base.resize(128);
    return base;
}

// ---- Streaming de verdade via HTTP chunked transfer encoding ----
// Cada chunk: "<tamanho em hex>\r\n<dados>\r\n" ; termina com "0\r\n\r\n".
// É isso que deixa o navegador (via fetch + ReadableStream) mostrar cada
// token assim que ele é gerado, em vez de esperar a resposta inteira —
// o mesmo princípio por trás do streaming que o DeepSeek/ChatGPT mostram.
static void send_chunked_headers(sock_t fd) {
    std::string head =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/x-ndjson; charset=utf-8\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n" // desliga buffering se tiver um proxy tipo nginx na frente
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n"
        "\r\n";
    send_raw(fd, head);
}

static bool send_chunk(sock_t fd, const std::string& data) {
    if (data.empty()) return true;
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%zx\r\n", data.size());
    if (!send_raw(fd, hex)) return false;
    if (!send_raw(fd, data)) return false;
    return send_raw(fd, "\r\n");
}

static void send_chunked_end(sock_t fd) {
    send_raw(fd, "0\r\n\r\n");
}

// -----------------------------------------------------------------------------
// Estado compartilhado do servidor: um modelo carregado por vez, acesso
// serializado por mutex (o motor de inferência não é thread-safe pra
// chamadas concorrentes de forward() no mesmo ChatState).
// -----------------------------------------------------------------------------
static ChatState   g_state;
static CalculadoraCusto g_custo;
static long long g_req_counter = 0;
static bool auth_ok(const HttpRequest& req) {
    if (!apikey_existe("")) return true;  // sem chave gerada = aberto (local)
    return apikey_verificar("", req.auth);
}
static std::mutex  g_mutex;
static std::string g_models_dir;

// Resposta é um stream de linhas JSON (newline-delimited JSON, "ndjson"):
// uma linha por token assim que ele é gerado — {"type":"token",...} — e
// uma linha final {"type":"done",...} com o resumo. É assim que o
// navegador consegue mostrar o texto aparecendo em tempo real, igual o
// DeepSeek/ChatGPT fazem, em vez de esperar a resposta inteira pronta.
static void handle_generate(const HttpRequest& req, sock_t fd) {
    std::string prompt;
    if (!json::get_string(req.body, "prompt", prompt) || prompt.empty()) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"error\":\"campo 'prompt' obrigatorio\"}");
        return;
    }
    double max_tokens = 200, temp = 0.7;
    bool reset = false;
    json::get_number(req.body, "max_tokens", max_tokens);
    json::get_number(req.body, "temp", temp);
    json_get_bool(req.body, "reset", reset);
    // Valores fora da faixa (ex: max_tokens=-5, temp=99) antes iam direto
    // para o sampler/motor. Trava em limites seguros.
    if (!(max_tokens >= 1)) max_tokens = 200;
    if (max_tokens > 4096) max_tokens = 4096;
    if (!(temp >= 0.f) || temp > 2.f) temp = 0.7;

    std::string save_as;
    bool has_save = json::get_string(req.body, "save_as", save_as);

    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_state.backend) {
        send_response(fd, 503, "Service Unavailable", "application/json", "{\"error\":\"nenhum modelo carregado\"}");
        return;
    }
    if (reset) reset_conversation(g_state);   // apaga a conversa em memória
    g_state.sampling.temperature = (float)temp;
    g_state.sampling.repeat_penalty = 1.25f;
    g_state.max_tokens = (int)max_tokens;
    chat_init(g_state, false);

    send_chunked_headers(fd);
    bool conn_alive = true;
    int generated_tokens = 0;

    auto t0 = std::chrono::steady_clock::now();
    std::string text = chat_reply(g_state, prompt, /*stream_stdout=*/false, /*live_stats=*/false,
        [&](const std::string& piece, int n_so_far, double dt_ms) {
            if (!conn_alive) return; // se o navegador fechou a aba, para de tentar mandar
            generated_tokens = n_so_far;
            double avg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::string line = "{\"type\":\"token\",\"text\":\"" + json_escape(piece) + "\","
                                "\"n\":" + std::to_string(n_so_far) + ","
                                "\"dt_ms\":" + std::to_string(dt_ms) + ","
                                "\"tok_per_s\":" + std::to_string(avg > 0 ? n_so_far/avg : 0.0) + "}\n";
            conn_alive = send_chunk(fd, line);
        });
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::string saved_field;
    if (has_save && !save_as.empty()) {
        std::string base = sanitize_filename(save_as);
        std::string out_path = "outputs/" + base;
        if (save_text_to_file(out_path, text)) {
            saved_field = ",\"saved_to\":\"" + json_escape(out_path) + "\"";
        } else {
            saved_field = ",\"save_error\":\"nao foi possivel escrever o arquivo\"";
        }
    }

    // Antes, "tokens" era uma estimativa (tamanho/3): a contagem real
    // já vem do callback, token a token.
    int approx_tokens = generated_tokens;
    g_custo.registrar(g_state.identity.name, (long long)prompt.size() / 3, approx_tokens);
    // Ramificação (1.8.4): a página mostra a marca quando o turno trocou
    // de ramificação (o resumo + últimos turnos foram herdados).
    std::string branch_field = ",\"branch\":" + std::to_string(g_state.branch);
    if (!g_state.branch_note.empty())
        branch_field += ",\"branch_note\":\"" + json_escape(g_state.branch_note) + "\"";
    std::string done_line = "{\"type\":\"done\",\"text\":\"" + json_escape(text) + "\","
                             "\"tokens\":" + std::to_string(approx_tokens) + ","
                             "\"elapsed_s\":" + std::to_string(el) + ","
                             "\"tok_per_s\":" + std::to_string(el > 0 ? approx_tokens/el : 0.0) +
                             branch_field + saved_field + "}\n";
    if (conn_alive) send_chunk(fd, done_line);
    send_chunked_end(fd);
}

static void handle_models(sock_t fd) {
    auto models = discover_models(g_models_dir);
    std::string body = "{\"loaded\":\"" + json_escape(g_state.model_path) + "\",\"models\":[";
    for (size_t i = 0; i < models.size(); ++i) {
        if (i) body += ",";
        body += "{\"filename\":\"" + json_escape(models[i].filename) + "\","
                "\"arch\":\"" + json_escape(models[i].arch) + "\","
                "\"runnable\":" + std::string(is_runnable_model(models[i]) ? "true" : "false") + ","
                "\"ok\":" + std::string(models[i].load_ok ? "true" : "false") + ","
                "\"size_mb\":" + std::to_string(models[i].size_mb) + "}";
    }
    body += "]}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

// Validação barata antes de trocar o modelo no servidor: lê o header
// GGUF (mmap, sem carregar pesos), confere arquitetura e quantizações.
// Sem isso, um arquivo ruim derrubaria o modelo atual antes de falhar —
// e no celular, com pouca RAM, carregar dois modelos ao mesmo tempo para
// validar (um rascunho + o atual) poderia estourar a memória.
static std::string validate_model_file(const std::string& path) {
    GgufFile g;
    if (!g.load(path)) return "nao consegui ler o arquivo (corrompido ou nao e GGUF)";
    std::string arch = g.arch();
    if (!create_backend(arch)) {
        std::string msg = arch_support_message(arch);
        return "arquitetura '" + arch + "' sem backend" + (msg.empty() ? "" : " -- " + msg);
    }
    for (const auto& t : g.tensors()) {
        if (!get_dequant(t.type)) {
            const char* motivo = ggml_type_unsupported_reason((GgmlType)t.type);
            return std::string("quantizacao sem suporte: ") + ggml_type_name((GgmlType)t.type) +
                   (motivo ? std::string(" -- ") + motivo : "");
        }
    }
    return "";
}

// POST /api/model {"model": "<nome, parte do nome ou caminho>"}
// Troca o modelo carregado sem reiniciar o servidor. Outro modelo =
// outra conversa: o histórico é limpo (reset_conversation). Se a troca
// falhar na validação, o modelo atual continua carregado. Se falhar
// DEPOIS da validação (só falta de tensor no backend), o servidor fica
// sem modelo mas vivo — outro /api/model carrega um modelo bom.
static void handle_model(const HttpRequest& req, sock_t fd) {
    std::string query;
    if (!json::get_string(req.body, "model", query) || query.empty()) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"campo 'model' obrigatorio (nome, parte do nome ou caminho)\"}");
        return;
    }
    std::vector<std::string> dirs;
    if (!g_models_dir.empty()) dirs.push_back(g_models_dir);
    for (auto& d : default_model_dirs()) dirs.push_back(d);
    std::string path;
    std::vector<ModelEntry> candidates;
    if (!resolve_model_path(query, dirs, path, candidates, ResolveKind::Runnable)) {
        std::string body = "{\"ok\":false,\"error\":\"modelo nao encontrado ou ambiguo\"";
        if (!candidates.empty()) {
            body += ",\"candidates\":[";
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (i) body += ",";
                body += "\"" + json_escape(candidates[i].filename) + "\"";
            }
            body += "]";
        }
        body += "}";
        send_response(fd, 404, "Not Found", "application/json", body);
        return;
    }
    std::string bad = validate_model_file(path);
    if (!bad.empty()) {
        send_response(fd, 422, "Unprocessable Entity", "application/json", "{\"ok\":false,\"error\":\"" + json_escape(bad) + "\"}");
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!load_model_smart(g_state, path, false)) {
        g_state.backend.reset();
        g_state.model_path.clear();
        g_state.identity = ModelIdentity{};
        g_state.tokens_seen.clear();
        g_state.cached_pos = 0;
        g_state.initialized = false;
        send_response(fd, 503, "Service Unavailable", "application/json", "{\"ok\":false,\"error\":\"falha ao carregar o modelo (o modelo anterior foi descarregado)\"}");
        return;
    }
    reset_conversation(g_state);
    const ModelIdentity& d = g_state.identity;
    std::string body = "{\"ok\":true,\"name\":\"" + json_escape(d.name) + "\",\"arch\":\"" + json_escape(d.arch) +
        "\",\"quant\":\"" + json_escape(d.quant) + "\",\"params\":" + std::to_string(d.params) + "}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

// POST /api/reset — limpa a conversa atual (janela + histórico em memória).
static void handle_reset(sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    reset_conversation(g_state);
    send_response(fd, 200, "OK", "application/json", "{\"ok\":true}");
}

static void handle_save(const HttpRequest& req, sock_t fd) {
    std::string text, filename;
    if (!json::get_string(req.body, "text", text) || !json::get_string(req.body, "filename", filename)) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"campos 'text' e 'filename' obrigatorios\"}");
        return;
    }
    std::string base = sanitize_filename(filename);
    std::string out_path = "outputs/" + base;
    bool ok = save_text_to_file(out_path, text);
    std::string body = ok
        ? "{\"ok\":true,\"path\":\"" + json_escape(out_path) + "\"}"
        : "{\"ok\":false,\"error\":\"nao foi possivel escrever o arquivo\"}";
    send_response(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error", "application/json; charset=utf-8", body);
}

static void handle_identity(sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const ModelIdentity& d = g_state.identity;
    std::string body = "{\"loaded\":" + std::string(g_state.backend ? "true" : "false") +
        ",\"name\":\"" + json_escape(d.name) + "\",\"arch\":\"" + json_escape(d.arch) +
        "\",\"quant\":\"" + json_escape(d.quant) + "\",\"params\":" + std::to_string(d.params) +
        ",\"ctx_train\":" + std::to_string(d.ctx_train) + ",\"ctx_max\":" + std::to_string(d.ctx_max) +
        ",\"ctx_active\":" + std::to_string(g_state.backend ? context_budget(g_state) : 0) +
        ",\"turns\":" + std::to_string(g_state.history.size()) +
        ",\"branch\":" + std::to_string(g_state.branch) +
        ",\"branches\":" + std::to_string(g_state.branch_starts.size()) + "}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_history(sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    size_t from = g_state.history.size() > 40 ? g_state.history.size() - 40 : 0;
    std::string body = "{\"turns\":[";
    for (size_t i = from; i < g_state.history.size(); ++i) {
        if (i > from) body += ",";
        body += "{\"u\":\"" + json_escape(g_state.history[i].user) + "\",\"a\":\"" + json_escape(g_state.history[i].assistant) + "\"}";
    }
    body += "]}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_v1_models(sock_t fd) {
    auto models = discover_models(g_models_dir);
    std::vector<std::string> ids;
    for (auto& m : models) if (is_runnable_model(m)) ids.push_back(m.filename);
    send_response(fd, 200, "OK", "application/json; charset=utf-8",
                  api_openai::build_models_response(ids, (int64_t)std::time(nullptr)));
}
static void handle_v1_chat(const HttpRequest& req, sock_t fd) {
    api_openai::ChatCompletionRequest cr; std::string erro;
    if (!api_openai::parse_chat_completion_request(req.body, cr, erro)) {
        send_response(fd, 400, "Bad Request", "application/json", api_openai::build_error_response(erro));
        return;
    }
    std::string prompt;
    for (auto& m : cr.messages) if (m.role == "user") prompt = m.content;
    if (prompt.empty() && !cr.messages.empty()) prompt = cr.messages.back().content;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_state.backend) {
        send_response(fd, 503, "Service Unavailable", "application/json",
                      api_openai::build_error_response("nenhum modelo carregado", "server_error"));
        return;
    }
    if (cr.has_temperature) g_state.sampling.temperature = (float)cr.temperature;
    g_state.sampling.repeat_penalty = 1.25f;
    if (cr.max_tokens > 0) g_state.max_tokens = std::min(cr.max_tokens, 4096);
    chat_init(g_state, false);
    std::string id = api_openai::format_completion_id((uint64_t)++g_req_counter);
    int64_t created = (int64_t)std::time(nullptr);
    std::string model = cr.model.empty() ? g_state.identity.name : cr.model;
    int gen = 0;
    if (cr.stream) {
        std::string head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        send_raw(fd, head);
        send_raw(fd, api_openai::build_chat_completion_chunk_sse(id, created, model, "", "", true));
        std::string text = chat_reply(g_state, prompt, false, false,
            [&](const std::string& piece, int n, double) {
                gen = n;
                send_raw(fd, api_openai::build_chat_completion_chunk_sse(id, created, model, piece));
            });
        (void)text;
        send_raw(fd, api_openai::build_chat_completion_chunk_sse(id, created, model, "", "stop"));
        send_raw(fd, api_openai::build_stream_done_sse());
    } else {
        std::string text = chat_reply(g_state, prompt, false, false,
            [&](const std::string&, int n, double) { gen = n; });
        send_response(fd, 200, "OK", "application/json; charset=utf-8",
            api_openai::build_chat_completion_response(id, created, model, text, "stop",
                (int)prompt.size() / 3, gen));
    }
    g_custo.registrar(model, (long long)prompt.size() / 3, gen);
}
static void handle_custo(sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    send_response(fd, 200, "OK", "text/plain; charset=utf-8", g_custo.relatorio());
}

static void handle_connection(sock_t fd) {
    HttpRequest req;
    if (read_request(fd, req)) {
        std::string path = req.path;
        size_t qm = path.find('?');
        if (qm != std::string::npos) path = path.substr(0, qm);

        bool precisa_auth = path.rfind("/api/", 0) == 0 || path.rfind("/v1/", 0) == 0;
        if (precisa_auth && !auth_ok(req)) {
            send_response(fd, 401, "Unauthorized", "application/json",
                          api_openai::build_error_response("chave de API ausente ou invalida", "authentication_error"));
        } else if (req.method == "GET" && path == "/") {
            send_response(fd, 200, "OK", "text/html; charset=utf-8", webui_html());
        } else if (req.method == "GET" && path == "/v1/models") {
            handle_v1_models(fd);
        } else if (req.method == "POST" && path == "/v1/chat/completions") {
            handle_v1_chat(req, fd);
        } else if (req.method == "GET" && path == "/api/custo") {
            handle_custo(fd);
        } else if (req.method == "GET" && path == "/api/models") {
            handle_models(fd);
        } else if (req.method == "GET" && path == "/api/identity") {
            handle_identity(fd);
        } else if (req.method == "GET" && path == "/api/history") {
            handle_history(fd);
        } else if (req.method == "POST" && path == "/api/generate") {
            handle_generate(req, fd);
        } else if (req.method == "POST" && path == "/api/model") {
            handle_model(req, fd);
        } else if (req.method == "POST" && path == "/api/reset") {
            handle_reset(fd);
        } else if (req.method == "POST" && path == "/api/save") {
            handle_save(req, fd);
        } else if (req.method == "OPTIONS") {
            send_response(fd, 204, "No Content", "text/plain", "");
        } else {
            send_response(fd, 404, "Not Found", "application/json", "{\"error\":\"rota nao encontrada\"}");
        }
    }
    LUNA_CLOSESOCK(fd);
}

int run_http_server(int port, const std::string& initial_model, const std::string& models_dir,
                     int ctx) {
    g_models_dir = models_dir;
    g_state.ctx_budget = ctx;
    g_custo.carregar_config("");
    if (apikey_existe("")) std::fprintf(stderr, "[serve] chave de API ativa: /api e /v1 exigem Authorization: Bearer <chave>\n");

#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2,2), &wsa) != 0) {
        std::fprintf(stderr, "falha ao iniciar winsock\n");
        return 1;
    }
#endif

    if (!initial_model.empty()) {
        if (load_model_smart(g_state, initial_model, true)) {
            std::fprintf(stderr, "[serve] modelo carregado; a conversa vive so em memoria (nada persiste entre reinicios)\n");
        } else {
            std::fprintf(stderr, "nao foi possivel carregar o modelo inicial — servidor sobe sem modelo, use /api/models pra ver as opcoes\n");
        }
    } else {
        std::fprintf(stderr, "nenhum modelo inicial passado (-m) — suba com -m ou use um endpoint depois de implementar troca de modelo\n");
    }

    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == LUNA_INVALID_SOCK) { std::fprintf(stderr, "falha ao criar socket\n"); return 1; }

    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY; // escuta em todas as interfaces — dá
                                        // pra acessar de outro aparelho na
                                        // mesma rede local, não só localhost
    addr.sin_port = htons((uint16_t)port);

    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) {
        std::fprintf(stderr, "falha ao fazer bind na porta %d (ja esta em uso?)\n", port);
        return 1;
    }
    if (listen(srv, 16) != 0) {
        std::fprintf(stderr, "falha ao escutar na porta %d\n", port);
        return 1;
    }

    std::fprintf(stderr,
        "\nluna-lite servidor rodando em http://0.0.0.0:%d\n"
        "  - nesse mesmo aparelho: http://localhost:%d\n"
        "  - de outro aparelho na mesma rede: http://<ip-deste-aparelho>:%d\n"
        "Ctrl+C pra parar.\n\n", port, port, port);

    while (true) {
        sockaddr_in cli{};
#if defined(_WIN32)
        int cli_len = sizeof(cli);
#else
        socklen_t cli_len = sizeof(cli);
#endif
        sock_t fd = accept(srv, (sockaddr*)&cli, &cli_len);
        if (fd == LUNA_INVALID_SOCK) continue;
        // Uma thread por conexão — simples, e como as requisições reais
        // (geração) serializam no g_mutex de qualquer forma, não tem
        // problema de corrida; só paraleliza a parte de I/O de rede.
        std::thread(handle_connection, fd).detach();
    }

    LUNA_CLOSESOCK(srv);
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}

}
