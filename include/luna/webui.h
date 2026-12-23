#pragma once

// =============================================================================
// luna/webui.h — interface web do luna-lite (header-only, sem dependência)
//
// Página de chat completa (HTML/CSS/JS embutidos numa string), sem nenhum
// recurso externo: nem CDN, nem fonte, nem imagem. Funciona offline na rede
// local, no PC e no celular (layout responsivo, gaveta de ajustes no mobile).
//
// Integração (quem serve é o httpserver.cpp; este header não abre socket):
//
//     #include "luna/webui.h"
//     send_response(fd, 200, "OK", "text/html; charset=utf-8",
//                   luna::webui_html());   // const std::string& (drop-in)
//
// Endpoints que a página consome — exatamente os que o httpserver.cpp já
// expõe hoje (conferidos no código, nada inventado):
//
//   GET  /api/identity  {loaded,name,arch,quant,params,ctx_train,ctx_max,
//                        ctx_active,turns,branch,branches}
//   GET  /api/models    {loaded,models:[{filename,arch,runnable,ok,size_mb}]}
//   GET  /api/history   {turns:[{u,a}]}            (últimos 40 turnos)
//   POST /api/generate  {prompt,temp,max_tokens}   -> stream NDJSON chunked:
//                        {"type":"token","text":..,"n":..,"dt_ms":..,
//                         "tok_per_s":..} por token e, no fim,
//                        {"type":"done","text":..,"tokens":..,"elapsed_s":..,
//                         "tok_per_s":..,"branch":..,"branch_note"?,
//                         "saved_to"?}; erro = JSON {"error":..} (400/503)
//   POST /api/model     {model} -> {ok,name,arch,quant,params} ou
//                        {ok:false,error,candidates?} (troca limpa a conversa)
//   POST /api/reset     -> {ok:true}
//   POST /api/save      {text,filename} -> {ok,path} | {ok:false,error}
//
// Chave de API: o campo "Chave de API" nos ajustes manda
// "Authorization: Bearer <chave>" em TODAS as chamadas (fetch same-origin,
// sem preflight). O servidor atual ainda não lê esse header (read_request só
// procura Content-Length), então hoje a chave é ignorada sem quebrar nada;
// quando a autenticação entrar no servidor, basta ele aceitar Bearer — a
// página já responde 401/403 pedindo pra conferir a chave. A chave fica só
// no navegador (localStorage), nunca vai na URL.
//
// Segurança do render: todo texto (usuário e modelo) passa por escapeHtml
// ANTES do markdown mínimo; link só vira <a> se for http/https.
// =============================================================================

#include <string>
#include <string_view>

namespace luna {

inline constexpr std::string_view WEBUI_HTML = R"LUNAHTML(<!DOCTYPE html>
<html lang="pt-BR" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="dark light">
<title>Luna — chat local</title>
<style>
  :root, [data-theme="dark"] {
    --bg: #0b0e14; --bg-2: #0e1219; --panel: #131824; --panel-2: #171d2c;
    --text: #e9ecf4; --muted: #98a2b8; --faint: #67718a;
    --accent: #6d8dff; --accent-2: #9a6dff; --accent-text: #ffffff;
    --bubble-user: linear-gradient(135deg, #3556c9, #5b4bc4);
    --bubble-ai: #151b29; --border: #232b3f; --border-soft: #1b2233;
    --input: #0e1320; --code-bg: #0a0d14; --code-text: #d7e0f2;
    --ok: #3ecf8e; --warn: #f5b84c; --danger: #f0564f;
    --shadow: 0 18px 50px rgba(0,0,0,.45);
    --glow: radial-gradient(900px 480px at 75% -10%, rgba(109,141,255,.16), transparent 60%),
            radial-gradient(700px 420px at 0% 110%, rgba(154,109,255,.10), transparent 60%);
  }
  [data-theme="light"] {
    --bg: #f4f6fb; --bg-2: #eef1f8; --panel: #ffffff; --panel-2: #f7f9fd;
    --text: #171c28; --muted: #5b6579; --faint: #8a93a8;
    --accent: #2f5fe8; --accent-2: #7a4fe0; --accent-text: #ffffff;
    --bubble-user: linear-gradient(135deg, #2f5fe8, #6a45d8);
    --bubble-ai: #ffffff; --border: #dde3ef; --border-soft: #e7ebf4;
    --input: #ffffff; --code-bg: #141a28; --code-text: #d7e0f2;
    --ok: #12805c; --warn: #b7791f; --danger: #d92d20;
    --shadow: 0 18px 50px rgba(30,45,90,.14);
    --glow: radial-gradient(900px 480px at 75% -10%, rgba(47,95,232,.10), transparent 60%);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--glow), var(--bg); color: var(--text);
    font-family: -apple-system, system-ui, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
    display: flex; height: 100dvh; overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }
  button { font-family: inherit; cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
  :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .hidden { display: none !important; }

  /* ---------- barra lateral / gaveta de ajustes ---------- */
  #sidebar {
    width: 300px; flex: 0 0 300px; display: flex; flex-direction: column;
    background: var(--panel); border-right: 1px solid var(--border-soft);
    padding: calc(16px + env(safe-area-inset-top, 0px)) 16px calc(14px + env(safe-area-inset-bottom, 0px));
    overflow-y: auto; z-index: 30;
  }
  .brand { display: flex; align-items: center; gap: 11px; margin-bottom: 16px; }
  .brand .moon {
    width: 40px; height: 40px; flex: 0 0 40px; border-radius: 12px;
    display: grid; place-items: center; color: #fff;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    box-shadow: 0 6px 18px rgba(109,141,255,.35);
  }
  .brand h1 { font-size: 17px; margin: 0; letter-spacing: .2px; }
  .brand small { color: var(--muted); font-size: 12px; display: block; margin-top: 1px; }
  .card {
    background: var(--panel-2); border: 1px solid var(--border-soft);
    border-radius: 14px; padding: 12px; margin-bottom: 12px;
  }
  .card h2 {
    font-size: 11px; text-transform: uppercase; letter-spacing: .12em;
    color: var(--faint); margin: 0 0 10px; font-weight: 700;
  }
  #identityName { font-size: 14px; font-weight: 650; word-break: break-word; }
  #identityMeta { font-size: 12px; color: var(--muted); margin-top: 3px; line-height: 1.5; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--faint); margin-right: 6px; }
  .dot.on { background: var(--ok); box-shadow: 0 0 0 3px color-mix(in srgb, var(--ok) 22%, transparent); }
  label.field { display: block; font-size: 12.5px; color: var(--muted); margin-bottom: 10px; }
  label.field > span { display: flex; justify-content: space-between; margin-bottom: 5px; }
  label.field output { color: var(--text); font-variant-numeric: tabular-nums; font-weight: 600; }
  select, input[type="number"], input[type="password"], input[type="text"] {
    width: 100%; background: var(--input); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 10px; font-size: 14px; font-family: inherit;
  }
  input[type="range"] { width: 100%; accent-color: var(--accent); margin: 2px 0 0; }
  .keyrow { display: flex; gap: 6px; }
  .keyrow input { flex: 1; min-width: 0; }
  .hint { font-size: 11.5px; color: var(--faint); line-height: 1.45; margin-top: 6px; }
  .btn {
    border: 1px solid var(--border); background: transparent; color: var(--text);
    border-radius: 10px; padding: 9px 12px; font-size: 13.5px; font-weight: 550;
  }
  .btn:hover:not(:disabled) { border-color: var(--accent); }
  .btn.wide { width: 100%; margin-bottom: 8px; text-align: left; }
  .btn.small { padding: 8px 10px; font-size: 12.5px; white-space: nowrap; }
  .sidefoot { margin-top: auto; font-size: 11.5px; color: var(--faint); line-height: 1.5; padding-top: 10px; }
  #backdrop { display: none; }

  /* ---------- área principal ---------- */
  main { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  header {
    display: flex; align-items: center; gap: 10px;
    padding: calc(10px + env(safe-area-inset-top, 0px)) 16px 10px;
    border-bottom: 1px solid var(--border-soft);
    background: color-mix(in srgb, var(--panel) 72%, transparent);
    backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  }
  #menuBtn { display: none; }
  .iconbtn {
    border: 1px solid var(--border); background: transparent; color: var(--text);
    width: 38px; height: 38px; border-radius: 10px; font-size: 16px; flex: 0 0 auto;
    display: grid; place-items: center;
  }
  #headTitle { min-width: 0; flex: 1; }
  #headTitle .t { font-weight: 650; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #headTitle .s { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  /* indicador de velocidade */
  #speed {
    display: flex; align-items: center; gap: 9px; flex: 0 0 auto;
    border: 1px solid var(--border); border-radius: 999px; padding: 5px 13px 5px 10px;
    background: var(--panel-2); font-variant-numeric: tabular-nums;
  }
  #speed .pulse { width: 9px; height: 9px; border-radius: 50%; background: var(--faint); flex: 0 0 auto; }
  #speed.live .pulse { background: var(--ok); animation: pulse 1s ease-in-out infinite; }
  @keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--ok) 45%, transparent); }
                     50% { box-shadow: 0 0 0 6px transparent; } }
  #speedVal { font-size: 16px; font-weight: 750; line-height: 1; }
  #speedVal small { font-size: 11px; font-weight: 600; color: var(--muted); }
  #speedSub { font-size: 11px; color: var(--muted); line-height: 1.25; }

  #status {
    margin: 12px auto 0; width: min(820px, calc(100% - 24px));
    padding: 10px 13px; border-radius: 12px; font-size: 13.5px; line-height: 1.45;
    background: var(--panel); border: 1px solid var(--border);
  }
  #status.error { border-color: var(--danger); color: var(--danger); }

  #log { flex: 1; overflow-y: auto; padding: 22px 16px 10px; scroll-behavior: smooth; }
  .col { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
  .row { display: flex; gap: 10px; align-items: flex-start; animation: rise .25s ease both; }
  @keyframes rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
  .row.user { flex-direction: row-reverse; }
  .avatar {
    width: 30px; height: 30px; flex: 0 0 30px; border-radius: 50%;
    display: grid; place-items: center; font-size: 12px; font-weight: 700; color: #fff;
    background: linear-gradient(135deg, var(--accent), var(--accent-2)); margin-top: 2px;
  }
  .row.user .avatar { background: var(--panel-2); color: var(--muted); border: 1px solid var(--border); }
  .msg { max-width: min(88%, 680px); padding: 11px 15px; border-radius: 16px; line-height: 1.6; font-size: 15px; overflow-wrap: break-word; }
  .row.user .msg { background: var(--bubble-user); color: #fff; border-bottom-right-radius: 5px; white-space: pre-wrap; box-shadow: var(--shadow); }
  .row.ai .msg { background: var(--bubble-ai); border: 1px solid var(--border-soft); border-bottom-left-radius: 5px; }
  .msg .body > :first-child { margin-top: 0; }
  .msg .body > :last-child { margin-bottom: 0; }
  .msg p { margin: 0 0 9px; }
  .msg h3, .msg h4, .msg h5 { margin: 14px 0 7px; line-height: 1.3; }
  .msg ul, .msg ol { margin: 6px 0 10px; padding-left: 22px; }
  .msg li { margin: 3px 0; }
  .msg blockquote { margin: 8px 0; padding: 2px 12px; border-left: 3px solid var(--accent); color: var(--muted); }
  .msg hr { border: none; border-top: 1px solid var(--border); margin: 12px 0; }
  .msg a { color: var(--accent); }
  .msg code {
    background: var(--code-bg); color: var(--code-text); padding: 1px 6px; border-radius: 6px;
    font-size: 13px; font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  }
  .codeblock { margin: 10px 0; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
  .codehead {
    display: flex; justify-content: space-between; align-items: center;
    background: var(--code-bg); color: var(--muted); padding: 5px 8px 5px 12px; font-size: 12px;
  }
  .codehead button {
    border: 1px solid var(--border); background: transparent; color: var(--code-text);
    border-radius: 7px; padding: 3px 9px; font-size: 12px;
  }
  .codeblock pre { margin: 0; padding: 12px; background: var(--code-bg); overflow-x: auto; }
  .codeblock pre code { background: none; padding: 0; font-size: 13px; line-height: 1.5; }
  .row.ai.streaming .body::after {
    content: ""; display: inline-block; width: 8px; height: 15px; margin-left: 3px;
    vertical-align: -2px; border-radius: 2px; background: var(--accent);
    animation: blink 1s steps(1) infinite;
  }
  @keyframes blink { 50% { opacity: 0; } }
  .typing { display: inline-flex; gap: 5px; padding: 7px 2px; }
  .typing span { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); animation: tb 1.2s infinite; }
  .typing span:nth-child(2) { animation-delay: .2s; } .typing span:nth-child(3) { animation-delay: .4s; }
  @keyframes tb { 0%,80%,100% { opacity: .25; transform: none; } 40% { opacity: 1; transform: translateY(-2px); } }
  .meta { display: flex; align-items: center; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
  .stats { font-size: 11.5px; color: var(--faint); font-variant-numeric: tabular-nums; }
  .meta button {
    border: 1px solid var(--border-soft); background: transparent; color: var(--muted);
    border-radius: 7px; padding: 3px 9px; font-size: 12px;
  }
  .meta button:hover { color: var(--text); border-color: var(--accent); }
  .branch-note { text-align: center; font-size: 12px; color: var(--faint); }

  #empty { text-align: center; padding: 7vh 10px 0; }
  #empty .big { font-size: 44px; margin-bottom: 8px; }
  #empty h2 { margin: 0 0 6px; font-size: 22px; }
  #empty p { color: var(--muted); margin: 0 auto 20px; max-width: 460px; line-height: 1.55; font-size: 14.5px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
  .chip {
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    border-radius: 999px; padding: 9px 15px; font-size: 13.5px;
  }
  .chip:hover { border-color: var(--accent); }

  /* ---------- caixa de escrever ---------- */
  #composerWrap { padding: 10px 16px calc(10px + env(safe-area-inset-bottom, 0px)); }
  #composer {
    max-width: 820px; margin: 0 auto; display: flex; gap: 8px; align-items: flex-end;
    background: var(--panel); border: 1px solid var(--border); border-radius: 18px;
    padding: 8px; box-shadow: var(--shadow);
  }
  #composer:focus-within { border-color: var(--accent); }
  #prompt {
    flex: 1; min-width: 0; resize: none; border: none; background: transparent; color: var(--text);
    padding: 9px 10px; font-size: 16px; font-family: inherit; line-height: 1.45; max-height: 160px;
  }
  #prompt:focus { outline: none; }
  #send, #stopBtn {
    border: none; border-radius: 13px; min-height: 42px; padding: 0 18px;
    font-size: 14.5px; font-weight: 700; color: var(--accent-text); flex: 0 0 auto;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
  }
  #stopBtn { background: var(--danger); }
  #composerHint { max-width: 820px; margin: 7px auto 0; text-align: center; font-size: 11.5px; color: var(--faint); }

  /* ---------- celular ---------- */
  @media (max-width: 860px) {
    #sidebar {
      position: fixed; inset: 0 auto 0 0; width: min(86vw, 320px); flex-basis: auto;
      transform: translateX(-105%); transition: transform .25s ease; box-shadow: var(--shadow);
    }
    body.drawer-open #sidebar { transform: none; }
    #backdrop {
      display: block; position: fixed; inset: 0; background: rgba(4,6,12,.55);
      opacity: 0; pointer-events: none; transition: opacity .25s ease; z-index: 20;
    }
    body.drawer-open #backdrop { opacity: 1; pointer-events: auto; }
    #menuBtn { display: grid; }
    #speedSub { display: none; }
    #log { padding: 16px 10px 8px; }
    .msg { max-width: 86%; font-size: 15px; }
    .avatar { width: 26px; height: 26px; flex-basis: 26px; }
    #composerWrap { padding: 8px 10px calc(8px + env(safe-area-inset-bottom, 0px)); }
    #send, #stopBtn { padding: 0 15px; }
    #composerHint { display: none; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
  }
</style>
</head>
<body>
<div id="backdrop" onclick="closeDrawer()"></div>

<aside id="sidebar" aria-label="Ajustes">
  <div class="brand">
    <span class="moon" aria-hidden="true">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
    </span>
    <div><h1>Luna</h1><small>chat local · luna-lite</small></div>
  </div>

  <div class="card">
    <h2>Modelo carregado</h2>
    <div id="identityName"><span class="dot" id="identityDot"></span>carregando…</div>
    <div id="identityMeta"></div>
  </div>

  <div class="card">
    <h2>Conversa</h2>
    <label class="field"><span>Modelo</span>
      <select id="modelSelect" onchange="switchModel()"><option value="">carregando modelos…</option></select>
    </label>
    <label class="field"><span>Temperatura <output id="tempOut">0.7</output></span>
      <input id="tempInput" type="range" min="0" max="2" step="0.05" value="0.7">
    </label>
    <label class="field"><span>Máx. de tokens na resposta</span>
      <input id="maxInput" type="number" min="1" max="4096" step="1" value="200">
    </label>
    <button class="btn wide" onclick="clearChat()">＋ Nova conversa</button>
    <button class="btn wide" onclick="regenerate()">↻ Regenerar última resposta</button>
    <button class="btn wide" onclick="saveLast()">⤓ Salvar última resposta</button>
  </div>

  <div class="card">
    <h2>Acesso</h2>
    <label class="field"><span>Chave de API</span>
      <span class="keyrow">
        <input id="apiKey" type="password" autocomplete="off" spellcheck="false"
               placeholder="luna-… (vazio = sem chave)">
        <button class="btn small" id="keyToggle" type="button" onclick="toggleKey()">mostrar</button>
      </span>
    </label>
    <button class="btn wide" onclick="testKey()">Testar chave / reconectar</button>
    <div class="hint">Enviada como <code>Authorization: Bearer …</code> em todas as
      chamadas. Fica guardada só neste navegador; apague o campo para remover.</div>
  </div>

  <div class="sidefoot">⚠️ A conversa vive só na memória do servidor e some ao
    reiniciar. Sem chave configurada no servidor, qualquer aparelho da mesma
    rede pode usar — use só na sua rede local.</div>
</aside>

<main>
  <header>
    <button class="iconbtn" id="menuBtn" onclick="openDrawer()" aria-label="Abrir ajustes">☰</button>
    <div id="headTitle">
      <div class="t" id="headName">Luna</div>
      <div class="s" id="headSub">conectando…</div>
    </div>
    <div id="speed" title="Velocidade de geração">
      <span class="pulse"></span>
      <span id="speedVal">— <small>tok/s</small></span>
      <span id="speedSub">aguardando</span>
    </div>
    <button class="iconbtn" id="themeBtn" onclick="toggleTheme()" aria-label="Alternar tema claro/escuro">☀️</button>
  </header>

  <div id="status" class="hidden" role="status" aria-live="polite"></div>

  <div id="log">
    <div class="col" id="col">
      <div id="empty">
        <div class="big" aria-hidden="true">🌙</div>
        <h2>Como posso ajudar?</h2>
        <p>Modelo rodando localmente pelo luna-lite. A resposta aparece token a
           token, com a velocidade de geração no topo.</p>
        <div class="chips">
          <button class="chip" onclick="ask(this)">Explique o que você consegue fazer</button>
          <button class="chip" onclick="ask(this)">Escreva um poema curto sobre a lua</button>
          <button class="chip" onclick="ask(this)">Me ajude a planejar um projeto</button>
          <button class="chip" onclick="ask(this)">Quanto é 17 × 24?</button>
        </div>
      </div>
    </div>
  </div>

  <div id="composerWrap">
    <div id="composer">
      <textarea id="prompt" rows="1" placeholder="Pergunte alguma coisa…"
                aria-label="Sua mensagem"></textarea>
      <button id="stopBtn" class="hidden" onclick="stopGeneration()">Parar</button>
      <button id="send" onclick="send()">Enviar</button>
    </div>
    <div id="composerHint">Enter envia · Shift+Enter quebra a linha</div>
  </div>
</main>

<script>
"use strict";
const $ = id => document.getElementById(id);
let lastReply = "", lastUserPrompt = "", abortCtrl = null, generating = false;
let statusTimer = null, authWarned = false;

/* ---------------- tema (escuro por padrão) ---------------- */
function applyTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
  $("themeBtn").textContent = t === "dark" ? "☀️" : "🌙";
  try { localStorage.setItem("luna-theme", t); } catch (e) {}
}
function toggleTheme() {
  applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
}
try {
  const saved = localStorage.getItem("luna-theme");
  applyTheme(saved === "light" ? "light" : "dark");
} catch (e) { applyTheme("dark"); }

/* ---------------- gaveta (celular) ---------------- */
function openDrawer() { document.body.classList.add("drawer-open"); }
function closeDrawer() { document.body.classList.remove("drawer-open"); }

/* ---------------- status ---------------- */
function showStatus(msg, isError) {
  const el = $("status");
  el.textContent = msg;
  el.className = isError ? "error" : "";
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => el.classList.add("hidden"), 9000);
}

/* ---------------- chave de API + fetch com Authorization ---------------- */
function apiKey() { return $("apiKey").value.trim(); }
function apiFetch(path, opts) {
  opts = opts || {};
  const headers = Object.assign({}, opts.headers || {});
  const key = apiKey();
  if (key) headers["Authorization"] = "Bearer " + key;
  return fetch(path, Object.assign({}, opts, { headers: headers }));
}
function noteAuthError(status) {
  if (status !== 401 && status !== 403) return false;
  if (!authWarned) {
    authWarned = true;
    showStatus("O servidor recusou o acesso (" + status + "). Confira a chave de API nos ajustes.", true);
    if (window.innerWidth <= 860) openDrawer();
    $("apiKey").focus();
  }
  return true;
}
function toggleKey() {
  const input = $("apiKey");
  const show = input.type === "password";
  input.type = show ? "text" : "password";
  $("keyToggle").textContent = show ? "ocultar" : "mostrar";
}
$("apiKey").addEventListener("input", () => {
  authWarned = false;
  try {
    const key = apiKey();
    if (key) localStorage.setItem("luna-api-key", key);
    else localStorage.removeItem("luna-api-key");
  } catch (e) {}
});
try { $("apiKey").value = localStorage.getItem("luna-api-key") || ""; } catch (e) {}
async function testKey() {
  authWarned = false;
  const ok = await refreshIdentity();
  await loadModels();
  if (ok) showStatus(apiKey() ? "Chave aceita — conectado." : "Conectado (sem chave).");
}

/* ---------------- ajustes salvos ---------------- */
function bindSetting(id, key, apply) {
  const el = $(id);
  try { const v = localStorage.getItem(key); if (v !== null) el.value = v; } catch (e) {}
  apply();
  el.addEventListener("input", () => {
    apply();
    try { localStorage.setItem(key, el.value); } catch (e) {}
  });
}
bindSetting("tempInput", "luna-temp", () => { $("tempOut").textContent = Number($("tempInput").value).toFixed(2).replace(/0$/, ""); });
bindSetting("maxInput", "luna-max", () => {});

/* ---------------- escape + markdown mínimo e seguro ----------------
   O escape vem SEMPRE antes da formatação: texto do usuário/modelo nunca
   vira HTML cru. Link só vira <a> se começar com http:// ou https://. */
function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
function renderInline(escaped) {
  const codes = [];
  let s = escaped.replace(/`([^`\n]+)`/g, (m, c) => {
    codes.push("<code>" + c + "</code>");
    return "\u0000" + (codes.length - 1) + "\u0000";
  });
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
                '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
  s = s.replace(/(^|[^*\n])\*([^*]+)\*/g, "$1<em>$2</em>");
  return s.replace(/\u0000(\d+)\u0000/g, (m, i) => codes[Number(i)]);
}
function renderTextBlock(raw) {
  const lines = escapeHtml(raw).split("\n");
  const out = [];
  let list = null, para = [];
  const flushPara = () => { if (para.length) { out.push("<p>" + para.join("<br>") + "</p>"); para = []; } };
  const flushList = () => { if (list) { out.push("</" + list + ">"); list = null; } };
  for (const line of lines) {
    const t = line.trim();
    let m;
    if (!t) { flushPara(); flushList(); }
    else if ((m = t.match(/^(#{1,3})\s+(.*)$/))) {
      flushPara(); flushList();
      const lvl = m[1].length + 2;
      out.push("<h" + lvl + ">" + renderInline(m[2]) + "</h" + lvl + ">");
    } else if (/^(-{3,}|\*{3,})$/.test(t)) { flushPara(); flushList(); out.push("<hr>"); }
    else if ((m = t.match(/^&gt;\s?(.*)$/))) {
      flushPara(); flushList();
      out.push("<blockquote>" + renderInline(m[1]) + "</blockquote>");
    } else if ((m = t.match(/^[-*]\s+(.*)$/))) {
      flushPara();
      if (list !== "ul") { flushList(); out.push("<ul>"); list = "ul"; }
      out.push("<li>" + renderInline(m[1]) + "</li>");
    } else if ((m = t.match(/^\d+[.)]\s+(.*)$/))) {
      flushPara();
      if (list !== "ol") { flushList(); out.push("<ol>"); list = "ol"; }
      out.push("<li>" + renderInline(m[1]) + "</li>");
    } else { flushList(); para.push(renderInline(line)); }
  }
  flushPara(); flushList();
  return out.join("");
}
function renderMarkdown(raw) {
  const chunks = raw.split("```");
  const out = [];
  for (let i = 0; i < chunks.length; i++) {
    if (i % 2 === 1) {
      let code = chunks[i].replace(/^\n/, ""), lang = "";
      const nl = code.indexOf("\n");
      if (nl > 0 && /^[a-zA-Z0-9_+-]{1,20}$/.test(code.slice(0, nl).trim())) {
        lang = code.slice(0, nl).trim();
        code = code.slice(nl + 1);
      }
      out.push('<div class="codeblock"><div class="codehead"><span>' +
        escapeHtml(lang || "código") +
        '</span><button type="button" onclick="copyCode(this)">copiar</button></div><pre><code>' +
        escapeHtml(code.replace(/\n$/, "")) + "</code></pre></div>");
    } else if (chunks[i].trim()) {
      out.push(renderTextBlock(chunks[i]));
    }
  }
  return out.join("");
}

/* ---------------- copiar ---------------- */
function copyText(text, btn) {
  const done = () => {
    if (!btn) return;
    const old = btn.textContent;
    btn.textContent = "copiado!";
    setTimeout(() => { btn.textContent = old; }, 1200);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
  } else fallbackCopy(text, done);
}
function fallbackCopy(text, done) {
  const ta = document.createElement("textarea");
  ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  try { document.execCommand("copy"); } catch (e) {}
  document.body.removeChild(ta); done();
}
function copyCode(btn) {
  copyText(btn.closest(".codeblock").querySelector("code").textContent, btn);
}

/* ---------------- mensagens ---------------- */
function hideEmpty() { const e = $("empty"); if (e) e.remove(); }
function nearBottom() {
  const log = $("log");
  return log.scrollHeight - log.scrollTop - log.clientHeight < 160;
}
function scrollLog(force) {
  const log = $("log");
  if (force || nearBottom()) log.scrollTop = log.scrollHeight;
}
function addRow(role) {
  hideEmpty();
  const row = document.createElement("div");
  row.className = "row " + role;
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "Você" : "🌙";
  if (role === "user") avatar.style.fontSize = "10px";
  const msg = document.createElement("div");
  msg.className = "msg";
  const body = document.createElement("div");
  body.className = "body";
  msg.appendChild(body);
  row.appendChild(avatar);
  row.appendChild(msg);
  $("col").appendChild(row);
  scrollLog(true);
  return { row: row, msg: msg, body: body };
}
function addMeta(msg, statsText, rawText) {
  const meta = document.createElement("div");
  meta.className = "meta";
  if (statsText) {
    const st = document.createElement("span");
    st.className = "stats";
    st.textContent = statsText;
    meta.appendChild(st);
  }
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.textContent = "copiar";
  copyBtn.onclick = () => copyText(rawText, copyBtn);
  meta.appendChild(copyBtn);
  msg.appendChild(meta);
  return meta;
}
function addMsg(role, rawText) {
  const parts = addRow(role);
  if (role === "user") {
    parts.body.textContent = rawText; /* usuário: sempre texto, nunca HTML */
  } else {
    parts.body.innerHTML = renderMarkdown(rawText);
    addMeta(parts.msg, "", rawText);
  }
  scrollLog(true);
  return parts;
}
function ask(chip) { if (!generating) send(chip.textContent.trim()); }

/* ---------------- indicador de tok/s ---------------- */
function setSpeed(tokPerS, sub, live) {
  $("speed").classList.toggle("live", !!live);
  $("speedVal").innerHTML = (tokPerS == null ? "—" : tokPerS.toFixed(1)) + " <small>tok/s</small>";
  $("speedSub").textContent = sub || "";
}

/* ---------------- identidade / modelos / histórico ---------------- */
function fmtParams(p) { return p >= 1e9 ? (p / 1e9).toFixed(1) + "B" : Math.round(p / 1e6) + "M"; }
async function refreshIdentity() {
  try {
    const r = await apiFetch("/api/identity");
    if (!r.ok) { noteAuthError(r.status); return false; }
    const d = await r.json();
    $("identityDot").className = "dot" + (d.loaded ? " on" : "");
    if (!d.loaded) {
      $("identityName").lastChild.textContent = "nenhum modelo carregado";
      $("identityMeta").textContent = "Escolha um modelo abaixo para começar.";
      $("headName").textContent = "Luna";
      $("headSub").textContent = "nenhum modelo carregado";
      return true;
    }
    $("identityName").lastChild.textContent = d.name || "(sem nome)";
    $("identityMeta").textContent =
      d.arch + " · ~" + fmtParams(d.params) + " parâmetros · " + d.quant +
      " · janela " + d.ctx_active + " tokens · " + d.turns + " turno(s) em memória" +
      (d.branch > 1 ? " · ramificação " + d.branch : "");
    $("headName").textContent = d.name || "Luna";
    $("headSub").textContent = d.arch + " · " + d.quant + " · janela " + d.ctx_active;
    return true;
  } catch (e) {
    $("headSub").textContent = "sem conexão com o servidor";
    return false;
  }
}
async function loadModels() {
  const sel = $("modelSelect");
  try {
    const r = await apiFetch("/api/models");
    if (!r.ok) { noteAuthError(r.status); throw new Error("http " + r.status); }
    const d = await r.json();
    sel.innerHTML = "";
    const models = d.models || [];
    if (!models.length) {
      sel.innerHTML = '<option value="">(nenhum modelo encontrado)</option>';
      return;
    }
    for (const m of models) {
      const o = document.createElement("option");
      const runnable = m.runnable !== false && m.ok !== false;
      o.value = m.filename;
      o.disabled = !runnable;
      o.textContent = m.filename + " (" + m.arch + ", " + m.size_mb + " MB)" +
        (runnable ? "" : " — sem backend");
      if (d.loaded && d.loaded.endsWith("/" + m.filename)) o.selected = true;
      sel.appendChild(o);
    }
  } catch (e) {
    sel.innerHTML = '<option value="">(erro ao listar modelos)</option>';
  }
}
async function loadHistory() {
  try {
    const r = await apiFetch("/api/history");
    if (!r.ok) { noteAuthError(r.status); return; }
    const d = await r.json();
    for (const t of (d.turns || [])) {
      addMsg("user", t.u);
      addMsg("ai", t.a);
      lastReply = t.a; lastUserPrompt = t.u;
    }
  } catch (e) { /* servidor fora do ar: o cabeçalho já avisa */ }
}

/* ---------------- ações ---------------- */
function setGenerating(on) {
  generating = on;
  $("send").disabled = on;
  $("stopBtn").classList.toggle("hidden", !on);
  $("modelSelect").disabled = on;
}
async function clearChat() {
  if (generating) return;
  try {
    const r = await apiFetch("/api/reset", { method: "POST" });
    if (!r.ok) { noteAuthError(r.status); showStatus("Não consegui limpar (" + r.status + ").", true); return; }
    const d = await r.json();
    if (d.ok) {
      $("col").innerHTML = "";
      lastReply = ""; lastUserPrompt = "";
      setSpeed(null, "aguardando", false);
      closeDrawer();
      refreshIdentity();
    } else showStatus(d.error || "não consegui limpar", true);
  } catch (e) { showStatus("Erro de rede ao limpar.", true); }
}
async function switchModel() {
  if (generating) return;
  const sel = $("modelSelect");
  const name = sel.value;
  if (!name) return;
  if (lastUserPrompt && !confirm("Trocar de modelo limpa a conversa atual. Continuar?")) {
    loadModels();
    return;
  }
  sel.disabled = true;
  showStatus("Trocando de modelo para " + name + "… (pode demorar no celular)");
  try {
    const r = await apiFetch("/api/model", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: name })
    });
    const d = await r.json().catch(() => ({}));
    if (r.ok && d.ok) {
      $("col").innerHTML = "";
      lastReply = ""; lastUserPrompt = "";
      setSpeed(null, "aguardando", false);
      closeDrawer();
      await refreshIdentity();
      showStatus("Modelo trocado: " + d.name + " (" + d.arch + ").");
    } else {
      noteAuthError(r.status);
      showStatus("Não trocou: " + (d.error || r.status), true);
      loadModels(); /* volta a seleção para o modelo carregado */
    }
  } catch (e) { showStatus("Erro de rede ao trocar de modelo.", true); }
  sel.disabled = false;
}
async function saveLast() {
  if (!lastReply) { showStatus("Nada para salvar ainda.", true); return; }
  const name = prompt("Salvar como (dentro de outputs/):", "resposta.txt");
  if (!name) return;
  try {
    const r = await apiFetch("/api/save", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: lastReply, filename: name })
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) noteAuthError(r.status);
    showStatus(d.ok ? "Salvo em " + d.path : "Erro: " + (d.error || r.status), !d.ok);
  } catch (e) { showStatus("Erro de rede ao salvar.", true); }
}
function stopGeneration() { if (abortCtrl) abortCtrl.abort(); }
async function regenerate() {
  if (generating) return;
  if (!lastUserPrompt) { showStatus("Nada para regenerar ainda.", true); return; }
  closeDrawer();
  const rows = $("col").querySelectorAll(".row.ai");
  if (rows.length) rows[rows.length - 1].remove();
  await send(lastUserPrompt, true);
}

/* ---------------- envio com streaming NDJSON ----------------
   POST /api/generate responde application/x-ndjson (chunked): uma linha
   JSON por token e uma linha final "done". O parser também tolera linhas
   no formato SSE ("data: {...}") caso o servidor mude um dia — hoje ele
   manda NDJSON puro. */
async function send(promptOverride, skipUserBubble) {
  const box = $("prompt");
  const text = (promptOverride !== undefined ? promptOverride : box.value).trim();
  if (!text || generating) return;
  if (promptOverride === undefined) { box.value = ""; autosize(); }
  lastUserPrompt = text;
  if (!skipUserBubble) addMsg("user", text);

  const parts = addRow("ai");
  parts.row.classList.add("streaming");
  parts.body.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';

  const temp = Math.min(2, Math.max(0, parseFloat($("tempInput").value) || 0.7));
  const maxTok = Math.min(4096, Math.max(1, parseInt($("maxInput").value, 10) || 200));

  abortCtrl = new AbortController();
  setGenerating(true);
  setSpeed(null, "gerando…", true);

  let accumulated = "", gotToken = false, finished = false;
  const t0 = performance.now();
  let firstTokenAt = 0, lastRender = 0;
  const timer = setInterval(() => {
    if (gotToken && !finished) {
      const el = ((performance.now() - t0) / 1000).toFixed(1);
      $("speedSub").textContent = el + "s decorridos";
    }
  }, 200);

  const renderStream = () => {
    const now = performance.now();
    if (now - lastRender < 60) return; /* não redesenha a cada token */
    lastRender = now;
    const stick = nearBottom();
    parts.body.innerHTML = renderMarkdown(accumulated);
    if (stick) scrollLog(true);
  };

  try {
    const resp = await apiFetch("/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: text, temp: temp, max_tokens: maxTok }),
      signal: abortCtrl.signal
    });
    if (!resp.ok || !resp.body) {
      const d = await resp.json().catch(() => ({}));
      noteAuthError(resp.status);
      parts.body.textContent = "[erro " + resp.status + "] " + (d.error || "resposta inválida do servidor");
      setSpeed(null, "erro", false);
      return;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buf += decoder.decode(chunk.value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        let line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        if (line.indexOf("data:") === 0) line = line.slice(5).trim(); /* tolera SSE */
        if (line === "[DONE]") continue;
        let ev;
        try { ev = JSON.parse(line); } catch (e) { continue; }

        if (ev.type === "token") {
          if (!gotToken) { gotToken = true; firstTokenAt = performance.now(); }
          accumulated += ev.text;
          renderStream();
          setSpeed(ev.tok_per_s,
                   ev.n + " tokens · " + ev.dt_ms.toFixed(0) + " ms/token", true);
        } else if (ev.type === "done") {
          finished = true;
          lastReply = ev.text;
          parts.body.innerHTML = renderMarkdown(ev.text);
          const ttft = firstTokenAt ? " · 1º token em " + ((firstTokenAt - t0) / 1000).toFixed(1) + "s" : "";
          addMeta(parts.msg,
            ev.tokens + " tokens em " + ev.elapsed_s.toFixed(1) + "s · " +
            ev.tok_per_s.toFixed(1) + " tok/s" + ttft +
            (ev.saved_to ? " · salvo em " + ev.saved_to : ""),
            ev.text);
          setSpeed(ev.tok_per_s, ev.tokens + " tokens · média da resposta", false);
          if (ev.branch_note) {
            const note = document.createElement("div");
            note.className = "branch-note";
            note.textContent = "[" + ev.branch_note + "]";
            parts.row.parentNode.insertBefore(note, parts.row);
          }
        } else if (ev.error) {
          parts.body.textContent = "[erro] " + ev.error;
          setSpeed(null, "erro", false);
        }
      }
    }
    if (!finished && accumulated) {
      /* stream fechou sem a linha "done": mostra o que chegou */
      parts.body.innerHTML = renderMarkdown(accumulated);
      lastReply = accumulated;
      addMeta(parts.msg, "resposta cortada (stream fechou sem concluir)", accumulated);
      setSpeed(null, "cortado", false);
    }
  } catch (e) {
    if (e && e.name === "AbortError") {
      if (accumulated) {
        parts.body.innerHTML = renderMarkdown(accumulated);
        lastReply = accumulated;
        addMeta(parts.msg, "interrompido aqui (o servidor pode terminar de gerar)", accumulated);
      } else {
        parts.body.textContent = "(interrompido antes do primeiro token)";
      }
      setSpeed(null, "interrompido", false);
    } else {
      parts.body.textContent = accumulated || ("[erro de rede] " + e);
      setSpeed(null, "erro de rede", false);
    }
  } finally {
    clearInterval(timer);
    parts.row.classList.remove("streaming");
    setGenerating(false);
    scrollLog(false);
    refreshIdentity();
    if (window.innerWidth > 860) box.focus();
  }
}

/* ---------------- caixa de escrever ---------------- */
const promptBox = $("prompt");
function autosize() {
  promptBox.style.height = "auto";
  promptBox.style.height = Math.min(160, promptBox.scrollHeight) + "px";
}
promptBox.addEventListener("input", autosize);
promptBox.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") closeDrawer();
});

/* ---------------- início ---------------- */
refreshIdentity();
loadModels();
loadHistory();
</script>
</body>
</html>
)LUNAHTML";

// A mesma página como std::string (instância única, criada na 1ª chamada):
// encaixa direto em send_response(..., const std::string&) do httpserver.cpp,
// sem cópia a cada requisição.
inline const std::string& webui_html() {
    static const std::string html(WEBUI_HTML);
    return html;
}

}  // namespace luna
