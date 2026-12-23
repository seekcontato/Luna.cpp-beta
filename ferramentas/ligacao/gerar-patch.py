#!/usr/bin/env python3
"""Gera o patch do cliente de ligação contra src/httpserver.cpp.

Fonte única: ligacao.js é embutido verbatim na página servida (o serve
entrega um HTML só, sem arquivos estáticos). Este script injeta CSS,
painel HTML e o JS+cola em âncoras exatas do arquivo original e emite
um diff unificado aplicável com `git apply` / `patch -p1` na raiz do
repo. Não edita a árvore de trabalho: lê de lá, escreve aqui.

Uso: python3 gerar-patch.py [caminho/httpserver.cpp]
Na arvore integrada o httpserver.cpp JA tem o cliente embutido:
rodar contra uma copia sem o cliente (ex.: a do backup) e instalar
a copia gerada; as ancoras falham alto se ja estiver embutido.
Saídas: 0001-cliente-ligacao.patch, httpserver.cpp.com-ligacao (cópia)
"""
import difflib
import pathlib
import sys

AQUI = pathlib.Path(__file__).resolve().parent
ORIGINAL = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else (
    AQUI.parents[2] / "src" / "httpserver.cpp")

CSS = """  /* ---- ligação (tempo real): painel + orbe de estado ---- */
  #ligacaoBar { display: flex; align-items: center; gap: 10px; padding: 8px 12px;
    border-top: 1px solid var(--border); background: var(--panel); font-size: 13px; }
  #ligacaoOrbe { width: 16px; height: 16px; border-radius: 50%; flex: none;
    background: var(--muted); transition: background .2s; }
  #ligacaoOrbe.ouvindo { background: #2fbf71; animation: ligacaoPulso 1.6s infinite; }
  #ligacaoOrbe.pensando { background: #f5a623; animation: ligacaoPulso .7s infinite; }
  #ligacaoOrbe.falando { background: var(--accent); animation: ligacaoPulso .45s infinite; }
  @keyframes ligacaoPulso { 0%,100% { transform: scale(1); } 50% { transform: scale(1.35); } }
  #ligacaoEstado { color: var(--muted); min-width: 0; }
  #ligacaoParcial { flex: 1; min-width: 0; color: var(--text); font-style: italic;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #ligacaoBar label { color: var(--muted); display: flex; align-items: center; gap: 4px; }
"""

HTML = """<div id="ligacaoBar">
  <span id="ligacaoOrbe"></span>
  <button id="ligacaoBtn" onclick="alternarLigacao()">&#x1F4DE; Ligar</button>
  <span id="ligacaoEstado">ligação desligada</span>
  <span id="ligacaoParcial"></span>
  <label title="Mostrar a transcrição enquanto você fala (desligado por padrão: cada parcial é um Whisper inteiro e pesa no aparelho)"><input id="ligacaoParcialChk" type="checkbox" onchange="ligacao.setParcial(this.checked)"> parcial</label>
</div>
"""

COLA = r"""
// ---- cola da ligação com a página: reusa fetchApi/addMsg/showStatus ----
let ligacaoBolha = null;
const ligacao = LunaLigacao.criar({
  fetchApi: fetchApi,
  mostrarStatus: showStatus,
  // Ligacao: curto por construcao (temp 0.5, 48 tokens = 1-2 frases
  // faladas). Os campos temp/max da pagina valem pro chat de texto.
  parametros: () => ({ temp: 0.5, max_tokens: 48 }),
  parcial: false, // Whisper parcial tem RTF>1: opt-in no checkbox
  aoMudarEstado: (estado, detalhe) => {
    const orbe = document.getElementById('ligacaoOrbe');
    orbe.className = estado === 'desligado' ? '' : estado;
    document.getElementById('ligacaoEstado').textContent =
      estado === 'desligado' ? 'ligação desligada' : (detalhe || estado);
    document.getElementById('ligacaoBtn').innerHTML =
      estado === 'desligado' ? '&#x1F4DE; Ligar' : '&#x1F4F4; Desligar';
    // Durante a ligação, texto/mic avulso brigariam pelo mesmo turno.
    const emLigacao = estado !== 'desligado';
    document.getElementById('send').disabled = emLigacao;
    document.getElementById('micBtn').disabled = emLigacao;
    document.getElementById('modelSelect').disabled = emLigacao;
    if (!emLigacao) document.getElementById('ligacaoParcial').textContent = '';
  },
  aoTranscricao: (texto, parcial) => {
    if (parcial) {
      document.getElementById('ligacaoParcial').textContent = '“' + texto + '…”';
    } else {
      document.getElementById('ligacaoParcial').textContent = '';
      ligacaoBolha = null;
      addMsg('user', texto);
    }
  },
  aoResposta: (texto, fim) => {
    if (!ligacaoBolha) ligacaoBolha = addMsg('ai', '');
    ligacaoBolha.dataset.raw = texto;
    const corpo = ligacaoBolha.querySelector('.body');
    if (fim) { corpo.innerHTML = renderMarkdown(texto); lastReply = texto; }
    else corpo.textContent = texto;
    scrollLog();
  }
});
function alternarLigacao() { ligacao.alternar(); }
"""


def injetar(texto, ancora, insercao, onde="antes"):
    n = texto.count(ancora)
    if n != 1:
        raise SystemExit(f"âncora {ancora!r} aparece {n}x (esperado 1) — "
                         "httpserver.cpp mudou; revisar gerar-patch.py")
    if onde == "antes":
        return texto.replace(ancora, insercao + ancora, 1)
    return texto.replace(ancora, ancora + insercao, 1)


def main():
    original = ORIGINAL.read_text(encoding="utf-8")
    js = (AQUI / "ligacao.js").read_text(encoding="utf-8")
    for proibido in ("</script", ')HTML"'):
        if proibido in js or proibido in COLA:
            raise SystemExit(f"ligacao.js contém {proibido!r}: quebraria a página embutida")

    novo = injetar(original, "  @media (min-width: 700px)", CSS)
    novo = injetar(novo, '<div id="bar">', HTML)
    novo = injetar(novo, "const promptBox = document.getElementById('prompt');",
                   "// ===== cliente de ligação (frentes-ligacao/cliente/ligacao.js) =====\n"
                   + js + COLA + "\n")

    (AQUI / "httpserver.cpp.com-ligacao").write_text(novo, encoding="utf-8")
    diff = difflib.unified_diff(
        original.splitlines(keepends=True), novo.splitlines(keepends=True),
        fromfile="a/src/httpserver.cpp", tofile="b/src/httpserver.cpp")
    patch = "".join(diff)
    (AQUI / "0001-cliente-ligacao.patch").write_text(patch, encoding="utf-8")
    print(f"patch: {len(patch.splitlines())} linhas, "
          f"{len(patch.encode())} bytes; copia patcheada escrita")


if __name__ == "__main__":
    main()
