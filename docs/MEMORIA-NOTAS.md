# Memória tipo Obsidian (notas locais)

Quem guarda é o **aplicativo**, não o modelo. Os pesos do GGUF não
mudam e o modelo não "salva" nada — o app anota e entrega um sinal
mínimo pro modelo usar. Rota rotulada:
`memoria:app-notas` (aparece no `done` do chat e da ligação).

## Como funciona

- Cofre de notas markdown locais (padrão `~/.luna/memoria`, ou
  `--memoria <pasta>` / `$LUNA_MEMORIA_DIR`), ligadas por `[[links]]`
  — abre no Obsidian de verdade, se quiser.
- `Perfil.md`: o importante sobre o usuário (nome, idade, cidade,
  o que faz, gostos, projetos, preferências), extraído **por regra
  do app** do que o usuário disse, com origem e data. Categoria
  única (nome/idade/cidade/trabalho) substitui; o resto acumula sem
  duplicar.
- `Conversas/AAAA-MM-DD-HH-MM.md`: cada sessão vira nota, turno a
  turno, ligando `[[Perfil]]` e marcando o que foi guardado.
- Sinal no turno: extração do dito agora antes de responder (nome já entra no mesmo turno, rota `turno_atual=K`), sinal curto/direto pro modelo pequeno: papéis em destaque (o modelo pelo próprio nome, rodando no Luna — Luna é o motor/projeto, não o nome dele; quem fala é pessoa humana), regras usar só fatos/admitir não saber/não dizer sem acesso; teto corta extras, nunca papéis/regras. Gravação depois da resposta; histórico só pergunta original.

## Ligar/desligar

Serve e chat nascem com memória ligada:

```
./build/luna serve -m <modelo> --host 127.0.0.1 --port 8090
```

```
./build/luna serve -m <modelo> --sem-memoria
```

```
./build/luna chat -m <modelo> --memoria ~/minhas-notas
```

No chat do terminal, `/memoria` mostra o perfil guardado.

## Ver, editar, apagar

```
./build/luna memoria listar
```

```
./build/luna memoria perfil
```

```
./build/luna memoria buscar gatos
```

```
./build/luna memoria ver Perfil.md
```

```
./build/luna memoria apagar Conversas/2026-12-29-10-00.md
```

API (mesma trava sensível da visão: sem chave, só 127.0.0.1):

- `GET /api/memoria/status`
- `GET /api/memoria/notas`
- `GET /api/memoria/nota?caminho=Perfil.md`
- `POST /api/memoria/nota` `{"caminho":"Ideias/x.md","conteudo":"..."}`
- `POST /api/memoria/apagar` `{"caminho":"Ideias/x.md"}`
- `GET /api/memoria/busca?q=gatos`

Só `.md` dentro do cofre; caminho com `..` ou absoluto é recusado.

## Privacidade e limites honestos

- Tudo local, nenhum envio pra rede. Apagar a nota apaga a lembrança.
- **Turno confiável:** o sinal de memória só entra (e o turno só é
  registrado no cofre) em turno de 127.0.0.1 ou autenticado com
  `LUNA_SERVE_API_KEY`. Quem conversa pela rede local sem chave não
  recebe o perfil na resposta e não envenena o `Perfil.md` dizendo
  "meu nome é…". A API `/api/memoria/*` tem a mesma trava.
- Tetos: nota ≤ 512 KiB, busca lê no máximo 1000 notas (256 KiB de
  cada) com até 8 termos, perfil guarda no máximo 200 fatos e a
  nota de conversa gira para uma nova ao passar de 512 KiB.
- Extração é por regra pt-BR: só pega padrão explícito ("meu nome
  é…", "tenho N anos", "gosto de…"). Sem padrão, não inventa fato.
  Pode errar o recorte — por isso cada fato tem origem/data e a nota
  é editável.
- Valores guardados sem acento (dobra p/ casar padrão).
- Modelo pequeno pode usar mal o sinal (inventar em cima dele);
  o sinal manda não inventar além do guardado, mas quem gera é ele.
- Uma nota de conversa por sessão do serve/chat; reset de conversa
  não apaga notas (apagar é ato do usuário).
