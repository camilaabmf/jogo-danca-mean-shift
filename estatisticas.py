"""Etapa 7: estatísticas das partidas do jogo de reflexo.

Lê os arquivos salvos pelo reflexo.py em resultados/ e gera figuras
(salvas em figuras/):
  estat_1_reacao.png      distribuição do tempo de reação: histograma + KDE 1D
                          e a moda encontrada pelo Mean Shift
  estat_2_partida.png     tempo de reação alvo a alvo na última partida, com o
                          tempo-limite (dificuldade) e os erros
  estat_3_mapa.png        onde ficaram os alvos na tela: acertos coloridos pelo
                          tempo de reação e erros marcados
  estat_4_evolucao.png    média e aproveitamento partida a partida (se houver 2+)
  estat_5_fases.png       acertos e tempo de reação em cada fase da progressão

Uso:
  python estatisticas.py                    todas as partidas de resultados/
  python estatisticas.py --ultimas 3        só as 3 mais recentes
  python estatisticas.py --pasta outra/ --sem-janela

A MESMA MATEMÁTICA DO RASTREAMENTO, EM 1D
-----------------------------------------
Com os tempos de reação r_1, ..., r_n, a densidade estimada é

    f(r) = 1/(n h √(2π)) · Σ exp(−(r − r_i)² / (2h²))

e a moda (o tempo de reação "mais típico") é achada pelo Mean Shift:

    r ← Σ w_i r_i / Σ w_i,   w_i = exp(−(r − r_i)² / (2h²)),

exatamente a subida de gradiente usada para achar a mão, só que em uma
variável. h vem da regra de Silverman: h = 0,9 · min(σ, IQR/1,34) · n^(−1/5).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PASTA_RESULTADOS = Path(__file__).with_name("resultados")
PASTA_FIGURAS = Path(__file__).with_name("figuras")
TINTA = "#1f1f1f"
COR_MAO = {"verde": "#2ca02c", "magenta": "#c2185b"}
NOME_MAO = {"verde": "verde", "magenta": "rosa"}
COR_ERRO = "#d1495b"


# --------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------
def carregar_partidas(pasta, ultimas=None):
    """Lista de partidas (dicts) em ordem cronológica (pelo nome do arquivo)."""
    arquivos = sorted(Path(pasta).glob("partida_*.json"))
    partidas = []
    for arq in arquivos:
        try:
            with open(arq, encoding="utf-8") as f:
                dados = json.load(f)
            dados["alvos"]  # arquivo sem a lista de alvos também é inválido
        except (json.JSONDecodeError, KeyError, UnicodeDecodeError) as erro:
            # Ex.: o jogo foi fechado no meio do salvamento. Um arquivo
            # quebrado não pode impedir a análise das outras partidas.
            print(f"[aviso] ignorando {arq.name}: arquivo inválido ({erro})")
            continue
        dados["arquivo"] = arq.name
        partidas.append(dados)
    # --ultimas conta PARTIDAS válidas (cortar a lista de arquivos antes
    # faria um arquivo quebrado "ocupar" uma das vagas).
    return partidas[-ultimas:] if ultimas else partidas


# Tempo de reação humano visual-motor nunca fica abaixo de ~0,15 s; um valor
# menor é artefato de detecção (ex.: alvo nascendo encostado numa bola grande,
# antes dessa correção existir), não reflexo. Fica fora das contas.
REACAO_MINIMA = 0.15


def reacoes_validas(alvos):
    return [a["reacao"] for a in alvos if a["acertou"] and a["reacao"] >= REACAO_MINIMA]


def tempos_de_reacao(partidas):
    return np.array([r for p in partidas for r in reacoes_validas(p["alvos"])])


def descartadas(partidas):
    return sum(a["acertou"] and a["reacao"] < REACAO_MINIMA for p in partidas for a in p["alvos"])


def modo_da_partida(p):
    """'progressão' ou o nível fixo, para não misturar partidas diferentes."""
    if any(a.get("fase") for a in p["alvos"]):
        return "progressão"
    r = p.get("regras", {})
    return f"nível fixo ({r.get('limite_inicial', '?')} s)"


# --------------------------------------------------------------------------
# KDE e Mean Shift em 1D
# --------------------------------------------------------------------------
def largura_silverman(x):
    """Regra de Silverman para a largura de banda h de um KDE gaussiano 1D."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.05
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    s = min(np.std(x, ddof=1), iqr / 1.34) if iqr > 0 else np.std(x, ddof=1)
    return max(0.9 * s * len(x) ** (-0.2), 1e-3)


def kde_1d(r, amostras, h):
    """f(r) para um array de pontos r."""
    r = np.asarray(r, float)[:, None]
    z = (r - np.asarray(amostras, float)[None, :]) / h
    return np.exp(-0.5 * z**2).sum(axis=1) / (len(amostras) * h * np.sqrt(2 * np.pi))


def moda_mean_shift_1d(amostras, h, tol=1e-6, max_iter=500):
    """Moda global de f: Mean Shift partindo do maior valor de f entre as
    amostras (assim cai no pico mais alto, não num pico secundário)."""
    amostras = np.asarray(amostras, float)
    r = amostras[np.argmax(kde_1d(amostras, amostras, h))]
    for _ in range(max_iter):
        w = np.exp(-0.5 * ((amostras - r) / h) ** 2)
        novo = (w * amostras).sum() / w.sum()
        if abs(novo - r) < tol:
            return novo
        r = novo
    return r


def resumo(partidas):
    """Números gerais de todas as partidas juntas."""
    alvos = [a for p in partidas for a in p["alvos"]]
    r = tempos_de_reacao(partidas)
    out = {"partidas": len(partidas), "alvos": len(alvos),
           "acertos": sum(a["acertou"] for a in alvos)}
    out["aproveitamento"] = out["acertos"] / len(alvos) if alvos else 0.0
    if len(r):
        h = largura_silverman(r)
        out |= {"reacao_media": float(r.mean()), "reacao_mediana": float(np.median(r)),
                "reacao_melhor": float(r.min()), "h": h,
                "reacao_moda": float(moda_mean_shift_1d(r, h))}
        for cor in COR_MAO:
            rc = reacoes_validas([a for a in alvos if a["cor"] == cor])
            out[f"reacao_media_{cor}"] = float(np.mean(rc)) if rc else None
    return out


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def estilo(ax, titulo):
    ax.set_title(titulo, fontsize=11, color=TINTA, loc="left")
    ax.tick_params(labelsize=9, colors="#555555")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")
    ax.grid(alpha=0.25, linewidth=0.6)


def fig_reacao(plt, partidas, res):
    r = tempos_de_reacao(partidas)
    fig, ax = plt.subplots(figsize=(9, 5))
    h = res["h"]
    grade = np.linspace(max(0, r.min() - 3 * h), r.max() + 3 * h, 400)
    f = kde_1d(grade, r, h)
    ax.hist(r, bins="auto", density=True, color="#c9c3e6", edgecolor="white",
            label=f"histograma ({len(r)} acertos)")
    ax.plot(grade, f, color="#4b2e83", lw=2, label=f"KDE gaussiano  (h = {h:.3f} s)")
    ax.axvline(res["reacao_moda"], color=COR_ERRO, lw=2,
               label=f"moda pelo Mean Shift: {res['reacao_moda']:.2f} s")
    ax.axvline(res["reacao_media"], color=TINTA, lw=1.2, ls="--",
               label=f"média: {res['reacao_media']:.2f} s")
    ax.set_xlabel("tempo de reação (s)")
    ax.set_ylabel("densidade f(r)")
    estilo(ax, f"Distribuição do tempo de reação — {res['partidas']} partida(s)")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    return fig


def fig_partida(plt, partida):
    alvos = partida["alvos"]
    n = [a["numero"] for a in alvos]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.step(n, [a["limite"] for a in alvos], where="mid", color="#999999", lw=1.5,
            label="tempo-limite")
    for cor in COR_MAO:
        xs = [a["numero"] for a in alvos if a["acertou"] and a["cor"] == cor]
        ys = [a["reacao"] for a in alvos if a["acertou"] and a["cor"] == cor]
        ax.scatter(xs, ys, s=60, color=COR_MAO[cor], edgecolor="white", zorder=3,
                   label=f"acerto ({NOME_MAO[cor]})")
    erros = [a for a in alvos if not a["acertou"]]
    for motivo, marca in (("tempo", "x"), ("cor errada", "^")):
        e = [a for a in erros if a["motivo"] == motivo]
        if e:
            ax.scatter([a["numero"] for a in e], [a["limite"] for a in e], s=70,
                       marker=marca, color=COR_ERRO, zorder=4, label=f"erro: {motivo}")
    ax.set_xlabel("alvo")
    ax.set_ylabel("segundos")
    ax.set_xticks(n[::max(1, len(n) // 20)])
    ax.set_ylim(0, max(a["limite"] for a in alvos) * 1.1)
    est = partida["estatisticas"]
    estilo(ax, f"Última partida: {est['acertos']}/{est['alvos']} acertos, "
               f"maior sequência {est['melhor_sequencia']}")
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower left")
    fig.tight_layout()
    return fig


def fig_mapa(plt, partidas, largura=640, altura=480):
    alvos = [a for p in partidas for a in p["alvos"]]
    ok = [a for a in alvos if a["acertou"]]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    if ok:
        sc = ax.scatter([a["centro"][0] for a in ok], [a["centro"][1] for a in ok],
                        c=[a["reacao"] for a in ok], cmap="Purples", s=90,
                        edgecolor="#444444", linewidth=0.5, vmin=0, label="acerto")
        fig.colorbar(sc, ax=ax, shrink=0.8, label="tempo de reação (s)")
    erros = [a for a in alvos if not a["acertou"]]
    if erros:
        ax.scatter([a["centro"][0] for a in erros], [a["centro"][1] for a in erros],
                   marker="x", s=80, color=COR_ERRO, linewidth=2, label="erro")
    ax.set_xlim(0, largura)
    ax.set_ylim(altura, 0)  # coordenadas de imagem: y para baixo
    ax.set_aspect("equal")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    estilo(ax, "Onde ficaram os alvos (visão do jogador, espelhada)")
    ax.legend(fontsize=9, frameon=True, loc="upper right")
    fig.tight_layout()
    return fig


CORES_MODO = ["#4b2e83", "#e08a00", "#2a9d8f", "#888888"]


def fig_evolucao(plt, partidas):
    ns = np.arange(1, len(partidas) + 1)
    medias = [np.mean(r) if (r := reacoes_validas(p["alvos"])) else np.nan for p in partidas]
    aprov = [100 * sum(a["acertou"] for a in p["alvos"]) / max(len(p["alvos"]), 1)
             for p in partidas]
    modos = [modo_da_partida(p) for p in partidas]
    cor_modo = {m: CORES_MODO[k % len(CORES_MODO)] for k, m in enumerate(dict.fromkeys(modos))}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(ns, medias, "-", color="#cccccc", lw=1.5, zorder=1)
    for m, c in cor_modo.items():
        idx = [k for k, mm in enumerate(modos) if mm == m]
        a1.scatter(ns[idx], np.array(medias)[idx], s=60, color=c, zorder=2, label=m)
        a2.bar(ns[idx], np.array(aprov)[idx], color=c, width=0.6, label=m)
    a1.legend(fontsize=8, frameon=False)
    a1.set_xlabel("partida")
    a1.set_ylabel("tempo de reação médio (s)")
    estilo(a1, "Tempo de reação médio por partida")
    a2.set_ylim(0, 100)
    a2.set_xlabel("partida")
    a2.set_ylabel("aproveitamento (%)")
    estilo(a2, "Aproveitamento por partida")
    for ax in (a1, a2):
        ax.set_xticks(ns)
    fig.tight_layout()
    return fig


NOME_FASE = {"facil": "fácil", "normal": "normal", "dificil": "difícil"}
COR_FASE = {"facil": "#3aa655", "normal": "#e0a800", "dificil": "#d1495b"}


def fig_fases(plt, partidas):
    """Modo progressão: acertos e tempo de reação em cada fase (mostra que a
    dificuldade sobe de verdade). None se não há partida em progressão."""
    alvos = [a for p in partidas for a in p["alvos"] if a.get("fase")]
    if not alvos:
        return None
    fases = [f for f in ("facil", "normal", "dificil") if any(a["fase"] == f for a in alvos)]
    n_prog = sum(any(a.get("fase") for a in p["alvos"]) for p in partidas)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, f in enumerate(fases):
        af = [a for a in alvos if a["fase"] == f]
        ac = 100 * sum(a["acertou"] for a in af) / len(af)
        a1.bar(k, ac, color=COR_FASE[f], width=0.6)
        a1.text(k, ac + 2, f"{ac:.0f}%\n({sum(a['acertou'] for a in af)}/{len(af)})",
                ha="center", fontsize=9, color=TINTA)
        r = reacoes_validas(af)
        if r:  # cada acerto é um ponto; a barra preta é a média
            x = k + np.random.default_rng(k).uniform(-0.18, 0.18, len(r))
            a2.scatter(x, r, s=18, color=COR_FASE[f], alpha=0.6)
            a2.plot([k - 0.28, k + 0.28], [np.mean(r)] * 2, color=TINTA, lw=2.5)
            a2.text(k + 0.32, np.mean(r), f"{np.mean(r):.2f} s", va="center", fontsize=9)
    for ax in (a1, a2):
        ax.set_xticks(range(len(fases)))
        ax.set_xticklabels([NOME_FASE[f] for f in fases])
    a1.set_ylim(0, 115)
    a1.set_ylabel("acertos (%)")
    estilo(a1, f"Acertos por fase ({n_prog} partida(s) em progressão)")
    a2.set_ylabel("tempo de reação (s)")
    estilo(a2, "Tempo de reação por fase (pontos = acertos)")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pasta", default=str(PASTA_RESULTADOS))
    ap.add_argument("--ultimas", type=int, help="usa só as N partidas mais recentes")
    ap.add_argument("--sem-janela", action="store_true", help="só salva os PNGs")
    args = ap.parse_args()

    partidas = carregar_partidas(args.pasta, args.ultimas)
    if not partidas:
        sys.exit(f"Nenhuma partida em {args.pasta}. Jogue com: python reflexo.py")
    res = resumo(partidas)

    print(f"{res['partidas']} partida(s), {res['alvos']} alvos, "
          f"{res['acertos']} acertos ({100 * res['aproveitamento']:.0f}%)")
    if (n := descartadas(partidas)):
        print(f"[aviso] {n} tempo(s) de reação abaixo de {REACAO_MINIMA} s ignorado(s): "
              "rápido demais para um humano, é artefato de detecção")
    if "reacao_media" not in res:
        print("Nenhum acerto ainda: a distribuição do tempo de reação fica de fora.")
    else:
        print(f"tempo de reação: média {res['reacao_media']:.3f} s, mediana "
          f"{res['reacao_mediana']:.3f} s, moda (Mean Shift) {res['reacao_moda']:.3f} s, "
          f"melhor {res['reacao_melhor']:.3f} s")
        for cor in COR_MAO:
            m = res[f"reacao_media_{cor}"]
            print(f"  mão {NOME_MAO[cor]}: média {m:.3f} s" if m is not None
                  else f"  mão {NOME_MAO[cor]}: sem acertos")

    import matplotlib
    if args.sem_janela:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figuras = {}
    if "reacao_media" in res:
        figuras["estat_1_reacao"] = fig_reacao(plt, partidas, res)
    figuras["estat_2_partida"] = fig_partida(plt, partidas[-1])
    figuras["estat_3_mapa"] = fig_mapa(plt, partidas)
    if len(partidas) >= 2:
        figuras["estat_4_evolucao"] = fig_evolucao(plt, partidas)
    f5 = fig_fases(plt, partidas)
    if f5 is not None:
        figuras["estat_5_fases"] = f5
    PASTA_FIGURAS.mkdir(exist_ok=True)
    for nome, fig in figuras.items():
        fig.savefig(PASTA_FIGURAS / f"{nome}.png", dpi=150)
        print(f"Salvo: figuras/{nome}.png")
    if not args.sem_janela:
        plt.show()


if __name__ == "__main__":
    main()
