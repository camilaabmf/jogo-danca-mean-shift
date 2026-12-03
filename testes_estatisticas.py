"""Testes da Etapa 7 (KDE e Mean Shift em 1D, leitura das partidas).

Uso:  python testes_estatisticas.py
"""
import json
import tempfile
from pathlib import Path

import numpy as np

from estatisticas import (carregar_partidas, descartadas, fig_evolucao, fig_fases,
                          kde_1d, largura_silverman, moda_mean_shift_1d, resumo)

rng = np.random.default_rng(0)


def teste_kde_integra_1():
    x = rng.normal(0.7, 0.15, 200)
    h = largura_silverman(x)
    r = np.linspace(-1, 3, 20001)
    integral = np.trapezoid(kde_1d(r, x, h), r)
    assert abs(integral - 1) < 1e-6, integral
    print(f"OK  ∫ f(r) dr = {integral:.6f}  (h de Silverman = {h:.4f})")


def teste_silverman():
    x = rng.normal(0, 1, 1000)
    esperado = 0.9 * min(np.std(x, ddof=1),
                         np.subtract(*np.percentile(x, [75, 25])) / 1.34) * 1000 ** -0.2
    assert np.isclose(largura_silverman(x), esperado)
    assert largura_silverman([0.5]) > 0          # uma amostra só: não quebra
    print("OK  regra de Silverman")


def teste_moda_e_maximo_de_f():
    """A moda do Mean Shift é um ponto onde f'(r) = 0 e coincide com o
    máximo de f numa grade fina."""
    x = rng.lognormal(np.log(0.7), 0.3, 300)
    h = largura_silverman(x)
    m = moda_mean_shift_1d(x, h)
    grade = np.linspace(x.min(), x.max(), 20001)
    assert abs(m - grade[np.argmax(kde_1d(grade, x, h))]) < 2e-3
    d = 1e-5
    derivada = (kde_1d([m + d], x, h)[0] - kde_1d([m - d], x, h)[0]) / (2 * d)
    assert abs(derivada) < 1e-3, derivada
    assert m < np.median(x) < x.mean()           # distribuição assimétrica à direita
    print(f"OK  moda {m:.3f} = máximo de f, f'(moda) ≈ {derivada:.1e}; moda < mediana < média")


def teste_moda_pega_o_pico_mais_alto():
    x = np.concatenate([rng.normal(0.5, 0.05, 50), rng.normal(1.2, 0.05, 150)])
    m = moda_mean_shift_1d(x, 0.05)
    assert abs(m - 1.2) < 0.03, m
    print(f"OK  com dois picos, a moda é o mais alto ({m:.2f} s)")


def _partida(numero, reacoes, erros=0):
    alvos = [{"numero": i + 1, "cor": "verde" if i % 2 else "magenta", "acertou": True,
              "motivo": "acerto", "reacao": r, "limite": 2.0, "centro": [300, 200]}
             for i, r in enumerate(reacoes)]
    alvos += [{"numero": len(alvos) + k + 1, "cor": "verde", "acertou": False,
               "motivo": "tempo", "reacao": None, "limite": 2.0, "centro": [100, 100]}
              for k in range(erros)]
    return {"regras": {}, "estatisticas": {}, "alvos": alvos}


def teste_carregar_e_resumir():
    with tempfile.TemporaryDirectory() as pasta:
        for nome, reacoes, erros in [("partida_20261201_100000.json", [0.5, 0.7], 1),
                                     ("partida_20261202_100000.json", [0.4, 0.6], 0),
                                     ("partida_20261130_100000.json", [0.9], 1)]:
            (Path(pasta) / nome).write_text(json.dumps(_partida(0, reacoes, erros)))
        (Path(pasta) / "outro.json").write_text("{}")    # ignorado
        # salvamento interrompido: arquivo quebrado é pulado, não derruba tudo
        (Path(pasta) / "partida_20261203_100000.json").write_text('{"alvos": [')
        todas = carregar_partidas(pasta)
        assert [p["arquivo"][8:16] for p in todas] == ["20261130", "20261201", "20261202"]
        assert len(carregar_partidas(pasta, ultimas=2)) == 2
        res = resumo(todas)
        assert res["alvos"] == 7 and res["acertos"] == 5
        assert np.isclose(res["reacao_media"], np.mean([0.9, 0.5, 0.7, 0.4, 0.6]))
        assert res["reacao_melhor"] == 0.4
    print("OK  partidas em ordem cronológica, --ultimas e resumo")


def teste_reacao_impossivel_e_figuras():
    """Reação < 0,15 s (artefato) fica fora das contas; a figura das fases
    sai quando há partida em progressão e não sai quando não há."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = _partida(0, [0.07, 0.6, 0.8])
    assert descartadas([p]) == 1
    res = resumo([p])
    assert res["reacao_melhor"] == 0.6 and np.isclose(res["reacao_media"], 0.7)
    assert fig_fases(plt, [p]) is None                       # sem progressão
    prog = _partida(0, [0.5, 0.6, 0.7, 0.9], erros=1)
    for a, f in zip(prog["alvos"], ["facil", "facil", "normal", "dificil", "dificil"]):
        a["fase"] = f
    assert fig_fases(plt, [p, prog]) is not None
    assert fig_evolucao(plt, [p, prog]) is not None
    plt.close("all")
    print("OK  reação impossível descartada; gráfico por fase e evolução por modo")


if __name__ == "__main__":
    teste_kde_integra_1()
    teste_silverman()
    teste_moda_e_maximo_de_f()
    teste_moda_pega_o_pico_mais_alto()
    teste_carregar_e_resumir()
    teste_reacao_impossivel_e_figuras()
    print("\nTodos os testes passaram.")
