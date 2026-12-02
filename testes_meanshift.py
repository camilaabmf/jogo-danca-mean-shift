"""Verifica numericamente as propriedades matemáticas do Mean Shift.

Uso:  python testes_meanshift.py
Cada teste imprime OK ou levanta AssertionError. Útil também como
"prova" na apresentação de que a implementação bate com a teoria.
"""
import numpy as np

from meanshift import (RastreadorMeanShift, agrupar, densidade,
                       densidade_grade, gradiente, mean_shift,
                       passo_mean_shift)

rng = np.random.default_rng(42)


def nuvem(centro, desvio, n):
    return rng.normal(centro, desvio, size=(n, 2))


def teste_integral_igual_a_1():
    """∬ f dA ≈ 1 (a integral imprópria do kernel gaussiano vale 1)."""
    pts = nuvem([0, 0], 5, 200)
    h = 4.0
    xs = ys = np.linspace(-60, 60, 241)
    _, _, Z = densidade_grade(pts, h, xs, ys)
    dA = (xs[1] - xs[0]) * (ys[1] - ys[0])
    integral = Z.sum() * dA
    assert abs(integral - 1) < 1e-3, integral
    g, massas = agrupar(pts, 50)  # com massas a integral também deve dar 1
    _, _, Zm = densidade_grade(g, h, xs, ys, massas)
    assert abs(Zm.sum() * dA - 1) < 1e-3, Zm.sum() * dA
    print(f"OK  integral de f sobre R² ≈ {integral:.6f} (também com massas)")


def teste_gradiente_vs_diferencas_finitas():
    """∇f analítico bate com (f(x+δ) - f(x-δ)) / 2δ."""
    pts = nuvem([10, -5], 8, 300)
    h, d = 6.0, 1e-4
    for _ in range(5):
        x = rng.uniform(-10, 30, 2)
        num = np.array([
            (densidade(x + [d, 0], pts, h) - densidade(x - [d, 0], pts, h)) / (2 * d),
            (densidade(x + [0, d], pts, h) - densidade(x - [0, d], pts, h)) / (2 * d),
        ])
        ana = gradiente(x, pts, h)
        assert np.allclose(ana, num, rtol=1e-5, atol=1e-12), (ana, num)
    print("OK  gradiente analítico = diferenças finitas")


def teste_mean_shift_eh_subida_de_gradiente():
    """m(x) = h² · ∇f(x) / f(x)."""
    pts = nuvem([0, 0], 10, 400)
    h = 7.0
    for _ in range(5):
        x = rng.uniform(-25, 25, 2)
        m = passo_mean_shift(x, pts, h) - x
        esperado = h**2 * gradiente(x, pts, h) / densidade(x, pts, h)
        assert np.allclose(m, esperado, rtol=1e-8), (m, esperado)
    print("OK  vetor Mean Shift = h² ∇f / f")


def teste_densidade_cresce_e_converge_para_moda():
    """f cresce a cada passo e, no fim, ∇f ≈ 0 perto do centro da nuvem."""
    pts = np.vstack([nuvem([100, 80], 6, 600),          # a "mão"
                     rng.uniform(0, 300, size=(60, 2))])  # ruído espalhado
    h = 10.0
    moda, traj = mean_shift([140, 40], pts, h, tol=0.01, max_iter=200)
    f = [densidade(p, pts, h) for p in traj]
    assert all(b >= a - 1e-15 for a, b in zip(f, f[1:])), "f diminuiu"
    assert np.linalg.norm(moda - [100, 80]) < 3, moda
    g = np.linalg.norm(gradiente(moda, pts, h))
    print(f"OK  subida monótona em {len(traj) - 1} passos; "
          f"moda={moda.round(2)}, |∇f(moda)|={g:.2e}")


def teste_duas_maos_modas_distintas():
    """Partindo perto de cada mão, cada subida acha a sua própria moda."""
    pts = np.vstack([nuvem([50, 50], 5, 300), nuvem([200, 60], 5, 300)])
    a, _ = mean_shift([70, 40], pts, 10.0)
    b, _ = mean_shift([180, 70], pts, 10.0)
    assert np.linalg.norm(a - [50, 50]) < 2 and np.linalg.norm(b - [200, 60]) < 2
    print(f"OK  duas modas separadas: {a.round(1)} e {b.round(1)}")


def teste_rastreador():
    """Mão se movendo: o rastreador acompanha; sem pixels, retorna None."""
    r = RastreadorMeanShift(h=15)
    for t in range(10):
        centro = np.array([100 + 8 * t, 120 - 3 * t])
        pos = r.atualizar(nuvem(centro, 10, 800))
        assert np.linalg.norm(pos - centro) < 4, (t, pos, centro)
    iteracoes = r.iteracoes
    assert r.atualizar(np.empty((0, 2))) is None
    print(f"OK  rastreador acompanha a mão (última subida: {iteracoes} it.)")


def retangulo(x0, y0, largura, altura, passo=1):
    """Pixels de um retângulo cheio (uma 'luva' de cor uniforme)."""
    xs, ys = np.meshgrid(np.arange(x0, x0 + largura, passo),
                         np.arange(y0, y0 + altura, passo))
    return np.column_stack((xs.ravel(), ys.ravel())).astype(np.float64)


def teste_objeto_grande_sem_plato():
    """Mancha grande e uniforme: mesmo partindo da borda, chega ao centro."""
    for largura, altura in [(70, 90), (140, 230)]:
        pts = retangulo(250, 125, largura, altura)
        centro = np.array([250 + (largura - 1) / 2, 125 + (altura - 1) / 2])
        r = RastreadorMeanShift(h=25)
        r.posicao = np.array([255.0, 130.0])  # começa quase no canto
        pos = r.atualizar(pts)
        erro = np.linalg.norm(pos - centro)
        assert erro < 1.5, (largura, altura, erro)
        print(f"OK  objeto {largura}x{altura}: erro {erro:.2f} px em "
              f"{r.iteracoes} it. (h usado = {r.h_efetivo:.0f})")


def teste_minimo_em_pixels_reais():
    """Com a máscara reduzida (1 a cada 2 px), o mínimo conta pixels reais."""
    pts = retangulo(100, 100, 14, 14, passo=2)  # 49 pontos = 196 px reais
    r = RastreadorMeanShift(h=25, min_pixels=150, pixels_por_ponto=4)
    assert r.atualizar(pts) is not None
    r = RastreadorMeanShift(h=25, min_pixels=150, pixels_por_ponto=1)
    assert r.atualizar(pts) is None  # 49 < 150 se cada ponto fosse 1 px
    print("OK  mínimo de pixels medido em pixels reais da imagem")


def teste_rastreador_nao_fica_preso_em_ruido():
    """Mão se move rápido para longe; perto da posição antiga sobrou um
    reflexo pequeno da mesma cor. O rastreador deve seguir a mão."""
    r = RastreadorMeanShift(h=25, pixels_por_ponto=4)
    r.atualizar(retangulo(160, 260, 80, 80, passo=2))           # mão em ~(200, 300)
    ruido = retangulo(224, 244, 12, 12, passo=2)                 # reflexo em ~(230, 250)
    mao = retangulo(440, 240, 80, 80, passo=2)                   # mão foi para ~(480, 280)
    pos = r.atualizar(np.vstack([mao, ruido]))
    assert np.linalg.norm(pos - [479, 279]) < 5, pos
    print(f"OK  rastreador segue a mão rápida e ignora o reflexo ({pos.round(0)})")


def teste_objeto_da_mesma_cor_no_fundo():
    """Um cartaz da mesma cor, MAIOR que a mão, parado no fundo: o rastreador
    continua na mão e o h não incha com a área do cartaz."""
    r = RastreadorMeanShift(h=25, pixels_por_ponto=4)
    cartaz = retangulo(480, 40, 130, 130, passo=2)          # 16900 px
    r.atualizar(retangulo(65, 265, 70, 70, passo=2))        # começa vendo a mão
    erros = []
    for k in range(40):
        mx = 100 + 6 * k
        pos = r.atualizar(np.vstack([retangulo(mx - 35, 265, 70, 70, passo=2), cartaz]))
        erros.append(np.linalg.norm(pos - [mx - 1, 299]))
    assert max(erros) < 2 and r.h_efetivo < 30, (max(erros), r.h_efetivo)
    print(f"OK  cartaz da mesma cor no fundo não rouba o rastreio "
          f"(maior erro {max(erros):.1f} px, h = {r.h_efetivo:.0f})")


def teste_raio_da_mancha():
    """Para uma bola (disco) de raio 60 px, r = √(área/π) ≈ 60."""
    ys, xs = np.mgrid[0:480:2, 0:640:2]
    disco = (xs - 320) ** 2 + (ys - 240) ** 2 <= 60 ** 2
    pts = np.column_stack((xs[disco], ys[disco])).astype(np.float64)
    r = RastreadorMeanShift(h=25, pixels_por_ponto=4)
    for _ in range(3):
        r.atualizar(pts)
    assert abs(r.raio_mancha - 60) < 4, r.raio_mancha
    assert RastreadorMeanShift().raio_mancha == 0.0          # ninguém visto ainda
    print(f"OK  raio da bola estimado pela área: {r.raio_mancha:.1f} px (real 60)")


def teste_agrupamento_preserva_resultado():
    """Agrupar em células (com massas) quase não muda f nem a moda."""
    pts = retangulo(200, 100, 80, 110)  # 8800 px > max_pontos
    g, massas = agrupar(pts, 1500)
    assert len(g) <= 1500 and massas.sum() == len(pts)
    assert np.allclose((g * massas[:, None]).sum(0) / massas.sum(), pts.mean(0))
    x, h = np.array([215.0, 120.0]), 25.0
    f_orig, f_agr = densidade(x, pts, h), densidade(x, g, h, massas)
    assert abs(f_agr - f_orig) / f_orig < 0.01, (f_orig, f_agr)
    m = passo_mean_shift(x, g, h, massas) - x
    esperado = h**2 * gradiente(x, g, h, massas) / densidade(x, g, h, massas)
    assert np.allclose(m, esperado, rtol=1e-8)
    a, _ = mean_shift(x, pts, h)
    b, _ = mean_shift(x, g, h, massas=massas)
    assert np.linalg.norm(a - b) < 0.5, (a, b)
    print(f"OK  agrupamento: {len(pts)} px -> {len(g)} pontos, "
          f"diferença na moda {np.linalg.norm(a - b):.3f} px")


def teste_sem_tremida():
    """Mesma máscara em quadros seguidos -> exatamente a mesma posição."""
    pts = nuvem([300, 200], 30, 5000)  # mais que max_pontos: força amostragem
    r = RastreadorMeanShift(h=25)
    posicoes = [r.atualizar(pts).copy() for _ in range(5)]
    salto = max(np.linalg.norm(b - a) for a, b in zip(posicoes, posicoes[1:]))
    assert salto < 0.2, salto
    print(f"OK  mão parada não treme (maior salto entre quadros: {salto:.3f} px)")


if __name__ == "__main__":
    teste_integral_igual_a_1()
    teste_gradiente_vs_diferencas_finitas()
    teste_mean_shift_eh_subida_de_gradiente()
    teste_densidade_cresce_e_converge_para_moda()
    teste_duas_maos_modas_distintas()
    teste_rastreador()
    teste_objeto_grande_sem_plato()
    teste_minimo_em_pixels_reais()
    teste_rastreador_nao_fica_preso_em_ruido()
    teste_objeto_da_mesma_cor_no_fundo()
    teste_raio_da_mancha()
    teste_agrupamento_preserva_resultado()
    teste_sem_tremida()
    print("\nTodos os testes passaram.")
