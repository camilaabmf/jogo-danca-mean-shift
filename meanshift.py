"""Etapa 4: núcleo do Mean Shift implementado do zero com NumPy.

Matemática (para os slides)
---------------------------
Dados n pixels candidatos x_1, ..., x_n em R², a densidade estimada por
kernel gaussiano (KDE) com largura de banda h é a função de duas variáveis

    f(x) = 1/(2π h² n) · Σ_i exp( -‖x - x_i‖² / (2h²) )

Cada termo é uma gaussiana 2D cuja integral (imprópria) sobre R² vale 1,
então ∬ f dA = 1: f é de fato uma densidade de probabilidade.

O gradiente de f é

    ∇f(x) = 1/(2π h⁴ n) · Σ_i w_i (x_i - x),   w_i = exp( -‖x - x_i‖² / (2h²) )

Isolando, obtemos o vetor Mean Shift:

    m(x) = Σ w_i x_i / Σ w_i  -  x   =   h² · ∇f(x) / f(x)

Ou seja, andar de x para a média ponderada dos pontos é um passo de
SUBIDA DE GRADIENTE com tamanho de passo adaptativo h²/f(x): grande onde a
densidade é baixa, pequeno perto do pico. Repetindo, x converge para uma
MODA (máximo local) de f, onde ∇f = 0 — a posição da mão.

Para acelerar, pixels vizinhos podem ser agrupados num só ponto com massa
c_i (quantos pixels ele representa). As fórmulas ficam iguais trocando
w_i por c_i·w_i e n por Σ c_i — a identidade m(x) = h²∇f/f continua valendo.
"""
import numpy as np


def _pesos(x, pontos, h, massas=None):
    """w_i = c_i · exp(-‖x - x_i‖² / (2h²)) para todos os pontos de uma vez.

    massas (c_i) é opcional: quando cada ponto representa vários pixels
    (veja `agrupar`), ele conta c_i vezes. Sem massas, c_i = 1.
    """
    d2 = np.sum((pontos - x) ** 2, axis=1)
    w = np.exp(-d2 / (2.0 * h * h))
    return w if massas is None else w * massas


def _total(pontos, massas):
    return len(pontos) if massas is None else massas.sum()


def densidade(x, pontos, h, massas=None):
    """f(x): estimativa de densidade por kernel gaussiano no ponto x=(x, y)."""
    x = np.asarray(x, dtype=np.float64)
    n = _total(pontos, massas)
    return _pesos(x, pontos, h, massas).sum() / (2.0 * np.pi * h * h * n)


def gradiente(x, pontos, h, massas=None):
    """∇f(x), calculado analiticamente."""
    x = np.asarray(x, dtype=np.float64)
    w = _pesos(x, pontos, h, massas)
    n = _total(pontos, massas)
    return (w[:, None] * (pontos - x)).sum(axis=0) / (2.0 * np.pi * h**4 * n)


def densidade_grade(pontos, h, xs, ys, massas=None):
    """f avaliada numa grade (para superfície 3D e curvas de nível na Etapa 5)."""
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X, dtype=np.float64)
    c = np.ones(len(pontos)) if massas is None else massas
    for (px, py), ci in zip(pontos, c):  # uma gaussiana por vez: pouca memória
        Z += ci * np.exp(-((X - px) ** 2 + (Y - py) ** 2) / (2.0 * h * h))
    return X, Y, Z / (2.0 * np.pi * h * h * c.sum())


def passo_mean_shift(x, pontos, h, massas=None):
    """Um passo: x -> média dos pontos ponderada pelo kernel."""
    w = _pesos(x, pontos, h, massas)
    soma = w.sum()
    if soma < 1e-300:  # x longe demais de todos os pontos: sem informação
        return x
    return (w[:, None] * pontos).sum(axis=0) / soma


def mean_shift(x0, pontos, h, tol=0.1, max_iter=100, massas=None):
    """Sobe o gradiente de f a partir de x0 até a moda.

    Retorna (moda, trajetoria), onde trajetoria é um array (k, 2) com os
    pontos visitados — útil para desenhar a subida sobre as curvas de nível.
    tol está em pixels: para quando o passo ‖m(x)‖ fica menor que isso.
    """
    x = np.asarray(x0, dtype=np.float64)
    trajetoria = [x.copy()]
    for _ in range(max_iter):
        novo = passo_mean_shift(x, pontos, h, massas)
        trajetoria.append(novo.copy())
        if np.linalg.norm(novo - x) < tol:
            x = novo
            break
        x = novo
    return x, np.array(trajetoria)


def agrupar(pontos, max_pontos):
    """Reduz os pixels a no máximo ~max_pontos, sem sortear e sem distorcer.

    Divide o plano em células s×s; cada célula vira UM ponto (o centróide dos
    seus pixels) com massa = número de pixels nela. Assim:
      - o custo por quadro fica limitado (≈ max_pontos pontos);
      - o centróide total é preservado exatamente (Σ c_i x_i / Σ c_i);
      - é determinístico: mão parada => mesma entrada => posição não treme
        (um sorteio aleatório de pixels faria a moda tremer).
    Retorna (pontos, massas); massas é None quando não precisou agrupar.
    """
    if len(pontos) <= max_pontos:
        return pontos, None
    s = int(np.ceil(np.sqrt(len(pontos) / max_pontos))) + 1
    celulas = np.floor(pontos / s).astype(np.int64)
    celulas -= celulas.min(axis=0)
    # Um número inteiro por célula (linha * largura + coluna): agrupar
    # inteiros 1D é bem mais rápido que agrupar pares (x, y).
    chave = celulas[:, 1] * (celulas[:, 0].max() + 1) + celulas[:, 0]
    _, rotulo, massas = np.unique(chave, return_inverse=True, return_counts=True)
    somas = np.column_stack((np.bincount(rotulo, weights=pontos[:, 0]),
                             np.bincount(rotulo, weights=pontos[:, 1])))
    return somas / massas[:, None], massas.astype(np.float64)


class RastreadorMeanShift:
    """Rastreia uma mão quadro a quadro.

    Em cada quadro, o Mean Shift parte da posição do quadro anterior: como a
    mão se move pouco entre quadros, a subida converge em poucas iterações e
    não "pula" para outro objeto da mesma cor longe dali.

    h é a largura de banda mínima. Para manchas grandes, o h usado
    (h_efetivo) cresce com o tamanho da mancha: num objeto grande e uniforme
    o centro é um "platô" com ∇f ≈ 0, e com h pequeno a subida para antes de
    chegar ao pico. Com h ∝ tamanho, f vira um morro com um único pico nítido.
    """

    def __init__(self, h=25.0, min_pixels=150, max_pontos=1500, tol=0.1,
                 max_iter=100, fator_h=0.3, pixels_por_ponto=1):
        self.h = h
        self.min_pixels = min_pixels          # em pixels REAIS da imagem
        self.max_pontos = max_pontos
        self.tol = tol
        self.max_iter = max_iter
        self.fator_h = fator_h
        # Se os pontos vêm de uma máscara reduzida (1 a cada s pixels em x e
        # em y), cada ponto representa s² pixels reais.
        self.pixels_por_ponto = pixels_por_ponto
        self.h_efetivo = h
        self.posicao = None      # np.array([x, y]) ou None se a mão sumiu
        self._area_mao = None    # área local da mancha rastreada (px reais)
        self.trajetoria = None   # última subida, para visualização
        self.iteracoes = 0

    @property
    def raio_mancha(self):
        """Raio aproximado da mancha rastreada (px), tratando-a como um disco:
        área = π r²  =>  r = √(área/π). 0 se a mão não está visível."""
        if self.posicao is None or not self._area_mao:
            return 0.0
        return float(np.sqrt(self._area_mao / np.pi))

    def _area_local(self, centro, pts, massas, h):
        """Pixels reais da máscara a até 2h do centro: o tamanho da mancha
        em volta daquele pico (e não de TODOS os pixels daquela cor)."""
        perto = np.sum((pts - centro) ** 2, axis=1) <= (2 * h) ** 2
        n = perto.sum() if massas is None else massas[perto].sum()
        return float(n) * self.pixels_por_ponto

    def atualizar(self, pontos):
        """pontos: array (n, 2) com coordenadas (x, y) dos pixels da máscara."""
        area = len(pontos) * self.pixels_por_ponto
        if area < self.min_pixels:
            self.posicao, self.trajetoria, self.iteracoes = None, None, 0
            self._area_mao = None
            return None
        # Raiz da área ≈ lado da mancha; h acompanha o tamanho DA MÃO (a área
        # local medida no quadro anterior). Usar a área total da cor faria um
        # objeto da mesma cor no fundo inflar o h da mão.
        if self.posicao is not None and self._area_mao:
            area_ref = min(area, self._area_mao)
        else:
            area_ref = area
        h = float(max(self.h, self.fator_h * np.sqrt(area_ref)))
        self.h_efetivo = h
        pts, massas = agrupar(pontos, self.max_pontos)
        centroide = pontos.mean(axis=0)
        # Sem posição anterior (início ou mão reapareceu): parte do centróide.
        x0 = self.posicao if self.posicao is not None else centroide
        moda, traj = mean_shift(x0, pts, h, self.tol, self.max_iter, massas)
        # "Segunda opinião": se a mão se moveu rápido, a subida a partir da
        # posição anterior pode parar num pico pequeno (um ruído ou reflexo
        # que ficou ali). Sobe também a partir do centróide; se cair num pico
        # DIFERENTE e bem maior (4x a área), troca. Só "maior" não basta: um
        # objeto da mesma cor no fundo, maior que a mão, roubaria o rastreio.
        if self.posicao is not None:
            moda2, traj2 = mean_shift(centroide, pts, h, self.tol,
                                      self.max_iter, massas)
            if np.linalg.norm(moda2 - moda) > h:
                a1 = self._area_local(moda, pts, massas, h)
                a2 = self._area_local(moda2, pts, massas, h)
                if a1 < 0.25 * a2:
                    moda, traj = moda2, traj2
        self._area_mao = self._area_local(moda, pts, massas, h)
        self.posicao, self.trajetoria = moda, traj
        self.iteracoes = len(traj) - 1
        return moda
