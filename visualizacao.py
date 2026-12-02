"""Etapa 5: visualiza a matemática do Mean Shift com matplotlib.

Gera 4 figuras (salvas em figuras/) a partir de UM quadro:
  1_mascara.png          quadro original, máscara bruta e máscara limpa
  2_superficie.png       superfície z = f(x, y) da densidade (KDE)
  3_curvas_gradiente.png curvas de nível, campo ∇f e subidas até a moda
  4_largura_banda.png    efeito de h: quantas modas aparecem (máscara bruta)

Uso:
  python visualizacao.py --exemplo              cena sintética (sem webcam)
  python visualizacao.py --luva magenta         webcam: ESPAÇO congela o quadro
  python visualizacao.py --imagem foto.png --luva verde
Opções:  --h 25      largura de banda mínima (cresce com o objeto)
         --h-fixo    usa exatamente --h
         --sem-janela  só salva os PNGs
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from camera import abrir_camera, janela_fechada, ler_quadro
from mascaras import carregar_config, mascaras_luvas, pixels_candidatos
from meanshift import (RastreadorMeanShift, agrupar, densidade,
                       densidade_grade, mean_shift)

PASTA_FIGURAS = Path(__file__).with_name("figuras")
PASSO_PIXELS = 2      # usa 1 de cada 2 pixels (como no rastreamento)
PASSO_GRADE = 4       # resolução da grade onde f é avaliada (em pixels)
MAX_PONTOS = 1500
TINTA = "#1f1f1f"     # cor do texto/trajetórias
DESTAQUE = "#d1495b"  # cor da moda


# --------------------------------------------------------------------------
# Obtenção do quadro
# --------------------------------------------------------------------------
def quadro_exemplo():
    """Cena sintética: uma 'mão' verde + ruído (pontinhos e uma manchinha)."""
    rng = np.random.default_rng(7)
    img = np.full((240, 320, 3), 235, np.uint8)
    verde = (40, 220, 60)
    cv2.ellipse(img, (190, 130), (38, 50), 15, 0, 360, verde, -1)   # palma
    for dx in (-24, -8, 8, 24):                                        # dedos
        cv2.ellipse(img, (190 + dx, 72), (6, 20), 0, 0, 360, verde, -1)
    cv2.circle(img, (70, 60), 9, verde, -1)          # objeto verde pequeno
    for _ in range(120):                             # ruído do sensor
        y, x = rng.integers(240), rng.integers(320)
        img[y:y + 2, x:x + 2] = verde
    return img


def quadro_webcam():
    cap = abrir_camera()
    print("ESPAÇO = congela o quadro    q = sair")
    quadro = None
    while True:
        frame = ler_quadro(cap)
        if frame is None:
            break
        cv2.imshow("Escolha o quadro (ESPACO)", frame)
        tecla = cv2.waitKey(1) & 0xFF
        # Clicar no X da janela também fecha o programa (sem isto o
        # OpenCV recria a janela no próximo imshow e o laço nunca acaba).
        if janela_fechada("Escolha o quadro (ESPACO)"):
            break
        if tecla == ord(" "):
            quadro = frame
            break
        if tecla == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if quadro is None:
        sys.exit("Nenhum quadro escolhido.")
    return quadro


# --------------------------------------------------------------------------
# Cálculo
# --------------------------------------------------------------------------
def preparar_pontos(mascara):
    pts = pixels_candidatos(mascara[::PASSO_PIXELS, ::PASSO_PIXELS]) * PASSO_PIXELS
    if len(pts) == 0:
        sys.exit("A máscara está vazia: a luva escolhida não aparece no quadro.")
    return agrupar(pts, MAX_PONTOS)


def grade(shape):
    alt, larg = shape[:2]
    return np.arange(0, larg, PASSO_GRADE), np.arange(0, alt, PASSO_GRADE)


def mesmo_pico(a, b, pts, massas, h, folga=0.98):
    """Duas modas são o mesmo pico se não há 'vale' de f no segmento entre elas.

    Num platô a subida para em pontos ligeiramente diferentes; eles não são
    máximos distintos, porque f não desce entre eles.
    """
    fa, fb = densidade(a, pts, h, massas), densidade(b, pts, h, massas)
    caminho = [a + t * (b - a) for t in np.linspace(0, 1, 15)]
    menor = min(densidade(p, pts, h, massas) for p in caminho)
    return menor >= folga * min(fa, fb)


def encontrar_modas(pts, massas, h, xs, ys, n=8):
    """Roda o Mean Shift a partir de uma malha n×n de pontos de partida e
    junta as subidas que chegaram ao mesmo pico. Retorna as modas."""
    modas = []
    for x0 in np.linspace(xs[0], xs[-1], n + 2)[1:-1]:
        for y0 in np.linspace(ys[0], ys[-1], n + 2)[1:-1]:
            moda, _ = mean_shift([x0, y0], pts, h, tol=0.01, max_iter=500,
                                 massas=massas)
            # Partida longe de todos os pixels: os pesos somem e x não sai do
            # lugar. Isso não é um pico, então descarta.
            if densidade(moda, pts, h, massas) < 1e-12:
                continue
            for i, m in enumerate(modas):
                if mesmo_pico(moda, m, pts, massas, h):
                    # Mesmo pico: fica com o ponto de maior f (o mais alto).
                    if densidade(moda, pts, h, massas) > densidade(m, pts, h, massas):
                        modas[i] = moda
                    break
            else:
                modas.append(moda)
    return np.array(modas)


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def estilo_eixo(ax, titulo):
    ax.set_title(titulo, fontsize=11, color=TINTA, loc="left")
    ax.set_aspect("equal")
    ax.invert_yaxis()  # coordenadas de imagem: y cresce para baixo
    ax.tick_params(labelsize=8, colors="#666666")
    for lado in ax.spines.values():
        lado.set_color("#bbbbbb")


def fig_mascaras(plt, quadro, bruta, limpa):
    fig, eixos = plt.subplots(1, 3, figsize=(13, 3.8))
    eixos[0].imshow(cv2.cvtColor(quadro, cv2.COLOR_BGR2RGB))
    eixos[1].imshow(bruta, cmap="gray")
    eixos[2].imshow(limpa, cmap="gray")
    for ax, t in zip(eixos, ["Quadro original", "Máscara HSV (bruta)",
                             "Após erosão + dilatação"]):
        ax.set_title(t, fontsize=11, color=TINTA, loc="left")
        ax.axis("off")
    fig.tight_layout()
    return fig


def fig_superficie(plt, X, Y, Z, moda, f_moda):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, cmap="Purples", linewidth=0, antialiased=True,
                    rstride=1, cstride=1, alpha=0.95)
    ax.scatter([moda[0]], [moda[1]], [f_moda], color=DESTAQUE, s=40,
               depthshade=False, label="moda (máximo de f)")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.set_zlabel("f(x, y)")
    ax.invert_yaxis()
    ax.view_init(elev=35, azim=-60)
    ax.set_title("Densidade estimada  f(x, y) = (1/2πh²n) Σ exp(−‖x−xᵢ‖²/2h²)",
                 fontsize=11, color=TINTA)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    return fig


def fig_curvas_gradiente(plt, X, Y, Z, pts, massas, h, xs, ys, moda):
    fig, ax = plt.subplots(figsize=(9, 7))
    niveis = np.linspace(Z.max() * 0.02, Z.max(), 12)
    ax.contourf(X, Y, Z, levels=niveis, cmap="Purples", alpha=0.85)
    cs = ax.contour(X, Y, Z, levels=niveis, colors="#5b3a8c", linewidths=0.6)
    ax.clabel(cs, cs.levels[::3], fontsize=7, fmt="%.1e")

    # Campo gradiente: ∇f por diferenças finitas na grade, só a direção
    # (setas de mesmo tamanho), e só onde f não é desprezível.
    gy, gx = np.gradient(Z, ys, xs)
    s = max(1, len(xs) // 25)
    Xs, Ys, Gx, Gy, Zs = (a[::s, ::s] for a in (X, Y, gx, gy, Z))
    norma = np.hypot(Gx, Gy)
    vis = (Zs > Z.max() * 0.01) & (norma > 0)
    ax.quiver(Xs[vis], Ys[vis], Gx[vis] / norma[vis], Gy[vis] / norma[vis],
              color="#444444", angles="xy", scale=40, width=0.0025,
              label="direção de ∇f")

    # Subidas do Mean Shift a partir de 4 pontos de partida.
    # Partidas nos 4 cantos do retângulo que envolve o objeto: ficam na
    # "encosta" de f, onde ∇f é grande e a subida é bem visível.
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    partidas = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    for i, p in enumerate(partidas):
        _, traj = mean_shift(p, pts, h, tol=0.05, max_iter=300, massas=massas)
        ax.plot(traj[:, 0], traj[:, 1], "-o", color=TINTA, lw=1.5, ms=3,
                label="subida do Mean Shift" if i == 0 else None)
        ax.plot(*traj[0], "s", color="white", mec=TINTA, ms=7,
                label="ponto de partida" if i == 0 else None)
    ax.plot(*moda, "*", color=DESTAQUE, ms=18, mec="white",
            label=f"moda ({moda[0]:.0f}, {moda[1]:.0f})")

    estilo_eixo(ax, f"Curvas de nível de f, campo ∇f e subidas até a moda  (h = {h:.0f})")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[-1], ys[0])
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    return fig


def fig_largura_banda(plt, mascara_bruta, xs, ys, valores_h):
    pts, massas = preparar_pontos(mascara_bruta)
    fig, eixos = plt.subplots(1, len(valores_h), figsize=(5 * len(valores_h), 4.3))
    for ax, h in zip(eixos, valores_h):
        X, Y, Z = densidade_grade(pts, h, xs, ys, massas)
        ax.contourf(X, Y, Z, levels=12, cmap="Purples")
        ax.contour(X, Y, Z, levels=12, colors="#5b3a8c", linewidths=0.4)
        modas = encontrar_modas(pts, massas, h, xs, ys)
        if len(modas):  # objeto minúsculo longe de todas as partidas: nenhuma
            ax.plot(modas[:, 0], modas[:, 1], "*", color=DESTAQUE, ms=13, mec="white")
        estilo_eixo(ax, f"h = {h:g}  →  {len(modas)} moda(s) encontrada(s)")
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(ys[-1], ys[0])
    fig.suptitle("Efeito da largura de banda h na máscara SEM limpeza "
                 "(h pequeno: cada ruído vira um pico) — modas achadas a partir "
                 "de 64 pontos de partida", fontsize=11, color=TINTA)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exemplo", action="store_true", help="cena sintética")
    ap.add_argument("--imagem", help="usa uma imagem salva em vez da webcam")
    ap.add_argument("--luva", default="verde", choices=["verde", "magenta"])
    ap.add_argument("--h", type=float, default=25.0,
                    help="largura de banda mínima (cresce com o objeto, "
                         "como no rastreamento)")
    ap.add_argument("--h-fixo", action="store_true",
                    help="usa exatamente --h, sem adaptar ao tamanho do objeto")
    ap.add_argument("--sem-janela", action="store_true", help="só salva os PNGs")
    args = ap.parse_args()

    import matplotlib
    if args.sem_janela:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.exemplo:
        quadro, luva = quadro_exemplo(), "verde"
    elif args.imagem:
        quadro, luva = cv2.imread(args.imagem), args.luva
        if quadro is None:
            sys.exit(f"Não consegui abrir {args.imagem}")
    else:
        quadro, luva = quadro_webcam(), args.luva

    config = carregar_config()
    if args.exemplo:
        # A cena sintética usa um verde "puro": não depende da calibração
        # de quem está rodando (que pode ter faixas bem apertadas).
        config["verde"]["faixas"] = [{"min": [40, 80, 80], "max": [85, 255, 255]}]
    bruta, limpa = mascaras_luvas(quadro, config)[luva]
    pts, massas = preparar_pontos(limpa)
    xs, ys = grade(quadro.shape)
    # Mesmo h adaptativo do rastreamento: h cresce com o tamanho do objeto,
    # senão um objeto grande vira um platô onde ∇f ≈ 0 e a subida não anda.
    area = int(np.count_nonzero(limpa))
    h = args.h if args.h_fixo else max(args.h, RastreadorMeanShift().fator_h * np.sqrt(area))
    print(f"h usado = {h:.1f}  (área do objeto: {area} px)")
    escala = quadro.shape[1] / 320  # valores de h da fig. 4 pensados p/ 320 px

    print("Calculando a densidade na grade...")
    X, Y, Z = densidade_grade(pts, h, xs, ys, massas)
    # A figura chama a moda de "máximo de f", então a subida parte do ponto
    # mais alto da grade (não do centróide, que pode cair perto de um pico
    # menor quando há várias manchas) e só refina a posição.
    i, j = np.unravel_index(np.argmax(Z), Z.shape)
    moda, _ = mean_shift([X[i, j], Y[i, j]], pts, h, tol=0.05, max_iter=300,
                         massas=massas)
    f_moda = densidade(moda, pts, h, massas)

    PASTA_FIGURAS.mkdir(exist_ok=True)
    figuras = {
        "1_mascara": fig_mascaras(plt, quadro, bruta, limpa),
        "2_superficie": fig_superficie(plt, X, Y, Z, moda, f_moda),
        "3_curvas_gradiente": fig_curvas_gradiente(plt, X, Y, Z, pts, massas,
                                                   h, xs, ys, moda),
        "4_largura_banda": fig_largura_banda(plt, bruta, xs, ys,
                                              [round(v * escala) for v in (4, 12, 30)]),
    }
    for nome, fig in figuras.items():
        caminho = PASTA_FIGURAS / f"{nome}.png"
        fig.savefig(caminho, dpi=150)
        print(f"Salvo: {caminho}")
    if not args.sem_janela:
        plt.show()


if __name__ == "__main__":
    main()
