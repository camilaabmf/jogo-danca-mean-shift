"""Testes do sistema inteiro (máscaras + Mean Shift + jogo) num vídeo sintético
"realista", sem webcam. Leva uns 10 segundos.

Uso:  python testes_sistema.py

O vídeo tem panos com dobras e sombras, rosto com reflexo rosa na bochecha,
boca, fundo colorido, ruído de sensor, borrão de movimento, luz piscando e
compressão JPEG. Como as mãos seguem trajetos conhecidos, dá para medir o
erro do rastreamento em pixels e comparar o tempo de reação que o jogo mede
com o tempo de reação verdadeiro de um "jogador virtual".

Os testes usam as faixas HSV PADRÃO (não as calibradas na sua casa), para
dar o mesmo resultado em qualquer computador.
"""
import numpy as np
import cv2

from logica_reflexo import JogoReflexo, Regras
from mascaras import limpar_mascara, mascaras_luvas, pixels_candidatos
from meanshift import RastreadorMeanShift

CONFIG_PADRAO = {
    "verde": {"faixas": [{"min": [40, 47, 57], "max": [85, 255, 255]}]},
    "magenta": {"faixas": [{"min": [140, 114, 62], "max": [175, 255, 255]}]},
    "morfologia": {"tamanho_kernel": 5, "iter_erosao": 1, "iter_dilatacao": 2},
}


def hsv_bgr(h, s, v):
    return cv2.cvtColor(np.dstack([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2BGR)


def cor_bgr(h, s, v):
    return tuple(int(c) for c in hsv_bgr(np.array([[h]]), np.array([[s]]), np.array([[v]]))[0, 0])


class Cena:
    """Gera quadros 640x480 com as mãos onde mandarmos."""

    def __init__(self, semente=0, ruido=6, jpeg=70, flicker=0.12):
        self.rng = np.random.default_rng(semente)
        self.ruido, self.jpeg, self.flicker = ruido, jpeg, flicker
        yy, xx = np.mgrid[0:480, 0:640]
        self.fundo = hsv_bgr(np.full((480, 640), 20), 25 + 15 * xx / 640, 170 + 40 * yy / 480)
        for _ in range(6):  # objetos no fundo com cores FORA das faixas
            x, y = self.rng.integers(0, 560), self.rng.integers(0, 240)
            cor = cor_bgr(self.rng.choice([0, 15, 100, 120]), self.rng.integers(60, 200),
                          self.rng.integers(80, 200))
            cv2.rectangle(self.fundo, (int(x), int(y)), (int(x) + 60, int(y) + 90), cor, -1)

    def pano(self, img, centro, cor, ang):
        h0, s0 = (50, 210) if cor == "verde" else (162, 175)
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.ellipse(m, (int(centro[0]), int(centro[1])), (34, 46), ang, 0, 360, 255, -1)
        ys, xs = np.nonzero(m)
        dobra = np.sin((xs * np.cos(np.radians(ang)) + ys * np.sin(np.radians(ang))) / 6.0)
        v = np.clip(200 + 45 * dobra + self.rng.normal(0, 10, len(xs)), 60, 255)
        s = np.clip(s0 + 25 * dobra + self.rng.normal(0, 10, len(xs)), 0, 255)
        h = np.clip(h0 + self.rng.normal(0, 2, len(xs)), 0, 179)
        img[ys, xs] = hsv_bgr(h[:, None], s[:, None], v[:, None])[:, 0]

    def quadro(self, t, maos):
        img = self.fundo.copy()
        cx, cy = 320, 168
        cv2.ellipse(img, (cx, cy), (55, 72), 0, 0, 360, cor_bgr(12, 95, 205), -1)      # rosto
        cv2.ellipse(img, (cx, cy + 40), (18, 6), 0, 0, 360, cor_bgr(172, 120, 150), -1)  # boca
        cv2.rectangle(img, (cx - 110, cy + 80), (cx + 110, 480), cor_bgr(110, 30, 230), -1)
        if np.hypot(*(maos["magenta"] - [cx, cy])) < 140:  # reflexo do pano na bochecha
            ov = img.copy()
            cv2.circle(ov, (cx + 35, cy + 10), 22, cor_bgr(165, 105, 200), -1)
            cv2.addWeighted(ov, 0.8, img, 0.2, 0, img)
        for cor, p in maos.items():
            self.pano(img, p, cor, ang=int(30 * np.sin(t * 2)))
        borrao = np.zeros((7, 7))
        borrao[3] = 1 / 7
        img = cv2.filter2D(img, -1, borrao)
        img = img.astype(float) * (1 + self.flicker * np.sin(t * 7))
        img = np.clip(img + self.rng.normal(0, self.ruido, img.shape), 0, 255).astype(np.uint8)
        _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])
        return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def detectar(img, rastreadores):
    return {c: rastreadores[c].atualizar(pixels_candidatos(limpa[::2, ::2]) * 2)
            for c, (_, limpa) in mascaras_luvas(img, CONFIG_PADRAO).items()}


def novos_rastreadores():
    return {c: RastreadorMeanShift(h=25, pixels_por_ponto=4) for c in ("verde", "magenta")}


# --------------------------------------------------------------------------
def teste_rastreamento_no_video():
    """Mãos fazendo círculos, passando perto do rosto: erro pequeno, nunca perdida."""
    for nome, kw in [("normal", {}), ("ruído forte + JPEG ruim", {"ruido": 14, "jpeg": 40}),
                     ("luz piscando forte", {"flicker": 0.3})]:
        cena, rs = Cena(semente=1, **kw), novos_rastreadores()
        erros = {"verde": [], "magenta": []}
        for k in range(90):
            t = k / 30
            real = {"verde": np.array([170 + 120 * np.sin(t * 1.3), 300 + 90 * np.cos(t * 1.7)]),
                    "magenta": np.array([430 + 110 * np.sin(t * 1.1 + 1), 220 + 120 * np.sin(t * 0.9)])}
            pos = detectar(cena.quadro(t, real), rs)
            for c in erros:
                assert pos[c] is not None, (nome, c, k)
                erros[c].append(np.linalg.norm(pos[c] - real[c]))
        pior = max(max(e) for e in erros.values())
        assert pior < 8, (nome, pior)
        print(f"OK  rastreamento ({nome}): mediana "
              f"{np.median(erros['verde'] + erros['magenta']):.1f} px, pior {pior:.1f} px")


def teste_jogo_inteiro_com_jogador_virtual():
    """Jogador virtual com reação conhecida: todos os alvos certos, e o tempo
    de reação medido pelo jogo bate com o verdadeiro."""
    rng, cena, rs = np.random.default_rng(5), Cena(semente=3), novos_rastreadores()
    repouso = {"verde": np.array([170.0, 380.0]), "magenta": np.array([470.0, 380.0])}
    mao = {c: p.copy() for c, p in repouso.items()}
    jogo = JogoReflexo(semente=11, regras=Regras(total_alvos=10))
    jogo.iniciar(1.0)
    plano, difs, t = None, [], 0.0
    while not jogo.terminou and t < 60:
        t += 1 / 30
        a = jogo.alvo
        if a is not None and (plano is None or plano["alvo"] is not a):
            reacao, dur = rng.uniform(0.25, 0.6), rng.uniform(0.15, 0.35)
            plano = {"alvo": a, "t0": a.inicio + reacao, "dur": dur,
                     "de": mao[a.cor].copy(), "para": a.centro.copy()}
            ss = np.linspace(0, 1, 20001)
            u = 3 * ss**2 - 2 * ss**3   # movimento suave (acelera e freia)
            traj = plano["de"] + u[:, None] * (plano["para"] - plano["de"])
            dentro = np.linalg.norm(traj - a.centro, axis=1) <= jogo.regras.raio
            plano["verdade"] = reacao + dur * ss[np.argmax(dentro)]
        if plano is not None:
            s = np.clip((t - plano["t0"]) / plano["dur"], 0, 1)
            mao[plano["alvo"].cor] = plano["de"] + (3 * s**2 - 2 * s**3) * (plano["para"] - plano["de"])
            if a is None:
                for c in mao:
                    mao[c] = mao[c] + 0.15 * (repouso[c] - mao[c])
        res = jogo.atualizar(t, detectar(cena.quadro(t, mao), rs))
        if res is not None:
            assert res.acertou, res
            difs.append((res.reacao - plano["verdade"]) * 1000)
    assert jogo.terminou and jogo.acertos == 10
    assert max(abs(d) for d in difs) < 10, difs
    print(f"OK  jogo inteiro: 10/10 acertos; reação medida − verdadeira: "
          f"média {np.mean(difs):+.1f} ms, pior {max(abs(d) for d in difs):.1f} ms")


def teste_cor_fora_da_faixa_some():
    """Se o pano sai da faixa HSV calibrada (ex.: luz amarelada mudando o H),
    a mão some (None) em vez de virar uma posição errada qualquer."""
    cena, rs = Cena(semente=2), novos_rastreadores()
    img = cena.quadro(0.0, {"verde": np.array([170.0, 300.0]), "magenta": np.array([450.0, 250.0])})
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    verde = cv2.inRange(hsv, (40, 47, 57), (85, 255, 255)) > 0
    hsv[..., 0][verde] = 30                      # "amarelou" o pano verde
    img2 = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    pos = detectar(img2, rs)
    assert pos["verde"] is None and pos["magenta"] is not None
    print("OK  pano fora da faixa HSV: a mão some (não vira posição falsa)")


def teste_brilho_da_lampada_vira_buraco_preenchido():
    """Lâmpada em cima: o brilho no alto da bola sai da máscara (buraco).
    Preenchendo os buracos, o tamanho e o centro da bola voltam ao certo;
    manchas separadas e formas abertas não ganham área nenhuma."""
    m = np.zeros((480, 640), np.uint8)
    cv2.circle(m, (320, 240), 60, 255, -1)
    cv2.circle(m, (320, 215), 25, 0, -1)          # o brilho
    resultado = {}
    for preencher in (False, True):
        r = RastreadorMeanShift(h=25, pixels_por_ponto=4)
        limpa = limpar_mascara(m, preencher_buracos=preencher)
        for _ in range(3):
            p = r.atualizar(pixels_candidatos(limpa[::2, ::2]) * 2)
        resultado[preencher] = (np.linalg.norm(p - [320, 240]), r.raio_mancha)
    assert resultado[False][0] > 10                      # sem preencher: centro desloca
    assert resultado[True][0] < 1 and abs(resultado[True][1] - 60) < 4
    m2 = np.zeros((480, 640), np.uint8)
    cv2.circle(m2, (200, 240), 40, 255, -1)
    cv2.circle(m2, (420, 240), 40, 255, -1)
    cv2.ellipse(m2, (320, 380), (60, 60), 0, 200, 340, 255, 12)   # forma de C
    assert (limpar_mascara(m2) > 0).sum() == (limpar_mascara(m2, preencher_buracos=False) > 0).sum()
    print(f"OK  brilho da lâmpada: centro desloca {resultado[False][0]:.0f} px sem preencher, "
          f"{resultado[True][0]:.1f} px preenchendo (raio {resultado[True][1]:.0f}, real 60)")


if __name__ == "__main__":
    teste_rastreamento_no_video()
    teste_jogo_inteiro_com_jogador_virtual()
    teste_cor_fora_da_faixa_some()
    teste_brilho_da_lampada_vira_buraco_preenchido()
    print("\nTodos os testes passaram.")
