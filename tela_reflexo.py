"""Visual do jogo de reflexo (só desenho; as regras ficam em logica_reflexo.py).

Tudo é desenhado numa tela ampliada ESCALA vezes em relação à imagem da
câmera, para o texto ficar grande e nítido no projetor. Os efeitos com
transparência só misturam o retângulo em volta do desenho (misturar a tela
inteira a cada quadro custaria muito mais).
"""
import unicodedata
from collections import deque

import cv2
import numpy as np

from logica_reflexo import PAUSA_ENTRE_FASES, multiplicador

ESCALA = 1.5
FONTE = cv2.FONT_HERSHEY_DUPLEX
FONTE_TITULO = cv2.FONT_HERSHEY_TRIPLEX

# Paleta (BGR)
BRANCO, PRETO = (255, 255, 255), (0, 0, 0)
CINZA, CINZA_ESCURO = (175, 175, 175), (70, 70, 70)
AMARELO = (0, 215, 255)
OK, ERRO, ALERTA = (90, 230, 90), (80, 80, 245), (0, 150, 255)
COR = {"verde": (70, 235, 100), "magenta": (190, 80, 255)}
NOME = {"verde": "VERDE", "magenta": "ROSA"}
NOME_NIVEL = {"facil": "FACIL", "normal": "NORMAL", "dificil": "DIFICIL",
              "progressao": "PROGRESSAO"}
COR_NIVEL = {"facil": (90, 230, 90), "normal": (0, 215, 255), "dificil": (80, 80, 245)}
DICA_NIVEL = {"facil": "Alvos grandes e tempo de sobra. Aqueca!",
              "normal": "Menos tempo, alvo menor e mais longe da mao.",
              "dificil": "Cuidado: siga o TEXTO do alvo, NAO a cor dele!"}


# --------------------------------------------------------------------------
# Primitivas
# --------------------------------------------------------------------------
def sem_acentos(msg):
    """A fonte do OpenCV não tem 'ç', 'ã', 'é'...: troca pelas letras simples."""
    return unicodedata.normalize("NFKD", msg).encode("ascii", "ignore").decode()


def tela(p):
    """Coordenada da câmera -> coordenada da tela ampliada."""
    return int(round(p[0] * ESCALA)), int(round(p[1] * ESCALA))


def fundo(frame):
    """Quadro da câmera escurecido (os desenhos aparecem mais) e ampliado."""
    escuro = cv2.convertScaleAbs(frame, alpha=0.7)  # escurece ainda pequeno
    return cv2.resize(escuro, None, fx=ESCALA, fy=ESCALA)


def recorte(img, x0, y0, x1, y1):
    alt, larg = img.shape[:2]
    x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), larg), min(int(y1), alt)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def escurecer(img, x0, y0, x1, y1, alpha=0.6):
    """Retângulo escuro semitransparente (fundo para texto)."""
    r = recorte(img, x0, y0, x1, y1)
    if r:
        roi = img[r[1]:r[3], r[0]:r[2]]
        cv2.convertScaleAbs(roi, dst=roi, alpha=1 - alpha)


def translucido(img, caixa, desenho, alpha):
    """Executa desenho(camada, dx, dy) numa cópia do recorte e mistura."""
    r = recorte(img, *caixa)
    if not r:
        return
    roi = img[r[1]:r[3], r[0]:r[2]]
    camada = roi.copy()
    desenho(camada, -r[0], -r[1])
    cv2.addWeighted(camada, alpha, roi, 1 - alpha, 0, roi)


def cartao(img, x0, y0, x1, y1, raio=18, alpha=0.72, borda=None):
    """Painel escuro com cantos arredondados."""
    def desenho(c, dx, dy):
        a0, b0, a1, b1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
        cv2.rectangle(c, (a0 + raio, b0), (a1 - raio, b1), (18, 18, 22), -1)
        cv2.rectangle(c, (a0, b0 + raio), (a1, b1 - raio), (18, 18, 22), -1)
        for cx, cy in ((a0 + raio, b0 + raio), (a1 - raio, b0 + raio),
                       (a0 + raio, b1 - raio), (a1 - raio, b1 - raio)):
            cv2.circle(c, (cx, cy), raio, (18, 18, 22), -1, cv2.LINE_AA)
    translucido(img, (x0, y0, x1 + 1, y1 + 1), desenho, alpha)
    if borda is not None:
        cv2.line(img, (x0 + raio, y0), (x1 - raio, y0), borda, 2, cv2.LINE_AA)


def texto(img, msg, y, escala, cor=BRANCO, x=None, grossura=2, fonte=FONTE,
          contorno=True, alinhar="centro"):
    """Texto com contorno. x=None centraliza na tela; alinhar='centro'
    centraliza em x, 'esquerda'/'direita' usa x como borda."""
    msg = sem_acentos(msg)
    (larg, _), _ = cv2.getTextSize(msg, fonte, escala, grossura)
    if x is None:
        x = img.shape[1] // 2
    x0 = {"centro": x - larg // 2, "esquerda": x, "direita": x - larg}[alinhar]
    if contorno and grossura >= 2:
        cv2.putText(img, msg, (int(x0), int(y)), fonte, escala, PRETO, grossura + 4, cv2.LINE_AA)
    cv2.putText(img, msg, (int(x0), int(y)), fonte, escala, cor, grossura, cv2.LINE_AA)
    return larg


def pilula(img, msg, cx, cy, cor_fundo, cor_texto=PRETO, escala=0.7):
    """Etiqueta arredondada (ex.: 'MAO VERDE' em cima do alvo)."""
    msg = sem_acentos(msg)
    (lw, lh), _ = cv2.getTextSize(msg, FONTE, escala, 2)
    a, b = lw // 2 + 14, lh // 2 + 9
    cv2.rectangle(img, (cx - a + b, cy - b), (cx + a - b, cy + b), cor_fundo, -1, cv2.LINE_AA)
    cv2.circle(img, (cx - a + b, cy), b, cor_fundo, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + a - b, cy), b, cor_fundo, -1, cv2.LINE_AA)
    cv2.putText(img, msg, (cx - lw // 2, cy + lh // 2), FONTE, escala, cor_texto, 2, cv2.LINE_AA)


def cor_do_tempo(fracao):
    """Verde com bastante tempo -> amarelo -> vermelho no fim."""
    if fracao > 0.5:
        return OK
    if fracao > 0.25:
        return AMARELO
    return ERRO


# --------------------------------------------------------------------------
# Elementos do jogo
# --------------------------------------------------------------------------
class Tela:
    """Guarda o que precisa de memória entre quadros: rastros das mãos e
    efeitos animados (explosão de acerto, X de erro, pontos subindo)."""

    def __init__(self, nivel="normal", so_texto=False):
        self.nivel = nivel
        # so_texto: etiquetas brancas (a cor da etiqueta não pode entregar a
        # resposta quando há alvos enganosos).
        self.so_texto = so_texto
        self.rastros = {c: deque(maxlen=10) for c in COR}
        self.efeitos = []

    # ---------------- mãos ----------------
    def maos(self, img, posicoes, raios=None, fracao_bola=0.5):
        for cor, p in posicoes.items():
            rastro = self.rastros[cor]
            if p is None:
                rastro.clear()
                continue
            rastro.append(tela(p))
            pts = list(rastro)
            for k in range(1, len(pts)):  # rastro: mais fino e escuro no fim
                if np.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]) > 120:
                    continue  # salto (mão sumiu e voltou): não é movimento
                f = k / len(pts)
                c = tuple(int(v * (0.3 + 0.7 * f)) for v in COR[cor])
                cv2.line(img, pts[k - 1], pts[k], c, max(1, int(8 * f)), cv2.LINE_AA)
            c = pts[-1]
            # Anel fino = alcance de toque da bola (o alvo conta quando este
            # anel encosta bem no alvo).
            alcance = int(fracao_bola * (raios or {}).get(cor, 0.0) * ESCALA)
            if alcance > 22:
                cv2.circle(img, c, alcance, PRETO, 4, cv2.LINE_AA)
                cv2.circle(img, c, alcance, COR[cor], 2, cv2.LINE_AA)
            cv2.circle(img, c, 17, PRETO, 5, cv2.LINE_AA)
            cv2.circle(img, c, 17, COR[cor], 3, cv2.LINE_AA)
            cv2.circle(img, c, 7, BRANCO, -1, cv2.LINE_AA)

    # ---------------- alvo ----------------
    def alvo(self, img, alvo, restante, raio, t, so_texto=None):
        so_texto = self.so_texto if so_texto is None else so_texto
        # Alvo enganoso: desenhado com a cor da OUTRA mão; vale o texto.
        cor_desenho = next(k for k in COR if k != alvo.cor) if alvo.enganoso else alvo.cor
        c, r, cor = tela(alvo.centro), int(raio * ESCALA), COR[cor_desenho]
        fracao = restante / alvo.limite
        pulso = 0.5 + 0.5 * np.sin(t * 10)
        brilho = int(r * (1.35 + 0.08 * pulso))

        def halo(camada, dx, dy):
            cv2.circle(camada, (c[0] + dx, c[1] + dy), brilho, cor, -1, cv2.LINE_AA)
            cv2.circle(camada, (c[0] + dx, c[1] + dy), r, cor, -1, cv2.LINE_AA)
        translucido(img, (c[0] - brilho - 2, c[1] - brilho - 2, c[0] + brilho + 3,
                          c[1] + brilho + 3), halo, 0.18)

        def miolo(camada, dx, dy):
            cv2.circle(camada, (c[0] + dx, c[1] + dy), r, cor, -1, cv2.LINE_AA)
        translucido(img, (c[0] - r - 2, c[1] - r - 2, c[0] + r + 3, c[1] + r + 3), miolo, 0.3)

        cv2.circle(img, c, r, PRETO, 7, cv2.LINE_AA)
        cv2.circle(img, c, r, cor, 4, cv2.LINE_AA)
        cv2.circle(img, c, int(r * 0.45), BRANCO, 2, cv2.LINE_AA)   # "mira"
        # Arco do tempo: começa cheio e vai sumindo no sentido horário.
        ra = r + 16
        cv2.ellipse(img, c, (ra, ra), 0, 0, 360, CINZA_ESCURO, 6, cv2.LINE_AA)
        if fracao > 0:
            cv2.ellipse(img, c, (ra, ra), -90, 0, 360 * fracao, cor_do_tempo(fracao), 6,
                        cv2.LINE_AA)
        # Etiqueta com a cor da mão; embaixo se o alvo estiver perto do topo.
        y = c[1] - ra - 26
        if y < 150:
            y = c[1] + ra + 30
        if so_texto:
            pilula(img, f"MAO {NOME[alvo.cor]}", c[0], y, BRANCO, PRETO, escala=0.8)
        else:
            pilula(img, f"MAO {NOME[alvo.cor]}", c[0], y, cor)

    # ---------------- efeitos ----------------
    def registrar(self, res, centro, t):
        """Cria a animação do alvo que acabou de ser decidido."""
        self.efeitos.append({"res": res, "c": tela(centro), "t0": t})

    DURACAO_EFEITO = 0.55  # s; menor que a pausa entre alvos (0,6 s)

    def desenhar_efeitos(self, img, t, raio):
        """Anel + faíscas no acerto, X no erro. Somem por TRANSPARÊNCIA
        (escurecer a cor deixaria riscos pretos por cima do próximo alvo)."""
        r = int(raio * ESCALA)
        vivos = []
        for e in self.efeitos:
            idade = t - e["t0"]
            if idade > self.DURACAO_EFEITO:
                continue
            vivos.append(e)
            res, (cx, cy) = e["res"], e["c"]
            f = idade / self.DURACAO_EFEITO
            alcance = int(r * 3.3) + 10
            caixa = (cx - alcance, cy - alcance, cx + alcance, cy + alcance)
            if res.acertou:
                cor = COR[res.cor]

                def explosao(c, dx, dy):
                    x, y = cx + dx, cy + dy
                    cv2.circle(c, (x, y), int(r * (1 + 1.4 * f)), cor, 5, cv2.LINE_AA)
                    for k in range(12):
                        ang = 2 * np.pi * k / 12 + 0.3
                        d0, d1 = r * (0.7 + 1.6 * f), r * (1.0 + 2.2 * f)
                        cv2.line(c, (int(x + d0 * np.cos(ang)), int(y + d0 * np.sin(ang))),
                                 (int(x + d1 * np.cos(ang)), int(y + d1 * np.sin(ang))),
                                 BRANCO if k % 2 else cor, 3, cv2.LINE_AA)
                translucido(img, caixa, explosao, 1 - f)
                y_pts = max(cy - int(r * 1.2) - int(60 * f), 130)  # não invade o placar
                if f < 0.85:
                    texto(img, f"+{res.pontos}", y_pts, 1.3, AMARELO, x=cx, grossura=3)
            else:
                d = int(r * 0.7)

                def xis(c, dx, dy):
                    x, y = cx + dx, cy + dy
                    for s in (-1, 1):
                        cv2.line(c, (x - d, y - s * d), (x + d, y + s * d), PRETO, 14, cv2.LINE_AA)
                        cv2.line(c, (x - d, y - s * d), (x + d, y + s * d), ERRO, 8, cv2.LINE_AA)
                translucido(img, caixa, xis, 1 - f * f)
        self.efeitos = vivos

    # ---------------- mensagem central ----------------
    def mensagem(self, img, res, idade):
        if res is None or not 0 <= idade < 0.7:
            return
        if res.acertou:
            msg = "PERFEITO!" if res.reacao < 0.45 else ("OTIMO!" if res.reacao < 0.7 else "BOM!")
            cor, sub = OK, f"{res.reacao:.2f} s"
        else:
            msg, cor = ("TEMPO!", ERRO) if res.motivo == "tempo" else ("COR ERRADA!", ERRO)
            sub = None
        escala = 1.8 + 0.4 * max(0.0, 1 - idade / 0.25)   # "salta" e assenta
        y = img.shape[0] // 2 + 20
        texto(img, msg, y, escala, cor, grossura=5, fonte=FONTE_TITULO)
        if sub:
            texto(img, sub, y + 45, 0.9, BRANCO, grossura=2)

    # ---------------- placar (topo) ----------------
    def placar(self, img, jogo, t):
        alt, larg = img.shape[:2]
        escurecer(img, 0, 0, larg, 92, 0.65)
        cv2.line(img, (0, 92), (larg, 92), AMARELO, 2)
        # pontos (esquerda)
        texto(img, "PONTOS", 28, 0.55, CINZA, x=24, alinhar="esquerda", grossura=1)
        texto(img, f"{jogo.pontos}", 74, 1.5, BRANCO, x=22, alinhar="esquerda", grossura=3)
        # progresso: uma bolinha por alvo (verde acerto, vermelho erro)
        n = jogo.regras.total_alvos
        passo = min(30, 400 // max(n, 1))
        vao = 14 if jogo.fases else 0   # espaço extra entre as fases
        r_bol = max(4, min(9, int(passo * 0.4)))  # com muitos alvos, bolinhas menores
        fase_de = [jogo.fase_do_alvo(k) if jogo.fases else 0 for k in range(n)]
        x0 = larg // 2 - (passo * (n - 1) + vao * fase_de[-1]) // 2
        for k in range(n):
            p = (x0 + k * passo + vao * fase_de[k], 40)
            if k < len(jogo.resultados):
                cor = OK if jogo.resultados[k].acertou else ERRO
                cv2.circle(img, p, r_bol, cor, -1, cv2.LINE_AA)
            elif k == len(jogo.resultados) and jogo.alvo is not None:
                raio = int(r_bol + 3 * (0.5 + 0.5 * np.sin(t * 8)))
                cv2.circle(img, p, raio, BRANCO, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, p, max(3, r_bol - 3), CINZA_ESCURO, -1, cv2.LINE_AA)
        if jogo.fases:
            # Durante a transição já mostra a fase que vai começar.
            f = jogo.fase
            if jogo.troca_de_fase and jogo.alvo is None:
                f = jogo.troca_de_fase[1]
            nivel = jogo.fases[f][0]
            limite = (jogo.limite_atual() if f == jogo.fase
                      else jogo._regras_fases[f].limite_inicial)
            texto(img, f"FASE {f + 1}/{len(jogo.fases)}  {NOME_NIVEL[nivel]}"
                       f"   |   tempo-limite {limite:.2f} s",
                  78, 0.55, COR_NIVEL[nivel], grossura=1)
        else:
            texto(img, f"alvo {min(len(jogo.resultados) + 1, n)} de {n}   |   "
                       f"tempo-limite {jogo.limite_atual():.2f} s", 78, 0.55, CINZA, grossura=1)
        # combo (direita)
        if jogo.sequencia >= 2:
            texto(img, f"x{multiplicador(jogo.sequencia + 1):.1f}", 62, 1.4, AMARELO,
                  x=larg - 24, alinhar="direita", grossura=3)
            texto(img, f"COMBO {jogo.sequencia}", 84, 0.55, AMARELO,
                  x=larg - 24, alinhar="direita", grossura=1)
        else:
            texto(img, f"{jogo.acertos}  /  {jogo.erros}", 62, 1.0, BRANCO,
                  x=larg - 24, alinhar="direita", grossura=2)
            texto(img, "acertos / erros", 84, 0.5, CINZA, x=larg - 24, alinhar="direita",
                  grossura=1)

    # ---------------- telas inteiras ----------------
    def inicio(self, img, posicoes, progresso):
        """Tela de espera: título, instruções e quais mãos já aparecem."""
        alt, larg = img.shape[:2]
        x0, x1, y0, y1 = larg // 2 - 330, larg // 2 + 330, 60, 500
        cartao(img, x0, y0, x1, y1, borda=AMARELO)
        texto(img, "REFLEXO", y0 + 82, 2.6, AMARELO, grossura=5, fonte=FONTE_TITULO)
        texto(img, f"rastreamento das maos por Mean Shift   |   nivel {self.nivel.upper()}",
              y0 + 122, 0.65, CINZA, grossura=1)
        if self.nivel == "progressao":
            linhas = ["Leve a mao da cor indicada ate o alvo antes do arco acabar.",
                      "3 fases: FACIL -> NORMAL -> DIFICIL, cada vez mais rapido.",
                      "Na fase DIFICIL, siga o TEXTO do alvo: a cor pode enganar!"]
        elif self.so_texto:
            linhas = ["Siga o TEXTO do alvo (MAO VERDE / MAO ROSA),",
                      "NAO a cor dele: alguns alvos vem com a cor trocada!",
                      "Mao errada no alvo = erro.  Rapidez e combo = mais pontos."]
        else:
            linhas = ["Um alvo aparece com a cor de uma das maos.",
                      "Leve a mao DESSA cor ate ele antes do arco acabar.",
                      "Mao errada no alvo = erro.  Rapidez e combo = mais pontos."]
        for k, l in enumerate(linhas):
            texto(img, l, y0 + 175 + 34 * k, 0.65, BRANCO, grossura=1)
        # situação de cada mão
        for k, cor in enumerate(("verde", "magenta")):
            cx = larg // 2 + (-150 if k == 0 else 150)
            cy = y0 + 285
            vista = posicoes.get(cor) is not None
            cv2.circle(img, (cx - 70, cy), 13, COR[cor] if vista else CINZA_ESCURO, -1, cv2.LINE_AA)
            cv2.circle(img, (cx - 70, cy), 13, COR[cor], 2, cv2.LINE_AA)
            texto(img, f"MAO {NOME[cor]}", cy + 8, 0.7, COR[cor] if vista else CINZA,
                  x=cx - 48, alinhar="esquerda", grossura=2)
            texto(img, "pronta" if vista else "nao encontrada", cy + 34, 0.5,
                  OK if vista else ALERTA, x=cx - 48, alinhar="esquerda", grossura=1)
        # barra "segure as mãos visíveis"
        bx0, bx1, by = x0 + 60, x1 - 60, y1 - 32
        cv2.line(img, (bx0, by), (bx1, by), CINZA_ESCURO, 10, cv2.LINE_AA)
        if progresso > 0:
            cv2.line(img, (bx0, by), (int(bx0 + (bx1 - bx0) * progresso), by), AMARELO, 10,
                     cv2.LINE_AA)
        texto(img, "Mostre as duas maos para comecar" if progresso == 0 else "Segure...",
              by - 18, 0.6, BRANCO, grossura=1)

    def transicao_de_fase(self, img, jogo, t):
        """Cartão 'FASE 2 — NORMAL' com a dica do que muda, durante a pausa
        entre as fases."""
        if not jogo.troca_de_fase:
            return
        t0, f = jogo.troca_de_fase
        idade = t - t0
        if not 0 <= idade < PAUSA_ENTRE_FASES:
            return
        alt, larg = img.shape[:2]
        nivel = jogo.fases[f][0]
        cor = COR_NIVEL[nivel]
        entra = min(1.0, idade / 0.25)            # cartão "cresce" ao aparecer
        meia_l, meia_a = int(330 * entra), int(130 * entra)
        cy = alt // 2 + 10
        cartao(img, larg // 2 - meia_l, cy - meia_a, larg // 2 + meia_l, cy + meia_a,
               alpha=0.8, borda=cor)
        if entra < 1:
            return
        texto(img, f"FASE {f + 1} de {len(jogo.fases)}", cy - 70, 0.9, CINZA, grossura=2)
        texto(img, NOME_NIVEL[nivel], cy + 10, 2.6, cor, grossura=6, fonte=FONTE_TITULO)
        texto(img, DICA_NIVEL[nivel], cy + 60, 0.7, BRANCO, grossura=1)
        resto = 1 - idade / PAUSA_ENTRE_FASES      # barrinha do tempo até começar
        bx0, bx1 = larg // 2 - 200, larg // 2 + 200
        cv2.line(img, (bx0, cy + 95), (bx1, cy + 95), CINZA_ESCURO, 6, cv2.LINE_AA)
        cv2.line(img, (bx0, cy + 95), (int(bx0 + (bx1 - bx0) * resto), cy + 95), cor, 6,
                 cv2.LINE_AA)

    def contagem(self, img, falta):
        alt, larg = img.shape[:2]
        n = int(np.ceil(falta))
        f = n - falta  # 0 -> 1 dentro de cada segundo
        c = (larg // 2, alt // 2)
        cv2.circle(img, c, int(90 + 120 * f), tuple(int(v * (1 - f)) for v in AMARELO),
                   max(1, int(8 * (1 - f))), cv2.LINE_AA)
        texto(img, "PREPARE-SE", c[1] - 130, 1.2, BRANCO, grossura=3)
        texto(img, str(n), c[1] + 55, 5.5 - 1.5 * f, AMARELO, grossura=12, fonte=FONTE_TITULO)

    def final(self, img, est, nota, reacoes, caminho):
        alt, larg = img.shape[:2]
        escurecer(img, 0, 0, larg, alt, 0.55)
        x0, x1, y0, y1 = larg // 2 - 380, larg // 2 + 380, 40, alt - 40
        cartao(img, x0, y0, x1, y1, borda=AMARELO)
        texto(img, "FIM DE JOGO", y0 + 60, 1.5, AMARELO, grossura=3, fonte=FONTE_TITULO)
        if est.get("por_fase"):  # resumo de cada fase, cada uma na sua cor
            partes = [(f"{NOME_NIVEL[f['fase']]} {f['acertos']}/{f['alvos']}",
                       COR_NIVEL[f["fase"]]) for f in est["por_fase"]]
            largs = [cv2.getTextSize(m, FONTE, 0.65, 2)[0][0] for m, _ in partes]
            x = larg // 2 - (sum(largs) + 40 * (len(partes) - 1)) // 2
            for (m, cor), lw in zip(partes, largs):
                texto(img, m, y0 + 95, 0.65, cor, x=x, alinhar="esquerda", grossura=2)
                x += lw + 40
        else:
            texto(img, f"nivel {NOME_NIVEL[self.nivel]}", y0 + 90, 0.6, CINZA, grossura=1)
        # nota grande à esquerda e pontos
        cor_nota = {"S": AMARELO, "A": OK, "B": (230, 200, 90), "C": ALERTA, "D": ERRO}[nota]
        texto(img, nota, y0 + 230, 6, cor_nota, x=x0 + 150, grossura=12, fonte=FONTE_TITULO)
        texto(img, "nota", y0 + 265, 0.6, CINZA, x=x0 + 150, grossura=1)
        texto(img, f"{est['pontos']}", y0 + 150, 2.0, BRANCO, x=x0 + 470, grossura=4)
        texto(img, "pontos", y0 + 180, 0.65, CINZA, x=x0 + 470, grossura=1)
        # números
        media = f"{est['reacao_media']:.2f} s" if est["reacao_media"] is not None else "--"
        melhor = f"{est['reacao_melhor']:.2f} s" if est["reacao_melhor"] is not None else "--"
        itens = [(f"{est['acertos']}/{est['alvos']}", "acertos"),
                 (media, "reacao media"), (melhor, "melhor tempo"),
                 (str(est["melhor_sequencia"]), "maior combo")]
        for k, (valor, rotulo) in enumerate(itens):
            cx = x0 + 330 + (k % 2) * 250
            cy = y0 + 240 + (k // 2) * 75
            texto(img, valor, cy, 1.05, BRANCO, x=cx, grossura=2)
            texto(img, rotulo, cy + 24, 0.5, CINZA, x=cx, grossura=1)
        # Mini-histograma dos tempos de reação, só se couber entre os números
        # e os botões (numa webcam 16:9 a tela tem 540 px de altura e não cabe;
        # o gráfico completo está em estatisticas.py).
        topo_hist, base_hist = y0 + 400, min(y0 + 520, y1 - 95)
        if base_hist - topo_hist >= 60:
            self._histograma(img, reacoes, x0 + 60, topo_hist, x1 - 60, base_hist)
        texto(img, "r  jogar de novo        q  sair", y1 - 45, 0.8, BRANCO, grossura=2)
        if caminho:
            texto(img, f"salvo em {caminho}", y1 - 15, 0.45, CINZA, grossura=1)

    def _histograma(self, img, reacoes, x0, y0, x1, y1):
        texto(img, "seus tempos de reacao", y0 - 10, 0.5, CINZA, x=x0, alinhar="esquerda",
              grossura=1)
        cv2.line(img, (x0, y1), (x1, y1), CINZA_ESCURO, 2)
        if not reacoes:
            texto(img, "nenhum acerto", (y0 + y1) // 2, 0.6, CINZA, grossura=1)
            return
        bordas = np.linspace(0, max(2.0, max(reacoes)), 21)
        cont, _ = np.histogram(reacoes, bordas)
        larg_barra = (x1 - x0) / len(cont)
        for k, n in enumerate(cont):
            if n:
                h = int((y1 - y0 - 10) * n / cont.max())
                a = int(x0 + k * larg_barra + 2)
                b = int(x0 + (k + 1) * larg_barra - 2)
                cv2.rectangle(img, (a, y1 - h), (b, y1 - 1), AMARELO, -1)
        for s in (0.5, 1.0, 1.5, 2.0):
            if s <= bordas[-1]:
                x = int(x0 + (x1 - x0) * s / bordas[-1])
                texto(img, f"{s:.1f}s", y1 + 20, 0.45, CINZA, x=x, grossura=1)

    def aviso_afaste_se(self, img, t):
        """Bolas tão grandes (perto da câmera) que não sobra lugar justo para o
        alvo: pede para o jogador se afastar."""
        alt, larg = img.shape[:2]
        cy = alt // 2
        cartao(img, larg // 2 - 300, cy - 55, larg // 2 + 300, cy + 55, alpha=0.8, borda=ALERTA)
        pisca = ALERTA if int(t * 3) % 2 else AMARELO
        texto(img, "AFASTE-SE UM POUCO DA CAMERA", cy - 5, 1.0, pisca, grossura=3)
        texto(img, "as bolas estao grandes demais: nao sobra lugar para o alvo",
              cy + 30, 0.55, CINZA, grossura=1)

    def fps(self, img, valor):
        cor = CINZA if valor >= 20 else ALERTA
        texto(img, f"{valor:3.0f} FPS", img.shape[0] - 10, 0.45, cor,
              x=img.shape[1] - 12, alinhar="direita", grossura=1)


def nota_da_partida(est):
    """S, A, B, C ou D pelo aproveitamento (e rapidez, para o S)."""
    a, m = est["aproveitamento"], est["reacao_media"]
    if a >= 0.95 and m is not None and m < 0.6:
        return "S"
    return "A" if a >= 0.85 else "B" if a >= 0.7 else "C" if a >= 0.5 else "D"
