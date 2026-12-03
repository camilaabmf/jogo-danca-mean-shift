"""Etapa 6: regras do jogo de reflexo (sem câmera e sem desenho, para testar).

REGRAS
------
- Um alvo aparece num lugar aleatório da tela, com a cor de uma das mãos.
- ACERTO: a mão da cor certa entra no alvo antes do tempo-limite acabar,
  SEM a outra mão junto (levar as duas juntas não vale).
  O tempo de reação é medido do alvo aparecer até a mão chegar nele.
- ERRO: o tempo acaba, ou a mão da cor ERRADA fica no alvo (0,15 s).
- O alvo nunca aparece em cima de nenhuma das duas mãos.
- Dificuldade: a cada acerto seguido o tempo-limite diminui (até um mínimo);
  um erro zera a sequência e devolve o tempo-limite inicial.
- Entre um alvo e outro há uma pausa curta para mostrar o resultado.

"Entrar no alvo" é uma pergunta de distância: a posição p da mão (a moda
encontrada pelo Mean Shift) acerta o alvo de centro c e raio R quando
‖p − c‖ ≤ R.
"""
from dataclasses import dataclass, field

import numpy as np

CORES = ("verde", "magenta")


def entrada_no_circulo(p0, p1, c, raio):
    """Fração s ∈ [0, 1] do segmento p0 → p1 em que ele entra no círculo
    (centro c, raio R), ou None se não entra.

    A mão anda em linha reta entre dois quadros: p(s) = p0 + s·d, d = p1 − p0.
    Ela está na borda quando ‖p(s) − c‖² = R², isto é,

        (d·d) s² + 2 (d·(p0 − c)) s + (‖p0 − c‖² − R²) = 0,

    uma equação do 2º grau em s. A menor raiz em [0, 1] é a entrada.
    """
    p0, p1, c = (np.asarray(v, float) for v in (p0, p1, c))
    d, m = p1 - p0, p0 - c
    cc = m @ m - raio * raio
    if cc <= 0:
        return 0.0                      # já começou dentro
    a, b = d @ d, 2 * (d @ m)
    delta = b * b - 4 * a * cc
    if a == 0 or delta < 0:
        return None                     # parado, ou a reta não toca o círculo
    s = (-b - np.sqrt(delta)) / (2 * a)  # menor raiz = primeiro toque
    return float(s) if 0 <= s <= 1 else None


def multiplicador(sequencia):
    """Combo: cada acerto seguido vale 10% a mais, até o dobro."""
    return 1 + 0.1 * min(max(sequencia - 1, 0), 10)


def pontos_do_acerto(reacao, limite, sequencia):
    """100 pelo acerto + até 100 de bônus de rapidez (proporcional ao tempo
    que sobrou), vezes o multiplicador do combo."""
    bonus = 100 * max(0.0, 1 - reacao / limite)
    return int(round((100 + bonus) * multiplicador(sequencia)))


@dataclass
class Regras:
    total_alvos: int = 20
    raio: float = 45.0          # px (na imagem 640x480 da câmera)
    limite_inicial: float = 2.0  # s para alcançar o alvo
    limite_minimo: float = 1.0
    reducao_por_acerto: float = 0.05
    pausa: float = 0.6          # s entre um alvo e o próximo
    permanencia_cor_errada: float = 0.15  # s com a mão errada no alvo = erro
    salto_maximo: float = 250.0  # px: acima disso entre 2 quadros não é movimento
    margem: float = 0.12        # fração da tela que o alvo evita nas bordas
    topo_livre: float = 75.0    # px no topo reservados para o placar
    base_livre: float = 35.0    # px embaixo reservados para a barra
    distancia_minima: float = 0.0  # fração da largura: o alvo nasce pelo menos
                                   # isso longe da mão que vai alcançá-lo
    fracao_bola: float = 0.5    # o alvo conta como tocado quando a distância
                                # entre os centros é ≤ R + fracao_bola × r_bola
    enganosos: float = 0.0      # fração de alvos pintados com a cor da OUTRA
                                # mão (vale o texto, não a cor: efeito Stroop)


# Níveis de dificuldade (o jogo usa "normal" se nada for escolhido).
DIFICULDADES = {
    "facil": dict(limite_inicial=2.5, limite_minimo=1.5, reducao_por_acerto=0.03,
                  raio=50.0),
    "normal": dict(limite_inicial=1.4, limite_minimo=0.7, reducao_por_acerto=0.07,
                   raio=38.0, distancia_minima=0.35),
    "dificil": dict(limite_inicial=1.2, limite_minimo=0.55, reducao_por_acerto=0.06,
                    raio=32.0, distancia_minima=0.4, enganosos=0.35,
                    permanencia_cor_errada=0.1),
}


def regras_do_nivel(nivel, **ajustes):
    """Regras de um nível, com ajustes opcionais (ex.: total_alvos=10)."""
    return Regras(**{**DIFICULDADES[nivel], **ajustes})


# Modo progressão: a partida passa pelos três níveis, nesta ordem.
ORDEM_DAS_FASES = ("facil", "normal", "dificil")
PAUSA_ENTRE_FASES = 2.5  # s de tela "FASE 2 — NORMAL" antes do próximo alvo


def dividir_em_fases(total, niveis=ORDEM_DAS_FASES):
    """Reparte os alvos entre as fases; a sobra vai para as fases finais
    (20 -> 6, 7, 7). Fases que ficariam sem alvo são puladas."""
    base, sobra = divmod(total, len(niveis))
    contagens = [base + (k >= len(niveis) - sobra) for k in range(len(niveis))]
    return tuple((n, c) for n, c in zip(niveis, contagens) if c > 0)


@dataclass
class Alvo:
    cor: str
    centro: np.ndarray
    inicio: float               # instante em que apareceu
    limite: float               # segundos que o jogador tem
    enganoso: bool = False      # desenhado com a cor da outra mão


@dataclass
class Resultado:
    numero: int
    cor: str
    acertou: bool
    motivo: str                  # "acerto", "tempo", "cor errada"
    reacao: float | None         # s, só nos acertos
    limite: float
    centro: tuple
    pontos: int = 0              # 0 nos erros
    fase: str = ""               # nível da fase (modo progressão)


@dataclass
class JogoReflexo:
    largura: int = 640
    altura: int = 480
    regras: Regras = field(default_factory=Regras)
    semente: int | None = None
    # Modo progressão: ((nível, nº de alvos), ...). Vazio = nível fixo.
    fases: tuple = ()
    ajustes_fases: dict = field(default_factory=dict)

    def __post_init__(self):
        self.fase = 0
        self.troca_de_fase = None   # (instante, índice da fase) p/ a tela
        if self.fases:
            total = sum(n for _, n in self.fases)
            self._regras_fases = [regras_do_nivel(nivel, total_alvos=total,
                                                  **self.ajustes_fases)
                                  for nivel, _ in self.fases]
            self.regras = self._regras_fases[0]
        self._seq_fase = 0          # acertos seguidos DENTRO da fase atual
        self.aguardando_espaco = False  # sem lugar justo p/ o alvo (bolas enormes)
        self.rng = np.random.default_rng(self.semente)
        self.alvo: Alvo | None = None
        self.resultados: list[Resultado] = []
        self.sequencia = 0
        self.melhor_sequencia = 0
        self.proximo_em: float | None = None   # quando o próximo alvo aparece
        self._errada_desde: float | None = None  # mão errada no alvo desde...
        self._anterior: dict = {}   # cor -> (t, posição) do quadro anterior

    # ------------------------------------------------------------------
    @property
    def acertos(self):
        return sum(r.acertou for r in self.resultados)

    @property
    def erros(self):
        return len(self.resultados) - self.acertos

    @property
    def terminou(self):
        return len(self.resultados) >= self.regras.total_alvos

    def limite_atual(self):
        r = self.regras
        return max(r.limite_minimo, r.limite_inicial - r.reducao_por_acerto * self._seq_fase)

    # ------------------------------------------------------------------
    def fase_do_alvo(self, indice):
        """Índice da fase do alvo número `indice` (0, 1, 2...)."""
        acumulado = 0
        for k, (_, n) in enumerate(self.fases):
            acumulado += n
            if indice < acumulado:
                return k
        return len(self.fases) - 1

    @property
    def nome_fase(self):
        return self.fases[self.fase][0] if self.fases else ""

    # ------------------------------------------------------------------
    def sortear_centro(self, posicoes, mao_certa=None, raios=None, raio_certa=0.0):
        """Ponto aleatório dentro da área livre, longe das mãos (senão o acerto
        seria "de graça") e do alvo anterior. A mão que vai ter de alcançá-lo
        fica a pelo menos distancia_minima × largura (força um movimento grande)."""
        r = self.regras
        raios = raios or [0.0] * len(posicoes)
        # A mão (bola) tem tamanho: a folga mínima conta a partir da BORDA dela.
        minimo_certa = max(3 * r.raio, r.distancia_minima * self.largura) + raio_certa
        x0, x1 = r.margem * self.largura, (1 - r.margem) * self.largura
        y0 = max(r.margem * self.altura, r.topo_livre + r.raio)
        y1 = min((1 - r.margem) * self.altura, self.altura - r.base_livre - r.raio)
        anterior = self.resultados[-1].centro if self.resultados else None
        melhor, melhor_nota = None, -np.inf
        for _ in range(300):
            c = np.array([self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)])
            # Essencial: o alvo não nasce encostado em NENHUMA das bolas.
            livre = all(p is None or np.linalg.norm(c - p) > 3 * r.raio + rr
                        for p, rr in zip(posicoes, raios))
            d_certa = np.inf if mao_certa is None else np.linalg.norm(c - mao_certa)
            longe_anterior = (anterior is None or
                              np.linalg.norm(c - np.asarray(anterior)) > 0.25 * self.largura)
            if livre and d_certa > minimo_certa and longe_anterior:
                return c
            # Plano B se nada servir: mantém o essencial (não encostar em
            # nenhuma bola) e, entre esses, fica com o mais longe da mão certa.
            if livre and d_certa > melhor_nota:
                melhor, melhor_nota = c, d_certa
        # None = não existe lugar justo (bolas grandes demais para a tela):
        # quem chamou deve esperar em vez de criar um alvo já encostado.
        return melhor

    def iniciar(self, t):
        self.proximo_em = t
        if self.fases:  # tela de apresentação da fase 1 antes do 1º alvo
            self.troca_de_fase = (t, 0)
            self.proximo_em = t + PAUSA_ENTRE_FASES

    def raio_de_toque(self, cor, raios):
        """Distância máxima entre o centro da bola e o centro do alvo para
        contar como toque: R + fracao_bola × r_bola (dois círculos que se
        sobrepõem bem). Sem raio informado, vale só o centro: R."""
        return self.regras.raio + self.regras.fracao_bola * (raios or {}).get(cor, 0.0)

    def atualizar(self, t, posicoes, raios=None):
        """Avança o jogo para o instante t.

        posicoes: {"verde": array([x, y]) ou None, "magenta": ...}
        raios: {"verde": raio da bola em px, ...} (opcional; vem do rastreador)
        Retorna o Resultado se um alvo foi decidido neste quadro, senão None.
        """
        if self.terminou or self.proximo_em is None:
            return None

        if self.alvo is None:
            if t < self.proximo_em:
                return None  # pausa entre alvos
            if self.fases:
                f = self.fase_do_alvo(len(self.resultados))
                if f != self.fase:   # começou uma fase nova: regras do nível novo
                    self.fase, self.regras, self._seq_fase = f, self._regras_fases[f], 0
            cor = self.rng.choice(CORES)
            # Longe das DUAS mãos: em cima da mão certa o acerto seria de graça;
            # em cima da errada, o jogador perderia o ponto sem fazer nada.
            centro = self.sortear_centro([posicoes.get(c) for c in CORES],
                                         mao_certa=posicoes.get(str(cor)),
                                         raios=[(raios or {}).get(c, 0.0) for c in CORES],
                                         raio_certa=(raios or {}).get(str(cor), 0.0))
            if centro is None:
                # Nenhum lugar livre: o jogador está perto demais da câmera (bolas
                # enormes). Espera um pouco, sem gastar o tempo do alvo, e a
                # tela pede para ele se afastar.
                self.aguardando_espaco = True
                self.proximo_em = t + 0.1
                return None
            self.aguardando_espaco = False
            # Só sorteia "enganoso" se o nível usa isso (não muda a sequência
            # aleatória dos outros níveis).
            enganoso = bool(self.regras.enganosos and
                            self.rng.random() < self.regras.enganosos)
            self.alvo = Alvo(str(cor), centro, t, self.limite_atual(), enganoso)
            self._errada_desde = None
            # Posições do quadro em que o alvo nasceu: ponto de partida dos
            # segmentos do próximo quadro.
            self._anterior = {c: (t, np.asarray(q, float)) for c, q in posicoes.items()
                              if q is not None}
            return None

        a = self.alvo
        toque = {c: self.raio_de_toque(c, raios) for c in CORES}
        dentro = {c: p is not None and np.linalg.norm(np.asarray(p) - a.centro) <= toque[c]
                  for c, p in posicoes.items()}
        outra = next(c for c in CORES if c != a.cor)
        # A mão certa pode ter ATRAVESSADO o alvo entre o quadro anterior e
        # este (mão rápida, 30 quadros/s). Testa o segmento entre as duas
        # posições; o s da entrada também diz o instante exato do toque.
        anterior, p = self._anterior.get(a.cor), posicoes.get(a.cor)
        entrada = None
        if anterior is not None and p is not None:
            t0, p0 = anterior
            # Um salto enorme é o rastreador trocando de mancha, não movimento.
            if np.linalg.norm(np.asarray(p) - p0) <= self.regras.salto_maximo:
                entrada = entrada_no_circulo(p0, p, a.centro, toque[a.cor])
                if entrada is not None:
                    entrada = t0 + entrada * (t - t0)
        if entrada is None and dentro.get(a.cor):
            entrada = t  # sem quadro anterior utilizável: vale a posição atual
        self._anterior = {c: (t, np.asarray(q, float)) for c, q in posicoes.items()
                          if q is not None}
        # Acerto só com a mão certa SOZINHA no alvo: se valesse com as duas,
        # dava para levar as mãos juntas a todo alvo e nunca escolher a cor.
        # O acerto vale se a mão ENTROU antes do prazo, mesmo que o quadro
        # que mostrou isso tenha chegado um pouco depois (a entrada é
        # interpolada entre os quadros). Entrou depois do prazo: é tempo.
        if (entrada is not None and not dentro.get(outra)
                and entrada - a.inicio <= a.limite):
            return self._decidir(t, True, "acerto", max(entrada - a.inicio, 0.0))
        # Cor errada só conta se a mão PERMANECER no alvo um instante: passar
        # por cima (ou um quadro com detecção errada) não tira ponto.
        if dentro.get(outra):
            self._errada_desde = self._errada_desde if self._errada_desde is not None else t
            if t - self._errada_desde >= self.regras.permanencia_cor_errada:
                return self._decidir(t, False, "cor errada", None)
        else:
            self._errada_desde = None
        if t - a.inicio >= a.limite:
            return self._decidir(t, False, "tempo", None)
        return None

    def _decidir(self, t, acertou, motivo, reacao):
        a = self.alvo
        self.sequencia = self.sequencia + 1 if acertou else 0
        self._seq_fase = self._seq_fase + 1 if acertou else 0
        pontos = pontos_do_acerto(reacao, a.limite, self.sequencia) if acertou else 0
        res = Resultado(len(self.resultados) + 1, a.cor, acertou, motivo,
                        reacao, a.limite, tuple(float(v) for v in a.centro), pontos,
                        self.nome_fase)
        self.resultados.append(res)
        self.melhor_sequencia = max(self.melhor_sequencia, self.sequencia)
        self.alvo = None
        self.proximo_em = t + self.regras.pausa
        if self.fases and not self.terminou:
            proxima = self.fase_do_alvo(len(self.resultados))
            if proxima != self.fase:  # pausa maior para a tela da fase nova
                self.troca_de_fase = (t, proxima)
                self.proximo_em = t + PAUSA_ENTRE_FASES
        return res

    # ------------------------------------------------------------------
    def tempo_restante(self, t):
        return None if self.alvo is None else max(0.0, self.alvo.limite - (t - self.alvo.inicio))

    def estatisticas(self):
        reacoes = [r.reacao for r in self.resultados if r.acertou]
        return {
            "alvos": len(self.resultados),
            "acertos": self.acertos,
            "erros": self.erros,
            "aproveitamento": self.acertos / len(self.resultados) if self.resultados else 0.0,
            "reacao_media": float(np.mean(reacoes)) if reacoes else None,
            "reacao_melhor": float(min(reacoes)) if reacoes else None,
            "melhor_sequencia": self.melhor_sequencia,
            "erros_tempo": sum(r.motivo == "tempo" for r in self.resultados),
            "erros_cor": sum(r.motivo == "cor errada" for r in self.resultados),
            "pontos": self.pontos,
            "por_fase": [{"fase": nivel,
                          "alvos": sum(r.fase == nivel for r in self.resultados),
                          "acertos": sum(r.fase == nivel and r.acertou
                                         for r in self.resultados)}
                         for nivel, _ in self.fases],
        }

    @property
    def pontos(self):
        return sum(r.pontos for r in self.resultados)
