"""Testes das regras do jogo de reflexo (sem webcam).

Uso:  python testes_reflexo.py
"""
import numpy as np

from logica_reflexo import (DIFICULDADES, PAUSA_ENTRE_FASES, JogoReflexo, Regras,
                            dividir_em_fases, entrada_no_circulo, multiplicador,
                            pontos_do_acerto, regras_do_nivel)

NADA = {"verde": None, "magenta": None}


def novo_jogo(**kw):
    jogo = JogoReflexo(semente=1, regras=Regras(**kw))
    jogo.iniciar(0.0)
    jogo.atualizar(0.0, NADA)  # faz o primeiro alvo aparecer em t = 0
    return jogo


def outra(cor):
    return "magenta" if cor == "verde" else "verde"


def teste_acerto_mede_reacao():
    jogo = novo_jogo()
    a = jogo.alvo
    assert jogo.atualizar(0.3, NADA) is None                 # ainda não chegou
    res = jogo.atualizar(0.45, {a.cor: a.centro + [10, 0], outra(a.cor): None})
    assert res.acertou and res.motivo == "acerto" and np.isclose(res.reacao, 0.45)
    assert jogo.alvo is None and jogo.sequencia == 1
    print(f"OK  acerto com a cor certa (reação {res.reacao:.2f} s)")


def teste_borda_do_alvo():
    """‖p − c‖ ≤ R acerta; um pixel além do raio não."""
    jogo = novo_jogo()
    a, R = jogo.alvo, jogo.regras.raio
    assert jogo.atualizar(0.1, {a.cor: a.centro + [R + 1, 0], outra(a.cor): None}) is None
    assert jogo.atualizar(0.2, {a.cor: a.centro + [0, R], outra(a.cor): None}).acertou
    print("OK  borda do alvo: ‖p − c‖ ≤ R acerta, R + 1 não")


def teste_cor_errada_e_tempo():
    jogo = novo_jogo()
    a = jogo.alvo
    errada = {a.cor: None, outra(a.cor): a.centro}
    # Passar rapidinho pelo alvo (um quadro) não conta...
    assert jogo.atualizar(0.10, errada) is None
    assert jogo.atualizar(0.13, NADA) is None
    # ...ficar 0,15 s com a mão errada no alvo conta.
    assert jogo.atualizar(0.20, errada) is None
    res = jogo.atualizar(0.36, errada)
    assert not res.acertou and res.motivo == "cor errada"
    jogo.atualizar(jogo.proximo_em, NADA)                     # próximo alvo
    b = jogo.alvo
    assert jogo.atualizar(b.inicio + b.limite - 0.01, NADA) is None
    res = jogo.atualizar(b.inicio + b.limite + 1e-6, NADA)
    assert not res.acertou and res.motivo == "tempo"
    print("OK  erro por cor errada e por tempo esgotado")


def teste_duas_maos_juntas_nao_valem():
    """Levar as duas mãos juntas ao alvo não é acerto: depois de 0,15 s
    com a mão errada lá dentro, é erro de cor."""
    jogo = novo_jogo()
    a = jogo.alvo
    juntas = {a.cor: a.centro, outra(a.cor): a.centro + [5, 0]}
    assert jogo.atualizar(0.30, juntas) is None
    res = jogo.atualizar(0.46, juntas)
    assert not res.acertou and res.motivo == "cor errada"
    # Já tirar a mão errada a tempo e ficar só com a certa vale.
    jogo.atualizar(jogo.proximo_em, NADA)
    b = jogo.alvo
    assert jogo.atualizar(b.inicio + 0.2, {b.cor: b.centro, outra(b.cor): b.centro}) is None
    res = jogo.atualizar(b.inicio + 0.3, {b.cor: b.centro, outra(b.cor): None})
    assert res.acertou
    print("OK  as duas mãos juntas no alvo não valem como acerto")


def teste_equacao_da_entrada():
    """Segmento da esquerda para a direita num círculo de raio 10 em (0, 0)."""
    assert np.isclose(entrada_no_circulo([-20, 0], [20, 0], [0, 0], 10), 0.25)
    assert entrada_no_circulo([-20, 15], [20, 15], [0, 0], 10) is None   # passa por cima
    assert entrada_no_circulo([-40, 0], [-20, 0], [0, 0], 10) is None   # não chega
    assert entrada_no_circulo([0, 5], [30, 5], [0, 0], 10) == 0.0       # já dentro
    # tangente (toca num ponto só): delta = 0
    assert np.isclose(entrada_no_circulo([-20, 10], [20, 10], [0, 0], 10), 0.5)
    print("OK  equação do 2º grau da entrada no círculo")


def teste_mao_rapida_atravessa_o_alvo():
    """Antes do alvo num quadro, depois dele no seguinte: conta, e o tempo
    de reação é o instante da entrada (interpolado), não o do quadro."""
    jogo = novo_jogo()
    a = jogo.alvo
    R = jogo.regras.raio
    antes, depois = a.centro + [-80, 0], a.centro + [80, 0]
    assert jogo.atualizar(0.300, {a.cor: antes, outra(a.cor): None}) is None
    res = jogo.atualizar(0.340, {a.cor: depois, outra(a.cor): None})
    s = (80 - R) / 160                      # fração do caminho até a borda
    assert res.acertou and np.isclose(res.reacao, 0.300 + s * 0.040)
    print(f"OK  mão rápida que atravessa o alvo conta (reação {res.reacao:.3f} s, "
          f"entre os quadros de 0.300 e 0.340 s)")


def teste_salto_do_rastreador_nao_e_movimento():
    """Se a posição pula mais que salto_maximo, não traça segmento."""
    jogo = novo_jogo()
    a = jogo.alvo
    longe = a.centro + [-300, 0]
    jogo.atualizar(0.3, {a.cor: longe, outra(a.cor): None})
    assert jogo.atualizar(0.33, {a.cor: a.centro + [300, 0], outra(a.cor): None}) is None
    print("OK  salto grande do rastreador não vira acerto falso")


def teste_dificuldade_e_sequencia():
    jogo = novo_jogo(limite_inicial=2.0, limite_minimo=1.0, reducao_por_acerto=0.25)
    limites = []
    t = 0.0
    for _ in range(6):                                        # 6 acertos seguidos
        a = jogo.alvo
        limites.append(a.limite)
        t = a.inicio + 0.2
        jogo.atualizar(t, {a.cor: a.centro, outra(a.cor): None})
        jogo.atualizar(jogo.proximo_em, NADA)
    assert limites == [2.0, 1.75, 1.5, 1.25, 1.0, 1.0]        # para no mínimo
    a = jogo.alvo
    jogo.atualizar(a.inicio + a.limite + 1e-6, NADA)          # erra por tempo
    jogo.atualizar(jogo.proximo_em, NADA)
    assert jogo.sequencia == 0 and jogo.alvo.limite == 2.0 and jogo.melhor_sequencia == 6
    print(f"OK  tempo-limite cai a cada acerto {limites} e volta a 2.0 no erro")


def teste_pausa_e_fim():
    jogo = novo_jogo(total_alvos=3, pausa=0.6)
    for _ in range(3):
        a = jogo.alvo
        res = jogo.atualizar(a.inicio + 0.3, {a.cor: a.centro, outra(a.cor): None})
        assert jogo.atualizar(res and jogo.proximo_em - 0.01, NADA) is None
        assert jogo.alvo is None                              # ainda na pausa
        jogo.atualizar(jogo.proximo_em, NADA)
    assert jogo.terminou and jogo.alvo is None
    est = jogo.estatisticas()
    assert est["acertos"] == 3 and np.isclose(est["reacao_media"], 0.3)
    print("OK  pausa entre alvos e fim depois do último")


def teste_alvo_longe_da_mao_e_dentro_da_tela():
    """O alvo nunca nasce em cima da mão que precisa alcançá-lo, nem fora
    da área livre (bordas, placar no topo, barra embaixo)."""
    regras = Regras()
    jogo = JogoReflexo(semente=3, regras=regras)
    mao = np.array([320.0, 240.0])
    for _ in range(300):
        c = jogo.sortear_centro([mao])
        assert np.linalg.norm(c - mao) > 3 * regras.raio
        assert regras.margem * 640 <= c[0] <= (1 - regras.margem) * 640
        assert regras.topo_livre + regras.raio <= c[1] <= 480 - regras.base_livre - regras.raio
    # Ao criar o alvo, o jogo evita as DUAS mãos (não só a da cor sorteada).
    for s in range(50):
        jogo = JogoReflexo(semente=s)
        jogo.iniciar(0.0)
        maos = {"verde": np.array([200.0, 250.0]), "magenta": np.array([440.0, 250.0])}
        jogo.atualizar(0.0, maos)
        assert all(np.linalg.norm(jogo.alvo.centro - p) > 3 * regras.raio
                   for p in maos.values())
    print("OK  alvos sorteados longe das duas mãos e dentro da área livre")


def teste_cores_sorteadas_equilibradas():
    jogo = JogoReflexo(semente=0, regras=Regras(total_alvos=400, pausa=0))
    jogo.iniciar(0.0)
    t = 0.0
    while not jogo.terminou:
        jogo.atualizar(t, NADA)
        t += jogo.alvo.limite
        jogo.atualizar(t, NADA)   # erra por tempo
    verdes = sum(r.cor == "verde" for r in jogo.resultados)
    assert 160 < verdes < 240, verdes
    print(f"OK  cores sorteadas equilibradas ({verdes} verdes em 400)")


def teste_partidas_aleatorias():
    """300 partidas com mãos se mexendo ao acaso, quadros irregulares e
    mãos sumindo: nenhuma regra pode ser quebrada."""
    rng = np.random.default_rng(2026)
    for k in range(300):
        reg = Regras(total_alvos=int(rng.integers(1, 10)), pausa=float(rng.uniform(0, 0.8)),
                     limite_inicial=float(rng.uniform(0.5, 3)), limite_minimo=0.3)
        jogo = JogoReflexo(semente=k, regras=reg)
        t = 0.0
        jogo.iniciar(t)
        pos = {c: rng.uniform([0, 0], [640, 480]) for c in ("verde", "magenta")}
        for _ in range(2000):
            t += float(rng.choice([1 / 60, 1 / 30, 1 / 15, 0.1]))
            for c in pos:
                pos[c] = np.clip(pos[c] + rng.normal(0, 40, 2), [0, 0], [640, 480])
                if jogo.alvo is not None and c == jogo.alvo.cor and rng.random() < 0.3:
                    pos[c] = pos[c] + 0.5 * (jogo.alvo.centro - pos[c])
            vis = {c: None if rng.random() < 0.05 else p.copy() for c, p in pos.items()}
            a = jogo.alvo
            res = jogo.atualizar(t, vis)
            if res is not None:
                outra_mao = vis[outra(a.cor)]
                if res.acertou:
                    assert 0 <= res.reacao <= a.limite + 1e-9, (k, res)
                    assert outra_mao is None or np.linalg.norm(outra_mao - a.centro) > reg.raio
                elif res.motivo == "tempo":
                    assert t - a.inicio >= a.limite - 1e-9
            if jogo.terminou:
                break
        assert jogo.terminou, k
        e = jogo.estatisticas()
        assert e["acertos"] + e["erros"] == reg.total_alvos
        assert e["erros_tempo"] + e["erros_cor"] == e["erros"]
    print("OK  300 partidas aleatórias sem quebrar nenhuma regra")


def teste_pontuacao():
    assert pontos_do_acerto(0.0, 2.0, 1) == 200          # instantâneo: 100 + 100
    assert pontos_do_acerto(1.0, 2.0, 1) == 150          # metade do tempo: +50
    assert pontos_do_acerto(2.0, 2.0, 1) == 100          # no limite: só os 100
    assert multiplicador(1) == 1.0 and np.isclose(multiplicador(4), 1.3)
    assert multiplicador(50) == 2.0                      # teto do combo
    jogo = novo_jogo(total_alvos=3)
    for _ in range(3):
        a = jogo.alvo
        jogo.atualizar(a.inicio + 0.5, {a.cor: a.centro, outra(a.cor): None})
        jogo.atualizar(jogo.proximo_em, NADA)
    esperado = [pontos_do_acerto(0.5, r.limite, k + 1) for k, r in enumerate(jogo.resultados)]
    assert [r.pontos for r in jogo.resultados] == esperado
    assert jogo.estatisticas()["pontos"] == sum(esperado)
    print(f"OK  pontuação com bônus de rapidez e combo ({esperado})")


def teste_niveis_de_dificuldade():
    f, n, d = (regras_do_nivel(k) for k in ("facil", "normal", "dificil"))
    # cada nível é mais apertado que o anterior: menos tempo e alvo menor
    assert f.limite_inicial > n.limite_inicial > d.limite_inicial
    assert f.limite_minimo > n.limite_minimo > d.limite_minimo
    assert f.raio > n.raio > d.raio
    assert regras_do_nivel("dificil", total_alvos=7).total_alvos == 7
    for nivel in DIFICULDADES:
        jogo = JogoReflexo(semente=4, regras=regras_do_nivel(nivel, total_alvos=300, pausa=0))
        jogo.iniciar(0.0)
        mao = {"verde": np.array([160.0, 300.0]), "magenta": np.array([480.0, 300.0])}
        t, enganosos = 0.0, 0
        while not jogo.terminou:
            jogo.atualizar(t, mao)
            a = jogo.alvo
            r = jogo.regras
            # o alvo nasce longe da mão que precisa alcançá-lo
            assert np.linalg.norm(a.centro - mao[a.cor]) > max(3 * r.raio,
                                                               r.distancia_minima * 640) - 1e-6
            enganosos += a.enganoso
            t += a.limite + 1e-6
            jogo.atualizar(t, {"verde": None, "magenta": None})
        frac = enganosos / 300
        assert (frac == 0) if r.enganosos == 0 else abs(frac - r.enganosos) < 0.08, (nivel, frac)
    print(f"OK  níveis: limite {f.limite_inicial}/{n.limite_inicial}/{d.limite_inicial} s, "
          f"raio {f.raio:.0f}/{n.raio:.0f}/{d.raio:.0f} px; alvos enganosos só no difícil")


def teste_divisao_em_fases():
    assert dividir_em_fases(20) == (("facil", 6), ("normal", 7), ("dificil", 7))
    assert dividir_em_fases(9) == (("facil", 3), ("normal", 3), ("dificil", 3))
    assert dividir_em_fases(2) == (("normal", 1), ("dificil", 1))   # fácil fica sem alvo
    assert sum(n for _, n in dividir_em_fases(13)) == 13
    print("OK  alvos repartidos entre as fases (20 -> 6, 7, 7)")


def teste_progressao_de_fases():
    """Fácil -> normal -> difícil: as regras mudam na hora certa, há uma pausa
    maior na troca, o tempo-limite volta ao começo do nível novo e o combo
    continua."""
    fases = dividir_em_fases(9)
    jogo = JogoReflexo(semente=2, fases=fases, ajustes_fases={"pausa": 0.5})
    jogo.iniciar(0.0)
    assert jogo.troca_de_fase == (0.0, 0) and jogo.proximo_em == PAUSA_ENTRE_FASES
    assert jogo.atualizar(1.0, NADA) is None and jogo.alvo is None  # ainda na abertura
    vistos, t = [], PAUSA_ENTRE_FASES
    while not jogo.terminou:
        jogo.atualizar(t, NADA)
        a = jogo.alvo
        vistos.append((jogo.nome_fase, a.limite, jogo.regras.raio))
        t = a.inicio + 0.2
        res = jogo.atualizar(t, {a.cor: a.centro, outra(a.cor): None})   # sempre acerta
        assert res.acertou and res.fase == vistos[-1][0]
        if not jogo.terminou:
            fim_da_fase = jogo.fase_do_alvo(len(jogo.resultados)) != jogo.fase
            pausa = PAUSA_ENTRE_FASES if fim_da_fase else 0.5
            assert np.isclose(jogo.proximo_em - t, pausa)
            if fim_da_fase:
                assert jogo.troca_de_fase == (t, jogo.fase + 1)
            t = jogo.proximo_em
    nomes = [v[0] for v in vistos]
    assert nomes == ["facil"] * 3 + ["normal"] * 3 + ["dificil"] * 3
    f, n, d = (regras_do_nivel(k) for k in ("facil", "normal", "dificil"))
    # 1º alvo de cada fase começa no limite inicial daquele nível
    assert [vistos[k][1] for k in (0, 3, 6)] == [f.limite_inicial, n.limite_inicial,
                                                 d.limite_inicial]
    assert [vistos[k][2] for k in (0, 3, 6)] == [f.raio, n.raio, d.raio]
    assert jogo.sequencia == 9 and jogo.melhor_sequencia == 9   # combo atravessa fases
    por_fase = jogo.estatisticas()["por_fase"]
    assert [(p["fase"], p["alvos"], p["acertos"]) for p in por_fase] == \
        [("facil", 3, 3), ("normal", 3, 3), ("dificil", 3, 3)]
    print("OK  progressão fácil -> normal -> difícil (regras, pausas, limite e combo)")


def teste_enganosos_so_na_fase_dificil():
    jogo = JogoReflexo(semente=8, fases=dividir_em_fases(300), ajustes_fases={"pausa": 0})
    jogo.iniciar(0.0)
    t = PAUSA_ENTRE_FASES
    por_fase = {"facil": [], "normal": [], "dificil": []}
    while not jogo.terminou:
        jogo.atualizar(t, NADA)
        a = jogo.alvo
        por_fase[jogo.nome_fase].append(a.enganoso)
        t = a.inicio + a.limite + 1e-6
        jogo.atualizar(t, NADA)
        t = jogo.proximo_em
    assert not any(por_fase["facil"]) and not any(por_fase["normal"])
    assert 0.25 < np.mean(por_fase["dificil"]) < 0.45
    print("OK  alvos de cor trocada só aparecem na fase difícil")


def teste_bola_grande_encostando_no_alvo():
    """Bola de raio 100 px cobrindo o alvo, com o CENTRO fora dele: conta
    (círculos se sobrepõem: d ≤ R + ½ r). Sem informar o raio, não contaria."""
    for com_raio in (True, False):
        jogo = novo_jogo()
        a, R = jogo.alvo, jogo.regras.raio
        perto = a.centro + [R + 40, 0]            # centro 40 px fora do alvo
        raios = {a.cor: 100.0, outra(a.cor): 0.0} if com_raio else None
        res = jogo.atualizar(0.3, {a.cor: perto, outra(a.cor): None}, raios)
        assert (res is not None and res.acertou) == com_raio, com_raio
    # longe demais nem com a bola grande: d = R + 0.5·100 + 1
    jogo = novo_jogo()
    a, R = jogo.alvo, jogo.regras.raio
    longe = a.centro + [R + 51, 0]
    assert jogo.atualizar(0.3, {a.cor: longe, outra(a.cor): None},
                          {a.cor: 100.0, outra(a.cor): 0.0}) is None
    print("OK  bola grande encostando no alvo conta (d ≤ R + ½ r_bola)")


def teste_bola_grande_da_cor_errada_tambem_conta():
    """A regra vale igual para a bola errada (justo nos dois sentidos)."""
    jogo = novo_jogo()
    a, R = jogo.alvo, jogo.regras.raio
    errada = {a.cor: None, outra(a.cor): a.centro + [R + 40, 0]}
    raios = {a.cor: 0.0, outra(a.cor): 100.0}
    assert jogo.atualizar(0.20, errada, raios) is None
    res = jogo.atualizar(0.36, errada, raios)
    assert not res.acertou and res.motivo == "cor errada"
    print("OK  bola grande da cor errada encostando no alvo também é erro")


def teste_alvo_nasce_longe_da_borda_da_bola():
    for s in range(40):
        jogo = JogoReflexo(semente=s, regras=regras_do_nivel("normal"))
        jogo.iniciar(0.0)
        maos = {"verde": np.array([170.0, 300.0]), "magenta": np.array([470.0, 300.0])}
        raios = {"verde": 70.0, "magenta": 70.0}
        jogo.atualizar(0.0, maos, raios)
        a, R = jogo.alvo, jogo.regras.raio
        for c, p in maos.items():
            assert np.linalg.norm(a.centro - p) > 3 * R + raios[c] - 1e-6
    print("OK  alvo nasce longe da BORDA das bolas (não dá acerto 'de graça')")


def teste_bolas_enormes_pedem_para_se_afastar():
    """Bolas tão grandes (jogador colado na câmera) que não sobra lugar justo:
    o jogo NÃO cria um alvo já encostado; espera e avisa. Quando as bolas
    diminuem, o alvo aparece normalmente e o tempo dele só começa aí."""
    jogo = JogoReflexo(640, 360, regras_do_nivel("normal"), semente=1)
    jogo.iniciar(0.0)
    maos = {"verde": np.array([250.0, 200.0]), "magenta": np.array([390.0, 200.0])}
    enormes = {"verde": 150.0, "magenta": 150.0}
    for k in range(20):
        assert jogo.atualizar(0.1 * k, maos, enormes) is None
        assert jogo.alvo is None and jogo.aguardando_espaco
    normais = {"verde": 30.0, "magenta": 30.0}
    jogo.atualizar(2.1, maos, normais)
    assert jogo.alvo is not None and not jogo.aguardando_espaco
    assert jogo.alvo.inicio == 2.1 and not jogo.resultados
    print("OK  bolas enormes: o jogo espera e pede para se afastar (sem alvo injusto)")


if __name__ == "__main__":
    teste_acerto_mede_reacao()
    teste_borda_do_alvo()
    teste_cor_errada_e_tempo()
    teste_duas_maos_juntas_nao_valem()
    teste_equacao_da_entrada()
    teste_mao_rapida_atravessa_o_alvo()
    teste_salto_do_rastreador_nao_e_movimento()
    teste_dificuldade_e_sequencia()
    teste_pausa_e_fim()
    teste_alvo_longe_da_mao_e_dentro_da_tela()
    teste_cores_sorteadas_equilibradas()
    teste_partidas_aleatorias()
    teste_pontuacao()
    teste_niveis_de_dificuldade()
    teste_divisao_em_fases()
    teste_progressao_de_fases()
    teste_enganosos_so_na_fase_dificil()
    teste_bola_grande_encostando_no_alvo()
    teste_bola_grande_da_cor_errada_tambem_conta()
    teste_alvo_nasce_longe_da_borda_da_bola()
    teste_bolas_enormes_pedem_para_se_afastar()
    print("\nTodos os testes passaram.")
