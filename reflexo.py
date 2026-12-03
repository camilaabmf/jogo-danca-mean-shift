"""Etapa 6: jogo de reflexo com as mãos rastreadas pelo Mean Shift.

Uso:  python reflexo.py              (30 alvos: 10 fáceis -> 10 normais -> 10 difíceis)
      python reflexo.py --dificuldade dificil    (um nível fixo: facil/normal/dificil)
      python reflexo.py --alvos 10 --limite 2.5
      python reflexo.py --camera 1      (outra webcam, ex.: USB)
      python reflexo.py --tela-cheia    (para o projetor)
Teclas:  q = sair    f = tela cheia liga/desliga    r = jogar de novo (tela final)

Um alvo aparece na tela com a cor de uma das mãos (VERDE ou ROSA). Leve a mão
daquela cor até ele antes do anel fechar. A mão da cor errada no alvo conta
como erro. Ao final, as estatísticas são mostradas e salvas em resultados/.

Sobre o tempo de reação: ele é medido entre o quadro em que o alvo aparece e
o quadro em que a mão é vista dentro dele. Por isso inclui o atraso da webcam
e do processamento (algumas dezenas de ms) — é igual em toda jogada, então
serve para comparar partidas e pessoas, mas não é o reflexo "puro".
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2

from camera import abrir_camera, janela_fechada, ler_quadro
from logica_reflexo import (CORES, DIFICULDADES, JogoReflexo, dividir_em_fases,
                            regras_do_nivel)
from mascaras import carregar_config, mascaras_luvas, pixels_candidatos
from meanshift import RastreadorMeanShift
from tela_reflexo import Tela, fundo, nota_da_partida

PASSO_PIXELS = 2
ALVOS_POR_FASE = 10  # progressão padrão: 10 fáceis + 10 normais + 10 difíceis
JANELA = "Jogo de Reflexo"
PASTA_RESULTADOS = Path(__file__).with_name("resultados")

# --------------------------------------------------------------------------
# Câmera e rastreamento
# --------------------------------------------------------------------------
def detectar(frame, config, rastreadores):
    """Posição (x, y) de cada mão pelo Mean Shift, ou None se não aparece."""
    pos = {}
    for cor, (_, limpa) in mascaras_luvas(frame, config).items():
        pontos = pixels_candidatos(limpa[::PASSO_PIXELS, ::PASSO_PIXELS]) * PASSO_PIXELS
        pos[cor] = rastreadores[cor].atualizar(pontos)
    return pos


def raios_das_maos(rastreadores):
    """Raio das bolas (px), estimado pela área da mancha: r = √(área/π).

    As duas bolas têm o mesmo tamanho de verdade; se uma parece menor é
    porque a máscara dela pega só parte da bola (ex.: verde amarelado perto
    do limite de H da calibração). Por isso as duas usam o MAIOR raio medido:
    o alcance de toque fica igual para as duas mãos.
    """
    raios = {cor: r.raio_mancha for cor, r in rastreadores.items()}
    maior = max(raios.values())
    return {cor: maior if raio > 0 else 0.0 for cor, raio in raios.items()}


def salvar_resultados(jogo):
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    nome = datetime.now().strftime("partida_%Y%m%d_%H%M%S.json")
    caminho = PASTA_RESULTADOS / nome
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump({"regras": asdict(jogo.regras),
                   "estatisticas": jogo.estatisticas(),
                   "alvos": [asdict(r) for r in jogo.resultados]},
                  f, indent=1, ensure_ascii=False)
    return caminho


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alvos", type=int,
                    help="alvos por partida (padrão: 30 na progressão = 10 por "
                         "fase; 20 num nível fixo)")
    ap.add_argument("--dificuldade", default="progressao",
                    choices=["progressao", *DIFICULDADES],
                    help="progressao (padrão: fácil -> normal -> difícil) ou um "
                         "nível fixo: facil, normal, dificil")
    ap.add_argument("--limite", type=float,
                    help="segundos para alcançar o alvo no começo (substitui o do nível)")
    ap.add_argument("--tela-cheia", action="store_true",
                    help="começa em tela cheia (a tecla f liga/desliga)")
    ap.add_argument("--camera", type=int, default=0,
                    help="número da webcam (1, 2... se houver mais de uma)")
    args = ap.parse_args()
    if args.alvos is None:
        args.alvos = ALVOS_POR_FASE * 3 if args.dificuldade == "progressao" else 20
    if args.alvos < 1 or (args.limite is not None and args.limite <= 0):
        sys.exit("Use --alvos 1 ou mais e --limite maior que 0.")
    progressao = args.dificuldade == "progressao"
    if progressao and args.limite is not None:
        sys.exit("--limite vale só para um nível fixo (ex.: --dificuldade facil).")
    fases = dividir_em_fases(args.alvos) if progressao else ()
    ajustes = {"total_alvos": args.alvos}
    if progressao:
        regras = regras_do_nivel("facil", **ajustes)  # a 1ª fase; o jogo troca sozinho
    elif args.limite is not None:
        minimo = DIFICULDADES[args.dificuldade]["limite_minimo"]
        ajustes |= {"limite_inicial": args.limite, "limite_minimo": min(minimo, args.limite)}
    if not progressao:
        regras = regras_do_nivel(args.dificuldade, **ajustes)

    config = carregar_config()
    cap = abrir_camera(args.camera)
    rastreadores = {cor: RastreadorMeanShift(h=25.0, pixels_por_ponto=PASSO_PIXELS**2)
                    for cor in CORES}

    # Janela redimensionável que mantém a proporção: em tela cheia (projetor)
    # a imagem cresce sem distorcer.
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cheia = args.tela_cheia
    if cheia:
        cv2.setWindowProperty(JANELA, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    estado = "esperando"           # esperando -> contagem -> jogando -> final
    jogo, desde, ultimo, caminho = None, None, None, None
    def nova_tela():
        return Tela(args.dificuldade, so_texto=regras.enganosos > 0)
    vis = nova_tela()
    fps, t_anterior = 0.0, time.perf_counter()
    while True:
        frame = ler_quadro(cap)  # espelhado, 640 px de largura
        if frame is None:
            print("A webcam parou de enviar imagens.")
            break
        t = time.perf_counter()
        pos = detectar(frame, config, rastreadores)
        img = fundo(frame)

        if estado == "esperando":
            # Começa quando as duas mãos aparecem juntas por 1 segundo.
            if all(p is not None for p in pos.values()):
                desde = desde or t
                if t - desde >= 1.0:
                    estado, desde = "contagem", t
            else:
                desde = None
            vis.inicio(img, pos, 0.0 if desde is None else min(t - desde, 1.0))

        elif estado == "contagem":
            falta = 3 - (t - desde)
            if falta <= 0:
                # área do jogo = tamanho real do quadro (640x480, ou 640x360
                # numa câmera 16:9)
                jogo = JogoReflexo(frame.shape[1], frame.shape[0], regras, fases=fases)
                jogo.iniciar(t)
                estado, ultimo = "jogando", None
            else:
                vis.contagem(img, falta)

        elif estado == "jogando":
            alvo = jogo.alvo
            raios = raios_das_maos(rastreadores)
            res = jogo.atualizar(t, pos, raios)
            if res is not None:
                ultimo = (res, t)
                vis.registrar(res, alvo.centro, t)
            r = jogo.regras  # muda a cada fase no modo progressão
            if jogo.alvo is not None:
                vis.alvo(img, jogo.alvo, jogo.tempo_restante(t), r.raio, t,
                         so_texto=r.enganosos > 0)
            vis.desenhar_efeitos(img, t, r.raio)
            vis.placar(img, jogo, t)
            if ultimo:
                vis.mensagem(img, ultimo[0], t - ultimo[1])
            vis.transicao_de_fase(img, jogo, t)
            if jogo.terminou and t - ultimo[1] > 1.0:
                caminho = salvar_resultados(jogo)
                print(json.dumps(jogo.estatisticas(), indent=1, ensure_ascii=False))
                estado = "final"

        if estado == "final":
            est = jogo.estatisticas()
            reacoes = [r.reacao for r in jogo.resultados if r.acertou]
            nome = (caminho.relative_to(Path.cwd()) if caminho.is_relative_to(Path.cwd())
                    else caminho)
            vis.final(img, est, nota_da_partida(est), reacoes, nome)
        else:
            vis.maos(img, pos, raios_das_maos(rastreadores),
                     jogo.regras.fracao_bola if jogo else 0.5)
            # Por cima de tudo (inclusive das bolas), para ser lido.
            if estado == "jogando" and jogo.aguardando_espaco and jogo.alvo is None:
                vis.aviso_afaste_se(img, t)

        # FPS no canto: se o jogo parecer "travado", mostra se é a câmera
        # (pouca luz faz a webcam entregar menos quadros por segundo).
        fps = 0.9 * fps + 0.1 / max(t - t_anterior, 1e-6)
        t_anterior = t
        vis.fps(img, fps)
        cv2.imshow(JANELA, img)
        tecla = cv2.waitKey(1) & 0xFF
        # Clicar no X da janela também fecha o programa (sem isto o
        # OpenCV recria a janela no próximo imshow e o laço nunca acaba).
        if janela_fechada(JANELA):
            break
        if tecla == ord("q"):
            break
        if tecla == ord("f"):
            cheia = not cheia
            cv2.setWindowProperty(JANELA, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if cheia else cv2.WINDOW_NORMAL)
        if tecla == ord("r") and estado == "final":
            estado, desde, vis = "esperando", None, nova_tela()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
