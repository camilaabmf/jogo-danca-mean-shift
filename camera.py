"""Abertura e leitura da webcam, iguais em todos os scripts.

- Pede 640x480, mas NÃO confia que a câmera obedeceu: muitas webcams HD
  entregam 1280x720 de qualquer jeito. Todo quadro é reduzido para 640 px de
  largura (mantendo a proporção), porque os valores ajustados do projeto
  (morfologia, h, raio do alvo) foram pensados para essa escala.
- Espelha a imagem (mais natural: mexer a mão direita mexe a da direita).
- Pede um buffer de 1 quadro: algumas câmeras guardam vários quadros na fila
  e entregam imagens velhas, o que atrasa tudo (e infla o tempo de reação).
"""
import sys

import cv2

LARGURA = 640
ALTURA_PADRAO = 480


def abrir_camera(indice=0):
    cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        sys.exit(f"Não foi possível abrir a webcam {indice}. Ela está conectada "
                 "e livre (nenhum outro programa usando)? Tente --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA_PADRAO)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignorado sem erro se não suportar
    return cap


def ler_quadro(cap):
    """Próximo quadro já espelhado e com 640 px de largura, ou None."""
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    if frame.shape[1] != LARGURA:
        altura = round(frame.shape[0] * LARGURA / frame.shape[1])
        frame = cv2.resize(frame, (LARGURA, altura), interpolation=cv2.INTER_AREA)
    return cv2.flip(frame, 1)


def janela_fechada(nome):
    """True se o usuário fechou a janela no X (sem isto o OpenCV recria a
    janela no próximo imshow e o laço nunca termina)."""
    return cv2.getWindowProperty(nome, cv2.WND_PROP_VISIBLE) < 1
