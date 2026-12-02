"""Etapa 4 ao vivo: rastreia as duas mãos com o Mean Shift feito em NumPy.

Uso:  python rastreamento.py
Teclas:  q = sair   + / - = aumenta/diminui a largura de banda h
         t = mostra/esconde a trajetória da subida de gradiente
         p = salva print
"""
import time

import cv2
import numpy as np

from camera import abrir_camera, janela_fechada, ler_quadro
from mascaras import carregar_config, mascaras_luvas, pixels_candidatos
from meanshift import RastreadorMeanShift

PASSO_PIXELS = 2  # usa 1 de cada 2 pixels em x e y (4x menos pontos)
COR = {"verde": (0, 255, 0), "magenta": (255, 0, 255)}


def main():
    config = carregar_config()
    cap = abrir_camera()

    rastreadores = {luva: RastreadorMeanShift(h=25.0, pixels_por_ponto=PASSO_PIXELS**2)
                    for luva in COR}
    mostrar_traj = True
    fps, t_ant, n_print = 0.0, time.perf_counter(), 0

    while True:
        frame = ler_quadro(cap)
        if frame is None:
            print("A webcam parou de enviar imagens.")
            break
        mascaras = mascaras_luvas(frame, config)

        t0 = time.perf_counter()
        linha_info = []
        for luva, (_, limpa) in mascaras.items():
            pontos = pixels_candidatos(limpa[::PASSO_PIXELS, ::PASSO_PIXELS]) * PASSO_PIXELS
            r = rastreadores[luva]
            pos = r.atualizar(pontos)
            if pos is None:
                linha_info.append(f"{luva}: --")
                continue
            x, y = int(pos[0]), int(pos[1])
            if mostrar_traj and r.trajetoria is not None and len(r.trajetoria) > 1:
                traj = r.trajetoria.astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [traj], False, (255, 255, 255), 1)
            cv2.circle(frame, (x, y), int(r.h_efetivo), COR[luva], 2)  # raio = h usado
            cv2.circle(frame, (x, y), 5, COR[luva], -1)          # moda
            linha_info.append(f"{luva}: ({x},{y}) {r.iteracoes} it. h={r.h_efetivo:.0f}")
        ms_meanshift = (time.perf_counter() - t0) * 1000

        agora = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(agora - t_ant, 1e-6)
        t_ant = agora

        h = rastreadores["verde"].h
        textos = [f"FPS {fps:4.1f} | Mean Shift {ms_meanshift:4.1f} ms | h min={h:.0f}"] + linha_info
        for i, txt in enumerate(textos):
            cv2.putText(frame, txt, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 3)
            cv2.putText(frame, txt, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1)
        cv2.imshow("Rastreamento Mean Shift", frame)

        tecla = cv2.waitKey(1) & 0xFF
        # Clicar no X da janela também fecha o programa (sem isto o
        # OpenCV recria a janela no próximo imshow e o laço nunca acaba).
        if janela_fechada("Rastreamento Mean Shift"):
            break
        if tecla == ord("q"):
            break
        if tecla in (ord("+"), ord("=")):
            for r in rastreadores.values():
                r.h = min(r.h + 5, 100)
        if tecla == ord("-"):
            for r in rastreadores.values():
                r.h = max(r.h - 5, 5)
        if tecla == ord("t"):
            mostrar_traj = not mostrar_traj
        if tecla == ord("p"):
            n_print += 1
            cv2.imwrite(f"print_rastreamento_{n_print}.png", frame)
            print(f"Print {n_print} salvo.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
