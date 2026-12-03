# Jogo de reflexo com Mean Shift

Trabalho de Cálculo II: um jogo de reflexo por detecção de movimento. Um alvo
aparece na tela com a cor de uma das mãos e o jogador precisa levar a mão
daquela cor até ele antes do tempo acabar. A posição de cada mão é encontrada pelo
algoritmo de **Mean Shift**, implementado do zero com NumPy (estimativa de
densidade por kernel gaussiano + subida de gradiente até a moda).

Cada mão usa um pano de cor sólida enrolado (verde-neon e rosa/magenta), detectado por
limiar em HSV e limpa com morfologia (erosão + dilatação).

## Estado atual

- [x] Etapa 1 – captura da webcam (`captura.py`)
- [x] Etapa 2 – calibração HSV das duas cores (`calibrar_hsv.py`)
- [x] Etapa 3 – limpeza morfológica (`mascaras.py`)
- [x] Etapa 4 – núcleo do Mean Shift (`meanshift.py`, `rastreamento.py`, `testes_meanshift.py`)
- [x] Etapa 5 – visualização (densidade, curvas de nível, gradiente) (`visualizacao.py`)
- [x] Etapa 6 – jogo de reflexo (`logica_reflexo.py`, `reflexo.py`, `testes_reflexo.py`)
- [x] Etapa 7 – estatísticas das partidas (`estatisticas.py`, `testes_estatisticas.py`)

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Como usar

1. **Calibrar as cores** (com a luva/objeto na frente da câmera, na luz em que
   vai jogar). Ajuste os controles até só o objeto ficar branco na máscara e
   aperte `s` para salvar em `config_cores.json` (`q` sai):

   ```bash
   python calibrar_hsv.py verde
   python calibrar_hsv.py magenta
   ```

2. **Testar a captura e as máscaras**:

   ```bash
   python captura.py
   ```

   Teclas: `q` sai, `m` mostra/esconde as máscaras (antes | depois da limpeza),
   `p` salva prints.

3. **Rastrear as mãos com o Mean Shift**:

   ```bash
   python rastreamento.py
   ```

   Teclas: `q` sai, `+`/`-` mudam a largura de banda mínima h (em manchas grandes o h
   usado cresce com o tamanho da mancha), `t` mostra/esconde a
   trajetória da subida de gradiente, `p` salva print.

4. **Conferir a matemática** (integral = 1, gradiente, m(x) = h²∇f/f):

   ```bash
   python testes_meanshift.py
   ```

5. **Gerar as figuras da matemática** (salvas em `figuras/`):

   ```bash
   python visualizacao.py --exemplo           # cena sintética, sem webcam
   python visualizacao.py --luva magenta      # webcam: ESPAÇO congela o quadro
   ```

   Gera: máscaras antes/depois, superfície 3D de f(x, y), curvas de nível com
   o campo ∇f e as subidas do Mean Shift, e o efeito de h no número de modas.
   `--h 40` muda a largura de banda mínima (para objetos grandes o h cresce
   com o tamanho, como no rastreamento); `--h-fixo` usa exatamente esse valor;
   `--sem-janela` só salva os PNGs.

6. **Jogar** (fique onde as duas mãos apareçam na câmera):

   ```bash
   python reflexo.py                        # progressão: 30 alvos (10 por fase)
   python reflexo.py --alvos 10 --limite 2.5
   python reflexo.py --camera 1             # outra webcam (ex.: USB)
   python reflexo.py --dificuldade dificil  # nível fixo: facil, normal ou dificil
   python reflexo.py --tela-cheia           # para o projetor (tecla f alterna)
   python testes_reflexo.py                 # testes das regras
   ```

   - Mostre as duas mãos por 1 s para começar; depois vem a contagem 3, 2, 1.
   - Leve a mão da cor indicada (VERDE ou ROSA) até o alvo antes de o anel
     branco fechar. A mão de cor errada parada no alvo conta como erro, e
     levar as duas mãos juntas não vale.
   - A cada acerto seguido o tempo-limite diminui (até 1 s); um erro volta
     ao tempo inicial.
   - Por padrão a partida é uma **progressão em 3 fases**: fácil → normal →
     difícil (30 alvos = 10 + 10 + 10), com uma tela de transição entre elas.
     O combo e os pontos continuam; no fim aparece o resultado de cada fase.
   - Níveis: **facil** (2,5 s, alvo grande), **normal** (1,4 s caindo até
     0,7 s, alvo longe da mão) e **dificil** (1,2 s até 0,55 s, alvo menor e
     35% dos alvos com a cor TROCADA — vale o texto, não a cor).
   - Pontos: 100 por acerto + até 100 de bônus de rapidez, vezes o combo
     (+10% por acerto seguido, até 2x). No fim aparece uma nota de S a D.
   - No fim aparecem acertos, tempo de reação médio e melhor, maior
     sequência e tipos de erro; tudo é salvo em `resultados/` (JSON).
     Na tela final, `r` joga de novo e `q` sai.

7. **Analisar as partidas** (lê `resultados/`, salva em `figuras/`):

   ```bash
   python estatisticas.py                 # todas as partidas
   python estatisticas.py --ultimas 3     # só as 3 mais recentes
   python testes_estatisticas.py
   ```

   Gera a distribuição do tempo de reação (histograma + KDE gaussiano 1D,
   com a moda achada pelo **mesmo Mean Shift**, agora em uma variável), o
   gráfico alvo a alvo da última partida com o tempo-limite, o mapa dos
   alvos na tela, a evolução entre partidas (cor = tipo de partida) e os
   acertos e tempos de reação em cada fase da progressão. Reações abaixo
   de 0,15 s são descartadas (rápidas demais para um humano: artefato).

8. **Testar o sistema inteiro sem webcam** (~15 s): vídeo sintético com
   panos dobrados, reflexo na bochecha, ruído, borrão e compressão; mede o
   erro do rastreamento e compara o tempo de reação medido com o verdadeiro.

   ```bash
   python testes_sistema.py
   ```

> A calibração depende da iluminação: cada pessoa provavelmente vai precisar
> recalibrar no próprio ambiente.

## Arquivos

| Arquivo | Função |
|---|---|
| `camera.py` | Abre a webcam e entrega quadros espelhados com 640 px de largura (qualquer câmera) |
| `mascaras.py` | Limiar HSV, limpeza morfológica e extração dos pixels candidatos |
| `calibrar_hsv.py` | Calibrador interativo com trackbars |
| `captura.py` | Webcam + contornos das luvas + máscaras antes/depois |
| `config_cores.json` | Faixas HSV calibradas e parâmetros da morfologia |
| `meanshift.py` | KDE gaussiano, gradiente, Mean Shift e rastreador |
| `rastreamento.py` | Demo do rastreamento das duas mãos ao vivo |
| `visualizacao.py` | Figuras: superfície, curvas de nível, ∇f, efeito de h |
| `logica_reflexo.py` | Regras do jogo de reflexo (testáveis sem câmera) |
| `reflexo.py` | O jogo: câmera, rastreamento e fluxo das telas |
| `tela_reflexo.py` | Visual do jogo: alvos, efeitos, placar, telas de início e fim |
| `estatisticas.py` | KDE 1D dos tempos de reação, moda por Mean Shift e gráficos |
