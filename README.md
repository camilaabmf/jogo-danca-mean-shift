# Jogo de dança com Mean Shift

Trabalho de Cálculo II: um jogo de detecção de movimento no estilo "dance game"
(coreografia da Macarena) em que a posição de cada mão é encontrada pelo
algoritmo de **Mean Shift**, implementado do zero com NumPy (estimativa de
densidade por kernel gaussiano + subida de gradiente até a moda).

Cada mão usa uma luva de cor sólida (verde-neon e magenta), detectada por
limiar em HSV e limpa com morfologia (erosão + dilatação).

## Estado atual

- [x] Etapa 1 – captura da webcam (`captura.py`)
- [x] Etapa 2 – calibração HSV das duas cores (`calibrar_hsv.py`)
- [x] Etapa 3 – limpeza morfológica (`mascaras.py`)
- [x] Etapa 4 – núcleo do Mean Shift (`meanshift.py`, `rastreamento.py`, `testes_meanshift.py`)
- [x] Etapa 5 – visualização (densidade, curvas de nível, gradiente) (`visualizacao.py`)
- [ ] Etapa 6 – roteiro da coreografia sincronizado com a música
- [ ] Etapa 7 – pontuação e placar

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

> A calibração depende da iluminação: cada pessoa provavelmente vai precisar
> recalibrar no próprio ambiente.

## Arquivos

| Arquivo | Função |
|---|---|
| `mascaras.py` | Limiar HSV, limpeza morfológica e extração dos pixels candidatos |
| `calibrar_hsv.py` | Calibrador interativo com trackbars |
| `captura.py` | Webcam + contornos das luvas + máscaras antes/depois |
| `config_cores.json` | Faixas HSV calibradas e parâmetros da morfologia |
