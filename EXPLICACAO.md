# Jogo de Reflexo com Mean Shift: como funciona e onde está o Cálculo II

Este texto explica o raciocínio por trás do projeto e mostra os trechos de
código em que aparecem os conteúdos de Cálculo II: **funções de várias
variáveis, gradiente, curvas de nível, máximos locais, integrais duplas e
impróprias**. As fórmulas estão escritas como no código, então dá para ir de
uma para a outra.

---

## 1. A ideia em uma frase

A câmera filma a pessoa segurando duas bolas de pano, uma **verde** e uma
**rosa**. Em cada quadro do vídeo, o programa descobre **onde está cada bola**,
e o jogo pede para levar a bola da cor certa até um alvo na tela.

O ponto central do trabalho é **como encontrar a posição da bola**: em vez de
usar uma função pronta, implementamos o algoritmo **Mean Shift** do zero. Ele
é uma **subida de gradiente** numa **função de duas variáveis** que mede a
"concentração" de pixels da cor da bola.

## 2. O caminho de cada quadro (pipeline)

```
câmera ──► cor (HSV) ──► limpeza ──► pixels da bola ──► Mean Shift ──► posição ──► jogo
           máscara       morfologia   pontos (x, y)      f(x, y), ∇f     moda
```

| Etapa | Arquivo | O que faz |
|---|---|---|
| Captura | `camera.py` | lê a webcam, espelha a imagem e deixa tudo com 640 px de largura |
| Cor | `mascaras.py` | separa os pixels da cor de cada bola (máscara em preto e branco) |
| Limpeza | `mascaras.py` | erosão + dilatação + preenchimento de buracos |
| Posição | `meanshift.py` | **Mean Shift**: acha o pico da densidade de pixels |
| Jogo | `logica_reflexo.py`, `reflexo.py`, `tela_reflexo.py` | alvos, acertos, pontos e telas |
| Visualização | `visualizacao.py` | superfície 3D, curvas de nível e campo gradiente |
| Estatísticas | `estatisticas.py` | tempos de reação: densidade 1D e moda pelo Mean Shift |

### 2.1 Separando a cor (HSV)

A imagem chega em RGB (na verdade BGR, no OpenCV). Convertemos para **HSV**:

- **H (matiz):** "qual cor" é;
- **S (saturação):** quão "forte" ela é;
- **V (brilho):** quão clara ela é.

A vantagem é que um pano verde na sombra e na luz tem quase o **mesmo H**,
enquanto em RGB os três números mudam. Cada cor é uma "caixa" de valores
(H, S e V mínimos e máximos), calibrada com `calibrar_hsv.py`. O pixel que
cai dentro da caixa vira branco na máscara.

### 2.2 Limpando a máscara (morfologia)

A máscara sai com ruído: pontinhos soltos e buracos. Por isso aplicamos três
passos:

1. **Erosão:** apaga os pontinhos isolados.
2. **Dilatação:** devolve o tamanho da bola.
3. **Preenchimento de buracos:** tudo o que está cercado pela cor passa a contar
   como bola. Isso resolve o **brilho de uma lâmpada no alto da bola**, que
   fica quase branco e sai da máscara.

Os pixels brancos que sobram viram uma lista de pontos
$x_1, x_2, \dots, x_n$ no plano, cada um com coordenadas $(x, y)$.

---

## 3. A função de duas variáveis: densidade por kernel gaussiano

Queremos achar **onde os pixels estão mais concentrados**. Para isso,
colocamos uma "montanhinha" gaussiana em cima de cada pixel e somamos todas:

$$
f(x, y) = \frac{1}{2\pi h^2 n}\sum_{i=1}^{n} \exp\!\left(-\frac{\lVert (x,y) - x_i\rVert^2}{2h^2}\right)
$$

- $f$ é uma **função de duas variáveis**, $f:\mathbb{R}^2 \to \mathbb{R}$.
- Onde há muitos pixels juntos (a bola), as montanhinhas se somam e $f$ fica
  **alta**. Longe da bola, $f$ é quase zero.
- $h$ é a **largura de banda**: o "raio" de cada montanhinha.

O gráfico de $f$ é uma **superfície** $z = f(x, y)$, com um **pico** em cima da
bola. A **posição da bola é o ponto de máximo de $f$** (a *moda*).

**No código** (`meanshift.py`):

```python
def _pesos(x, pontos, h, massas=None):
    """w_i = c_i · exp(-‖x - x_i‖² / (2h²)) para todos os pontos de uma vez."""
    d2 = np.sum((pontos - x) ** 2, axis=1)          # ‖x − x_i‖² de todos os pixels
    w = np.exp(-d2 / (2.0 * h * h))                 # a "montanhinha" de cada pixel
    return w if massas is None else w * massas


def densidade(x, pontos, h, massas=None):
    """f(x): estimativa de densidade por kernel gaussiano no ponto x=(x, y)."""
    x = np.asarray(x, dtype=np.float64)
    n = _total(pontos, massas)
    return _pesos(x, pontos, h, massas).sum() / (2.0 * np.pi * h * h * n)
```

> As `massas` só existem para deixar o programa rápido: pixels vizinhos são
> agrupados num ponto só, que "vale" por vários. Nas fórmulas, isso apenas
> troca $1$ por $c_i$ em cada termo.

### 3.1 Integral dupla imprópria: por que $f$ é uma densidade

Para $f$ ser uma **densidade de probabilidade**, o volume debaixo da superfície
precisa ser 1. Como a soma tem $n$ termos iguais (a menos de translação) e cada
um está dividido por $2\pi h^2 n$, basta mostrar que

$$
\iint_{\mathbb{R}^2} e^{-(x^2+y^2)/(2h^2)}\,dA = 2\pi h^2 .
$$

Essa é uma **integral imprópria** (a região é o plano inteiro), que se calcula
com **coordenadas polares** ($x^2 + y^2 = r^2$, $dA = r\,dr\,d\theta$):

$$
\int_0^{2\pi}\!\!\int_0^{\infty} e^{-r^2/(2h^2)}\, r\,dr\,d\theta
= 2\pi \lim_{R\to\infty}\Big[-h^2 e^{-r^2/(2h^2)}\Big]_0^{R}
= 2\pi\,(0 + h^2) = 2\pi h^2 .
$$

Logo $\iint_{\mathbb{R}^2} f\,dA = 1$. O programa **confere isso
numericamente**: em `testes_meanshift.py`, a soma de $f$ numa grade fina,
vezes a área de cada quadradinho, dá **1,000000**.

---

## 4. Gradiente e Mean Shift: subindo a montanha

Para achar o pico de $f$, usamos o **gradiente**, o vetor das derivadas
parciais, que aponta para onde $f$ **cresce mais rápido**:

$$
\nabla f = \left(\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}\right).
$$

Derivando a exponencial (regra da cadeia), com
$w_i = \exp\!\left(-\lVert \mathbf{x} - x_i\rVert^2 / 2h^2\right)$:

$$
\nabla f(\mathbf{x}) = \frac{1}{2\pi h^4 n}\sum_{i=1}^{n} w_i\,(x_i - \mathbf{x}).
$$

**No código:**

```python
def gradiente(x, pontos, h, massas=None):
    """∇f(x), calculado analiticamente."""
    x = np.asarray(x, dtype=np.float64)
    w = _pesos(x, pontos, h, massas)
    n = _total(pontos, massas)
    return (w[:, None] * (pontos - x)).sum(axis=0) / (2.0 * np.pi * h**4 * n)
```

O teste `teste_gradiente_vs_diferencas_finitas` confere essa fórmula contra a
**definição de derivada parcial** (diferenças finitas):
$\frac{f(x+\delta, y) - f(x-\delta, y)}{2\delta}$.

### 4.1 O passo do Mean Shift é uma subida de gradiente

Isolando $\mathbf{x}$ na fórmula do gradiente, aparece a ideia do algoritmo.
Se andarmos de $\mathbf{x}$ até a **média dos pixels ponderada pelos pesos**
$w_i$, o deslocamento é

$$
m(\mathbf{x}) = \frac{\sum w_i\, x_i}{\sum w_i} - \mathbf{x} \;=\; h^2\,\frac{\nabla f(\mathbf{x})}{f(\mathbf{x})}.
$$

Ou seja, **cada passo do Mean Shift anda na direção do gradiente**, com um
tamanho de passo $h^2/f$ que se ajusta sozinho: é grande onde $f$ é baixa
(longe da bola) e pequeno perto do pico. Repetindo os passos, $\mathbf{x}$
sobe a "montanha" até um ponto onde $\nabla f = \mathbf{0}$: um **ponto
crítico**, que aqui é um **máximo local**. Essa é a posição da bola.

**No código:**

```python
def passo_mean_shift(x, pontos, h, massas=None):
    """Um passo: x -> média dos pontos ponderada pelo kernel."""
    w = _pesos(x, pontos, h, massas)
    soma = w.sum()
    if soma < 1e-300:  # x longe demais de todos os pontos: sem informação
        return x
    return (w[:, None] * pontos).sum(axis=0) / soma


def mean_shift(x0, pontos, h, tol=0.1, max_iter=100, massas=None):
    """Sobe o gradiente de f a partir de x0 até a moda."""
    x = np.asarray(x0, dtype=np.float64)
    trajetoria = [x.copy()]
    for _ in range(max_iter):
        novo = passo_mean_shift(x, pontos, h, massas)
        trajetoria.append(novo.copy())
        if np.linalg.norm(novo - x) < tol:     # passo minúsculo: ∇f ≈ 0, chegamos
            x = novo
            break
        x = novo
    return x, np.array(trajetoria)
```

O teste `teste_mean_shift_eh_subida_de_gradiente` confere numericamente a
identidade $m(\mathbf{x}) = h^2\,\nabla f/f$, e
`teste_densidade_cresce_e_converge_para_moda` confere que **$f$ nunca
diminui** ao longo da subida e que, no fim, $\lVert\nabla f\rVert \approx 10^{-8}$.

### 4.2 Curvas de nível e gradiente

As **curvas de nível** de $f$ ($f(x,y) = k$) são "anéis" em volta da bola. O
gradiente é sempre **perpendicular** às curvas de nível e aponta para os
níveis mais altos. A figura `3_curvas_gradiente.png`, gerada por
`visualizacao.py`, mostra:

- as curvas de nível;
- o campo $\nabla f$ (setas), calculado na grade por diferenças finitas com
  `np.gradient(Z, ys, xs)`;
- quatro subidas do Mean Shift, saindo de cantos diferentes e chegando à mesma
  moda.

Quando há outro objeto da mesma cor, aparece um **segundo máximo local**, e uma
subida que começa perto dele termina lá. Isso mostra que o Mean Shift acha
o máximo **local** mais próximo, não necessariamente o maior.

### 4.3 O papel de $h$ (largura de banda)

- **$h$ pequeno:** cada ruído vira um pico próprio, e $f$ fica com **muitos
  máximos locais**.
- **$h$ grande:** os detalhes se fundem num morro só, liso.

A figura `4_largura_banda.png` mostra isso (por exemplo, 11 → 6 → 3 modas).

Num objeto **grande e uniforme**, o topo de $f$ vira um **platô**: uma região
onde $\nabla f \approx 0$ e a subida "para" antes do centro. Por isso o
rastreador usa um **$h$ adaptativo**, proporcional ao tamanho da mancha
($\sqrt{\text{área}}$ é aproximadamente o lado dela):

```python
h = float(max(self.h, self.fator_h * np.sqrt(area_ref)))
```

---

## 5. Geometria analítica no jogo

### 5.1 A mão "atravessa" o alvo entre dois quadros

A câmera captura 30 quadros por segundo. Num movimento rápido, a bola pode
estar **antes** do alvo num quadro e **depois** dele no seguinte, sem nunca
aparecer dentro. Por isso, o jogo supõe que a bola andou em **linha reta**
entre os quadros, $p(s) = p_0 + s\,d$ com $d = p_1 - p_0$ e $s \in [0,1]$, e
pergunta quando ela toca o círculo do alvo (centro $c$, raio $R$):

$$
\lVert p_0 + s\,d - c\rVert^2 = R^2
\;\Longleftrightarrow\;
(d\cdot d)\,s^2 + 2\,(d\cdot(p_0 - c))\,s + (\lVert p_0 - c\rVert^2 - R^2) = 0 .
$$

É uma **equação do 2º grau em $s$**. A menor raiz em $[0,1]$ é o momento da
entrada. O mesmo $s$ também dá o **instante exato** do toque entre os dois
quadros, o que deixa o tempo de reação mais preciso.

```python
def entrada_no_circulo(p0, p1, c, raio):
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
```

### 5.2 O tamanho da bola: área → raio → sobreposição de círculos

Uma bola grande pode **cobrir o alvo** com o centro ainda do lado de fora.
Para ser justo, o jogo estima o raio da bola pela área da mancha, tratando-a
como um disco ($A = \pi r^2 \Rightarrow r = \sqrt{A/\pi}$). O toque vale
quando os dois círculos se sobrepõem bem:

$$
\text{distância entre os centros} \;\le\; R + \tfrac{1}{2}\, r_{\text{bola}} .
$$

```python
def raio_de_toque(self, cor, raios):
    return self.regras.raio + self.regras.fracao_bola * (raios or {}).get(cor, 0.0)
```

---

## 6. Estatística: a mesma matemática, em uma variável

`estatisticas.py` analisa os **tempos de reação** $r_1, \dots, r_n$ das
partidas, com a mesma ideia do rastreamento, só que agora com uma variável:

$$
f(r) = \frac{1}{n\,h\sqrt{2\pi}}\sum_{i=1}^{n} e^{-(r - r_i)^2/(2h^2)},
\qquad
r \;\leftarrow\; \frac{\sum w_i\, r_i}{\sum w_i}.
$$

- A curva $f(r)$ é uma versão "suave" do histograma, e a sua integral também
  vale 1 (é a integral gaussiana $\int_{-\infty}^{\infty} e^{-u^2/2}\,du = \sqrt{2\pi}$).
- A **moda** (o tempo de reação mais típico) é achada pelo **mesmo Mean Shift**.
- O $h$ vem da **regra de Silverman**:
  $h = 0{,}9\cdot\min(\sigma,\ \text{IQR}/1{,}34)\cdot n^{-1/5}$.

```python
def moda_mean_shift_1d(amostras, h, tol=1e-6, max_iter=500):
    amostras = np.asarray(amostras, float)
    r = amostras[np.argmax(kde_1d(amostras, amostras, h))]
    for _ in range(max_iter):
        w = np.exp(-0.5 * ((amostras - r) / h) ** 2)
        novo = (w * amostras).sum() / w.sum()      # mesmo passo do Mean Shift 2D
        if abs(novo - r) < tol:
            return novo
        r = novo
    return r
```

**O que os dados reais mostraram:**

- **A ordem moda < mediana < média.** Tempos de reação têm uma "cauda" de
  respostas lentas, que puxa a média para a direita. A moda, encontrada pelo
  Mean Shift, fica no pico.
- **A dificuldade aparece nos acertos, não no tempo médio.** Nas fases mais
  difíceis o tempo-limite é menor, então as respostas lentas viram **erro** e
  só as rápidas contam como acerto. É um "viés de sobrevivência". Por isso o
  tempo médio dos acertos quase não muda entre as fases, enquanto a taxa de
  acertos cai (fácil 100%, normal 82%, difícil 39% nas nossas partidas).

---

## 7. Como a matemática é conferida (testes)

O projeto tem testes automáticos. Os que verificam o Cálculo II são:

| Teste | O que verifica |
|---|---|
| `teste_integral_igual_a_1` | $\iint f\,dA = 1$ (integral imprópria do kernel gaussiano) |
| `teste_gradiente_vs_diferencas_finitas` | $\nabla f$ analítico = derivadas parciais numéricas |
| `teste_mean_shift_eh_subida_de_gradiente` | $m(\mathbf{x}) = h^2\nabla f/f$ |
| `teste_densidade_cresce_e_converge_para_moda` | $f$ cresce a cada passo e $\nabla f \to 0$ na moda |
| `teste_equacao_da_entrada` | raízes da equação do 2º grau (inclusive o caso tangente, $\Delta = 0$) |
| `teste_kde_integra_1` e `teste_moda_e_maximo_de_f` | densidade 1D integra 1 e $f'(\text{moda}) \approx 0$ |

```bash
python testes_meanshift.py
python testes_reflexo.py
python testes_estatisticas.py
python testes_sistema.py      # o sistema inteiro num vídeo sintético
```

---

## 8. Como rodar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python calibrar_hsv.py verde      # calibrar as cores na luz do lugar
python calibrar_hsv.py magenta
python reflexo.py                 # o jogo (progressão fácil → normal → difícil)
python visualizacao.py --exemplo  # figuras da matemática (sem webcam)
python estatisticas.py            # gráficos das partidas jogadas
```

Dicas: luz de frente (nunca uma lâmpada logo acima), bolas presas com
elástico e recalibrar as cores no lugar da apresentação.
