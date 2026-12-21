---
title: "경사하강법(Gradient Descent)의 심화 내용을 알아보자"
date: 2026-12-21
categories: [Pytorch]
tags: [경사하강, 미분, 연쇄법칙, Forward pass, backward pass]
math: true
---

# 🔍 경사하강 심화

🔗 경사하강 기본 개념에 대한 내용은 아래의 링크에 있습니다<br>
[경사하강법(Gradient Descent)에 대해 쉽게 알아보자.](https://root0615.github.io/posts/gradient-descent/)<br>

## 🔍 Multi variate Single Neuron Neural Network
이전 글 경사하강에 대해 설명할 때는 `Single Neuron(단일 뉴런)`에 대해서만 얘기를 했다.<br>
응?? `Multi Neuron(멀티 뉴런)`도 하지 않았나?? 그 뭐냐 가중치(w)를 여러개 사용해서 수식을 정의했던 것 같은데???<br>
맞다. 그런데 그건 멀티 뉴런이 아니라 단일뉴런이고, 입력값이 여러개라 가중치가 여러개인 것이다.<br>
여기서 `가중치와 뉴런의 개념`이 없어서 그런가 나는 헷갈리기 시작했다.<br>

- 가중치: 이 입력을 얼마나 크게 반영할까를 정하는 값. 가중치의 기울기를 구하고 기울기의 반대방향으로 학습률 만큼의 보폭으로 경사하강을 하여 loss를 줄였다. 아래 그림에서 보면 입력값과 뉴런을 이어주는 화살표이다.

- 뉴런: 입력 x 가중치를 전부 더하고, 편향을 더한 뒤, 활성화 함수를 통과시켜 값 하나를 출력하는 계산단위이다. (회귀 모델의 마지막 출력층 처럼 활성화 함수를 생략하는 경우도 있음.) 하나의 뉴런은 하나의 출력값을 내놓으므로, 한 층의 뉴런 개수가 그 층의 출력 개수가 된다.

위의 말로 알 수 있듯이 지금까지는 여러개의 가중치를 얘기했고, 하나의 출력값으로 정의를 했다. <br>
그러니 지금까지는 단일 뉴런에 대해서만 알아봤다고 할 수 있다.<br>
단일뉴런일 때 가중치가 여러개가 되는 조건은 Multi variate(입력값이 여러개)일 때이다.<br>

![단일뉴런](../assets/img/ML_DL/multi_variate_single_neuron.png){: width="400"}<br>

위의 그림과 같이 입력값이 여러개이고 단일 뉴런일 때 가중치가 3개로 보인다.<br>
이정도만 얘기해도 어느정도 이해가 된다고 생각한다.<br>
그래서 계산이 어떻게 되냐하면, $x_1, \,  x_2, \, x_3$이 각각 입력값 3개라할 때,<br>

$$
y = x_1 w_1 + x_2 w_2 + x_3 w_3
$$

위와 같은 수식으로 계산이 된다. 그렇지만 이게 완전한 형태는 아니다. <br>
`편향`을 더하고, `활성화 함수`를 거쳐야 완전한 형태이며 진짜 출력되는 값이 나온다.<br>
편향을 $b$, 활성화 함수를 $\sigma$라 정의했을 때 아래와 같다.

$$
y = \sigma (x_1 w_1 + x_2 w_2 + x_3 w_3 + b)
$$

계산하는 형태를 보면 단순히 Scalar의 곱이다.<br>
그럼 이제 Multi variate(다중 입력) Multi Neuron(다중 뉴런) Neural Network를 살펴보자.<br>

## 🔍 Multi-variate Multi neuron Neural Network

### 📌 먼저 Single variate, Single Neuron을 복습해보자

⚠️ **편의상 활성화 함수는 빼고 아래의 이미지를 보자** <br>

![single variate single neuron](../assets/img/ML_DL/SVSN.png){: width="400"}<br>

지금까지 앞에서 공부했던 매우 단순한 뉴럴넷 예제이다.<br>

- Input &rarr; Hidden
    - $` h_1 = w_1 \times x `$
        - hidden 레이어에서의 결과 값은 입력값($`x`$)과 가중치1($`w_1`$)을 곱해서 hidden feature ($`h_1`$)을 출력한다.
- Hidden &rarr; Output
    - $` \hat{Y} = w_2 \times h_1`$
        - Output 레이어에서는 hidden 레이어의 결과물 hidden feature($`h_1`$)와 가중치2($`w_2`$)를 곱해서 예측값($`\hat{Y}`$)을 출력한다.
- Output &rarr; Loss
    - $`L = L(Y, \hat{Y})`$
        - 마지막에는 실제값($`Y`$)와 예측값($`\hat{Y}`$)의 손실함수 값을 계산하여 Loss(오차) 값을 얻는다.

⚠️ 위의 내용은 단순히 Scalar의 곱이다.<br>

### 🔍 Muti variate Multi-Neuron Neural Network Forward Pass
- 결론적으로 <mark>다중입력, 다중 뉴런의 forward pass 계산은 행렬의 곱(Matrix Multiplication)으로 표현</mark>할 수 있다. 

입력값이 3개이고 여러개의 뉴런 중 하나의 뉴런이 처리하는 과정을 보면, <br>

![weight_multi_aggregation](../assets/img/ML_DL/weight_multi_aggregation.png)<br>

- $`\displaystyle \sum_{i=1}^{3} x_i w_{ji}`$ : 이전 Layer의 출력값($`x_i`$)는 가중치($`w_{ji}`$)에 곱해져서 합해진다. <br>
    - 물론 이 뒤에 활성화 함수에 통과시켜 계산하지만 `일단 활성화 함수는 제외`하고 생각해보자.

- 참고로 $`w_{ji}`$에서 
    - $`j`$ 는 현재 Hidden ayer에서 $`j`$번째 뉴론을 의미
    - $`i`$ 는 이전 layer에서 $`i`$번째 뉴론을 의미

여기서 공식을 풀어써보자 <br>

$$
\displaystyle \sum_{i=1}^{3} x_i w_{ji} = w_{j1}x_1 + w_{j2}x_2 + w_{j3}x_3
$$

풀어써보니 이건 `벡터의 내적`(두 벡터를 같은 자리끼리 곱해서 모두 더한 값)과도 같다.<br>
그래서 행렬 곱으로 보면,<br>

$$
w_{j1}x_1 + w_{j2}x_2 + w_{j3}x_3 
= 
\begin{pmatrix} w_{j1} & w_{j2} & w_{j3} \end{pmatrix}
\begin{pmatrix} x_1 \\ x_2 \\ x_3 \end{pmatrix}
$$

이것이 `hidden layer 하나의 뉴런에서 계산되어 나온 결과`이다.<br>
그러면 이제 이걸 **$`N`$개의 입력값과 $`M`$개의 뉴런**으로 계산하는것을 행렬곱으로 표현해보자.<br>
헷갈리지 않게 참고사항을 한번 더 보고 행렬곱을 보자<br>

- **참고사항**
    - $`j`$ 는 현재 Hidden layer에서 $`j`$번째 뉴론을 의미
    - $`i`$ 는 이전 Hidden layer에서 $`i`$번째 뉴론을 의미
    - $`w_{ji}`$는 이전 레이어의 $`i`$ 번째 출력값($`x_i^{(t)}`$)과 현재 레이어의 $`j`$ 번째 뉴런 사이의 가중치를 의미
    - $`t`$ 는 이전 Hidden layer
    - $`t+1`$ 는 $`t`$ 레이어의 다음(현재) Hidden layer
    - $`x_i^{(t)}`$ 는 $`t`$ 레이어의 $`i`$ 번째 뉴런의 출력값
    - $`x_j^{(t+1)}`$ 는 $`t+1`$ 레이어의 $`j`$ 번째 뉴런의 출력값

$$
\begin{pmatrix} 
w_{11} & ... & w_{1i} & ... & w_{1N} \\
w_{j1} & ... & w_{ji} & ... & w_{jN} \\
w_{M1} & ... & w_{Mi} & ... & w_{MN}
\end{pmatrix}

\begin{pmatrix} 
x_1^{(t)} \\ ... \\ x_i^{(t)} \\ ... \\ x_N^{(t)}
\end{pmatrix}

=

\begin{pmatrix} 
\displaystyle \sum_{i=1}^{N} w_{1i}x_i^{(t)} \\
... \\
\displaystyle \sum_{i=1}^{N} w_{ji}x_i^{(t)} \\
... \\
\displaystyle \sum_{i=1}^{N} w_{Mi}x_i^{(t)}
\end{pmatrix}

= 

\begin{pmatrix} 
x_1^{(t+1)} \\ ... \\ x_j^{(t+1)} \\ ... \\ x_N^{(t+1)}
\end{pmatrix}
$$

결론적으로 간단하게 정리한 식으로 보면 아래와 같다<br>

$$
x_j^{(t+1)} = \displaystyle \sum_{i=1}^{N} w_{ji} x_i^{(t)}
$$

🧠 <mark>즉, 뉴럴 네트워크는 단순히 행렬곱이다라고 할 수 있다.(활성화 함수 제외)</mark><br>
만약 `활성화 함수도 포함`시킨다면 그저 행렬곱으로 나온 `출력값을 활성화 함수로 통과(계산)`하면 된다.<br>
활성화 함수를 **$`\sigma`$(시그마)** 라고 한다면 아래와 같이 계산한다.<br>

$$
x_j^{(t+1)} = \sigma 
\begin{pmatrix} 
\displaystyle \sum_{i=1}^{N} w_{ji} x_i^{(t)}
\end{pmatrix}
\, \rarr \, 
x^{(t+1)} = \sigma (Wx^{(t)})
$$

## 🔍 Partial Differentiation (편미분)
편미분의 개념을 갑작스럽게 꺼낸 이유는 지금까지 알아본 `loss.backward()`. 즉, `역전파`의 바탕이 되는 계산 방식을 알기 위해서이다.<br>
갑자기 편미분에 대해서 나오니 당황스러울 수 있다(나만 당황스럽다.)<br>
일단 편미분을 한줄로 요약하자면,<br>

> 편미분은 변수가 여러 개일 때, "하나만 움직이고 나머지는 고정한 채" 미분한다.

학창시절 열심히 공부 못한 나같은 사람들을 위해 최대한 쉽게 설명을 넣어보려고 한다.<br>
편미분을 알기전에 먼저 `미분`을 알아보자<br>

> 미분은 "지금 이 순간, 얼마나 빠르게 변하고 있나?"를 구하는 방법이다.

### 💬 미분에 대해 비유해서 쉽게 설명<br>
자동차를 끌고 서울에서 부산까지 400km를 4시간에 갔다면 속도 평균 속도는 100km/h이다.<br>
그런데 무조건 100km/h의 속도를 고정하진 않고 어느 구간에서는 빠르게 또는 느리게 가는 순간적인 부분들이 있을 것이다.<br>
딱 그 <mark>순간의 속도를 구하는 것이 미분</mark>이다.<br>
그런데 속도는 (거리/시간)인데, "순간"은 시간이 0이라 0으로 나누는 것은 불가하다.<br>
그래서 시간 간격을 0은 아니지만 0에 아주 가깝게 계속 줄여 보면서, 값이 어디에 가까워지는지 확인한다.<br>

그럼 예를 하나 들어서, $`y = x^2`$ 일 때 $`x = 3`$일 경우에서 `y를 x에 대해 미분한 값`을 구한다고 생각해보자.<br>
먼저 평균변화율을 구하는 공식을 보면,

$$
평균변화율 = (y의 \, 변화량) \, / \, (x의 \, 변화량)
$$

$`x`$를 1 만큼 움직인다고 했을 때, 3에서 4로 이동했으니 $`x`$의 변화량은 당연히 `1`이고, $`y = x^2`$ 에 대입하여 $`y`$의 변화량을 계산하면 `7`이다.<br>
거기에 평균변화율의 공식을 적용하면 $`7 \, / \, 1`$ 이므로 평균변화율은 `7`이다.
$$
(4^2 - 3^2) / 1 = 7
$$

이게 끝이 아니라 여기서 우리는 아까전에 얘기했듯이 `0에 아주 가깝게 줄여보면서 어디에 가까워지는지 확인`해보자고 했다. 

|x를 얼마나 움직였나 ($`\Delta x`$)|변화량 ÷ $`\Delta x`$|
|---|---|
|1|(16 − 9) ÷ 1 = 7|
|0.1|(9.61 − 9) ÷ 0.1 = 6.1|
|0.01|(9.0601 − 9) ÷ 0.01 = 6.01|
|0.001|6.001|

$x$의 간격을 0에 가깝게 줄일수록 `6`에 가까워지는걸 볼 수 있다.<br>
그래서 $x=3$ 에서 $y=x^2$의 미분값은 `6` 이라고 할 수 있다.<br>

그래프로 본다면,<br>
- 두 점을 이은 직선의 기울기 = **평균 변화율**
- 두 점을 계속 붙여서 결국 한 점에만 닿는 직선(접선)의 기울기 = **미분값**

### 📄 미분의 공식
$x^n$을 미분하면 $n \cdot x^{n-1}$ 이다. <mark>지수를 앞으로 내리고, 지수는 1 줄이기</mark>

- $x^2 \rarr 2x$
- $x^3 \rarr 3x^2$
- $5x \rarr 5$
- <mark>상수(예:7) &rarr; 0 (변하지 않으니까 변화율도 0)</mark>

### 💬 편미분을 쉽게 설명
지금까지는 $y=x^2$ 처럼 $x$ 하나만 바뀌는 경우였다.<br>
그런데 현실에서는 결과가 여러 값에 영향을 받는 경우가 많다.<br>

예를 들어 `치킨집 매출`이 `가격`과 `광고비` 두가지에 따라 달라진다고 해보자.<br>
"매출이 얼마나 변하나?"라고 한다면 가격을 바꿨을 때인지, 광고비를 바꿨을 때인지 애매하다.<br>
그래서 이렇게 나눠서 확인해본다.<br>
- `가격`만 바꾸고 광고비는 그대로 둘 때 &rarr; 매출 변화율 = **가격에 대한 편미분**
- `광고비`만 바꾸고 가격은 그대로 둘 때 &rarr; 매출 변화율 = **광고비에 대한 편미분**

📌 **핵심 정리**<br>
- 입력 `변수가 2개 이상`인 다변수 함수에 대해서 사용한다.
- <mark>변수들 중 하나만 기준으로 잡고 다른 변수들은 상수로 간주해서 미분한다.</mark>
- 그때 결과가 `얼마나 변하는지` 잰다.

### 📄 편미분을 미분 공식을 사용하여 풀이
📌 $f(x, y) = x^2 + xy$ 라고 할 때, $x=3$, $y=2$로 시작해보자.<br>
`고정한 변수는 그냥 숫자(상수)라고 생각하고 평소처럼 미분한다.`

- **x로 편미분** (y를 숫자 취급)
    - $x^2 \rarr 2x, \, xy \rarr y$ 이므로 $2x + y$ ($`x^0 = 1`$ 이다.)
        - $2x + y$ 에 $x=3, \, y=2$를 넣으면 $6 + 2 = 8$

- **y로 편미분** (x를 숫자 취급)
    - $x^2$는 y가 없으니 상수 $`\rarr 0`$, $xy \rarr x$ 이므로 $x$ 만 남음
        - $x=3$ 이므로 결과는 $3$


## 🔍 미분의 연쇄 법칙 (Chain Rule)
> 연쇄법칙은 "여러 단계를 거쳐 영향이 전달될 때, 각 단계의 변화율을 곱하면 전체 변화율이 된다"는 규칙이다.

### 💬 연쇄법칙을 쉽게 설명
#### 🧠 `톱니 바퀴`를 생각해보자<br>
톱니 바퀴 3개가 맞물려있다고 가정한다. : A &rarr; B &rarr; C
- A가 1바퀴 돌면 B는 2바퀴를 돈다.
- B가 1바퀴 돌면 C는 3바퀴를 돈다.

그럼 A가 1바퀴 돌 때 C는 몇 바퀴 도는가??<br>
&rarr; $2 \times 3 = 6$ 바퀴이다.

이게 연쇄 법칙의 전부이다. <mark>중간 단계의 비율을 곱하면 처음과 끝 사이의 비율이 나온다.</mark>

수식으로 쓰면, $u = f(x)$이고 $y = g(u)$일 때 ($x \rightarrow u \rightarrow y$) <br>
`합성함수` $y = g(f(x))$를 $x$에 대해 미분하면 연쇄법칙에 따라 다음과 같다.
(단, $f$는 $x$에서, $g$는 $f(x)$에서 미분 가능하다.)

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx} = g'(f(x)) \cdot f'(x)
$$

#### 🔢 실제 숫자를 이용해서 계산해보자.

$y=(2x+1)^2$ 를 $x$에 대해 미분해보자.<br>

1. **안쪽과 바깥쪽 나누기**
    - 안쪽 함수: $u = f(x) = 2x + 1$
    - 바깥쪽 함수: $y = g(u) = u^2$

> $x$ -- [ $f$ : 2배 하고 1더하기 ] &rarr; $u$ -- [ $g$ : 제곱하기] &rarr; $y$

2. **각 함수를 따로 미분하기**
    - $f'(x) = 2$ &rarr; x가 1 늘면 u 는 2늘어난다.
    - $g'(u) = 2u$ &rarr; u가 1 늘면 y는 2u 만큼 늘어난다.

3. **공식에 넣기**

    $$
    \frac{dy}{dx} = g'(f(x)) \cdot f'(x) = 2(2x + 1) \cdot 2 = 4(2x + 1)
    $$

4. **$x=1$ 을 넣어서 계산해보기**

    |단계|계산|값|
    |---|---|---|
    |먼저 안쪽 값 구하기|$f(1) = 2 \times 1 + 1$|$u = 3$|
    |바깥 함수의 미분(u=3에서)|$g'(3) = 2 \times 3$|$6$|
    |안쪽 함수의 미분|$f'(1)$|$2$|
    |곱하기|$6 \times 2$|$12$|

5. **숫자로 검산하기**<br>
    x를 1에서 1.01로 조금 움직인다면?<br>

    ||처음|움직인 후|변화량|
    |---|---|---|---|
    |$x$|1|1.01|0.01|
    |$u = 2x + 1$|3|3.02|0.02|
    |$y = u^2$|9|9.1204|0.1204|

    각 단계의 변화율을 따로 구해보면:<br>
    - $u$가 $x$에 대해 변한 비율 : $ 0.02 ÷ 0.01 = 2 \rarr f'(1) = 2 $ 와 같다.
    - $y$가 $u$에 대해 변한 비율 : $0.1204 ÷ 0.02 = 6.02 \rarr$ 간격을 줄이면 $g'(3) = 6$ 에 다가간다.
    - 둘을 곱하면 : $2 \times 6.02 = 12.04$
    - $y$가 $x$에 대해 직접 변한 비율 : $0.1204 ÷ 0.01 = 12.04$

    곱한 값과 직접 구한 값이 `정확히 같다`. 간격을 0에 가깝게 줄이면 둘 다 12가 된다.

이러한 연쇄를 반복적으로 이어나가는 `합성함수`인 $y = y(f_3(f_2(f_1(x))))$ 의 $x$에 대한 미분은 아래와 같다.

$$
\frac{dy}{dx} = \frac{dy}{df_3} \cdot \frac{df_3}{df_2} \cdot \frac{df_2}{df_1} \cdot \frac{df_1}{dx}
$$

## 🔍 Auto Differentiation(자동 미분)
> Auto Differentiation(자동 미분)은 복잡한 함수를 아주 작은 기본 연산(덧셈, 곱셈, sin 등)으로 쪼갠 다음, 각 연산의 미분을 chain rule(연쇄법칙)로 이어 붙여서 컴퓨터가 정확한 미분값을 자동으로 계산하는 기술

### 🔍 Auto Differentiation의 목적
- Gradient Descent(경사하강)을 수행하기 위해서는 `Loss`를 뉴럴넷 모델의 `weight parameter들에 대해서 미분한 값(경사)`이 필요하다.

    - 경사하강법은 $`w_{i+1} = w_i - \eta \cdot (\partial L/\partial w)`$ 로 업데이트 한다는 것을 기억해야한다.<br> 
    $`\partial L/\partial w`$는 <mark>미분하여 나온 기울기(경사)</mark>값이다.<br>
    경사를 알아야 `가중치를 어느쪽으로 움직여야 Loss가 줄어드는지 알려주는 나침반 역할`을 하기 때문이다.

- 즉, $`\frac{\partial L}{\partial w}`$ 을 뉴럴넷을 구성하는 각 weight parameter. $`w_i  \in \{w_1, ..., w_N\}`$ 들에 대해서 구해야한다.

    - 신경망에는 `수천 ~ 수억개의 가중치`가 있고 각 가중치마다 Loss에 미치는 영향이 다르다.<br>
    그래서 <mark>가중치 하나하나에 대해 올리거나 내려서 얼마나 Loss를 줄일 수 있는지 판단하기 위해 모든 가중치의 기울기를 구해야한다.</mark>
    - 그래서 결론적으로  $`\frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial w_2}, \frac{\partial L}{\partial w_3}, ..., \frac{\partial L}{\partial w_N}`$ 을 구해야한다.<br>

- Auto Differentiation은 미분의 chain rule 특징을 활용해서 Computationally Efficient(계산 효율적)하게 각 $`\frac{\partial L}{\partial w}`$을 구하는 방법이다.

- Auto Differentiation은 2가지 종류가 있다.
    - Forward Differentiation
    - `Reverse Differentiation`

- `Reverse Differentiation이 PyTorch, Tensorflow 등등 DL framework의 기반`이므로 Forward Differentiation은 생략한다.

### 🔍 Reverse Differentiation 의 원리

예를 들어 단순하게 100만개되는 가중치를 하나씩 살짝만 바꿔서 Loss를 계산한다면, 매 학습 스텝마다 모델 전체 계산을 100만번 이상해야한다. 현실적으로 불가능하다. <br>
그럼 `Chain rule(연쇄법칙)`을 쓰면 어떻게 달라질까?<br>
이전에 보았던 아주 단순한 신경망을 확인하여 예를 들어보자<br>

![single variate single neuron](assets/img/ML_DL/SVSN.png){: width="400"}<br>

> 값 : $`x=1, \, w_1 = 2, \, w_2 = 3, \, t(정답) = 5`$<br>

#### 🛠️ 1. Forward (앞으로 계산)<br>
- $`h_1 = w_1 \times x = 2 \times 1 = 2`$
- $`\hat{y} = w_2 \times h_1 = 3 \times 2 = 6`$
- $`L = (\hat{y} - t)^2 = (6 - 5)^2 = 1`$

⚠️ Forward로 계산하는 것은 각 뉴런의 출력값을 계산하는 것뿐 기울기는 계산되지 않은 상태이다.<br>


#### 🛠️ 2. Backward (뒤에서부터 미분을 전달)<br>
0️⃣ **backward를 한줄로 말하면**<br>
> Loss에서 출발해서, 뒤에서 앞으로 한 칸씩 가며 "이게 Loss에 얼마나 영향을 주나"를 전달하는 과정.

1️⃣ **backward 시작 전에 forward를 하면서 저장한 값을 확인한다.**<br>
- $`h = 2`$
- $`\hat{y} = 6`$
- $`L = 1`$
- backward는 이 저장한 재료를 쓴다.

2️⃣ **Backward의 규칙은 딱 하나이다.**<br>
각 칸의 하는일은 항상 같다.<br>

> 뒤에서 받은 값 X 이 칸의 국소 미분 = 앞으로 넘겨줄 값

- `뒤에서 받은 값(upstream gradient)`: "내 출력이 Loss에 얼마나 영향을 주나"
- `국소 미분(local gradient)`: "내 입력이 내 출력에 얼마나 영향을 주나"(그 칸 하나만 보고 구할 수 있는 쉬운 미분)
- `앞으로 넘겨줄 값`: "내 입력이 Loss에 얼마나 영향을 주나"

이게 chain rule을 한 칸씩 적용하는 것과 똑같다.<br>

3️⃣ **한 칸씩 직접 해보기**<br>

**0칸 출발** : $`\partial L / \partial L = 1`$<br>
`"L을 1만큼 바꾸면 L은 1만큼 바뀐다."` 당연한 값이고, 모든 backward는 여기서 시작한다.<br>

**1칸** : $`L = (\hat{y} - t)^2`$ 지점
- 뒤에서 받은 값 : $`\partial L / \partial L = 1`$
- 국소 미분 :<br>
    $`\partial L / \partial \hat{y} = 2(\hat{y} -t) = 2 \times (6 - 5) = 2 \larr`$ 메모해둔 $`\hat{y} = 6`$를 사용
- 넘겨줄 값 : $`1 \times 2 = \partial L / \partial \hat{y} = 2`$

**2칸** : $`\hat{y} = w_2 \times h`$ 지점<br>
이 칸에는 `입력이 두 개`($`w_2, h`$)라서 두 갈래로 나눠 넘긴다.

- 뒤에서 받은 값 : $`\partial L / \partial \hat{y} = 2`$
- $`w_2`$ 쪽 : 국소 미분 $`\partial \hat{y} / \partial w_2 = h = 2 \larr`$ 메모해둔 $`h=2`$ 사용<br> 
    $`\rarr 2 \times 2 = \partial L / \partial w_2 = 4`$ ✅ ($w_2$ 기울기 완성)
- $`h`$ 쪽 : 국소 미분 $`\partial \hat{y} / \partial h = w_2 = 3`$<br>
    $`\rarr 2 \times 3 = \partial L / \partial h = 6`$ (다음 칸으로 넘김)

**3칸** : $`h = w_1 \times x`$ 지점<br>

- 뒤에서 받은 값 : $`\partial L / \partial h = 6`$
- $w_1$ 쪽 : 국소 미분 $`\partial h / \partial w_1 = x = 1`$<br>
    $`\rarr 6 \times 1 = \partial L / \partial w_1 = 6`$ ✅ ($w_1$ 기울기 완성)
- $x$ 쪽 : $x$는 데이터라 고칠 대상이 아니므로 학습에서는 계산하지 않음.

**결과** : 뒤에서 앞으로 한번 훑었더니 모든 가중치의 기울기가 나왔다.
|weight|기울기|
|---|---|
|$w_1$|6|
|$w_2$|4|

#### 📈 Backward를 그래프로 확인해보자
나름 이해하기 쉽게 그려보려고 노력했는데 잘되었는지 모르겠다...<br>

![backward](../assets/img/ML_DL/reverse_differentiation_backward.png)<br>

💬 그래프에서 중요하게 봐야할 것은 <mark>뒤에서 받은 값을 재사용</mark>하고 있다는 점이다.<br>
Backward 때 재사용되는 값은 `두 종류`가 있다.<br>
방금 전에 말한 <mark>뒤에서 받은 값(backward 도중 넘겨받아 재사용하는 기울기)와 forward 때 저장해둔 값(국소 미분 재료)</mark>를 사용하여 backward를 진행한다.<br>

forward 때의 어떤것을 저장해놨는지 기억이 안나면 다시 위로 돌아가서 보고오는게 좋을 것 같다.<br>
지금 위의 이미지에서 뒤에서 받은 값(기울기)을 표시했다.
- 노란색 박스 ($`\partial L / \partial \hat{y}`$) : 1칸 지점에서 만들어졌고 2칸의 $w_2$ 쪽과 $h$ 쪽에서 2번 사용되었다.
- 빨간색 점선박스 ($`\partial L / \partial h`$) : 2칸에서 만들어졌으며, 3칸의 $w_1$ 쪽에서 재사용되었다.

🤔 **이 중간에 재사용되는 값들은 어떻게 저장되는거지??**<br>
- `forward 때의 저장된 값`의 경우 파이토치에서는 연산을 할 때마다 계산 그래프에 `연산 노드`를 하나씩 만들고, 그 노드가 backward에 필요한 값을 붙잡고 있다. <br>
각 연산 노드는 자기 국소 미분을 계산하는 데 필요한 값만 저장한다.<br>
텐서의 `grad_fn`이 바로 그 노드이다.<br>
그리고 backward로 국소 미분 계산이 끝나면 이 저장값은 기본적으로 `해제된다`.<br>
만약 해제되지 않고 남기고 싶다면 backward(retain_graph=True)로 호출하면 된다는데 확인은 안해봐서 참고만 하자.<br>

- `넘겨받는 기울기`의 경우 저장되지 않고 `"전달 후 버려짐"`<br>
backward 도중 다음 노드에 `전달되는 동안`만 메모리에 잠깐 있다가 받는 쪽이 다쓰고 나면 `버려진다`.<br>
중간 기울기도 일부러 남길 수는 있는데 forward 전에 h.retain_grad()를 호출하면 h.grad에 저장이 되어 디버깅할 때 쓰인다고 하니 참고만 하자.<br>

- 계속 남는건 `weight(가중치)의 기울기` 뿐이다.<br>
저장은 $w_1$.grad,  $w_2$.grad 에 저장이 되고 `zero_grad() 전까지 유지`가 된다.<br>
`.grad`는 backward를 또하면 덮어쓰는게 아니라 더해지기에(누적) zero_grad()로 0으로 초기화하는게 좋다.<br>
이후 가중치의 `기울기 자체가 오차가 커지는 방향`이니 그 `반대 방향`으로 가서 오차를 줄일 수 있다.<br>
그래서 `optimizer.step()`을 사용하여 기울기 `반대 방향으로 조절`한다.

#### 📝 정리하기
Reverse-mode 자동 미분(= 역전파)은 <mark>chain rule(연쇄법칙) 계산을 출력에서 입력 방향으로 진행하면서 중간 결과를 재사용(계산량 절약)해, 메모리를 조금 더 쓰는 대신 모든 weight의 기울기를 한 번에 구하는 효율적인 방법</mark>이다.<br>
이렇게 구한 기울기를 optimizer가 경사하강법에 써서 weight를 업데이트한다.<br>

핵심은 <mark>Backward(역전파)를 진행하여 모든 가중치의 기울기를 구하고 가중치가 어느 방향으로 움직여야 오차가 줄어드는지 확인</mark>할 수 있다.<br>
한가지 더 정확히 말하면 <mark>기울기는 "오차가 커지는 방향"</mark>이다. <br>
기울기($`\partial L/ \partial w`$)는 "가중치($w$)를 늘리면 Loss가 얼마나 늘어나나" 이므로, Loss가 가장 빠르게 커지는 방향을 가리킨다.<br>
그래서 update를 할 경우 식에 학습률($`\eta`$)에 <mark>마이너스</mark>가 붙어 계산된다.

$$
w \larr w - \eta \cdot \frac{\partial L}{\partial w}
$$

즉 "오차를 줄이는 기울기를 구한다" 기보다는 <mark>"오차가 커지는 방향을 구하고, 그 반대로 간다"</mark>가 정확하다.<br>

## 🔍 Multivariate Gradient Descent (다변수 경사 하강법)
> 결론부터 말하면, 원리는 지금까지 본 것과 똑같고, 숫자 하나 하나를 곱하던 것을 행렬로 한꺼번에 처리하는 것 뿐이다.

### 1️⃣ 다변수 경사 하강법 자체는 간단하다.
weight가 여러 개면 `모든 weight에 대한 편미분을 모은 벡터(또는 행렬)`를 gradient $\nabla L$ 이라고 부르고, 업데이트 식은 그대로이다.

$$
W \rarr W - \eta \cdot \frac{\partial L}{\partial W}
$$

$`\partial L / \partial W`$는 W와 모양이 똑같은 행렬이고, 각 칸에는 "그 weight 하나를 바꾸면 Loss가 얼마나 변하나"가 들어있다.<br>
그러니 업데이트는 `칸마다 따로 경사하강법을 하는 것`과 같다.<br>

진짜 질문은 "이 $`\partial L / \partial W`$ 행렬을 어떻게 한번에 구하나"이고, 여기서 행렬곱이 등장한다.<br>

### 2️⃣ Forward (순전파): 입력 2개 출력 2개인 층

$$
\hat{y} = Wx \\

\, \\

\begin{bmatrix}
\hat{y}_1 \\
\hat{y}_2
\end{bmatrix}

=

\begin{bmatrix}
W_{11} & W_{12} \\
W_{21} & W_{22}
\end{bmatrix}

\begin{bmatrix}
x_1 \\
x_2
\end{bmatrix}
$$

풀어 쓰면 결국 앞에서 본 곱셈과 덧셈이다.<br>
- $`\hat{y}_1 = W_{11} x_1 + W_{12} x_2`$
- $`\hat{y}_2 = W_{21} x_1 + W_{22} x_2`$

**숫자 예시**<br>
$$
x = 
\begin{bmatrix}
1 \\ 
2
\end{bmatrix}

, \,

W = 
\begin{bmatrix}
1 & 2 \\
0 & 1
\end{bmatrix}

, \,

t = 
\begin{bmatrix}
4 \\
0
\end{bmatrix}
$$

- $`\hat{y} = [\hat{y}_1, \, \hat{y}_2] = [5, \, 2]`$
    - $`\hat{y}_1 = 1 \cdot 1 + 2 \cdot 2 = 5`$
    - $`\hat{y}_2 = 0 \cdot 1 + 1 \cdot 2 = 2`$
- $`L = (5 - 4)^2 - (2 - 0)^2 = 1 + 4 = 5`$

### 3️⃣ Backward (역전파)
여기서 쓰는 규칙은 2가지이다.<br>
- 규칙 A: 곱셈의 backward는 `"받은 값 X 국소 미분 값"`
- 규칙 B: 한 변수가 여러 곳에 쓰였으면 돌아온 값을 `더한다`

그림으로 그리면 선이 4개이고, weight 하나가 선 하나에 붙어있다.

```plaintext
x₁ ──(W₁₁)──┐
             ├─(+)─→ ŷ₁
x₂ ──(W₁₂)──┘

x₁ ──(W₂₁)──┐
             ├─(+)─→ ŷ₂
x₂ ──(W₂₂)──┘
```

W의 첫번째 숫자 = 어느 출력으로 가는지, 두 번째 숫자 = 어느 입력에서 오는지이다.<br>
예를 들어 $W_{12}$는 "$x_2$ 에서 $\hat{y}_1$ 으로 가는 선"이다.<br>

#### 📌 1단계: Loss &rarr; $`\hat{y}_1, \hat{y}_2`$ (출력마다 따로)

앞에서 한 1칸을 출력 두 개에 각각 하면 된다.<br>
- $`\partial L / \partial \hat{y}_1 = 2(\hat{y}_1 - t_1) = 2 \times (5 - 4) = 2`$
- $`\partial L / \partial \hat{y}_2 = 2(\hat{y}_2 - t_2) = 2 \times (2 - 0) = 4`$

이제 $`\hat{y}_1`$ 쪽 선들은 `2`를, $`\hat{y}_2`$ 쪽 선들은 `4`를 받는다.

이렇게 받은 값이 숫자 하나가 아니라 `벡터 g = [2, 4]`가 된다.

#### 📌 2단계: 각 weight의 기울기 (규칙 A만 사용)

> weight의 기울기 = (그 선이 연결된 출력에서 받은 값) x (국소미분 값)

&rarr; 예를 들어 $`W_{11}`$은 $`W_{11} x_1 + W_{12} x_2`$에만 들어있고 이 선은 $\hat{y}_1$이므로<br>
먼저 국소 미분을 하면<br>
- $`W_{11}x_1 \rarr x_1, \, W_{12}x_2 \rarr 0`$ ($W_{12}$는 상수처리되므로 $0 \times 2 = 0$)
- 결국 남은건 $`\partial \hat{y}_1 / \partial W_{11} = x_1 = 1`$ 로 국소미분한 결과값은 `1`이다.

이제 그선에서 받은 값은 $g_1 = 2$ 이고 국소미분한 결과는 `1`이므로 계산하면

- $`\partial L / \partial W_{11} = g_1(받은값) \times x_1(국소 미분 값) = 2 \times 1 = 2`$

위 내용을 일반화하면,<br>

$$
\frac{\partial L}{\partial W_{ij}} = g_i \times x_j
$$

`i 번째 출력에서 받은값 x j번째 입력값`이다. <br>
모든 가중치를 계산하면 아래와 같다.

```plaintext
x₁ ──(W₁₁)──┐
             ├─(+)─→ ŷ₁
x₂ ──(W₁₂)──┘

x₁ ──(W₂₁)──┐
             ├─(+)─→ ŷ₂
x₂ ──(W₂₂)──┘
```

|weight|어느 선?|받은 값|x(곱하기) 국소미분값|기울기|
|---|---|---|---|---|
|$W_{11}$|$x_1 \rarr \hat{y}_1$|$g_1 = 2$|$`\times \, \partial \hat{y}_1 / \partial W_{11} = x_1 = 1`$|2|
|$W_{12}$|$x_2 \rarr \hat{y}_1$|$g_1 = 2$|$`\times \, \partial \hat{y}_1 / \partial W_{12} = x_2 = 2`$|4|
|$W_{21}$|$x_1 \rarr \hat{y}_2$|$g_2 = 4$|$`\times \, \partial \hat{y}_2 / \partial W_{21} = x_1 = 1`$|4|
|$W_{22}$|$x_2 \rarr \hat{y}_2$|$g_2 = 4$|$`\times \, \partial \hat{y}_2 / \partial W_{22} = x_2 = 2`$|8|

위의 내용을 한꺼번에 쓰면, <br>

$$
\frac{\partial L}{\partial W} = gx^T =

\begin{bmatrix}
2 \\
4
\end{bmatrix}

\begin{bmatrix}
1 & 2
\end{bmatrix}

=

\begin{bmatrix}
2 \cdot 1 & 2 \cdot 2 \\
4 \cdot 1 & 4 \cdot 2 
\end{bmatrix}

=

\begin{bmatrix}
2 & 4 \\
4 & 8 
\end{bmatrix}
$$

#### 📌 3단계: 앞 층으로 넘길 값 (규칙A + 규칙B)
이 층 앞에 또 층이 있다고 가정하면, $`x_1, x_2`$의 기울기를 넘겨줘야한다.<br>
그런데 그림을 보면 $x_1$도, $x_2$도 선이 2개씩 나가 있다.<br>
그래서 `규칙B(더하기)`가 필요하다<br>

까먹었을까봐 다시 초기값을 가져왔다.<br>
$$
x = 
\begin{bmatrix}
1 \\ 
2
\end{bmatrix}

, \,

W = 
\begin{bmatrix}
1 & 2 \\
0 & 1
\end{bmatrix}
$$

---

🛠️ **$x_1$ (선 2개: $W_{11}$, $W_{21}$)**<br>

|$x$|어느 선?|받은 값|x(곱하기) 국소미분값|기울기|
|---|---|---|---|---|
|$x_1$|$W_{11} \rarr \hat{y}_1$|$g_1 = 2$|$`\times \, \partial \hat{y}_1 / \partial x_1 = W_{11} = 1`$|2|
|$x_1$|$W_{21} \rarr \hat{y}_2$|$g_2 = 4$|$`\times \, \partial \hat{y}_2 / \partial x_1 = W_{21} = 0`$|0|

- 합: $`\partial L / \partial x_1 = 2 + 0 = 2`$

---

🛠️ **$x_2$ (선 2개: $W_{12}$, $W_{22}$)**<br>

|$x$|어느 선?|받은 값|x(곱하기) 국소미분값|기울기|
|---|---|---|---|---|
|$x_2$|$W_{12} \rarr \hat{y}_1$|$g_1 = 2$|$`\times \, \partial \hat{y}_1 / \partial x_2 = W_{12} = 2`$|4|
|$x_2$|$W_{22} \rarr \hat{y}_2$|$g_2 = 4$|$`\times \, \partial \hat{y}_2 / \partial x_2 = W_{22} = 1`$|4|

- 합: $`\partial L / \partial x_2 = 4 + 4 = 8`$

---

위에서 계산한 "곱하기 더하기"를 **모든 입력에 대해 한 번에 하는게 $W^T$(전치 행렬)곱**이다.<br>

$$
\frac{\partial L}{\partial x} = W^Tg =

\begin{bmatrix}
1 & 0 \\
2 & 1
\end{bmatrix}

\begin{bmatrix}
2 \\
4
\end{bmatrix}

=

\begin{bmatrix}
2 \\
8
\end{bmatrix}
$$

🤔 **왜 전치를 하는가??**<br>
forward에서 W는 "입력 &rarr; 출력" 방향으로 섞었다. <br>
backward는 "출력 &rarr; 입력" 방향으로 거꾸로 섞어야하니, 행과 열을 뒤집은 $W^T$를 사용한다.<br>
그리고 `행렬곱 안의 덧셈이 "여러 경로의 값을 더하는 것"을 자동으로 해준다.`

### 4️⃣ 업데이트
위에서 Backward(역전파)로 인해 경사하강법에 필요한 모든 가중치에 대한 편미분을 모은 행렬 gradient $\nabla L$을 구했다.<br>
학습률($\eta$)의 경우 우리가 파라미터로 넣어줘야하는 부분이기에 일단 $\eta = 0.01$ 로 업데이트 해보자<br>

$$
W_{new} = W - \eta \cdot \frac{\partial L}{\partial W}
$$

$$
W_{new} = 
\begin{bmatrix}
1 & 2 \\
0 & 1
\end{bmatrix}

- 0.01

\begin{bmatrix}
2 & 4 \\
4 & 8 
\end{bmatrix}

=

\begin{bmatrix}
0.98 & 1.96 \\
-0.04 & 0.92 
\end{bmatrix}
$$

업데이트 된 가중치($W_{new}$)를 이용해 `다시 forward를 진행`한다.<br>
1. 먼저 예측값 $\hat{y}$를 구한다.

$$
\hat{y} = W_{new} \cdot x
$$

$$
\hat{y} = 

\begin{bmatrix}
0.98 & 1.96 \\
-0.04 & 0.92 
\end{bmatrix}

\begin{bmatrix}
1 \\
2
\end{bmatrix}

= 

\begin{bmatrix}
0.98 + 3.92 \\
-0.04 + 1.84 
\end{bmatrix}

=

\begin{bmatrix}
4.9 \\
1.8
\end{bmatrix}
$$

2. 예측값과 정답의 오차를 구한다.<br>
$$
L = (\hat{y} - t)^2 = 0.9^2 + 3.24^2 = 4.05
$$

- 오차 값이 <mark>5 &rarr; 4.05로 감소</mark>한 것을 확인할 수 있다.


## 🔍 실습: Pytorch로 구현하는 Gradient Descent

### 🔍 Automatic Differentiation(자동미분): Pytorch의 backpropagation(역전파)<br>(각 Layer의 gradient에 대한 계산)

- PyTorch에는 미분을 자동으로 계산해 주는 엔진인 `torch.autograd`(자동 미분 엔진)가 내장(built-in)되어 있다.
    - 이 엔진 덕분에 Backpropagation(역전파)을 우리가 직접 계산하지 않아도 된다.

- `autograd`를 쓰면 모델의 weight(가중치), 즉 parameter(파라미터)마다 `Loss Gradient`(손실의 기울기, $\frac{\partial L}{\partial w}$)를 구할 수 있다.
    - Loss Gradient는 "이 weight를 조금 바꾸면 Loss(오차)가 얼마나 변하는가"를 나타내는 값이다.

- 동작 순서는 다음과 같다.
    1. **Forward(순전파)**: `PyTorch Module Class`(모델 클래스)의 `forward` 함수를 실행하면, 그 안의 연산(곱셈, 덧셈 등)들이 차례대로 수행된다.
    2. **Computational Graph(계산 그래프) 생성**: 연산이 수행될 때마다 PyTorch가 "어떤 값들로 어떤 연산을 했는지"를 기록해서 계산 그래프를 만든다.
        - 이때 각 연산 노드(Node, 마디)는 나중에 미분할 때 필요한 중간값도 함께 저장해 둔다.
    3. **Backward(역전파)**: `loss.backward()`를 호출하면, 만들어진 계산 그래프를 Loss에서부터 거꾸로 따라가며 각 weight의 Gradient(기울기)를 계산한다.
    4. 계산된 Gradient는 각 weight의 `.grad`에 저장되고, 이후 `optimizer.step()`(옵티마이저)이 이 값을 사용해 weight를 업데이트한다.

- 한 줄 요약: **forward를 하면 계산 그래프가 자동으로 만들어지고, backward를 하면 그 그래프를 거꾸로 따라가며 모든 weight의 기울기가 자동으로 계산된다.**

### 🔍 Computation Graph의 예시
다음과 같은 computational graph가 있다고 가정해보자.
- input = x
- parameter = W(가중치), b(편향)
- activation = tanh(하이퍼볼릭 탄젠트)
- loss function = MSE Loss (평균제곱 오차)


L = L(y_gt, y_pred)<br>
y_pred = activation(W @ x + b)<br>

```python
import torch

x = torch.rand(10)
y = torch.zeros(5)
W = torch.rand(10, 5, requires_grad=True)
b = torch.rand(5, requires_grad=True)
h = torch.matmul(x, W) + b
h = torch.tanh(h)
loss = torch.mean(torch.square(y-h))

print(x)
print(y)
print(W)
print(b)
print(h)
print(loss)
```

```plaintext
tensor([0.6990, 0.0061, 0.2549, 0.9512, 0.8602, 0.3278, 0.7571, 0.4544, 0.8727,
        0.0345])
tensor([0., 0., 0., 0., 0.])
tensor([[0.4562, 0.6964, 0.8582, 0.5752, 0.7611],
        [0.8372, 0.0503, 0.4223, 0.3877, 0.2717],
        [0.6819, 0.6097, 0.1837, 0.6362, 0.7408],
        [0.6965, 0.1818, 0.2477, 0.0812, 0.0484],
        [0.1685, 0.8804, 0.5604, 0.8499, 0.5292],
        [0.0821, 0.8329, 0.4819, 0.9797, 0.4251],
        [0.5173, 0.0479, 0.3855, 0.3878, 0.6665],
        [0.4665, 0.8203, 0.2514, 0.2516, 0.8015],
        [0.7389, 0.2188, 0.7785, 0.4154, 0.1702],
        [0.5717, 0.6358, 0.7800, 0.3674, 0.3449]], requires_grad=True)
tensor([0.4857, 0.1793, 0.8099, 0.7442, 0.8594], requires_grad=True)
tensor([0.9958, 0.9900, 0.9980, 0.9968, 0.9970], grad_fn=<TanhBackward0>)
tensor(0.9911, grad_fn=<MeanBackward0>)
```

### 🔍 Computing Gradients (기울기 계산하기)

- `output.backward()`(역전파 실행)를 호출하면, output(출력값, 보통 Loss)을 각 parameter(파라미터, weight)로 미분한 Gradient(기울기)를 PyTorch가 자동으로 계산해 준다.
    - 즉, $\frac{\partial\, \text{output}}{\partial w}$ 를 모든 weight에 대해 한 번에 구해준다.

- 계산된 기울기 $\frac{\partial\, \text{output}}{\partial\, \text{tensor}}$ 는 각 tensor(텐서)의 `.grad` 속성에 저장된다.
    - 예: `w1.grad`, `w2.grad`
    - 단, `requires_grad=True`(기울기 계산 필요)로 직접 만든 텐서(leaf tensor, 말단 텐서)에만 저장된다. 모델의 weight가 여기에 해당하고, 중간 계산값의 기울기는 저장되지 않고 버려진다.

- ⚠️ `.grad`는 덮어쓰기가 아니라 **누적(accumulate, 더하기)** 된다.
    - 이전에 `.backward()`를 실행해서 `.grad`에 기울기가 이미 들어 있다면, 다음 `.backward()`로 계산된 새 기울기는 기존 값에 **더해진다**.
    - 그래서 학습 루프에서는 매 스텝마다 `optimizer.zero_grad()`(기울기 0으로 초기화)를 먼저 호출해야 한다.

```python
w = torch.tensor(2.0, requires_grad=True)
print(w.grad)   # None

L = w * 3
L.backward()
print(w.grad)   # tensor(3.)  ← dL/dw = 3

L = w * 3
L.backward()
print(w.grad)   # tensor(6.)  ← 3 + 3, 누적됨!

w.grad.zero_()  # 초기화 (학습 루프에서는 optimizer.zero_grad())
print(w.grad)   # tensor(0.)
```

#### ⚠️ 참고사항
- pytorch에서 output.backward()를 괄호 안에 아무것도 없이(: gradient=None이 기본값) 호출하려면 `output이 숫자 하나(스칼라)여야 한다.` <br>
- Loss는 보통 mean이나 sum으로 숫자 하나로 만들기 때문에 문제가 없지만, 벡터에 바로 backward()를 부르면 "grad can be implicitly created only for scalar outputs" 에러가 난다.
- 물론 `Vector, Matrix 혹은 Tensor`에 대해서도 backward를 수행해줄 수 있지만 이때는 별도로, 각 `element들에 대한 gradient 옵션값을 명시`해주어야 한다.

### 🔍 Disabling Gradient Tracking (기울기 추적 끄기)

- PyTorch는 기본적으로(by default) forward(순전파)를 할 때, 나중에 backward(역전파)에서 쓸 중간값(intermediate values)들을 저장해 둔다.

- 왜 저장할까?
    - 계산 그래프(Computational Graph)에서 출력 쪽 끝(Loss)을 **Root(뿌리)**, 입력 쪽 끝(weight 등)을 **Leaf(잎)** 라고 부른다. (Pytorch 공식 튜토리얼 기준 참고)
    - 우리가 구하고 싶은 건 $\frac{\partial\, \text{Root}}{\partial\, \text{Leaf}}$, 즉 $\frac{\partial L}{\partial w}$ 이다.
    - 이를 위해 Root(Loss)에서 출발해 Leaf(weight)까지 거꾸로 따라가며 기울기를 계산하는데,
    - 이때 각 연산의 국소 미분(local gradient)을 계산하려면 forward 때의 값(각 layer(층)의 입력값, 출력값 등)이 필요하다.
    - 예: $\hat{y} = w \times h$ 에서 $\frac{\partial \hat{y}}{\partial w} = h$ 이므로, forward 때의 $h$ 값을 기억해 둬야 한다.

- 하지만 **inference(추론)** 또는 **evaluation(평가)** 단계에서는 `weight를 업데이트하지 않으므로 backward가 필요 없다.`
    - 따라서 중간값을 저장할 필요도, 기울기를 계산할 필요도 없다.
    - 그런데도 저장하면 **메모리 낭비 + 속도 저하**가 생긴다.

- 그래서 inference에서는 `torch.no_grad()`로 기울기 추적(Gradient Tracking)을 끈다.

```python
z = torch.matmul(x, W) + b
print(z.requires_grad)  # True

# torch.no_grad()
with torch.no_grad():
    z = torch.matmul(x, W) + b

print(z.requires_grad)  # False
```

### 🔍 To detach a tensor from computational graph (계산 그래프에서 텐서 떼어내기 / 기울기 계산 끄기)

- pre-trained(사전 학습된) 모델을 가져와 fine-tuning(미세 조정)할 때, 모든 layer(층)를 학습시키지 않고 일부만 학습시키고 싶을 때가 있다.
    - 예: 이미지 특징을 뽑는 앞부분(feature extractor, 특징 추출기)은 이미 잘 학습되어 있으니 그대로 두고, 뒤쪽 분류기(classifier)만 내 데이터에 맞게 학습
    - 이렇게 일부 weight를 학습되지 않게 고정하는 것을 **freeze(동결)** 라고 한다.

- **방법 1: `requires_grad = False` (weight를 freeze할 때 쓰는 일반적인 방법)**
    - freeze할 parameter(파라미터)의 기울기 추적을 꺼버린다.
    - 그러면 backward 때 이 weight의 기울기가 계산되지 않고, `.grad`도 비어 있으므로 업데이트되지 않는다.

```python
model = torchvision.models.resnet18(weights="DEFAULT")

# 1) 전체 weight freeze
for param in model.parameters():
    param.requires_grad = False

# 2) 마지막 층만 새로 교체 (새로 만든 층은 requires_grad=True가 기본값)
model.fc = torch.nn.Linear(512, 10)

# 3) 학습할 parameter만 optimizer에 전달
optimizer = torch.optim.SGD(model.fc.parameters(), lr=1e-2, momentum=0.9)
```

- **방법 2: `.detach()` (텐서를 계산 그래프에서 떼어낼 때)**
    - `.detach()`는 **같은 값을 가지지만 계산 그래프와 연결이 끊긴 새 텐서**를 돌려준다.
    - 이 텐서 뒤쪽에서 backward를 해도 기울기가 그 앞쪽으로 전달되지 않는다.
    - 그래서 feature extractor의 **출력**에 detach를 걸면, 기울기가 feature extractor까지 내려가지 않아 freeze와 비슷한 효과가 난다.

```python
features = feature_extractor(x).detach()  # 여기서 그래프 연결 끊김
pred = classifier(features)
loss = criterion(pred, y)
loss.backward()   # classifier만 기울기 계산됨
```

- 정리
    | 상황 | 쓰는 방법 |
    |---|---|
    | 모델의 특정 weight를 고정(freeze)하고 싶다 | `param.requires_grad = False` |
    | 특정 텐서(중간 출력값)에서 기울기 흐름을 끊고 싶다 | `tensor.detach()` |

- 한 줄 요약: **weight 고정은 `requires_grad = False`로, 중간 텐서에서 기울기 흐름을 끊는 건 `.detach()`로 한다.**