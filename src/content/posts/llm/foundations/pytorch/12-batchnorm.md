---
title: "Lesson 12 PyTorch-Batchnorm（批量归一化）"
description: "网络一深就训不动的原因：数据越传越小、梯度差了一百多倍；BatchNorm 用减均值除标准差把它拉回来，以及 gamma/beta、训练与推理两套做法、BatchNorm 与 LayerNorm 的区别。"
pubDate: 2026-12-17T00:12:17
category: "LLM"
tags: ["PyTorch", "BatchNorm", "学习笔记"]
cover: "/images/posts/llm-foundations.jpg"
draft: false
---

前面几课的网络都不深，最多三四个 `Linear`。这一课先看一个现象：**网络一深，训练就变得很难**。然后介绍一个常用的解决办法：`BatchNorm`。

用一句话说，`BatchNorm` 做的事是：**每一层把数据交给下一层之前，先把数据“减去均值、除以标准差”，让数据回到均值 0、大小相近的样子。**

这一课的数字都在同一台机器上真实运行过（PyTorch 2.15.0，CPU）。

## 1. 先看现象：网络一深，就训不动了

造一个 9 层的网络来拟合 `y = sin(x)`。同样的数据、同样的学习率，只比较加不加 `BatchNorm`：

```python
import torch
import torch.nn as nn


def make_model(use_bn, depth=8):
    """造一个全连接网络。use_bn 为 True 时，在每个隐藏层的 Linear 后面加一个 BatchNorm。"""
    layers = [nn.Linear(1, 32)]
    for _ in range(depth - 1):
        if use_bn:
            layers.append(nn.BatchNorm1d(32))
        layers += [nn.ReLU(), nn.Linear(32, 32)]
    layers += [nn.ReLU(), nn.Linear(32, 1)]
    return nn.Sequential(*layers)


X = torch.linspace(-3, 3, 200)[:, None]      # 200 个 x，范围 -3 到 3
Y = torch.sin(X)


def train(use_bn, lr=0.01, epochs=200):
    torch.manual_seed(0)
    model = make_model(use_bn)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    losses = []
    for _ in range(epochs):
        loss = nn.functional.mse_loss(model(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


for use_bn in (False, True):
    losses = train(use_bn)
    name = "加 BatchNorm" if use_bn else "不加 BatchNorm"
    print(f"{name}：第 10 轮 {losses[9]:.4f}，第 50 轮 {losses[49]:.4f}，第 200 轮 {losses[199]:.4f}")
```

```text
不加 BatchNorm：第 10 轮 0.5208，第 50 轮 0.5200，第 200 轮 0.4290
加 BatchNorm：第 10 轮 0.0755，第 50 轮 0.0005，第 200 轮 0.0000
```

不加 `BatchNorm` 时，loss 从第 10 轮起就停在 0.52 附近，训练 200 轮也只降到 0.43。加上之后，第 50 轮就已经降到 0.0005。

顺便算一个参照值。如果模型什么都不学，对所有的 `x` 都输出 `y` 的平均值，loss 是多少：

```python
mean_pred = torch.full_like(Y, Y.mean().item())
print(round(nn.functional.mse_loss(mean_pred, Y).item(), 4))
```

```text
0.5208
```

也就是说，不加 `BatchNorm` 的网络训练了 200 轮，只比“永远输出平均值”好一点点。

## 2. 找原因：数据越传越小

把不加 `BatchNorm` 的网络拿出来，**不训练**，只是把数据送进去，看每一层输出的大小。这里用标准差来衡量“大小”：标准差越大，说明这批数据越分散；标准差接近 0，说明它们几乎都是同一个数。

```python
def layer_std(use_bn):
    torch.manual_seed(0)
    model = make_model(use_bn)
    result = []
    with torch.no_grad():
        out = X
        for layer in model:
            out = layer(out)
            if isinstance(layer, nn.ReLU):
                result.append(round(out.std().item(), 3))
    return result


print("不加 BatchNorm，每一层的标准差：", layer_std(False))
print("加 BatchNorm，  每一层的标准差：", layer_std(True))
```

```text
不加 BatchNorm，每一层的标准差： [0.593, 0.261, 0.124, 0.061, 0.047, 0.068, 0.073, 0.072]
加 BatchNorm，  每一层的标准差： [0.558, 0.571, 0.561, 0.565, 0.567, 0.575, 0.592, 0.267]
```

不加 `BatchNorm` 时，数据每经过一层就缩小一些：0.59、0.26、0.12、0.06……到第 4 层以后只剩 0.05 左右，所有样本的输出几乎一样了。

加 `BatchNorm` 之后，每一层的标准差都保持在 0.56 左右，不会越传越小。

数据越传越小，训练用的梯度也会受影响。做一次 `backward()`，看每一层收到的梯度有多大：

```python
def layer_grad(use_bn):
    torch.manual_seed(0)
    model = make_model(use_bn)
    nn.functional.mse_loss(model(X), Y).backward()
    return [round(layer.weight.grad.norm().item(), 4)
            for layer in model if isinstance(layer, nn.Linear)]


print("不加 BatchNorm，每层 Linear 的梯度大小：", layer_grad(False))
print("加 BatchNorm，  每层 Linear 的梯度大小：", layer_grad(True))
```

```text
不加 BatchNorm，每层 Linear 的梯度大小： [0.0015, 0.0061, 0.006, 0.0064, 0.0054, 0.0067, 0.0266, 0.0924, 0.1875]
加 BatchNorm，  每层 Linear 的梯度大小： [0.0715, 1.5076, 1.5533, 1.4149, 1.1417, 0.7766, 0.6659, 0.8781, 0.7942]
```

不加时，第一层的梯度只有 0.0015，最后一层是 0.1875，相差一百多倍。第一层几乎收不到“该怎么改”的信息，所以训练了很久也没有起色。

这就是 `BatchNorm` 要解决的问题：**让数据在每一层之间传递时，大小保持稳定。**

## 3. BatchNorm 做了什么

它做的事情非常简单，只有两步：减去均值，再除以标准差。

用 4 个数来试：`1, 2, 3, 4`。

```python
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])      # 4 个样本，每个样本 1 个特征

mean = x.mean()
std = x.std(correction=0)                           # correction=0 表示除以 N，而不是 N-1
print("均值", mean.item(), "标准差", round(std.item(), 4))

y_manual = (x - mean) / std
print("手算结果：", [round(v, 6) for v in y_manual.flatten().tolist()])

bn = nn.BatchNorm1d(1)                              # 1 表示特征数
y = bn(x)
print("BatchNorm 的结果：", [round(v, 6) for v in y.flatten().tolist()])
```

```text
均值 2.5 标准差 1.118
手算结果： [-1.341641, -0.447214, 0.447214, 1.341641]
BatchNorm 的结果： [-1.341635, -0.447212, 0.447212, 1.341635]
```

两者几乎一样，只有小数点后第 6 位有一点差别。分步看这 4 个数的变化：

| 步骤 | 4 个数 | 说明 |
|---|---|---|
| 原始数据 | 1, 2, 3, 4 | 均值是 2.5 |
| 减去均值 2.5 | -1.5, -0.5, 0.5, 1.5 | 均值变成 0 |
| 除以标准差 1.118 | -1.342, -0.447, 0.447, 1.342 | 标准差变成 1 |

写成公式就是：

```text
y = (x - 均值) / sqrt(方差 + eps)
```

`eps` 是一个很小的数（默认 `0.00001`），用来防止方差为 0 时除以 0。

## 4. 两个可以学习的数：gamma 和 beta

如果只是把数据变成均值 0、标准差 1，有时候太死板：有的层可能就需要数据大一点，或者整体偏大一点。

所以 `BatchNorm` 在最后又加了两个步骤：乘一个数 `gamma`，再加一个数 `beta`。这两个数和 `Linear` 的权重一样，是**训练时自动学出来的**。

```python
bn = nn.BatchNorm1d(1)
print("gamma", bn.weight.item(), "beta", bn.bias.item())     # 一开始 gamma 是 1，beta 是 0

x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
print("默认：", [round(v, 4) for v in bn(x).flatten().tolist()])

with torch.no_grad():
    bn.weight.fill_(2.0)                                     # 把 gamma 改成 2
    bn.bias.fill_(10.0)                                      # 把 beta 改成 10

print("gamma=2, beta=10：", [round(v, 4) for v in bn(x).flatten().tolist()])
```

```text
gamma 1.0 beta 0.0
默认： [-1.3416, -0.4472, 0.4472, 1.3416]
gamma=2, beta=10： [7.3167, 9.1056, 10.8944, 12.6833]
```

第一行是 `-1.3416`，乘 2 加 10 之后是 `-1.3416 × 2 + 10 = 7.3167`，和第二行的第一个数一致。

`gamma` 负责把数据放大或缩小，`beta` 负责把数据整体平移。完整的公式是：

```text
y = gamma × (x - 均值) / sqrt(方差 + eps) + beta
```

用一张图回顾前四节：

![BatchNorm 做了什么、为什么要做、放在哪里](/images/posts/llm/pytorch/12-batchnorm-what.png)

- **左上**：第 3 节的手算过程。
- **右上**：第 2 节的每层标准差。灰色（不加）一层比一层矮，蓝色（加）每一层差不多高。
- **左下**：第 1 节的训练结果。灰色（不加）贴着红色的虚线，蓝色（加）很快降到了 0。
- **右下**：下一节要讲的放置位置。

## 5. 放在模型的哪里

通常的放法是：**每个隐藏层的 `Linear` 后面、`ReLU` 前面，放一个 `BatchNorm`。**

```python
model = nn.Sequential(
    nn.Linear(2, 32),
    nn.BatchNorm1d(32),          # 数字 32 = 前一层输出的特征数
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.BatchNorm1d(32),
    nn.ReLU(),
    nn.Linear(32, 3),             # 输出层，后面不加 BatchNorm
)

for name, p in model.named_parameters():
    print(name, tuple(p.shape))
```

```text
0.weight torch.Size([32, 2])
0.bias torch.Size([32])
1.weight torch.Size([32])
1.bias torch.Size([32])
3.weight torch.Size([32, 32])
3.bias torch.Size([32])
4.weight torch.Size([32])
4.bias torch.Size([32])
6.weight torch.Size([3, 32])
6.bias torch.Size([3])
```

三点说明：

- **`BatchNorm1d(32)` 的数字必须和前一层的输出对上。** 上面的网络里，`Linear(2, 32)` 输出 32 个特征，所以后面写 `BatchNorm1d(32)`。
- **`1.weight` 和 `1.bias` 就是第 4 节的 `gamma` 和 `beta`**，每个特征各有一对，所以形状是 `[32]`。
- **输出层后面不加。** 输出层要给出真正的预测值（比如第 7 课的 3 个类别的分数），如果也被拉回均值 0，预测就错了。

名字里的 `1d` 是指它处理的数据形状是 `(样本数, 特征数)`，也就是全连接层的输出。如果是卷积层的输出，形状是 `(样本数, 通道数, 高, 宽)`，那就要用 `BatchNorm2d`。

## 6. 训练和推理时，做法不一样

这里有一个容易踩坑的地方：`BatchNorm` 在训练和推理时，用的是**两套不同的做法**。

原因是：第 3 节里的均值和标准差，是用“一批数据”算出来的。可是推理的时候，可能只送进来 1 个样本。只有 1 个数，算不出标准差。

`BatchNorm` 的解决办法是：训练的时候，每来一批数据就现算一次均值和方差，同时把它们**记在一个“记事本”里**。推理的时候不算了，直接用记事本里的数。

![BatchNorm 的训练模式和推理模式](/images/posts/llm/pytorch/12-batchnorm-mode.png)

用代码看一下记事本里记了什么：

```python
torch.manual_seed(0)
bn = nn.BatchNorm1d(1)                      # 新建的模型默认是训练模式

for _ in range(100):                        # 模拟训练：送进去 100 批数据
    bn(torch.randn(4, 1) * 2 + 13)           # 每批 4 个数，大致在 13 上下

print("记事本里的均值：", round(bn.running_mean.item(), 4))
print("记事本里的方差：", round(bn.running_var.item(), 4))

bn.eval()                                   # 切换到推理模式
for v in [12.0, 13.0, 15.0]:
    print(v, "变成", round(bn(torch.tensor([[v]])).item(), 4))
```

```text
记事本里的均值： 13.1424
记事本里的方差： 5.3816
12.0 变成 -0.4925
13.0 变成 -0.0614
15.0 变成 0.8007
```

- 记事本里有两个数：`running_mean`（均值）和 `running_var`（方差）。训练时送进去的数据大致在 13 上下，记下来的均值就是 13.14。
- 切到 `eval()` 之后，只送 1 个样本也能算：`(12 - 13.14) / sqrt(5.38) ≈ -0.49`。

### 忘记写 `model.eval()` 会怎样

如果推理时模型还处在训练模式，`BatchNorm` 就会用“这一批数据”现算均值和标准差。这会带来两个问题。

**问题一：同一个样本，和不同的样本一起送进去，结果不一样。**

```python
bn.train()                                            # 忘了写 eval()
a = torch.tensor([[12.0], [13.0], [14.0], [15.0]])
b = torch.tensor([[12.0], [13.0], [14.0], [40.0]])     # 前 3 个样本一样，只多换了一个样本
print("样本 12 在第一批里：", round(bn(a)[0].item(), 4))
print("样本 12 在第二批里：", round(bn(b)[0].item(), 4))
```

```text
样本 12 在第一批里： -1.3416
样本 12 在第二批里： -0.6617
```

样本 `12`、`13`、`14` 都没变，只是把第 4 个样本从 `15` 换成 `40`，样本 `12` 的输出就从 `-1.34` 变成了 `-0.66`。因为训练模式下，均值是用整批数据算的，多了一个很大的 `40`，均值就被拉高了。

**问题二：一次只送 1 个样本，会直接报错。**

```python
bn(torch.tensor([[12.0]]))
```

```text
ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 1])
```

切换到 `eval()` 之后，这两个问题都不会出现。

所以推理前的固定写法是：

```python
model.eval()
with torch.no_grad():
    ...
```

这两行各管一件事：`model.eval()` 告诉 `BatchNorm`（和第 10 课的 `Dropout`）“现在是推理，换一套做法”；`torch.no_grad()` 表示“不用记录梯度，省内存”。

## 7. BatchNorm 和 LayerNorm

你可能还听过 `LayerNorm`。它和 `BatchNorm` 做的计算几乎一样，也是减均值、除以标准差，区别在于**用哪些数来算均值和标准差**。

把数据排成一个表格：每一行是一个样本，每一列是一个特征。

- `BatchNorm` **按列算**：同一列的 4 个数放在一起算。因为要用到多个样本，所以必须有一批数据才行。
- `LayerNorm` **按行算**：每一行自己的几个数算一次。因为只看单个样本，所以 1 个样本也能算。

```python
x = torch.tensor([[10.0, 20.0],
                  [12.0, 22.0]])           # 2 个样本，每个样本 2 个特征

print("BatchNorm：", [[round(v, 4) for v in row] for row in nn.BatchNorm1d(2)(x).tolist()])
print("LayerNorm： ", [[round(v, 4) for v in row] for row in nn.LayerNorm(2)(x).tolist()])
```

```text
BatchNorm： [[-1.0, -1.0], [1.0, 1.0]]
LayerNorm：  [[-1.0, 1.0], [-1.0, 1.0]]
```

- `BatchNorm` 的结果是 `[-1, -1]` 和 `[1, 1]`：第一列的 `10` 和 `12` 比较后是 `-1` 和 `1`，第二列的 `20` 和 `22` 比较后也是 `-1` 和 `1`。
- `LayerNorm` 的结果是 `[-1, 1]` 和 `[-1, 1]`：每一行里，第一个数比第二个数小，所以是 `-1` 和 `1`。

怎么选：

- **卷积网络**（处理图像）里常用 `BatchNorm`。
- **Transformer**（GPT 这类语言模型）里用的是 `LayerNorm`。因为语言模型推理时经常只有 1 个样本，而且每个样本的长度不一样，按列算不方便。

## 8. 常见坑

**坑 1：推理时忘了写 `model.eval()`**

第 6 节的两个问题都是它造成的。只要模型里有 `BatchNorm` 或 `Dropout`，推理前一定要写。

**坑 2：训练时 batch size 是 1**

训练模式下至少要有 2 个样本才能算标准差。如果数据集大小刚好让最后一批只剩 1 个样本，可以像第 6 课那样设置 `drop_last=True`。

**坑 3：`BatchNorm1d` 的数字写错**

数字必须等于前一层的输出特征数。写错了不会在创建模型时报错，而是在数据送进去时报错。

**坑 4：在输出层后面加了 `BatchNorm`**

输出层后面加了，预测值会被强行拉回均值 0。`BatchNorm` 只加在隐藏层。

**坑 5：`momentum` 和优化器的学习率搞混**

`nn.BatchNorm1d(32, momentum=0.1)` 里也有一个 `momentum`，它控制记事本每次更新多少，和 `SGD(momentum=0.9)` 里的那个不是一回事，一般不用改。

## 9. 本节练习

1. 把第 3 节的 4 个数改成 `10, 20, 30, 40`，先自己算出结果，再运行代码验证。想一想：为什么结果和 `1, 2, 3, 4` 一样？
2. 把第 5 节的 `BatchNorm1d(32)` 改成 `BatchNorm1d(16)`，运行一下，看看报错信息里提到了哪两个数字。
3. 在第 6 节里，把 `bn.eval()` 那一行删掉，再运行最后的三行 `print`，看看结果有什么变化。
4. 把第 1 节的网络从 9 层改成 3 层（`depth=2`），不加 `BatchNorm` 还能不能训练好？想一想这说明了什么。

## 下一课预告

**残差连接（Residual Connection）**：让数据“跳过”一层直接传到后面，和 `BatchNorm` 搭配使用，可以训练上百层的网络。
