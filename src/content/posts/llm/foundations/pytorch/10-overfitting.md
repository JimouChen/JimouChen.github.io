---
title: "Lesson 10 PyTorch-Overfitting（过拟合与正则化）"
description: "怎么判断模型是学会了规律还是背下了训练数据：训练集与验证集、欠拟合与过拟合的三个模型对比、早停，以及更多数据、权重衰减、Dropout 三条对策。"
pubDate: 2026-12-03T22:07:00
updatedDate: 2026-12-13
category: "LLM"
tags: ["PyTorch", "Overfitting", "学习笔记"]
cover: "/images/posts/llm-foundations.jpg"
draft: false
---

第 9 课留了一个尾巴："只保存最好的那份模型"，因为训练到最后一个 epoch 的模型不一定是最好的。这一课就把这件事讲清楚：模型什么时候是**学会了规律**，什么时候只是**把训练数据背了下来**，以及怎么对付后者。

## 1. 一个思想实验：背答案的学生

两个学生用同一套练习册备考，答案册也在他们手里。

- 学生 A 做题时总结出了"这类题先化简再代入"的套路。
- 学生 B 把每道题的答案都背了下来，练习册里的题全对。

模拟考（没见过的新题）成绩：

| | 练习册 | 模拟考 |
|---|---|---|
| 学生 A | 90 分 | 88 分 |
| 学生 B | 100 分 | 60 分 |

学生 B 的情况就是**过拟合**：训练数据上表现极好，新数据上表现很差。原因是我们给模型的训练数据里，**规律和噪声混在一起**：

```text
训练数据 = 真实规律 + 噪声
```

学生 B 把噪声也当成了规律去记。理想的模型只学规律、不学噪声，这件事叫**泛化**（generalization）。

模型"学没学会"，只能用**它没见过的数据**来判断。这就是为什么必须把数据分成两部分。

## 2. 训练集与验证集

- **训练集**：训练时用，模型通过它来调参数。
- **验证集**：训练时**不碰**，每个 epoch 结束后在它上面算一次 loss，用来判断模型学得怎么样。

造一份带噪声的数据。真实规律是 `y = sin(3x)`，每个点加上一个随机扰动：

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
n = 32
x = torch.rand(n, 1) * 2 - 1                    # 32 个点，范围 -1 到 1
y = torch.sin(3 * x) + 0.15 * torch.randn(n, 1)  # 真实规律 + 噪声

torch.manual_seed(123)
x_val = torch.rand(1000, 1) * 2 - 1
y_val = torch.sin(3 * x_val) + 0.15 * torch.randn(1000, 1)
```

训练集只有 32 个点（模拟"数据很少"的情况），验证集有 1000 个点，用来可靠地判断泛化能力。

这里训练集和验证集是分别生成的。如果手上只有一份数据，可以切分开：

```python
from torch.utils.data import TensorDataset, random_split

ds = TensorDataset(x, y)
train_set, val_set = random_split(ds, [26, 6], generator=torch.Generator().manual_seed(0))
print(len(train_set), len(val_set))             # 26 6
```

**先算一个基准数字。** 噪声是随机的，任何模型都不可能预测出噪声。一个"完美"的模型（输出恰好等于 `sin(3x)`）在验证集上的 MSE 是多少？

```python
print(((y_val - torch.sin(3 * x_val)) ** 2).mean())     # tensor(0.0229)
```

约等于 `0.15² = 0.0225`（噪声标准差的平方）。这个数是**验证 loss 的下限**：

- 验证 loss 接近 0.0225：模型学到了规律，剩下的误差全是噪声，已经到头了。
- 验证 loss 远大于 0.0225：模型没学到位（欠拟合），或者学了噪声（过拟合）。

**为什么用验证集来算这个数？** 下限来自噪声，和用哪个集合算无关。换成训练集来算，结果是同一个量级，只是训练集只有 32 个点，量出来不够准：

```python
print(((y - torch.sin(3 * x)) ** 2).mean())               # tensor(0.0265)
print(((y_val - torch.sin(3 * x_val)) ** 2).mean())       # tensor(0.0229)
```

验证集有 1000 个点，量出来的 0.0229 更接近真实的 `0.15²`。

但这个数在两个集合上的**含义不同**，原因是模型见过训练集、没见过验证集：

- **在验证集上，它是真正的下限。** 模型没法背没见过的点，只能靠学到的规律预测，所以 val loss 最低只能到 0.0225 附近，降不到更低。
- **在训练集上，它是一条分界线。** 模型可以专门去拟合这 32 个点，把噪声也记住，让 train loss 降到 0.0225 以下。第 3 节的大网络 train loss 是 0.0045，就是这样做到的。

```text
train loss < 0.0225  →  连噪声都拟合了 → 过拟合
val loss  ≈ 0.0225  →  误差里只剩噪声 → 学得刚好
val loss  > 0.0225  →  规律还没学到位 → 欠拟合
```

所以同一个数字 0.0225，在训练集上用来判断"有没有学多"，在验证集上用来判断"有没有学够"。

## 3. 欠拟合与过拟合：三个模型对比

写两个工具函数，后面反复用：

```python
def build(width, depth):
    """全连接网络：1 个输入 → depth 层（每层 width 个神经元）→ 1 个输出"""
    layers = [nn.Linear(1, width), nn.ReLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.ReLU()]
    layers += [nn.Linear(width, 1)]
    return nn.Sequential(*layers)

def train(model, epochs=2000, **opt_kwargs):
    opt = torch.optim.Adam(model.parameters(), lr=0.01, **opt_kwargs)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        train_loss = loss_fn(model(x), y).item()
        val_loss = loss_fn(model(x_val), y_val).item()
    return train_loss, val_loss
```

三个模型，从小到大：

```python
for name, make in [
    ("直线模型", lambda: nn.Linear(1, 1)),      # lambda 是一个临时函数，调用它才建模型
    ("小网络 4×1", lambda: build(4, 1)),
    ("大网络 256×3", lambda: build(256, 3)),
]:
    torch.manual_seed(0)                        # 先设种子，再建模型
    model = make()
    train_loss, val_loss = train(model)
    params = sum(p.numel() for p in model.parameters())
    print(f"{name}（{params} 个参数）: train = {train_loss:.4f}, val = {val_loss:.4f}")
```

```text
直线模型（2 个参数）: train = 0.1916, val = 0.1928
小网络 4×1（13 个参数）: train = 0.0346, val = 0.0539
大网络 256×3（132353 个参数）: train = 0.0045, val = 0.0669
```

三个模型对应三种状态：

| 模型 | train | val | 和下限 0.0225 比 | 状态 |
|---|---|---|---|---|
| 直线模型 | 0.1916 | 0.1928 | 两个都远大于下限 | **欠拟合** |
| 小网络 | 0.0346 | 0.0539 | 两个都高于下限 | **欠拟合** |
| 大网络 | **0.0045** | 0.0669 | train **低于**下限，val 是下限的 3 倍 | **过拟合** |

判断方法有两个：

1. **看 train loss 有没有低于下限。** 大网络的 train loss 是 0.0045，比"完美模型"的 0.0225 还低。它不可能比完美模型更懂规律，唯一解释是它把噪声也拟合了，也就是背答案。
2. **看 train 和 val 的差距。** 大网络 train 0.0045、val 0.0669，差了 15 倍：在见过的数据上表现好，在没见过的数据上差得多。

而直线模型的 train 和 val 几乎一样（0.19 都很差），这是欠拟合的特征：**不是只对训练数据有效，而是对什么都不行**。

```text
欠拟合：train 高，val 也高            → 模型太简单，或训练时间不够
刚好：  train 接近下限，val 接近下限
过拟合：train 很低（低于下限），val 高 → 模型把噪声也学了
```

值得注意的是最后两行：只有 13 个参数的小网络，val loss（0.0539）反而比 13 万个参数的大网络（0.0669）更低。**参数更多不等于模型更好**。数据只有 32 个点时，模型越强越容易去记噪声。

## 4. 过拟合是随训练逐渐加重的

同一个大网络，看它的 train loss 和 val loss 随 epoch 怎么变化：

```python
import copy

torch.manual_seed(0)
model = build(256, 3)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

best_val = float("inf")
best_epoch = 0
best_state = None

for epoch in range(1, 2001):
    model.train()
    loss = loss_fn(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

    model.eval()                               # 验证前切到推理模式
    with torch.no_grad():
        val_loss = loss_fn(model(x_val), y_val).item()

    if val_loss < best_val:                    # 第 9 课：只保存最好的
        best_val, best_epoch = val_loss, epoch
        best_state = copy.deepcopy(model.state_dict())

    if epoch in (100, 200, 500, 1000, 2000):
        with torch.no_grad():
            train_loss = loss_fn(model(x), y).item()
        print(f"epoch {epoch:4d}, train = {train_loss:.4f}, val = {val_loss:.4f}")

print(f"最好的 val = {best_val:.4f}，出现在第 {best_epoch} 个 epoch")
```

```text
epoch  100, train = 0.0202, val = 0.0358
epoch  200, train = 0.0181, val = 0.0317
epoch  500, train = 0.0190, val = 0.0507
epoch 1000, train = 0.0113, val = 0.0538
epoch 2000, train = 0.0045, val = 0.0669
最好的 val = 0.0304，出现在第 229 个 epoch
```

- **train loss 一路下降**：0.0202 → 0.0045，中途就跌破了下限 0.0225。模型对训练数据越来越"熟"，熟到把噪声也记住了。
- **val loss 先降后升**：最低 0.0304（第 229 个 epoch），之后一路回升到 0.0669，是最低值的两倍多。

两条曲线从第 229 个 epoch 前后开始往相反方向走，这就是过拟合的信号。同一个模型，训练 229 个 epoch 时是好的，训练 2000 个 epoch 反而变差了。

所以训练**不是越久越好**。训练到 val loss 开始回升时就停下，叫**早停**（early stopping）。即使不真的停，也应该像上面这样记住最好的那一版参数。

## 5. 对付过拟合：三条路

过拟合的本质是"模型有能力把 32 个点全记住"。解法只有三类：给更多数据、限制模型、让训练更难记。

![对付过拟合的三种方法](/images/posts/llm/pytorch/10-overfitting-methods.png)

上图把三种方法放在一起对比，分上下两排看：

- **上排是效果**。四张图都是同一个数据集，最左边是过拟合的模型，右边三张是分别用了三种方法之后的模型。灰色细线是过拟合时拟合出来的曲线，它为了穿过每一个带噪声的点而上下剧烈摆动；彩色粗线是用了对应方法之后的曲线，更贴近黑色的真实规律。每张图标题下的 val loss 就是它们的差距：过拟合时是 0.0669，更多数据之后降到 0.0230。
- **下排是原理**。最左边解释了为什么说它过拟合：train loss 比下限 0.0225 还低，说明它连噪声都背下来了。右边三张分别说明三种方法具体做了什么。

下面逐个讲解。

### 方法 1：更多数据

背 32 个答案容易，背 2000 个就难了。数据越多，噪声越难被当成规律，因为规律在每个点里都重复出现，而噪声各不相同。

```python
x_small, y_small = x, y                       # 先把 32 个点的训练集存起来

for n in [200, 2000]:
    torch.manual_seed(0)
    x_big = torch.rand(n, 1) * 2 - 1
    y_big = torch.sin(3 * x_big) + 0.15 * torch.randn(n, 1)

    torch.manual_seed(0)
    model = build(256, 3)
    x, y = x_big, y_big                       # 让 train() 暂时用新数据
    train_loss, val_loss = train(model)
    print(f"训练集 {n:4d} 个点: train = {train_loss:.4f}, val = {val_loss:.4f}")

x, y = x_small, y_small                       # 换回 32 个点，后面的实验继续用它
```

```text
训练集  200 个点: train = 0.0225, val = 0.0247
训练集 2000 个点: train = 0.0206, val = 0.0230
```

对照 32 个点时的结果（train 0.0045，val 0.0669）：

| 训练集大小 | train | val | 说明 |
|---|---|---|---|
| 32 | 0.0045 | 0.0669 | 背下来了 |
| 200 | 0.0225 | 0.0247 | 背不动了，train 回到下限附近 |
| 2000 | 0.0206 | 0.0230 | 接近完美模型（0.0229） |

数据够了，同一个模型、同样的训练方式，过拟合就自己消失了。**更多数据通常是最有效的办法**，只是现实中数据往往很难拿到。

### 方法 2：权重衰减

过拟合的模型往往有一个特点：权重数值很大。输出对输入的一点点变化非常敏感，所以才能在训练点之间剧烈地上下摆动。

**权重衰减**（weight decay）的做法是：每次更新参数时，额外把权重往 0 的方向拉一点。相当于告诉模型"别把权重搞太大，别对输入那么敏感"。使用时只需要给优化器加一个参数：

```python
for wd in [0.0, 0.0001, 0.001, 0.01, 0.1]:
    torch.manual_seed(0)
    model = build(256, 3)
    train_loss, val_loss = train(model, weight_decay=wd)

    with torch.no_grad():
        size = sum((p ** 2).sum().item() for p in model.parameters())
    print(f"weight_decay = {wd:<6} train = {train_loss:.4f}, val = {val_loss:.4f}, 权重平方和 = {size:7.2f}")
```

```text
weight_decay = 0.0    train = 0.0045, val = 0.0669, 权重平方和 = 909.64
weight_decay = 0.0001 train = 0.0113, val = 0.0450, 权重平方和 = 119.52
weight_decay = 0.001  train = 0.0178, val = 0.0321, 权重平方和 =  20.13
weight_decay = 0.01   train = 0.0261, val = 0.0369, 权重平方和 =  11.59
weight_decay = 0.1    train = 0.1323, val = 0.1501, 权重平方和 =   4.82
```

从上往下看：

- **权重确实被压小了**：从 910 降到 5。
- **train loss 一路升高**：模型越来越记不住训练数据，这正是权重衰减想要的效果。
- **val loss 先变好再变差**：`0.001` 时最好（0.0321，比不加的 0.0669 低了一半），再大就回升。
- **`0.1` 时变成了欠拟合**：权重被压得太小，模型学不动了，train 和 val 一起变差（0.13 和 0.15），回到了第 3 节直线模型那种状态。

这类"限制模型、让它别死记硬背"的手段统称**正则化**（regularization）。这张表说明正则化的力度要适中，而且**力度多大合适没有公式，只能靠验证集试出来**。

### 方法 3：Dropout

`Dropout` 在训练时随机把一部分神经元的输出置为 0：

```python
torch.manual_seed(0)
drop = nn.Dropout(0.5)                         # 每个数有 50% 的概率被丢弃
t = torch.ones(1, 8)

print(drop(t))                                 # 训练模式
print(t)                                       # 原来的张量没被改
drop.eval()
print(drop(t))                                 # 推理模式
```

```text
tensor([[0., 0., 2., 0., 0., 0., 2., 2.]])
tensor([[1., 1., 1., 1., 1., 1., 1., 1.]])
tensor([[1., 1., 1., 1., 1., 1., 1., 1.]])
```

三个细节：

1. **训练时随机丢弃**：8 个 1 变成了一半 0。
2. **留下的数被放大**：`1 / (1 - 0.5) = 2` 倍，保证这一层的总大小不变。
3. **推理时不丢弃**：`eval()` 之后原样输出。第 9 课说"推理前一定要 `eval()`"，就是为了这个。

每个 batch 被丢掉的神经元都不一样，模型没法依赖某几个特定的神经元，相当于每次都在训练一个不同的"残缺版"网络。这让死记硬背变得困难。

在网络里每一层后面加一个 Dropout 再试：

```python
for p in [0.0, 0.1, 0.3, 0.5]:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(1, 256), nn.ReLU(), nn.Dropout(p),
        nn.Linear(256, 256), nn.ReLU(), nn.Dropout(p),
        nn.Linear(256, 256), nn.ReLU(), nn.Dropout(p),
        nn.Linear(256, 1),
    )
    train_loss, val_loss = train(model)
    print(f"Dropout p = {p}: train = {train_loss:.4f}, val = {val_loss:.4f}")
```

```text
Dropout p = 0.0: train = 0.0045, val = 0.0669
Dropout p = 0.1: train = 0.0134, val = 0.0444
Dropout p = 0.3: train = 0.0261, val = 0.0559
Dropout p = 0.5: train = 0.0358, val = 0.0678
```

- `p = 0.0` 就是第 3 节的大网络，结果完全一样（0.0045 / 0.0669），说明 `p = 0` 的 Dropout 等于没加。
- **`p = 0.1` 时 val loss 最低**（0.0444），比不加 Dropout 好。这时的 train loss 是 0.0134，模型记不住那么多噪声了。
- **`p` 再大，val loss 又回升**：丢弃得太多，模型连规律都学不好了。

Dropout 和权重衰减的结论一模一样：**适中有帮助，过强就变成欠拟合**。而且这里最好的是 `p = 0.1`，换一份数据或换个模型，最好的值可能就不同了。所以每种正则化都要用自己的验证集试过才算数。

## 6. 还需要测试集吗

这一课用验证集来比较模型、挑选 `weight_decay` 的大小。但每比较一次，就等于把验证集的信息"泄露"给了自己一分：最后选出来的配置，是**在这一份验证集上**最好的，换一份没见过的数据未必最好。

数据充足时，会再留出第三份**测试集**，全程不碰，所有决定都做完之后只用它评估一次：

| 数据集 | 用途 | 用几次 |
|---|---|---|
| 训练集 | 调参数（`loss.backward()` + `opt.step()`） | 每个 batch |
| 验证集 | 调超参数（模型大小、`weight_decay`、训练多少个 epoch） | 每个 epoch |
| 测试集 | 最后报告成绩 | 最后一次 |

数据很少（比如只有 32 个点）时分不起三份，可以省掉测试集，但要清楚验证集上的分数偏乐观。

## 7. 和大模型的关联

- 大模型训练用的 `AdamW`，就是 Adam 加上权重衰减，这一课的 `weight_decay` 参数直接对应。
- Transformer 里也有 Dropout（注意力上的、残差之间的），GPT 的配置里的 `dropout` 就是它。
- 预训练大模型时很少用早停，因为预训练的目标是把数据学完，而且验证 loss 一般一直在降。微调时早停很常见。
- 微调大模型时最容易过拟合：可训练的参数很多，标注数据往往只有几千条。所以微调要设较小的学习率、较少的 epoch，并盯着验证 loss。

## 8. 常见坑

**坑 1：只用训练 loss 判断模型好坏**

train loss 很低不代表模型好，可能只是在背答案。每次训练都同时打印 train 和 val。

**坑 2：验证时忘了 `model.eval()`**

模型里有 `Dropout` 或 `BatchNorm` 时，验证前不切到推理模式，val loss 会偏高且每次不同。固定写法：

```python
model.eval()
with torch.no_grad():
    val_loss = loss_fn(model(x_val), y_val)
```

**坑 3：数据泄漏**

验证集里混进了训练数据，或者用全部数据先算了均值、标准差再切分。这样 val loss 会好得不可信。切分要在任何处理**之前**做，验证集只能用来算 loss。

**坑 4：用测试集调参**

反复在测试集上试不同配置，测试集就变成了另一份验证集，报出来的成绩偏乐观。

**坑 5：验证集太小**

一开始我用 8 个点做验证集，同一个模型的 val loss 在 0.030 到 0.041 之间来回跳，根本看不出规律。验证集太小，loss 里噪声的比重就大。数据够的话，验证集至少留几百个点。

**坑 6：正则化用得太猛**

`weight_decay = 0.1` 让模型直接欠拟合（第 5 节）。正则化是把"过拟合"往"刚好"的方向拉，拉过头就是"欠拟合"。

## 9. 本节练习

1. 把第 3 节的数据噪声从 `0.15` 改成 `0.5`，重新跑三个模型。先算出新的 loss 下限，再看大网络的 train loss 有没有低于它。
2. 把 `build(256, 3)` 改成 `build(1024, 4)`，看 train 和 val 的差距是否变大。
3. 在第 5 节的权重衰减实验里，再试 `0.0003`、`0.0005`、`0.002`、`0.005` 四个值，看有没有比 `0.001` 更好的。
4. 把第 4 节的训练集换成 2000 个点，看 val loss 还会不会先降后升。
5. 思考题：第 5 节里把训练集加到 2000 个点之后，train loss 是 0.0206，没有低于下限。这说明模型记下噪声了吗？如果继续训练 10000 个 epoch，你觉得 train loss 会怎么变？

## 下一课预告

**优化器与学习率**——`SGD` 和 `Adam` 有什么区别，学习率为什么是最重要的超参数，以及学习率调度器（`lr_scheduler`）怎么让训练后期更稳定。
