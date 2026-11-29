---
title: "Lesson 7 PyTorch-Loss-Classification（损失函数与分类任务）"
description: "分类任务要换什么、CrossEntropyLoss 到底算了什么：从 softmax、交叉熵到梯度，再到三分类螺旋线实战。"
pubDate: 2026-11-29T21:57:00
updatedDate: 2026-11-29
category: "LLM"
tags: ["PyTorch", "CrossEntropy", "学习笔记"]
cover: "/images/posts/llm-foundations.jpg"
draft: false
---

前几课一直在做**回归**：输入一个数，输出一个数，用 MSE 衡量差多少。但真实任务里更多是**分类**：这张图是猫还是狗？这封邮件是不是垃圾邮件？下一个字是"的"还是"地"？这一课讲清分类任务要换什么、`CrossEntropyLoss` 到底算了什么。

## 1. 回归 vs 分类：要换的不只是输出

| | 回归 | 分类 |
|---|---|---|
| 问的是什么 | "是多少？" | "是哪一类？" |
| 输出 | 连续数值 | 类别编号（0, 1, 2 ...） |
| 输出层 | 1 个（或几个）神经元，无约束 | **C 个神经元**（C = 类别数） |
| 标签类型 | 小数 | 整数 |
| 损失函数 | `MSELoss` | `CrossEntropyLoss` |
| 怎么评价 | loss 越小越好 | loss + **准确率** |
| 例子 | 房价、拟合 sin | 图片分类、垃圾邮件、下一个 token |

假设要做 3 分类（猫 / 狗 / 鸟），网络最后一层先输出 3 个数：

```python
import torch

logits = torch.tensor([2.0, 1.0, 0.1])
#          猫    狗    鸟
print(logits)      # tensor([2.0000, 1.0000, 0.1000])
```

这 3 个数叫 **logits**（分数）。它们可正可负、加起来也不等于 1，还不是概率。从分数到概率，中间差一个 softmax。

## 2. softmax：把分数变成概率

softmax 做两件事：**取指数（放大差距）** 和 **归一化（加起来等于 1）**。

```text
softmax(z)_i = exp(z_i) / Σ_j exp(z_j)
```

这个公式里带下标的 `i` 和 `j` 容易看晕，换成大白话：

```text
某个类别的概率 = exp(这个类别的分数) ÷ exp(所有类别分数) 的总和
                                      └──────── 分母对每个类别都是同一个数 ────────┘
```

用下面的例子（猫 = 2.0，狗 = 1.0，鸟 = 0.1）把公式完全展开。

**第 1 步：取指数**——对 3 个分数各算一次 e 的幂（e ≈ 2.718）：

```text
exp(2.0) = e²·⁰    = 2.718 × 2.718             ≈ 7.389
exp(1.0) = e¹·⁰    = 2.718                     ≈ 2.718
exp(0.1) = e⁰·¹                                ≈ 1.105
```

**第 2 步：求分母**——把 3 个结果加起来，得到一个共同的"总数"：

```text
Σ = exp(z_猫) + exp(z_狗) + exp(z_鸟) = 7.389 + 2.718 + 1.105 = 11.212
```

**第 3 步：归一化**——每个类别都除以这同一个总数，算出自己占的比例：

```text
猫:  P(猫) = exp(z_猫) / Σ = 7.389 / 11.212 = 0.659    ← 占 65.9%
狗:  P(狗) = exp(z_狗) / Σ = 2.718 / 11.212 = 0.242    ← 占 24.2%
鸟:  P(鸟) = exp(z_鸟) / Σ = 1.105 / 11.212 = 0.099    ← 占  9.9%

检验: 0.659 + 0.242 + 0.099 = 1.000
```

对照公式看：下标 `i` 就是"当前算的是哪个类别"（猫、狗、鸟各算一次），下标 `j` 是"分母里遍历的所有类别"。三行的分母完全相同，只有分子在变。

为什么取指数能"放大差距"？看原始分数，猫是 2.0、狗是 1.0，猫只是狗的 2 倍；取指数后变成 7.389 对 2.718，差距拉到约 2.7 倍。分数差得越多，指数拉开的倍数越大——所以 softmax 会让领先的类别更突出。

把三步的结果汇总：

| 类别 | 分数 z | exp(z) | 概率 |
|---|---|---|---|
| 猫 | 2.0 | 7.389 | **0.659** |
| 狗 | 1.0 | 2.719 | 0.242 |
| 鸟 | 0.1 | 1.105 | 0.099 |
| 合计 | — | 11.212 | 1.000 |

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.1])

probs = F.softmax(logits, dim=0)
print(probs)                          # tensor([0.6590, 0.2424, 0.0986])
print(probs.sum())                    # tensor(1.0000)
```

两个性质：

- **只看相对差**：所有分数同时加 100，概率不变（`F.softmax(logits + 100, dim=0)` 输出一模一样）。所以 logits 的绝对大小没意义，类别之间的差距才有意义。
- **不改变大小顺序**：分数最大的类别，softmax 之后概率仍然最大。所以"预测哪一类"只看 argmax，和 softmax 无关。

> 单个样本用 `dim=0`；batch 形状 `(N, C)` 时必须用 **`dim=1`**（沿类别维归一化）。

### argmax 是什么？

`argmax` 是"最大值在哪个位置"：它返回的是**下标**，不是最大值本身。

```python
print(logits.max())        # tensor(2.0)   ← 最大的分数是多少
print(logits.argmax())     # tensor(0)     ← 最大的分数在第几个位置
```

三个分数里 2.0 最大，它排在第 0 个位置，所以 `argmax()` 返回 0，也就是"猫"这个类别的编号。**分类任务的预测就是它**：模型输出 C 个分数，分数最大的那个位置就是预测的类别。

`dim=1` 的意思：batch 数据的形状是 `(32, 3)`，即 32 个样本、每个 3 个类别分数。`argmax(dim=1)` 表示"沿类别这一维找最大值"，每一行各自找，返回 32 个下标：

```text
logits (32, 3)                     argmax(dim=1) → (32,)
[[ 2.0,  1.0,  0.1],   ← 猫最大 → 0    [0,
 [ 0.5,  2.5, -1.0],   ← 狗最大 → 1     1,
 ...                                  ...
 [-1.0,  0.0,  3.0]]   ← 鸟最大 → 2     2]
```

记忆方法：`dim` 写哪一维，结果里哪一维就被压掉。`(32, 3)` 对 `dim=1` 取 argmax，3 没了，剩 `(32,)`——正好能和标签 `(32,)` 逐个比较。

和 softmax 的关系：softmax 只是把分数换成概率，不改变大小顺序，所以 `logits.argmax()` 和 `probs.argmax()` 结果完全一样。这就是上面那句"预测哪一类只看 argmax，和 softmax 无关"的意思：想预测，不需要 softmax，直接对分数取 argmax 就行。

## 3. CrossEntropyLoss：它到底算了什么

分类的损失回答一个问题：**模型给正确类别的概率有多大？** 越大 loss 越小。

```text
CrossEntropy = -ln( 正确类别的概率 )
```

概率越接近 1，loss 越接近 0；概率越接近 0，loss 趋向无穷。

```python
import torch.nn as nn

label = torch.tensor([0])                 # 正确答案是"猫"

# 官方一行
print(F.cross_entropy(logits, label))     # tensor(0.4170)

# 手动三步
probs = F.softmax(logits, dim=0)          # ① 分数 → 概率
print(probs)                              # tensor([0.6590, 0.2424, 0.0986])
print(-torch.log(probs[label]))           # ② 取正确类别的概率 ③ 取负对数
# tensor([0.4170])
```

如果正确答案是狗：loss = -ln(0.2424) = 1.4170；是鸟：2.3170。同一个输出，标签不同，loss 完全不同——**loss 衡量的是"模型和标签的匹配程度"**。

### 内部实现：log_softmax + NLL

`CrossEntropyLoss` 内部不是先算 softmax 再取 log，而是直接算 **log_softmax**：

```python
print(F.log_softmax(logits, dim=0))
# tensor([-0.4170, -1.4170, -2.3170])
```

注意：log_softmax 的每个值**正好就是"把该类别当标签时的 loss 取负"**。所以交叉熵可以一步得到：

```text
loss = - log_softmax(z)[label]
```

老代码里常见的等价写法：

```python
log_probs = F.log_softmax(logits, dim=0)            # (3,)
print(nn.NLLLoss()(log_probs.unsqueeze(0), label))  # tensor(0.4170)，和 CrossEntropyLoss 一样
```

`NLLLoss`（负对数似然）只做最后一步"取正确类别的值取负"，所以要先给它 log 概率，并且摆成 `(1, 3)` 的 batch 形状。现在一律用 `CrossEntropyLoss`，一行就够了。

### batch 怎么算

真实训练一次算一批，`CrossEntropyLoss` 会对 batch 内的样本**取平均**：

```python
logits = torch.tensor([
    [ 2.0,  1.0,  0.1],   # 样本 1
    [ 0.5,  2.5, -1.0],   # 样本 2
    [-1.0,  0.0,  3.0],   # 样本 3
    [ 1.0,  2.0,  0.0],   # 样本 4：模型最看好类别 1，但答案是 0
])
labels = torch.tensor([0, 1, 2, 0])       # 整数下标，不是 one-hot

loss_fn = nn.CrossEntropyLoss()
print(loss_fn(logits, labels))            # tensor(0.5109)

# 想看每个样本各自的 loss
print(F.cross_entropy(logits, labels, reduction="none"))
# tensor([0.4170, 0.1532, 0.0659, 1.4076])
```

四个数一平均：(0.4170 + 0.1532 + 0.0659 + 1.4076) / 4 = 0.5109。样本 4 答错了，它一个就贡献了整个 loss 的 70%。

整个流程画出来是这样：

![CrossEntropyLoss 的 batch 计算流程](/images/posts/llm/pytorch/07-crossentropy-batch.png)

从左到右分三步：

1. **softmax**：`logits` 的每一行是一个样本，各自变成概率，每行加起来等于 1。
2. **取标签指向的格子**：第 1 行标签是 0，就取第 0 格（0.6590）；第 2 行标签是 1，就取第 1 格……然后对取出来的数算 `-ln`，这一行其余格子的概率不参与计算。
3. **求平均**：4 个 loss 取平均，得到一个标量，`backward()` 就从这个数出发反向传播。

红色那一行是答错的样本 4：模型最看好类别 1（0.6652），但答案是类别 0（只有 0.2447），所以它的 loss 最大，一个就占了总 loss 的 69%。右边的红色条形长度和 loss 成正比，能直观看到这一个样本"拖累"了整个 batch。

三个形状约定：

```text
logits   (N, C)   N 个样本，每个 C 个类别分数
labels   (N,)     每个样本一个整数，范围 0 ~ C-1，dtype 必须是 torch.int64
loss     标量     batch 内的平均
```

### 换个角度：梯度长什么样？

接上第 3 课的 autograd，看看交叉熵对 logits 的梯度：

```python
z = logits[:1].clone().requires_grad_()   # 取第 1 个样本，保持 (1, 3) 的 batch 形状
F.cross_entropy(z, labels[:1]).backward()
print(z.grad)                             # tensor([[-0.3410,  0.2424,  0.0986]])
```

规律非常干净：**梯度 = 概率 − one-hot 标签**。

**one-hot 是什么？**——把类别编号变成"只有一个 1、其余全是 0"的向量。3 个类别时，编号 0 是 `[1, 0, 0]`，编号 1 是 `[0, 1, 0]`，编号 2 是 `[0, 0, 1]`。名字里的 one-hot 就是"只有一位是热的"。

```python
print(F.one_hot(labels, num_classes=3))
# tensor([[1, 0, 0],      ← 标签 0
#         [0, 1, 0],      ← 标签 1
#         [0, 0, 1],      ← 标签 2
#         [1, 0, 0]])     ← 标签 0
```

PyTorch 默认直接用整数编号当标签（省空间），所以 `CrossEntropyLoss` 内部会先把它换成 one-hot 再计算。画出来看：

![交叉熵对 logits 的梯度 = 概率 - one-hot 标签](/images/posts/llm/pytorch/07-gradient.png)

逐行看：

- **类别 0（正确答案）**：模型给了 0.659，但目标是 1，还差 0.341，所以梯度是 **−0.341**（负数）。更新时减去负数，等于把这一格的分数往上推。
- **类别 1、2（错误答案）**：目标是 0，模型多给了多少，梯度就是多少，所以是 **正数**，把这两个分数往下压。
- **三个梯度加起来是 0**：推高和压低的力度正好抵消，softmax 的"概率总和 = 1"在更新后依然成立。

最左边绿色条向左、红色条向右，长度就是梯度的大小：模型越自信答对（概率越接近 1），绿色的条越短，梯度越接近 0——这正是损失函数该有的样子。

> 别和 `argmax` 混了：`argmax` 是"预测结果"的下标，one-hot 是"正确答案"的一种写法，两者都是长度为 C 的向量里的一个位置。

## 4. 为什么最后一层不要加 Softmax

既然分类要概率，为什么不直接在模型最后加一层 `nn.Softmax`？因为 **`CrossEntropyLoss` 自己就会做 softmax**。再加一层就是做了两次。

```python
z = torch.tensor([[10.0, 0.0, 0.0]])      # 模型非常确定是类别 0
label = torch.tensor([0])

print(F.cross_entropy(z, label))                          # tensor(9.0833e-05)
print(F.cross_entropy(torch.softmax(z, dim=1), label))    # tensor(0.5515)
```

模型几乎 100% 确定答对了，正常的 loss 接近 0；做了两次 softmax 之后，loss 卡在 **0.55** 附近下不去。原因是 softmax 把 `[10, 0, 0]` 像压成了 `[0.9999, 0.0000454, 0.0000454]`，三个数挤在 0 ~ 1 之间，第二次 softmax 几乎把它们拉平。

三个后果：

| 后果 | 说明 |
|---|---|
| loss 失去意义 | 它不再等于 -ln(正确类别的概率)，答得再好也有 0.55 左右的"地板" |
| 梯度容易消失 | softmax 在饱和区（输出接近 0 或 1）导数接近 0，反向传播时梯度被再乘一次，训练变慢 |
| 数值不稳定 | 见下例 |

数值问题：先 softmax 得到概率再取 log，概率下溢成 0 时，log(0) = -inf。

```python
z = torch.tensor([1000.0, 0.0, 0.0])

print(torch.log(F.softmax(z, dim=0)))            # tensor([0., -inf, -inf])
print(F.cross_entropy(z, torch.tensor([1])))     # tensor(1000.)
```

`CrossEntropyLoss` 用 log-sum-exp 技巧直接算 log_softmax，全程不出 -inf。

**结论：模型只输出 logits（分数），概率化交给损失函数。** 需要概率的时机只有一个——**推理阶段想看置信度**，这时再手动 `torch.softmax(logits, dim=1)`。

## 5. 实战：三分类螺旋线

构造一个线性不可分的数据集：平面上三股互相缠绕的螺旋线，每根线一个类别。

```python
import math
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(0)

# ========== 1. 数据：三股螺旋，每类 100 个点 ==========
def make_spirals(n_per_class=100, noise=0.05):
    xs, ys = [], []
    for c in range(3):                                    # 3 个类别
        t = torch.linspace(0.0, 1.0, n_per_class)         # 沿螺线的进度
        r = 0.3 + 0.7 * t                                 # 半径逐渐变大
        angle = 2 * math.pi * t + 2 * math.pi * c / 3     # 每类错开 120°
        x = r * torch.cos(angle) + noise * torch.randn(n_per_class)
        y = r * torch.sin(angle) + noise * torch.randn(n_per_class)
        xs.append(torch.stack([x, y], dim=1))             # (100, 2)
        ys.append(torch.full((n_per_class,), c))          # (100,)，全是 c
    return torch.cat(xs), torch.cat(ys)

X, y = make_spirals()
print(X.shape, y.shape, y.dtype)      # torch.Size([300, 2]) torch.Size([300]) torch.int64

dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
print(len(loader))                    # 10   ← 300 ÷ 32，向上取整

# ========== 2. 模型、损失、优化器 ==========
model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),      # 输入是 2 维坐标
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 3),                 # ← 输出 3 个 logits，后面不加 Softmax
)
loss_fn = nn.CrossEntropyLoss()       # ← 内部自带 softmax
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# ========== 3. 训练：沿用上一课的双层循环 ==========
for epoch in range(200):
    total_loss, correct = 0.0, 0
    for xb, yb in loader:
        logits = model(xb)                    # (32, 3)
        loss = loss_fn(logits, yb)            # yb: (32,)，整数标签

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(xb)   # 和上一课一样，按样本数加权
        correct += (logits.argmax(dim=1) == yb).sum().item()

    if (epoch + 1) % 50 == 0:
        print(f"epoch {epoch+1}, loss = {total_loss / len(dataset):.4f}, "
              f"acc = {correct / len(dataset):.4f}")

# ========== 4. 验证：拿几个新点看预测 ==========
model.eval()
with torch.no_grad():
    test_x = torch.tensor([[0.75, -0.55],      # 第 0 条螺线上 t≈0.9 的点
                           [0.10,  0.92],      # 第 1 条
                           [-0.85, -0.38]])    # 第 2 条
    logits = model(test_x)
    probs = torch.softmax(logits, dim=1)       # 推理要看概率，这里才手动加
    print(probs)
    print(probs.argmax(dim=1))
```

运行结果：

```text
torch.Size([300, 2]) torch.Size([300]) torch.int64
10
epoch 50, loss = 0.0377, acc = 0.9967
epoch 100, loss = 0.0212, acc = 0.9967
epoch 150, loss = 0.0195, acc = 0.9967
epoch 200, loss = 0.0122, acc = 0.9933
tensor([[1.0000e+00, 6.0406e-08, 3.0219e-22],
        [8.5550e-21, 1.0000e+00, 7.2551e-08],
        [3.6567e-09, 3.8488e-19, 1.0000e+00]])
tensor([0, 1, 2])
```

以上是 torch 2.15.0 在 CPU 上的实际运行结果（约 2 秒），固定了随机种子，换机器或换版本数值会略有差异。

三点说明：

- **收敛很快**：数据简单（`noise=0.05`），第 20 个 epoch 时 acc 就有 95%，之后 loss 在 0.02 附近小幅波动，不再明显下降。
- **acc 会有小幅回落**（epoch 200 是 0.9933，低于 150 的 0.9967）：和上一课一样，这是 mini-batch 的噪声；而且 acc 是训练过程中边更新边统计的，不是最后统一测的。
- **三个测试点的概率接近 one-hot**（如 `1.0000e+00, 6.0406e-08, 3.0219e-22`）：模型已经非常确定。这么小的概率正是第 4 节说的"不能先 softmax 再取 log"的原因——直接算会下溢成 0。

### 训练过程逐帧动图

![三分类网络训练的逐帧过程](/images/posts/llm/pytorch/07-spiral-training.gif)

> 想一步一步看？打开[交互版逐帧演示](/demos/pytorch/spiral/)：点击画面或按 `→` 进入下一帧，每帧配有当前步骤的说明。

画面分四块，正好对应前四节讲的内容：

| 位置 | 看什么 | 对应小节 |
|---|---|---|
| 左边 | 网络结构 2 → 64 → 64 → 3：两个输入神经元（x, y 坐标）、两个 64 神经元的隐藏层、3 个输出。隐藏层画成 8×8 的小格，颜色深浅是激活值，浅色格子是 ReLU 砍成 0 的 | 第 5 节的 `nn.Sequential` |
| 中间 | 输入平面：每个点是一个样本，背景色块是模型当前的决策边界。黑边大点是当前 batch，红框是答错的 | 第 5 节的 `make_spirals` |
| 右边 | 当前 batch 的 logits、softmax 后的概率条、「预测 / 标签」 | 第 2 节 softmax、第 3 节交叉熵 |
| 下方 | 每个 batch 内的 5 步，橙色高亮是当前走到哪一步 | 第 3 节 `loss.backward()`、第 6 课训练循环 |

播放节奏分三段：

1. **batch 1（慢速）**：①~⑤ 各停一帧。① 前向时看右边：每个样本三个分数，最大的就是预测。② 算 loss 时红框圈出答错的样本。④ 反向时「梯度 W3[0,0]」从 None 变成数值，但决策边界还没动。⑤ 更新后同一个 batch 答对的从 13 个变成 18 个，决策边界也弯了。
2. **batch 2 ~ 10（中速）**：每个 batch 更新一次后给一帧，决策边界一点点弯曲。
3. **epoch 3 → 200（快速）**：每个关键 epoch 一帧。epoch 10 时准确率 0.75，epoch 20 时 0.96，epoch 200 时只剩 1 个样本分错。

和上一课的动图对比：那边红线是「函数图像」，这边色块是「决策边界」——回归看曲线贴不贴，分类看区域分得开不开。

### 和上一课的结构对比

训练骨架还是那 5 步，只换了四处：

| | 上一课（回归 sin） | 这一课（三分类） |
|---|---|---|
| 标签形状 | `(32, 1)`，小数 | `(32,)`，**int64** |
| 输出层 | `nn.Linear(32, 1)` | `nn.Linear(64, 3)`，后面不加 Softmax |
| 损失函数 | `nn.MSELoss()` | `nn.CrossEntropyLoss()` |
| 多出来的统计 | 无 | `argmax` 算准确率 |

**argmax 那一行是分类任务的"预测"**：`logits` 形状 `(32, 3)`，`argmax(dim=1)` 沿类别维取最大值的下标，得到 `(32,)` 的整数，正好能和 `yb` 逐个比较。

### 这个模型的数学公式长什么样？

能问出这个问题很好：第 4、5 课的模型是 `y = W·x + b`，那分类模型是不是也只是一个函数？**是的**。它就是一个「输入 2 个数、输出 3 个数」的函数，只不过比一条直线复杂。把代码逐层翻译成数学：

```text
代码                             数学公式                          形状
──────────────────────────────────────────────────────────────────────────
nn.Linear(2, 64)                 z⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾              x: (2,)   → z⁽¹⁾: (64,)
nn.ReLU()                        h⁽¹⁾ = max(0, z⁽¹⁾)              逐元素，负数归 0
nn.Linear(64, 64)                z⁽²⁾ = W⁽²⁾h⁽¹⁾ + b⁽²⁾          h⁽¹⁾: (64,) → z⁽²⁾: (64,)
nn.ReLU()                        h⁽²⁾ = max(0, z⁽²⁾)
nn.Linear(64, 3)                 logits = W⁽³⁾h⁽²⁾ + b⁽³⁾         h⁽²⁾: (64,) → logits: (3,)
──────────────────────────────────────────────────────────────────────────
softmax（推理时手动加）            p = softmax(logits)             p: (3,)，加起来 = 1
预测                              ŷ = argmax(p)                   一个类别编号
```

合起来写成一行（从里往外算，和代码的顺序一样）：

```text
logits = W⁽³⁾ · max(0, W⁽²⁾ · max(0, W⁽¹⁾ · x + b⁽¹⁾) + b⁽²⁾) + b⁽³⁾
```

拆开看，每个部分都只是第 4、5 课学过的东西：

| 符号 | 对应代码里的 | 形状 | 含义 |
|---|---|---|---|
| `x` | `xb[i]` | `(2,)` | 一个样本的 (x, y) 坐标 |
| `W⁽¹⁾`, `b⁽¹⁾` | `model[0].weight`, `model[0].bias` | `(64, 2)`, `(64,)` | 第 1 层的 128 + 64 = 192 个参数 |
| `W⁽²⁾`, `b⁽²⁾` | `model[2].weight`, `model[2].bias` | `(64, 64)`, `(64,)` | 第 2 层的 4096 + 64 = 4160 个参数 |
| `W⁽³⁾`, `b⁽³⁾` | `model[4].weight`, `model[4].bias` | `(3, 64)`, `(64,)` | 第 3 层的 192 + 3 = 195 个参数 |

三个 `W` 和三个 `b` 加起来一共 **192 + 4160 + 195 = 4547 个参数**，这就是训练要学的东西。

**展开一个神经元看看**。第 1 层的第 `j` 个神经元，就是一个带 ReLU 的线性函数：

```text
z⁽¹⁾ⱼ = wⱼ₁·x₁ + wⱼ₂·x₂ + bⱼ          （比如 j = 0：z⁽¹⁾₀ = w₀₀·x + w₀₁·y + b₀）
h⁽¹⁾ⱼ = max(0, z⁽¹⁾ⱼ)
```

它在平面上画出一条直线 `wⱼ₀·x + wⱼ₁·y + bⱼ = 0`，直线一侧输出正数、另一侧被 ReLU 砍成 0。64 个神经元就是 64 条不同方向、不同位置的直线，把平面切成很多小块——这就是第 5 课说的"ReLU 贡献折点"。第 2 层再把这 64 个小块重新组合，第 3 层把 64 个特征压成 3 个分数。

**训练在学什么？**——训练就是在调这 4547 个数，让决策边界把三股螺旋分开。数据本身有规律（由 `make_spirals` 的公式生成），但模型并不知道那个公式，它是靠 ReLU 的"折线"一点点拼出类似的形状。所以：

- **数据有公式**：`r = 0.3 + 0.7t`，`angle = 2πt + 2πc/3`（c 是类别），加一点噪声
- **模型没有用这个公式**：它只是 4547 个参数组成的折线函数，靠训练逼近数据的形状
- **决策边界**：不是某条简单的解析式，而是「三个 logits 中哪个最大」的分界面，由 4547 个参数共同决定

这也是为什么第 5 节的动图里，决策边界一开始是几块直线、后来慢慢弯出弧形：每个 ReLU 神经元贡献一条折线，层数越多、神经元越多，能拼出的形状越复杂。

> 和第 5 课对比：那边 `nn.Linear(1, 32) → ReLU → nn.Linear(32, 32) → ReLU → nn.Linear(32, 1)` 的模型，数学上是同一个套路，只是输入 1 个数、输出 1 个数。换成分类，输入变成 2 个数、输出变成 3 个数，中间的"线性 + ReLU"结构完全一样。

## 6. loss 和准确率：两个都要看

- **准确率（accuracy）**：只看 argmax 对不对，不管模型多有把握。
- **loss**：看模型给正确类别分配了多大的概率，有把握地答对 loss 更低。

两者可能不一致。假设 10 个样本：

| | 给正确类别的概率 | 平均 loss | 准确率 |
|---|---|---|---|
| 模型 A | 全部 0.45 | 0.80 | **100%** |
| 模型 B | 9 个 0.99，1 个 0.01 | **0.47** | 90% |

模型 A 全对但每次都犹豫；模型 B 极度自信，却错了一个。loss 说 B 好，准确率说 A 好。所以分类任务要**同时打印**两个指标：acc 反映"答对多少"，loss 反映"答得有多稳"。

## 7. 二分类与多标签：BCEWithLogitsLoss

不是所有分类都用 `CrossEntropyLoss`。关键看**类别之间是否互斥**。

**二分类**（是 / 不是）：用 `BCEWithLogitsLoss`。输出 1 个 logit，经 sigmoid 变成"是"的概率，标签是 float 的 0 或 1。

```python
logits = torch.tensor([[ 2.5],      # 正例，模型很确定
                       [-1.0],      # 负例
                       [ 0.3]])     # 正例，模型犹豫
targets = torch.tensor([[1.0], [0.0], [1.0]])    # float，不是 int64

loss_fn = nn.BCEWithLogitsLoss()
print(loss_fn(logits, targets))     # tensor(0.3155)
```

每个样本的 loss：-ln(0.924) = 0.079、-ln(0.731) = 0.313、-ln(0.574) = 0.554，平均 0.3155。

**多标签**（一篇文章可以同时有"科技"和"财经"两个标签）：每个类别独立做一次二分类，输出 `(N, C)`，标签也是 `(N, C)` 的 0/1 矩阵，仍然用 `BCEWithLogitsLoss`。

四种任务对照：

| 任务 | logits 形状 | 标签 | 损失函数 | 最后一层加不加激活 |
|---|---|---|---|---|
| 回归 | `(N, 1)` | float | `MSELoss` / `L1Loss` | 不加 |
| 单标签多分类（互斥） | `(N, C)` | int64 `(N,)` | `CrossEntropyLoss` | **不加** |
| 二分类 | `(N, 1)` | float 0/1 | `BCEWithLogitsLoss` | **不加** |
| 多标签 | `(N, C)` | float 0/1 `(N, C)` | `BCEWithLogitsLoss` | **不加** |

名字里带 **Logits** 的损失函数，都表示"我自己做概率化，你只给我分数"。

## 8. 和大模型的关联：下一个词预测就是分类

GPT 每生成一个字，做的事和这一课的螺旋线分类**完全一样**：

```text
图片分类：  图片 → CNN/MLP      → 3 个 logits   → CrossEntropyLoss（3 类）
GPT：      上文 → Transformer  → V 个 logits   → CrossEntropyLoss（V = 词表大小）
```

- 最后一层 `nn.Linear(hidden, V)` 输出 V 个 logits，**不加 Softmax**。
- 标签就是"下一个字符的编号"，一个 int64 整数。
- 损失就是 `CrossEntropyLoss`，训练循环的 5 步一步不变。
- 生成时用的 temperature 采样，就是在第 2 节的 softmax 上做的文章。

区别只有类别数：螺旋线是 3 类，Mini-GPT 是几十到几万类。后面写 Mini-GPT 时，这一课的代码可以直接复用。

## 9. 常见坑

**坑 1：标签不是 int64**

从文件读出来的标签往往是 float，`CrossEntropyLoss` 会直接报错：

```text
RuntimeError: expected target dtype to be Long or Byte, but got Float
```

修复：`loss_fn(logits, yb.long())`。

**坑 2：标签多了一个维度**

标签形状是 `(N, 1)` 而不是 `(N,)` 时会报错（第 5 课的 `unsqueeze` 用顺手了容易犯）：

```text
RuntimeError: 0D or 1D target tensor expected, multi-target not supported
```

修复：`yb.view(-1)` 或 `yb.squeeze()`。

**坑 3：标签越界**

3 个类别的标签只能是 0、1、2。标签里混进 3：

```text
IndexError: Target 3 is out of bounds.
```

标签应该从 0 开始编号，而且最大值要小于输出层的神经元个数。

**坑 4：softmax 的 dim 写错**

`F.softmax(logits, dim=0)` 在 batch 上是沿**样本方向**归一化：变成"这 32 个样本在类别 0 上的分数加起来等于 1"，毫无意义。batch 数据永远用 `dim=1`。

**坑 5：直接拿 logits 和标签比**

`logits == yb` 永远对不上：logits 是小数，标签是整数。必须先 `argmax(dim=1)`。

**坑 6：类别不平衡时只看准确率**

99% 样本是负例时，模型全部猜"负"也有 99% 准确率。这时 loss 更能说明问题，也可以给少数类加权：`nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 5.0]))`。

## 10. 本节练习

1. 把第 5 节代码跑通，然后把两个 `nn.ReLU()` 删掉再跑，观察准确率（三股螺旋线性不可分，acc 会掉到 33% 左右，等于瞎猜；loss 停在 `ln 3 ≈ 1.10` 附近）。
2. 把模型最后一层改成 `nn.Linear(64, 3), nn.Softmax(dim=1)` 再跑，观察 loss 是不是卡在 0.55 附近下不去。注意 acc 仍然能到 99%——这正是第 6 节说的"loss 和 acc 要一起看"。
3. 不用 `CrossEntropyLoss`，手动用 `softmax` → `log` → 取正确类别 → 取负 → 求平均，确认和官方结果一致。
4. 把 `make_spirals` 改成 4 类、输出层改成 `nn.Linear(64, 4)`，确认 loss 和 acc 正常。
5. 思考题：交叉熵的梯度是"概率 − one-hot"。如果模型给正确类别的概率已经是 0.999，梯度大概是多少？这说明训练后期为什么会变慢？

## 下一课预告

**GPU 与设备**——`.to(device)` 怎么用，CPU / MPS / CUDA 怎么选，以及"张量和模型不在同一个设备"这个经典报错。
