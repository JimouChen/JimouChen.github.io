---
title: "Lesson 8 PyTorch-Gpu-Device（GPU 与设备）"
description: "代码怎么写才能在 CPU / CUDA / MPS 之间随意切换：.to(device)、设备不一致的经典报错、标准训练模板，以及 GPU 什么时候反而更慢。"
pubDate: 2026-11-29T23:44:00
category: "LLM"
tags: ["PyTorch", "GPU", "学习笔记"]
cover: "/images/posts/llm-foundations.jpg"
draft: false
---

前 7 课的代码全部跑在 CPU 上。小模型没问题，但等到后面的 Mini-GPT、再往后的 Transformer，CPU 会慢到没法训练。这一课只解决一件事：**代码怎么写，才能在 CPU / GPU 之间随意切换**。

> 这一课的所有输出都在一台 **MacBook Pro（Apple M1，16 GB 内存）** 上真实运行，PyTorch 2.15.0。你的机器是别的芯片，数字会不一样，但结论和写法是通用的。

## 1. 为什么要用 GPU

神经网络训练 99% 的时间都花在一件事上：**矩阵乘法**。

以第 7 课的螺旋线模型为例，一次前向传播就是三次矩阵乘法：

```text
X (300×2)  @  W⁽¹⁾ (2×64)   → (300×64)
H (300×64) @  W⁽²⁾ (64×64)  → (300×64)
H (300×64) @  W⁽³⁾ (64×3)   → (300×3)
```

矩阵乘法的每个元素都是独立算出来的，互相不用等。这正是 CPU 和 GPU 的分水岭：

| | CPU | GPU |
|---|---|---|
| 核心数 | 少（几个到十几个） | 多（成百上千个） |
| 单个核心 | 强，时钟高 | 弱，时钟低 |
| 擅长 | 逻辑复杂、分支多的任务 | 大量重复、互不依赖的计算 |
| 类比 | 几个教授 | 一千个小学生 |
| 算一个矩阵乘法 | 几个教授轮流算，快但是人少 | 一千个小学生每人算一个格子 |

让一千个小学生同时算 300×64 = 19200 个格子，比几个教授快得多。GPU 并不是"更快的 CPU"，它是**只会做一件事但做得极多的硬件**。模型越大，GPU 的优势越明显。

## 2. 三种设备：cpu / cuda / mps

PyTorch 用一个字符串来表示设备：

| 名字 | 是什么 | 谁有 |
|---|---|---|
| `cpu` | 处理器 | 所有机器 |
| `cuda` | NVIDIA 显卡 | 装了 NVIDIA 显卡的机器（服务器、带 N 卡的 PC） |
| `mps` | Apple 芯片的 GPU（Metal） | Mac（M1 及以后） |

注意 **Mac 上没有 `cuda`**。NVIDIA 的 CUDA 是闭源的，Apple 芯片用的是自己的 Metal 框架，PyTorch 里叫 `mps`。

先看看自己手上有什么：

```python
import torch

print(torch.__version__)                      # 2.15.0
print(torch.cuda.is_available())              # False  ← 这台 Mac 没有 NVIDIA 显卡
print(torch.backends.mps.is_available())      # True
```

如果是在 NVIDIA 机器上，第一行会是 `True`。两个都是 `False` 就只能用 CPU。

**通用写法**（背下来，以后每个脚本开头都放这几行）：

```python
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(device)                                 # mps
```

逻辑是从好到差往下挑：有 NVIDIA 显卡就用 `cuda`，没有就看有没有 Apple 芯片，再没有就老老实实用 `cpu`。这样写出来的代码，不用改一个字就能在任何机器上跑。

也可以写成 `torch.device` 对象，效果一样：

```python
print(torch.device("cpu"), torch.device("mps"))   # cpu mps
```

## 3. 搬张量：.to(device)

每个张量都带着一个 `device` 属性，记录自己住在哪：

```python
x = torch.tensor([1.0, 2.0, 3.0])
print(x.device)            # cpu

x_gpu = x.to("mps")        # 搬一份到 GPU
print(x_gpu.device)        # mps:0
print(x.device)            # cpu   ← 原来的张量没动
```

两个要点：

1. **`.to()` 返回一个新张量**，原来在 CPU 上的 `x` 不受影响。所以必须赋值，`x.to("mps")` 单写一行等于什么都没做。
2. **CPU 和 GPU 的内存是两块独立的内存**。搬过去的是一份拷贝，不是同一个东西换了个地址。

`.to()` 接受的写法很灵活，下面几种都行：

```python
x.to("mps")                        # 字符串
x.to(device)                       # 前面选好的变量
x.to(torch.device("mps"))          # torch.device 对象
torch.tensor([1.0, 2.0], device="mps")   # 创建时直接指定
x.cpu()                            # 搬回 CPU 的快捷写法
```

多张显卡的机器上，`cuda:0`、`cuda:1` 表示第几张卡。MPS 只有一块，显示为 `mps:0`。

**拷贝的到底是什么？**

是的，拷贝的就是张量里存的**全部数字**。复制过去之后，计算用的全是 GPU 上的那一份。

一个张量可以拆成两部分看：

| 部分 | 内容 | `.to(device)` 怎么处理 |
|---|---|---|
| **数据** | 一串数字，比如 `torch.tensor([1.0, 2.0, 3.0])` 是 3 个 float32，共 12 字节 | 在 GPU 内存里开一块空间，逐字节复制过去 |
| **信息** | 形状、dtype、strides、是否需要梯度 | 新建一个张量对象，把这些信息带过去 |

实测验证：

```python
x = torch.arange(6).float()

print(x.to("cpu") is x)                  # True

g = x.to("mps")
g[0] = 100                               # 只改 GPU 上这一份
print(x)                                 # tensor([0., 1., 2., 3., 4., 5.])
print(g.cpu())                           # tensor([100., 1., 2., 3., 4., 5.])
```

三个结论：

1. **两边是互不相干的两块内存**。改 GPU 上的 `g[0]`，CPU 上的 `x` 不变。
2. **同设备、同类型时 `.to()` 不拷贝**，直接返回原张量（`x.to("cpu") is x` 是 `True`）。只有设备或 dtype 变化时才真的复制。
3. **只拷贝有效的数据**。如果原张量是切片（比如 `x[::2]`，内存里隔着取），搬过去后会被压成连续存放：

```python
s = x[::2]
print(s.stride(), s.is_contiguous())            # (2,) False
print(s.to("mps").cpu().stride())               # (1,)
```

所以第 7 节会说"小模型上 GPU 反而慢"：数据要先复制过去，算完 `.item()`、`.cpu()` 又要复制回来。模型小的时候，复制的时间比计算本身还长。

> 在 Apple 芯片的 Mac 上，CPU 和 GPU 其实共用同一块物理内存（统一内存架构），但 PyTorch 在逻辑上仍把它们当作两块独立的内存，该拷贝还是会拷贝。

## 4. 搬模型：model.to(device)

模型的参数（`weight`、`bias`）也是张量，同样有 `device`：

```python
import torch.nn as nn

model = nn.Linear(2, 3)
print(next(model.parameters()).device)     # cpu

model.to("mps")
print(next(model.parameters()).device)     # mps:0
```

`model.parameters()` 是第 4 课学过的参数迭代器，`next(...)` 取出第一个参数来看它在哪。

和搬张量有一个区别：**`model.to()` 是原地修改**，直接改模型自己，不需要写 `model = model.to(device)`（写了也不会错，因为它返回的就是自己）。可以这样验证：

```python
model = nn.Linear(2, 3)
print(model.to("cpu") is model)            # True
```

## 5. 经典报错：张量和模型不在同一个设备

算 `model(x)` 的时候，模型参数和输入必须在**同一块设备**上。一边在 CPU、一边在 GPU，会直接报错。

**情况 1：模型在 GPU，数据在 CPU**（最常见——记得搬模型，忘了搬数据）

```python
model = nn.Linear(2, 3).to("mps")
xb = torch.randn(4, 2)               # 忘了 .to("mps")
model(xb)
```

```text
RuntimeError: Tensor for argument input is on cpu but expected on mps
```

**情况 2：模型在 CPU，数据在 GPU**

```python
model = nn.Linear(2, 3)              # 忘了 .to("mps")
xb = torch.randn(4, 2, device="mps")
model(xb)
```

```text
RuntimeError: Tensor for argument weight is on cpu but expected on mps
```

看报错里的两个词就够了：`input` 是你传进去的数据，`weight` 是模型的参数。哪个在 `cpu` 上，就给哪个加 `.to(device)`。

> 另有一种 `Expected all tensors to be on the same device, but found at least two devices, mps:0 and cpu!` 的报错，出在优化器上，见第 9 节坑 3。NVIDIA 机器上的报错措辞会有些不同，但意思一样。

**情况 3：数据搬了，标签忘了搬**

数据 `X` 搬了，标签 `y` 还在 CPU 上。损失函数也是一次计算，同样要求两边在一起：

```python
logits = torch.randn(4, 3, device="mps")
yb = torch.tensor([0, 1, 2, 0])      # 忘了搬
loss_fn = nn.CrossEntropyLoss()
loss_fn(logits, yb)
```

```text
RuntimeError: target must be an MPS tensor
```

**情况 4：在没有 CUDA 的机器上用了 cuda**

```python
torch.tensor([1.0]).to("cuda")
```

```text
AssertionError: Torch not compiled with CUDA enabled
```

这就是为什么第 2 节要先检测、再选设备，而不是直接写死 `"cuda"`。

## 6. 标准训练模板

把设备相关的代码加进第 7 课的训练流程，只有 3 处和设备有关：

```python
import torch
import torch.nn as nn

# 【设备 1】选设备
device = "mps" if torch.backends.mps.is_available() else "cpu"

# 造数据：平面上的点，离原点远的是 1 类，近的是 0 类
torch.manual_seed(0)
X = torch.randn(300, 2) * 2
y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 2).long()

# 【设备 2】数据搬到设备
X, y = X.to(device), y.to(device)

# 【设备 3】模型搬到设备
model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 2),
).to(device)

opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

# 训练循环：和之前一模一样，没有任何设备相关的代码
for epoch in range(1, 201):
    logits = model(X)
    loss = loss_fn(logits, y)

    opt.zero_grad()
    loss.backward()
    opt.step()

    if epoch % 50 == 0:
        acc = (logits.argmax(dim=1) == y).float().mean()
        print(f"epoch {epoch}, loss = {loss.item():.4f}, acc = {acc.item():.4f}")
```

运行结果（MPS）：

```text
epoch 50, loss = 0.0129, acc = 1.0000
epoch 100, loss = 0.0033, acc = 1.0000
epoch 150, loss = 0.0013, acc = 1.0000
epoch 200, loss = 0.0007, acc = 1.0000
```

同一份代码把第一行改成 `device = "cpu"`，在 CPU 上的结果：

```text
epoch 50, loss = 0.0129, acc = 1.0000
epoch 100, loss = 0.0033, acc = 1.0000
epoch 150, loss = 0.0014, acc = 1.0000
epoch 200, loss = 0.0007, acc = 1.0000
```

两个设备的结果几乎一样，只有第 150 个 epoch 小数点后第四位不同（0.0013 和 0.0014）。这是正常的：GPU 和 CPU 的浮点运算顺序不同，会有极微小的差别。

模型、数据、loss 都在同一个设备上：

```python
print(next(model.parameters()).device, X.device, loss.device)   # mps:0 mps:0 mps:0
```

**用 DataLoader 的时候**（第 6 课）：Dataset 里的数据留在 CPU，每个 batch 取出来时再搬。因为数据集可能比 GPU 内存还大，而且 DataLoader 的子进程只负责在 CPU 上读数据：

```python
from torch.utils.data import TensorDataset, DataLoader

ds = TensorDataset(X.cpu(), y.cpu())           # Dataset 里放 CPU 数据
loader = DataLoader(ds, batch_size=64, shuffle=True)

for xb, yb in loader:
    xb, yb = xb.to(device), yb.to(device)      # 每个batch搬一次
    logits = model(xb)
    break

print(xb.shape, logits.shape, logits.device)   # torch.Size([64, 2]) torch.Size([64, 2]) mps:0
```

## 7. GPU 一定更快吗？

不一定。**搬运需要时间，GPU 启动计算也需要时间**。模型太小的时候，这两样开销比计算本身还大，GPU 反而更慢。

在 M1 上实测（同一个二分类模型，加宽隐藏层、加多样本，每组跑 3 次取最快）：

| 隐藏层宽度 | 样本数 | epoch 数 | CPU | MPS | 结论 |
|---|---|---|---|---|---|
| 64 | 300 | 200 | 0.066 s | 0.178 s | GPU **慢 2.7 倍** |
| 64 | 20000 | 200 | 0.813 s | 0.713 s | 基本持平 |
| 1024 | 20000 | 20 | 4.008 s | 2.074 s | GPU 快 1.9 倍 |
| 4096 | 20000 | 10 | 30.1 s | 16.5 s | GPU 快 1.8 倍 |

第一行就是第 7 课的螺旋线规模：300 个样本、64 宽，这种模型在 CPU 上跑反而更快。表格从上到下，计算量越来越大，GPU 才慢慢显出优势。

需要说清楚的是，这台 M1 是最早的一代 Apple 芯片，只快了不到 2 倍。NVIDIA 的独立显卡上差距会大得多，但我手头没有这类机器，给不出实测数字。

**为什么小模型上 GPU 慢？** 用一次大矩阵乘法看看时间花在哪：

```python
import time

x = torch.randn(4096, 4096, device="mps")

t0 = time.perf_counter()
y = x @ x
t1 = time.perf_counter()                 # 这一行返回时，GPU 可能还没算完
torch.mps.synchronize()                  # 等 GPU 真正算完
t2 = time.perf_counter()

print(f"发出指令 {t1 - t0:.4f}s, 算完 {t2 - t0:.4f}s")
# 发出指令 0.0461s, 算完 0.1432s
```

（每次运行数字会浮动，另一跑是 `0.0048s / 0.2615s`，但"算完"总是明显晚于"发出指令"。）

`x @ x` 这一行只是把任务**交给** GPU 就返回了，GPU 在后台算。所以给 GPU 计时的时候，必须先 `synchronize()`（同步）再读时间，否则量到的只是"发指令"的时间。CUDA 上对应的是 `torch.cuda.synchronize()`。

这也说明了一个现象：GPU 上训练时，进度条飞快地走完，最后却卡住一会儿才结束——那是在等 GPU 把剩下的活干完。

## 8. 其他设备相关的细节

**画图前要先回到 CPU**

`numpy` 只认 CPU 上的张量：

```python
out = torch.randn(3, device="mps")
out.numpy()
```

```text
TypeError: can't convert mps:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
```

如果这个张量还带着梯度（比如是模型参数），会先撞上第 3 课的那个报错。所以从 GPU 取数据画图的固定写法是：

```python
print(model[0].weight.detach().cpu().numpy().shape)   # (64, 2)
```

顺序是 `.detach()`（去掉梯度）→ `.cpu()`（搬回来）→ `.numpy()`。

**MPS 不支持 float64**

`numpy` 默认用 float64，而 MPS 只支持 float32。直接把 `numpy` 数组搬过去会报错：

```python
import numpy as np

a = np.array([1.0, 2.0, 3.0])          # float64
torch.from_numpy(a).to("mps")
```

```text
TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.
```

搬运时顺便转成 float32 即可：

```python
t = torch.from_numpy(a)
t2 = t.to("mps", dtype=torch.float32)
print(t2.cpu())                         # tensor([1., 2., 3.])
```

**from_numpy 是共享内存，.to(device) 是拷贝**

```python
a = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(a)
t2 = t.to("mps", dtype=torch.float32)

a[0] = 100                              # 改 numpy 数组
print(t)                                # tensor([100.,   2.,   3.], dtype=torch.float64)
print(t2.cpu())                         # tensor([1., 2., 3.])
```

`from_numpy` 得到的 `t` 和 `a` 是同一块内存，改 `a` 则 `t` 跟着变。搬到 GPU 的 `t2` 是独立的拷贝，不受影响。

**梯度可以跨设备流动**

`.to(device)` 是可导的操作，梯度能从 GPU 一路传回 CPU 上的张量。所以 `x.to(device)` 放进模型前不用担心断梯度。

**同样的随机种子，不同设备上的随机数不一样**

```python
for dev in ["cpu", "mps"]:
    torch.manual_seed(0)
    a = torch.randn(3, device=dev)
    torch.manual_seed(0)
    model = nn.Linear(2, 2).to(dev)
    print(dev, a.cpu())
    print(model.weight.detach().cpu())
```

```text
cpu tensor([ 1.5410, -0.2934, -2.1788])
tensor([[-0.0053,  0.3793],
        [-0.5820, -0.5204]])
mps tensor([-0.2345, -0.4574,  0.8833])
tensor([[-0.0053,  0.3793],
        [-0.5820, -0.5204]])
```

两个发现：

- `torch.randn(3, device=...)` 在两个设备上生成的数**完全不同**。随机数是各设备的硬件/内核各自生成的，同一个种子在不同设备上不是同一串数。
- 但模型的初始权重**完全相同**。因为 `nn.Linear` 是先在 CPU 上初始化，再被 `.to(dev)` 搬过去的。

所以想让实验可复现，数据也在 CPU 上生成、再 `.to(device)` 搬过去，是个稳妥的做法（第 6 节的模板就是这么写的）。

**MPS 不支持的算子**

MPS 比 CUDA 年轻，个别算子还没实现。遇到 `XXX not implemented for 'MPS'` 这种报错，可以在脚本最开头设置环境变量，让这类算子自动回退到 CPU 计算：

```python
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
```

最稳妥的设置方式是在命令行里带着环境变量运行：`PYTORCH_ENABLE_MPS_FALLBACK=1 python train.py`。

## 9. 常见坑

**坑 1：`.to(device)` 没有赋值**

```python
x = torch.tensor([1.0, 2.0])
x.to("mps")            # 没赋值，白搬
print(x.device)        # cpu
```

张量要写 `x = x.to(device)`，只有模型可以直接 `model.to(device)`。

**坑 2：搬了模型，忘了搬数据（或反过来）**

报错见第 5 节。检查方法：`print(x.device, next(model.parameters()).device)`。

**坑 3：模型在循环里被反复搬回去**

```python
model = nn.Linear(2, 3)
opt = torch.optim.Adam(model.parameters(), lr=0.1)

# ... 训练几步之后，中途把模型搬到 GPU ...
model.to("mps")
# 再 opt.step() 就报错：
# RuntimeError: Expected all tensors to be on the same device, but found at least two devices, mps:0 and cpu!
```

原因是 Adam 会在**第一次 `step()` 时**，给每个参数建一份自己的记录（比如动量）。这些记录建在了 CPU 上，之后 `model.to("mps")` 只搬了模型的参数，不会搬优化器的记录。于是一个在 GPU、一个在 CPU，`step()` 就冲突了。

所以 `model.to(device)` 要写一次就够了，而且要放在定义模型之后、**创建优化器之前**。

**坑 4：训练完直接 `.numpy()` 画图**

见第 8 节。固定写法 `.detach().cpu().numpy()`。

**坑 5：每一步都 `.item()`**

`loss.item()` 要把数据从 GPU 取回 CPU，会强制等 GPU 算完。每一步都取，等于每步都打断 GPU 的流水线。每 50 或 100 步打印一次就够了，或者用 `loss.detach()` 攒在 GPU 上，训练完再统一取。

**坑 6：数据太大，GPU 内存不够**

NVIDIA 机器上常见的报错是 `CUDA out of memory`。这条我在没有 N 卡的 Mac 上没法实际触发，但解决办法是通用的：减小 batch、减小模型，或者后面会学的混合精度。

## 10. 和大模型的关联

这一课的几行代码，是后面所有内容的地基：

- Mini-GPT、Transformer 的参数量是百万到上亿，不用 GPU 训练一次要等很久。
- 大模型训练通常用多张显卡，`cuda:0`、`cuda:1` 各放一份模型，这就是**分布式训练**的起点。
- 现在流行的大模型推理"量化"，本质是改变张量的 `dtype`，和 `.to(device, dtype=torch.float32)` 是同一个接口。

## 11. 本节练习

1. 把第 6 节的模板跑一遍，然后把 `X.to(device)` 那一行删掉，确认报的是第 5 节情况 1 的错。
2. 把 `device` 改成 `"cuda"`，看报什么错（这台 Mac 上是 `AssertionError: Torch not compiled with CUDA enabled`）。
3. 用 `time.perf_counter()` 给第 7 课的螺旋线模型计时，CPU 和 MPS 各跑一次，看是不是 CPU 更快。
4. 把第 7 节计时代码里的 `torch.mps.synchronize()` 删掉，看"算完"的时间变成多少（会变成只量到发指令的时间）。
5. 思考题：为什么 DataLoader 里的数据要放在 CPU，而不是一开始就全搬到 GPU？（提示：数据集比 GPU 内存大的时候怎么办？）

## 下一课预告

**保存与加载模型**——训练好的模型怎么存到硬盘（`state_dict`、`torch.save`），怎么读回来，以及怎么连优化器状态一起存、下次接着训。
