---
title: "Lesson 9 PyTorch-Save-Load（保存与加载模型）"
description: "训练的成果就是参数里的那些数字：state_dict 是什么、怎么用 torch.save 和 torch.load 存取、怎么连优化器一起存成检查点接着训，以及推理前必须做的两件事。"
pubDate: 2026-12-03T21:35:00
category: "LLM"
tags: ["PyTorch", "SaveLoad", "学习笔记"]
cover: "/images/posts/llm-foundations.jpg"
draft: false
---

训练一个模型可能要几分钟、几天甚至几个月，而训练的全部成果就是参数里的那些数字。程序一关，这些数字就没了。这一课讲怎么把训练结果存到硬盘、怎么读回来、怎么在训练中断后接着训。

## 1. 训练的成果是什么

回顾前面几课：模型的结构（几层、每层几个神经元）是你写代码时定好的，训练不会改它。训练唯一改变的，是每一层的 `weight` 和 `bias`。

所以"保存模型"保存的不是代码，而是**每个参数当前的数值**。只要代码还在，恢复一个训练好的模型只需要两步：

```text
第 1 步：用同样的代码建一个结构相同的新模型（参数是随机初始化的）
第 2 步：把保存的数值填进去
```

## 2. state_dict：模型的参数清单

PyTorch 用 `state_dict`（状态字典）来装这些数值。它就是一个普通的字典：键是参数的名字，值是参数的张量。

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(1, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)

for key, value in model.state_dict().items():
    print(key, tuple(value.shape))
```

```text
0.weight (32, 1)
0.bias (32,)
2.weight (32, 32)
2.bias (32,)
4.weight (1, 32)
4.bias (1,)
```

键的名字由两部分组成：层在 `nn.Sequential` 里的编号，加上参数的类型。编号是 0、2、4，因为 1 和 3 是 ReLU，它没有参数。

这个模型一共有 32 + 32 + 1024 + 32 + 32 + 1 = **1153 个参数**，`state_dict` 里就只存这 1153 个数。

**注意：`state_dict` 里的张量是"引用"，不是拷贝。** 它和模型里的参数指向同一块内存，模型变了它也跟着变：

```python
sd = model.state_dict()

with torch.no_grad():                    # 不通过训练，直接改模型的参数
    model[0].bias.add_(1)

print(torch.equal(sd["0.bias"], model[0].bias))    # True
```

所以想留住"某一时刻"的参数，要么立刻 `torch.save`，要么先复制一份（第 6 节会用到）。

## 3. 保存与加载

保存用 `torch.save`，加载用 `torch.load`，再把结果交给 `load_state_dict`。

**保存：**

```python
torch.save(model.state_dict(), "model.pt")
```

当前目录下会多出一个 `model.pt` 文件，约 7 KB（1153 个 float32 本身只有 4.6 KB，其余是文件格式的固定开销）。后缀用 `.pt` 或 `.pth` 都可以，只是个名字。

**加载：**

```python
# 第 1 步：建一个结构完全相同的新模型
model2 = nn.Sequential(
    nn.Linear(1, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)
model2.load_state_dict(torch.load("model.pt"))

# 第 2 步：验证两个模型的输出完全一样
x = torch.randn(4, 1)
print(torch.equal(model(x), model2(x)))            # True
```

`torch.load` 读出来的是一个字典，和保存时的 `state_dict` 一模一样：

```python
state = torch.load("model.pt")
print(type(state))
print(list(state.keys()))
```

```text
<class 'collections.OrderedDict'>
['0.weight', '0.bias', '2.weight', '2.bias', '4.weight', '4.bias']
```

`load_state_dict` 会检查键能不能对上，并返回检查结果：

```python
print(model2.load_state_dict(torch.load("model.pt")))
```

```text
<All keys matched successfully>
```

这里有一件事容易误会：**`model2` 一开始也是用随机数初始化的，它的参数和 `model` 并不相同**。是 `load_state_dict` 把保存的数值复制进去，覆盖掉了那些随机数。所以加载之前，`model2` 的初始化是什么样并不重要。

## 4. 存检查点：连优化器一起存，中断后接着训

只存模型参数，可以用来**预测**。但如果想在训练中断后**接着训**，还需要别的东西。先看只恢复模型参数会发生什么。

用一个拟合 `y = 3x²` 的小模型做实验，训练 40 个 epoch，中间不间断地跑一遍：

```python
torch.manual_seed(0)
X = torch.linspace(-1, 1, 100).unsqueeze(1)
y = 3 * X ** 2

model = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),
)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1, 41):
    loss = loss_fn(model(X), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 10 == 0:
        print(f"epoch {epoch}, loss = {loss.item():.4f}")
```

```text
epoch 10, loss = 0.8677
epoch 20, loss = 0.5241
epoch 30, loss = 0.2617
epoch 40, loss = 0.0695
```

现在换个方式：先训练 20 个 epoch 就停下并保存，再从第 21 个 epoch 接着训练到 40。

**第一段：训练 20 个 epoch，保存检查点。**

```python
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),
)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1, 21):
    loss = loss_fn(model(X), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 10 == 0:
        print(f"epoch {epoch}, loss = {loss.item():.4f}")

torch.save({
    "epoch": epoch,                        # 训练到了第几个 epoch
    "model_state": model.state_dict(),     # 模型参数
    "opt_state": opt.state_dict(),         # 优化器状态
    "loss": loss.item(),                   # 当时的 loss，存成数字而不是张量
}, "checkpoint.pt")

print("已保存 checkpoint.pt")
```

```text
epoch 10, loss = 0.8677
epoch 20, loss = 0.5241
已保存 checkpoint.pt
```

这样一个把所有训练进度装在一起的字典，叫做**检查点（checkpoint）**。

**第二段：读回检查点，从第 21 个 epoch 接着训。**

```python
model = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),
)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

checkpoint = torch.load("checkpoint.pt")
print(type(checkpoint), sorted(checkpoint.keys()), checkpoint["epoch"])
# <class 'dict'> ['epoch', 'loss', 'model_state', 'opt_state'] 20

model.load_state_dict(checkpoint["model_state"])
opt.load_state_dict(checkpoint["opt_state"])

for epoch in range(checkpoint["epoch"] + 1, 41):      # 从 21 开始
    loss = loss_fn(model(X), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 10 == 0:
        print(f"epoch {epoch}, loss = {loss.item():.4f}")
```

```text
epoch 30, loss = 0.2617
epoch 40, loss = 0.0695
```

和一口气训练 40 个 epoch 的结果**完全一样**，中间断开没有留下任何痕迹。

这里有两个顺序要注意：

1. **先建模型和优化器，再 `load_state_dict`**。读回来的是数值，得先有模型和优化器这些"容器"，才能往里填。
2. **优化器要用同样的方式创建**（同样是 Adam、同样的学习率），再把 `opt_state` 填进去。

**如果只恢复模型参数，不恢复优化器状态呢？**

```python
model.load_state_dict(checkpoint["model_state"])
# opt.load_state_dict(checkpoint["opt_state"])    # 这一行去掉

for epoch in range(checkpoint["epoch"] + 1, 41):
    ...                                            # 循环体同上
```

```text
epoch 30, loss = 0.1546
epoch 40, loss = 0.0132
```

结果和一口气训练的不一样了。原因是 Adam 自己也记着一些东西：每个参数的动量、已经走了多少步。新建的优化器对这些一无所知，相当于从头开始积累。

这个例子里后半段重新开始的 loss 反而更低，但那只是碰巧，换一个模型可能更高。想要"中断前后和没中断一样"，就必须把优化器状态一起存。

## 5. 在 GPU 上保存，在 CPU 上加载

保存下来的参数会记住自己原来所在的设备。第 8 课的模型在 GPU 上训练，保存后参数就带着 `mps:0`（NVIDIA 显卡上是 `cuda:0`）：

```python
model = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),
).to("mps")

torch.save(model.state_dict(), "model_mps.pt")

state = torch.load("model_mps.pt")
print(state["0.weight"].device)         # mps:0
```

如果在没有这种设备的机器上直接读，会报错，大意是"文件里的张量存在 `mps:0` 上，但这台机器没有"。解决方法是加载时用 `map_location` 指定放到哪里：

```python
state = torch.load("model_mps.pt", map_location="cpu")
print(state["0.weight"].device)         # cpu

model_cpu = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),
)
model_cpu.load_state_dict(state)
print(next(model_cpu.parameters()).device)     # cpu
```

`map_location="cpu"` 的意思是"不管它原来在哪，都搬到 CPU 上"。在 GPU 上训练、拿到别的机器上用，是最常见的场景，所以加载时写上 `map_location` 是个好习惯。

反过来也行：在 CPU 上保存，`load_state_dict` 到一个已经在 GPU 上的模型，参数会自动填到 GPU 的参数里。因为 `load_state_dict` 做的是**复制数值**，不是替换张量。

> 那条"设备不存在"的报错我没能在这台 Mac 上实际触发，因为它有 GPU。报错的原文以你实际看到的为准。

检查点里的优化器状态也是张量，同样适用：

```python
checkpoint = torch.load("checkpoint.pt", map_location="cpu")
print(checkpoint["opt_state"]["state"][0]["exp_avg"].device)     # cpu
```

`exp_avg` 就是 Adam 为第 0 个参数记录的动量。

## 6. 只保存最好的那份

训练到最后一个 epoch 的模型，不一定是最好的模型。后面的课程会讲到**过拟合**：训练太久，模型在训练数据上表现越来越好，在新数据上却开始变差。

所以更常见的做法是：每个 epoch 结束后评估一次，只在该评估结果刷新纪录时保存。

```python
import copy

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 1),
)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=0.01)

best_loss = float("inf")            # 先设成无穷大，保证第一次比较时会被刷新
best_state = None

for epoch in range(1, 51):
    # 把数据对半分成两个 batch 轮流训练
    for xb, yb in [(X[:50], y[:50]), (X[50:], y[50:])]:
        loss = loss_fn(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # 每个 epoch 结束后，在全部数据上评估一次
    with torch.no_grad():
        val_loss = loss_fn(model(X), y).item()

    if val_loss < best_loss:
        best_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())    # 复制一份，见第 2 节

    if epoch % 25 == 0:
        print(f"epoch {epoch}, loss = {val_loss:.4f}, 目前最好 = {best_loss:.4f}")

model.load_state_dict(best_state)          # 训练结束后，把模型换成最好的那一版
print(f"最好的 loss = {best_loss:.4f}")
```

```text
epoch 25, loss = 0.0298, 目前最好 = 0.0298
epoch 50, loss = 0.0045, 目前最好 = 0.0045
最好的 loss = 0.0045
```

这个例子里 loss 一直在下降，所以最好的就是最后一个。等后面见过 loss 先降后升的情况，这段代码的价值就体现出来了。

这里用了 `copy.deepcopy`，是因为第 2 节说过 `state_dict` 只是引用：不复制的话，`best_state` 会跟着模型一起变，永远等于"最新"而不是"最好"。

## 7. 推理前要做的两件事

加载好模型之后，通常是用它来预测，也叫**推理**。推理前有两件事要做。

**第一件：`model.eval()`。**

有些层在"训练"和"推理"时的行为不一样，`Dropout` 是最典型的：训练时随机丢掉一部分输入，防止模型死记硬背；推理时不丢。

```python
model = nn.Sequential(nn.Dropout(0.5), nn.Linear(2, 1))
x = torch.ones(1, 2)

print(model(x))              # 训练模式：每次运行结果都不一样
# tensor([[-0.4531]], grad_fn=<AddmmBackward0>)

model.eval()
print(model(x))              # 推理模式：每次运行结果都一样
# tensor([[-0.4595]], grad_fn=<AddmmBackward0>)
print(model.training, model[0].training)     # False False
```

上面的数值每次运行都不同，因为模型是随机初始化的。自己试的时候重点看：`eval()` 之前，同一行 `print(model(x))` 多运行几次，结果会变；`eval()` 之后，结果不变。

`eval()` 把模型和它里面所有的层都切换到推理模式。要切回训练模式用 `model.train()`。

**第二件：`torch.no_grad()`。**

推理只需要前向传播，不需要算梯度。不记录梯度计算会更快，也更省内存：

```python
x = torch.randn(3, 2)

with torch.no_grad():
    out = model(x)
print(out.requires_grad)         # False

print(model(x).requires_grad)    # True   不包在 no_grad 里，就会记录梯度
```

所以推理代码的固定写法是：

```python
model.eval()
with torch.no_grad():
    prediction = model(x)
```

这两件事互不替代：`eval()` 改变的是层的行为，`no_grad()` 关闭的是梯度记录。

## 8. 和大模型的关联

- 从 HuggingFace 下载的大模型权重文件（`model.safetensors`），本质上就是一份 `state_dict`：键是层名，值是参数张量。加载过程和这一课一样：按配置文件建模型，再把数值填进去。
- 大模型的训练动辄几天几周，中途机器会出故障，所以每隔一段时间存一次检查点是必须的。
- 微调大模型常用的 LoRA，做法是冻结原模型、只训练一小部分新参数，保存时只需要存这一小部分的 `state_dict`，文件比整个模型小几百倍。

## 9. 常见坑

**坑 1：加载时模型结构和保存时不一致**

`load_state_dict` 不会自动调整模型结构，它只负责把数值填进去。结构对不上会直接报错，把每一处不匹配都列出来：

```python
model_wrong = nn.Sequential(
    nn.Linear(1, 32), nn.ReLU(),
    nn.Linear(32, 16), nn.ReLU(),       # 第二层从 32 改成了 16
    nn.Linear(16, 1),
)
model_wrong.load_state_dict(torch.load("model.pt"))
```

```text
RuntimeError: Error(s) in loading state_dict for Sequential:
	size mismatch for 2.weight: copying a param with shape torch.Size([32, 32]) from checkpoint, the shape in current model is torch.Size([16, 32]).
	size mismatch for 2.bias: copying a param with shape torch.Size([32]) from checkpoint, the shape in current model is torch.Size([16]).
	size mismatch for 4.weight: copying a param with shape torch.Size([1, 32]) from checkpoint, the shape in current model is torch.Size([1, 16]).
```

如果连层的名字都对不上，报错会换成 `Missing key(s)` 和 `Unexpected key(s)`：

```python
nn.Linear(1, 1).load_state_dict(torch.load("model.pt"))
```

```text
RuntimeError: Error(s) in loading state_dict for Linear:
	Missing key(s) in state_dict: "weight", "bias".
	Unexpected key(s) in state_dict: "0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias".
```

`Missing` 是模型需要、文件里没有的；`Unexpected` 是文件里有、模型不需要的。遇到这类报错，先对照保存时的模型定义。

**坑 2：保存整个模型对象**

`torch.save(model, "model.pt")` 也能存下文件，但不推荐这样用。从 PyTorch 2.6 开始，`torch.load` 默认只允许读取纯数值（`weights_only=True`），读这种文件会报错：

```text
UnpicklingError: Weights only load failed. This file can still be loaded, to do so you have two options, do those steps only if you trust the source of the checkpoint.
(1) In PyTorch 2.6, we changed the default value of the `weights_only` argument in `torch.load` from `False` to `True`. ...
```

这个限制是为了安全：这种文件里可以夹带可执行的代码。统一用 `torch.save(model.state_dict())` 就不会遇到这个问题。

**坑 3：以为 `state_dict` 是一份拷贝**

见第 2 节。想保留某一时刻的参数，要 `copy.deepcopy` 或者立刻保存。

**坑 4：只在训练结束时保存**

训练几小时后程序崩溃，如果之前一次都没存，就只能从头再来。应该定期存检查点，比如每 10 个 epoch 存一次。

**坑 5：推理时忘了 `model.eval()`**

加载模型后直接预测，`Dropout` 还在随机丢弃输入，同一个输入每次得到不同的结果。只要模型里有 `Dropout` 或 `BatchNorm`，推理前一定要 `eval()`。

**坑 6：检查点里存了带梯度的张量**

第 4 节的检查点里，loss 存的是 `loss.item()`。如果直接存 `loss` 这个张量，文件会连带存下一大堆梯度计算记录，文件变大，读回来还带着不需要的信息。存数字就够了。

## 10. 本节练习

1. 把第 3 节的模型换成第 7 课的三分类模型，保存再加载，确认输出一致。
2. 把第 4 节的检查点里去掉 `opt_state`，改成只保存模型参数，再从第 21 个 epoch 接着训练，比较 loss 和不间断训练的结果。
3. 在第 6 节的代码里，把 `copy.deepcopy(model.state_dict())` 改成 `model.state_dict()`，观察 `best_state` 里的参数是否还会跟着模型变化。
4. 把学习率从 0.01 改成 0.1，重新跑第 4 节，比较恢复和不恢复优化器状态的差别是否变大了。
5. 思考题：如果训练时用了 `shuffle=True` 的 DataLoader，只保存模型和优化器状态，恢复后的训练和"从未中断"还完全一样吗？还有什么是没保存的？

## 下一课预告

**过拟合与正则化**——怎么判断模型是"学会了"还是"背下来了"：训练集和验证集的划分、Dropout、权重衰减，以及第 6 节"只保存最好的模型"真正发挥作用的时候。
