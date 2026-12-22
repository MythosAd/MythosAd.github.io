---
title: "μP ，Maximal Update Parametrization介绍"
date: 2025-08-25
lang: zh
topic: Theory
description: "小模型上调好的超参数怎样迁移到大模型：从前向、反向和更新量的尺度出发，推导 SGD、Adam、Muon 的初始化与学习率缩放。"
paper: "https://arxiv.org/abs/2203.03466"
cover: ./cover.png
coverCaption: "八种宽度下损失随学习率的变化（示意）：采用 μP 后，最优学习率不随宽度移动。"
---

由于计算成本和计算规模的原因，我们不可能在大型的LLM模型上基于几万张卡做参数调优，并且过大的参数空间，也不可能消耗这么大资源做参数搜索。因此，是否存在一种技术可以指导从小型模型的参数调整到超大的模型呢？答案是肯定的，今天就来介绍一篇论文 ([Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/pdf/2203.03466))。

首先定义：**μP (Maximal Update Parametrization)** 是研究超参数随模型尺度变换的规律。即在一个小模型上搜索最优的超参数组合，然后迁移到大模型上，这就是μP的使用场景和使用方法。

推导该规律的核心思想，是让模型的以下几个方面**不**随着模型尺度的变化而发生明显变化：

1.  前向传播中激活值的尺度
2.  反向传播中梯度的尺度
3.  训练过程中参数更新的尺度

### 1. 前向传播 (Forward Propagation)

为了维持前向传播的稳定性，我们需要保证网络中每一层输出的方差和输入的方差大致相同。衡量尺度稳定性的一个常用指标是均方根（Root Mean Square, RMS）。

#### 简要证明

我们首先设定一些基本假设，以便于推导：
*   权重 $W$ 和输入 $X$ 相互独立。
*   权重 $W$ 的每个元素和输入 $X$ 的每个元素都独立同分布，并且均值为0。
*   偏置项 $b$ 初始化为0，因此在方差计算中可以忽略。

**场景一：线性层**

对于一个简单的线性层 $Y = WX$ ，其中权重矩阵 $W \in \mathbb{R}^{d_{out} \times d_{in}}$，输入向量 $X \in \mathbb{R}^{d_{in}}$。输出向量 $Y$ 的任意一个元素 $y_i$ 可以表示为：

$y_i = \sum_{j=1}^{d_{in}} W_{ij}X_j$

我们要计算 $y_i$ 的方差 $Var(y_i)$。由于 $W_{ij}$ 和 $X_j$ 的均值都为0且相互独立，我们可以得到：

$Var(y_i) = Var(\sum_{j=1}^{d_{in}} W_{ij}X_j)$

因为各项相互独立，和的方差等于方差的和：

$Var(y_i) = \sum_{j=1}^{d_{in}} Var(W_{ij}X_j)$

对于两个独立的零均值随机变量A和B，$Var(AB) = Var(A)Var(B)$。因此：

$Var(y_i) = \sum_{j=1}^{d_{in}} Var(W_{ij})Var(X_j)$

因为权重和输入是独立同分布的，所以 $Var(W_{ij})$ 和 $Var(X_j)$ 对于所有的 $i, j$ 都是常数，我们记为 $Var(W)$ 和 $Var(X)$。上式可以简化为：

$Var(y_i) = d_{in} \cdot Var(W) \cdot Var(X)$

为了保证前向传播的稳定性，我们希望输出的方差等于输入的方差，即 $Var(y_i) = Var(X)$。 那么必须满足：

$d_{in} \cdot Var(W) = 1 \implies Var(W) = \frac{1}{d_{in}}$

这就是 **LeCun初始化**：“权重从均值为0、方差为 $\frac{1}{d_{in}}$ 的分布中随机初始化”。

**场景二：线性层 + ReLU激活**

如果在网络层中加入ReLU激活函数，即 $Y = \phi(WX)$，其中 $\phi$ 是ReLU函数。

我们沿用上面的推导，令 $Z=WX$。我们已经知道 $Var(z_i) = d_{in} \cdot Var(W) \cdot Var(X)$。现在我们需要计算 $y_i = ReLU(z_i)$ 的方差。

ReLU函数会将所有负值置为0。假设 $z_i$ 是一个以0为中心对称分布的随机变量（因为其均值为0），那么经过ReLU后，一半的输出会变为0。 这会导致输出的方差减半。具体来说，可以证明：

$Var(ReLU(z_i)) = \frac{1}{2} Var(z_i)$

因此，激活后的方差为：

$Var(y_i) = \frac{1}{2} d_{in} \cdot Var(W) \cdot Var(X)$

同样，为了使输出方差和输入方差相等，即 $Var(y_i) = Var(X)$，我们需要：

$\frac{1}{2} d_{in} \cdot Var(W) = 1 \implies Var(W) = \frac{2}{d_{in}}$

这就是 **Kaiming初始化**（或称He初始化）：“权重从均值为0、方差为 $\frac{2}{d_{in}}$ 的分布中随机初始化”。 这种初始化方法专为ReLU及其变种激活函数设计，能够有效缓解深度网络中的梯度消失问题。

### 结论一

要保证前向传播的稳定性，权重初始化应满足其**方差与输入神经元数量 $d_{in}$ 成反比**。具体来说：

*   对于线性或Sigmoid/Tanh等激活函数，应采用 LeCun 初始化，使方差为 $\frac{1}{d_{in}}$。

*   对于ReLU及其变种激活函数，应采用 Kaiming 初始化，使方差为 $\frac{2}{d_{in}}$。

### 2. 反向传播中梯度的尺度

在前向传播中，我们关心的是激活值（$Y$）的尺度稳定性。在反向传播中，我们关心的则是梯度（$\frac{\partial L}{\partial X}$）的尺度稳定性，即从后一层传到前一层的梯度，其尺度不应随网络宽度变化。

我们首先写出梯度计算的核心公式。假设 $Y = \phi(WX)$，根据链式法则，我们有：

*   **参数的梯度**：
    $\frac{\partial L}{\partial W} = \frac{\partial L}{\partial Y} \frac{\partial Y}{\partial W} = \left( \frac{\partial L}{\partial Y} \otimes \phi'(WX) \right) X^\top$

*   **向前传播的梯度**：
    $\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} \frac{\partial Y}{\partial X} = W^\top \left( \frac{\partial L}{\partial Y} \otimes \phi'(WX) \right)$

其中，$\otimes$ 是哈达玛积（element-wise product），$\phi'$ 是激活函数 $\phi$ 的导函数。
看到 $\frac{\partial L}{\partial X}$（损失对输入的梯度）可能会让人困惑：我们的目标是更新权重 $W$，为什么还要计算对输入 $X$ 的梯度呢？
在一个多层神经网络中，为了求得更深层（例如第 $k$ 层）的权重梯度 $\frac{\partial L}{\partial W_k}$，我们需要将梯度从输出层一步步地传回来。
根据链式法则，计算第 $k$ 层权重梯度的公式可以分解为：
$$
\frac{\partial L}{\partial W_k} = \frac{\partial L}{\partial Y_k} \frac{\partial Y_k}{\partial W_k}
$$
其中：

*   $\frac{\partial Y_k}{\partial W_k}$ 是**本层**的“局部梯度”，它只依赖于本层的输入 $X_k$ 和权重 $W_k$，计算起来很简单。

*   $\frac{\partial L}{\partial Y_k}$ 是从**后续所有层**传递到本层的“上游梯度”。这个梯度我们无法直接得到。

这里的关键在于，第 $k$ 层的输出 $Y_k$ 正是第 $k+1$ 层的输入 $X_{k+1}$。因此，我们需要的“上游梯度” $\frac{\partial L}{\partial Y_k}$，其实就是后一层计算出的**对它输入的梯度** $\frac{\partial L}{\partial X_{k+1}}$。
$$
\frac{\partial L}{\partial Y_k} = \frac{\partial L}{\partial X_{k+1}}
$$
所以，每一层计算 $\frac{\partial L}{\partial X}$ 的目的，就是为了将这个梯度作为“误差信号”传递给它的前一层，使得前一层能够完成其自身权重梯度的计算。

为了进行尺度分析，我们需要关注这些运算如何随网络宽度（$d_{in}, d_{out}$）变化。注意到一个关键事实：我们常用的激活函数（如ReLU, Tanh, Sigmoid），其导函数 $\phi'$ 的输出值通常被一个与模型尺度无关的常数所界定（例如，ReLU的导数是0或1）。因此，在分析数量级时，我们可以认为 $\phi'(XW)$ 这一项是 $O(1)$ 的，它不引入与 $d_{in}$ 或 $d_{out}$ 相关的缩放因子。

基于此，我们可以简化梯度公式的尺度关系：

$\frac{\partial L}{\partial W} \sim \frac{\partial L}{\partial Y} X^\top$

$\frac{\partial L}{\partial X} \sim W^\top \frac{\partial L}{\partial Y}$

现在我们来分析第二个公式，即向前传播的梯度。这个过程可以看作是将梯度 $\frac{\partial L}{\partial Y}$（维度为 $d_{out}$）通过矩阵 $W^\top$（维度为 $d_{in} \times d_{out}$）传播，得到梯度 $\frac{\partial L}{\partial X}$（维度为 $d_{in}$）。

这与前向传播 $Y = XW$ 的结构惊人地相似。在前向传播中，为了维持 $Var(Y) \approx Var(X)$，我们要求 $Var(W) = \frac{c}{d_{in}}$。同理，为了在反向传播中维持梯度尺度的稳定，即 $Var(\frac{\partial L}{\partial X}) \approx Var(\frac{\partial L}{\partial Y})$，我们需要对参与运算的矩阵 $W^\top$ 进行类似的约束。

在 $\frac{\partial L}{\partial X} \sim W^\top\frac{\partial L}{\partial Y}$ 这个运算中，“输入”的维度是 $d_{out}$。因此，为了保持方差稳定，我们需要 $W^\top$ 的权重方差满足 $Var(W_{ji}) = \frac{c}{d_{out}}$，这等价于 $Var(W_{ij}) = \frac{c}{d_{out}}$。

这就引出了 **Fan-out 初始化**：“权重从均值为0、方差正比于 $\frac{1}{d_{out}}$ 的分布中随机初始化。”

此时，一个矛盾出现了：

*   **前向传播**要求 $Var(W) \propto \frac{1}{d_{in}}$ (Fan-in)

*   **反向传播**要求 $Var(W) \propto \frac{1}{d_{out}}$ (Fan-out)

当 $d_{in} \neq d_{out}$ 时，这两个要求无法同时满足。为了解决这个冲突，Glorot和Bengio提出了一个折中策略：

**Xavier (Glorot) 初始化**：“权重从均值为0、方差为 $\frac{2}{d_{in} + d_{out}}$ 的分布中随机初始化。”

这种方法也被称为 “fan_avg 初始化”，因为它对 fan-in 和 fan-out 取了算术平均。Xavier 初始化试图同时兼顾前向和反向的稳定性，但也可以说两者都没能完美兼顾。

---

### 3. 训练过程中参数更新的尺度

前面我们分析了如何通过特定的初始化策略来稳定前向传播的激活值尺度和反向传播的梯度尺度。然而，这仅仅保证了在训练开始的“第0步”模型的初始状态是稳定的。

在训练过程中，参数 $W$ 会被不断更新。一个理想的参数化方案应该保证**参数更新的幅度**本身也具有尺度不变性，从而使得在小模型上调好的最优学习率等超参数可以被成功迁移到大模型上。要实现这一点，我们就必须分析损失函数的增量 $ΔL$。

#### 3.1 损失增量与学习率的关系

有了前向和反向传播的尺度分析，我们就可以进一步探究损失函数（Loss）的增量，并理解为何学习率需要随模型尺度进行调整。

当权重从 $W$ 更新到 $W + \Delta W$ 时，根据泰勒一阶展开，损失函数的变化量约为：

$\Delta L = L(W + \Delta W) - L(W) \approx \langle \frac{\partial L}{\partial W}, \Delta W \rangle_F$

这里的 $\langle \cdot, \cdot \rangle_F$ 是弗罗贝尼乌斯内积（Frobenius inner product），即把矩阵展平成向量后计算内积。

在标准的梯度下降中，参数更新的步长为 $\Delta W = -\eta \frac{\partial L}{\partial W}$，其中 $\eta$ 是学习率。代入上式，我们得到：

$\Delta L \approx -\eta \left\| \frac{\partial L}{\partial W} \right\|_F^2$

结合上一节的尺度分析 $\frac{\partial L}{\partial W} \sim \frac{\partial L}{\partial Y} X^\top$，我们可以得到损失增量的尺度关系：

$\Delta L \sim -\eta \left\| \frac{\partial L}{\partial Y} X^\top  \right\|_F^2$

这个式子揭示了为什么同一个学习率 $\eta$ 不能跨模型尺度使用。我们可以分解来看：

1.  **维度分析**：假设批大小为 $b$，那么 $X^\top$ 是一个 $b \times d_{in}$ 的矩阵，而 $\frac{\partial L}{\partial Y}$ 是一个 $d_{out} \times b$ 的矩阵。它们的乘积 $\frac{\partial L}{\partial Y} X^\top$ 是一个 $d_{out} \times d_{in}$ 的矩阵。
2.  **范数计算**：$\left\| \cdot \right\|_F^2$ 是将这个 $d_{out} \times d_{in}$ 矩阵的所有元素的平方相加。
3.  **元素尺度**：现在我们来分析矩阵 $\frac{\partial L}{\partial Y} X^\top$ 中单个元素的尺度。它的每个元素都是一个 $b$ 维向量的内积。通常，损失函数 $L$ 是对一个批次（batch）的样本计算得到的平均损失，这意味着计算梯度时已经包含了一个 $\frac{1}{b}$ 的因子。如果我们已经通过恰当的初始化，使得前向的 $X$ 和反向的 $\frac{\partial L}{\partial Y}$ 中每个元素的方差都稳定在 $O(1)$，那么经过包含 $\frac{1}{b}$ 因子的 $b$ 维内积后，结果矩阵中每个元素的方差也应该是 $O(1)$ 的。
4.  **总和尺度**：基于第3点，$\left\| \frac{\partial L}{\partial Y}X^\top \right\|_F^2$ 是 $d_{out} \times d_{in}$ 个 $O(1)$ 的平方和。因此，其总和的量级为 $O(d_{out} \times d_{in})$。

最终，我们得到的结论是，损失增量的尺度为：

$\Delta L \sim O(\eta \cdot d_{out} \cdot d_{in} )$

这个结论至关重要。它表明，如果我们保持学习率 $\eta$ 不变，并将模型从小尺度（小的 $d_{out}, d_{in}$）放大到大尺度（大的 $d_{out}, d_{in}$），那么每一步的损失更新量 $\Delta L$ 将会爆炸式增长。这会导致训练过程极不稳定，完全无法复现小模型上的收敛轨迹，甚至因为“步子迈得太大”而导致模型无法收敛。

一个自然的想法是：让学习率 $\eta \propto \frac{1}{d_{in}d_{out}}$ 来抵消这个缩放效应。然而，实际情况更为复杂，由于 fan-in 和 fan-out 的矛盾，我们无法同时完美地稳定前向和反向传播，这使得“每个元素都是 $O(1)$”的这个假设在标准参数化（Standard Parametrization, SP）下并不完全成立，从而需要更精细的调整策略。

#### 3.2 建立一个具体的分析模型

为了更精确地研究超参数随模型尺度的缩放规律，我们定义一个具体的模型簇。假设我们的任务是训练一个 $\mathbb{R}^{d_{in}} \mapsto \mathbb{R}^{d_{out}}$ 的模型，其中 $d_{in}$ 和 $d_{out}$ 由数据决定，是固定不变的常数。我们可以改变的是模型的中层宽度。

我们考虑如下的模型结构：

$Y_{in} = W_{in} X$

$Y_{out} = \text{NN}(Y_{in}, \Theta)$

$Z = W_{out} Y_{out}$

其中：

*   $X$ 是输入，维度为 $d_{in} × b$ (b是批大小)。

*   $W_{in}$ 是输入层权重，维度为 $d × d_{in}$。

*   $Y_{in}$ 是输入层激活值，维度为 $d × b$。

*   $NN$ 是任意一个 $\mathbb{R}^{d} \mapsto \mathbb{R}^{d}$ 的神经网络，其参数为 $Θ$。

*   $Y_{out}$ 是 $NN$ 的输出，维度为 $d × b$。

*   $W_{out}$ 是输出层权重，维度为 $d_{out} × d$。

*   $Z$ 是最终输出，维度为 $d_{out} × b$。

*   $d$ 是我们常说的隐藏层维度（hidden size），也是我们可以随意调大以提升模型规模的**关键尺度变量**。

*   μP 的目标就是研究最优超参数（如学习率）关于 $d$ 的变化规律。

更具体地，我们假设 $NN$ 是一个 $K$ 层的 MLP：

$H_0 = Y_{in}$

$H_{k+1} = \phi(W_{k+1} H_k)$ for $k=0, \dots, K-1$

$Y_{out} = H_K$

这里 $Θ = {W_1, ..., W_K}$，且所有的 $W_k$ 都是 $d × d$ 的方阵。对于方阵，fan-in 和 fan-out 初始化是等价的，因此可以同时满足前向和反向的稳定性要求，确保 $NN$ 内部是尺度稳定的。值得注意的是，在实践中，多个这样的方阵操作常被合并为一个更大的矩阵以提高计算效率。例如，一个$d × 4d$的权重矩阵可以被视为四个$d × d$方阵的水平拼接（Concatenation）。

#### 3.3 组装：推导不同层的学习率缩放率

有了具体的模型后，我们可以分析不同部分参数（$W_{in}$, $Θ$, $W_{out}$）的梯度，并推导它们对应的学习率，目标是让每一部分的 $ΔL$ 都保持 $O(1)$。

梯度的近似表达式为：

$\frac{\partial L}{\partial W_{out}} = \frac{\partial L}{\partial Z} Y_{out}^\top$

$\frac{\partial L}{\partial W_k} \sim (\dots) H_k^\top$  （省略了复杂的反向传播项）

$\frac{\partial L}{\partial W_{in}} = \frac{\partial L}{\partial Y_{in}} X^\top$


现在，我们来观察规律并推导学习率的缩放法则：

1.  **输出层 ($W_{out}$)**：
    *   $∂L/∂W_{out}$ 是一个 $d_{out} × d$ 的矩阵。
    *   由于 $Y_{out}$ 和 $∂L/∂Z$ 的元素尺度都是 $O(1)$，$∂L/∂W_{out}$ 的元素尺度也是 $O(1)$。
    *   $\left\| \frac{\partial L}{\partial W_{out}} \right\|_F^2$ 是 $d_{out} × d$ 个 $O(1)$ 元素的平方和。因为 $d_{out}$ 是常数，所以其量级为 $O(d)$。
    *   为了使 $ΔL_{out} ≈ -η_{out} * O(d)$ 保持为 $O(1)$，学习率必须满足： **$η_{out} ∝ 1/d$**。

2.  **中间层 ($W_k \in Θ$)**：
    *   $∂L/∂W_k$ 是一个 $d × d$ 的方阵。
    *   这里，μP 提出一个关键操作：**将 $W_{out}$ 的初始化方差从 $O(1/d)$ (fan-out) 调整为 $O(1/d²)$** (其合理性将在下一节解释)。
    *   在这个特殊设置下，可以推导出 $∂L/∂W_k$ 的元素均方根(RMS)为 $O(1/d)$。
    *   因此，$\left\| \frac{\partial L}{\partial W_k} \right\|_F^2$ 是 $d²$ 个 $O(1/d^2)$ 元素的平方和，其总量级为 $d^2 * O(1/d^2) = O(1)$。
    *   为了使 $ΔL_k ≈ -η_k * O(1)$ 保持为 $O(1)$，学习率**无需随 $d$ 变化**： **$η_k ∝ 1$ (常数)**。

3.  **输入层 ($W_{in}$)**：
    *   $∂L/∂W_{in}$ 是一个 $d × d_{in}$ 的矩阵。
    *   与中间层类似，在 $W_{out}$ 的新初始化下，$∂L/∂W_{in}$ 的元素RMS也是 $O(1/d)$。
    *   $\left\| \frac{\partial L}{\partial W_{in}} \right\|_F^2$ 是 $d × d_{in}$ 个 $O(1/d²)$ 元素的平方和。因为 $d_{in}$ 是常数，所以其总量级为 $O(d * 1/d²) = O(1/d)$。
    *   为了使 $ΔL_{in} ≈ -η_{in} * O(1/d)$ 保持为 $O(1)$，学习率必须放大以抵消衰减： **$η_{in} ∝ d$**。

#### 3.4 补充约束：特征更新的稳定性

上述推导依赖于一个关键但尚未证明的假设：我们将 $W_{out}$ 的初始化方差设为 $∝ 1/d²$。为什么要做这个看似武断的调整？

原因是，仅仅要求 $ΔL = O(1)$ 这个宏观指标是不够的，它允许多种解。例如，如果 $Var(W_{out}) ∝ 1/d$，我们可以通过统一调整所有层的学习率 $η ∝ 1/d$ 同样使 $ΔL$ 稳定。

为了得到唯一的缩放法则，我们需要引入一个更强的、来自模型内部的约束：**模型每一层输出的特征（激活值）的变化量也应具有尺度不变性。**

考虑中间层 $H_k = \phi(W_k H_{k-1})$。当参数 $W_k$ 更新为 $W_k + ΔW_k$ 时，它带来的输出变化（忽略激活函数和输入变化的影响）约为：

$\Delta H_k \approx (W_k + \Delta W_k)H_{k-1} - W_k H_{k-1} = (\Delta W_k) H_{k-1}$

*   $ΔW_k$ 的维度是 $d × d$，$H_{k-1}$ 的维度是 $d × b$。
*   $ΔH_k$ 中每个元素的计算，都涉及到 $d$ 维向量的内积（$ΔW_k$ 的某一行与 $H_{k-1}$ 的某一列）。
*   与初始化时权重和输入独立不同，$ΔW_k$ 是梯度的函数，与 $H_{k-1}$ 相关。一个 $d$ 维内积操作会引入一个与 $d$ 相关的尺度因子。

为了让特征更新 $ΔH_k$ 的尺度保持稳定（即 $RMS(ΔH_k) = O(1)$），我们必须对参数更新量 $ΔW_k$ 的尺度施加约束。可以推导，这要求：

**$RMS(ΔW_k) = O(1/d)$**

这个对参数更新量本身提出的新约束，当它与 $ΔL = O(1)$ 的要求相结合时，便可以唯一地确定之前章节中提出的初始化和学习率缩放方案是正确的选择。它从根本上解释了为什么我们需要对 $W_{out}$ 进行特殊的 $Var(W_{out}) ∝ 1/d²$ 初始化，从而确保整个训练动态（而不仅是损失下降）在不同模型尺度下保持一致。


### 4. 将μP分析推广到其他优化器

前面的分析都是基于最基础的 `SGD` 优化器。然而，在实践中我们更常使用像 `Adam` 这样的自适应优化器。μP框架同样可以应用于这些优化器，但需要对它们的更新行为进行适当的近似。

#### 4.1 Adam优化器的μP分析

对于 `Adam` 优化器，我们通常使用 `SignSGD` 近似来进行数量级的分析。`SignSGD` 的核心思想是，参数的更新方向由梯度的符号决定，而不是其大小。

*   **更新规则近似**:
    $\Delta W \approx -\eta \cdot \text{sign}\left(\frac{\partial L}{\partial W}\right)$
*   **损失增量近似**:
    $\Delta L \approx \langle \frac{\partial L}{\partial W}, \Delta W \rangle_F \approx -\eta \left\langle \frac{\partial L}{\partial W}, \text{sign}\left(\frac{\partial L}{\partial W}\right) \right\rangle_F = -\eta \sum_{i,j} \left| \frac{\partial L}{\partial W_{ij}} \right| = -\eta \left\| \frac{\partial L}{\partial W} \right\|_1$
    这里的 $\| \cdot \|_1$ 指的是L1范数，即矩阵所有元素的绝对值之和。

现在，我们模仿 `SGD` 的过程，使用L1范数来分析 `Adam` 的学习率缩放规律：

1.  **输出层 ($W_{out}$)**:
    *   梯度 $\frac{\partial L}{\partial W_{out}}$ 的维度为 $d_{out} \times d$，其元素的均方根（RMS）为 $O(1)$。
    *   $\left\| \frac{\partial L}{\partial W_{out}} \right\|_1$ 是 $d_{out} \times d$ 个 $O(1)$ 元素的绝对值之和。因为 $d_{out}$ 是常数，所以其总量级为 $O(d)$。
    *   为了使 $\Delta L_{out} \approx -\eta_{out} \cdot O(d)$ 保持为 $O(1)$，学习率必须满足： **$\eta_{out} \propto 1/d$**。

2.  **中间层 ($W_k$)**:
    *   我们沿用之前的关键假设：$Var(W_{out}) \propto 1/d^2$。这使得梯度 $\frac{\partial L}{\partial W_k}$ 的元素RMS为 $O(1/d)$。
    *   $\left\| \frac{\partial L}{\partial W_k} \right\|_1$ 是 $d \times d$ ($d^2$) 个 $O(1/d)$ 元素的绝对值之和，其总量级为 $d^2 \cdot O(1/d) = O(d)$。
    *   为了使 $\Delta L_k \approx -\eta_k \cdot O(d)$ 保持为 $O(1)$，学习率需要相应地缩放： **$\eta_k \propto 1/d$**。

3.  **输入层 ($W_{in}$)**:
    *   梯度 $\frac{\partial L}{\partial W_{in}}$ 的元素RMS同样为 $O(1/d)$。
    *   $\left\| \frac{\partial L}{\partial W_{in}} \right\|_1$ 是 $d \times d_{in}$ 个 $O(1/d)$ 元素的绝对值之和。因为 $d_{in}$ 是常数，其总量级为 $d \cdot O(1/d) = O(1)$。
    *   由于损失增量已经与尺度 $d$ 无关，学习率也无需随尺度改变： **$\eta_{in} \propto 1$** (常数)。

#### 4.2 Muon优化器的μP分析

与 `Adam` 用 `SignSGD` 近似类似，我们可以用 `MSignSGD` 来近似 `Muon` 优化器。

*   **更新规则近似**:
    $\Delta W \approx -\eta \cdot \text{msign}\left(\frac{\partial L}{\partial W}\right)$
*   **损失增量近似**:
    $\Delta L \approx -\eta \left\| \frac{\partial L}{\partial W} \right\|_*$
    这里的 $\| \cdot \|_*$ 指的是核范数（Nuclear Norm），即矩阵所有奇异值之和。
*   **进一步近似**: 计算核范数较为复杂。我们知道，弗罗贝尼乌斯范数 $\| \cdot \|_F$ 是奇异值的平方和的平方根。在数量级分析中，我们常用弗罗贝尼乌斯范数来近似核范数。因此：
    $\Delta L \approx -\eta \left\| \frac{\partial L}{\partial W} \right\|_F$

现在，我们使用弗罗贝尼乌斯范数来分析 `Muon` 的学习率缩放规律：

1.  **输出层 ($W_{out}$)**:
    *   梯度 $\frac{\partial L}{\partial W_{out}}$ 的元素RMS为 $O(1)$。
    *   $\left\| \frac{\partial L}{\partial W_{out}} \right\|_F$ 是 $d_{out} \times d$ 个 $O(1)$ 元素的平方和的平方根，其量级为 $\sqrt{O(d)} = O(\sqrt{d})$。
    *   为了使 $\Delta L_{out} \approx -\eta_{out} \cdot O(\sqrt{d})$ 保持为 $O(1)$，学习率需满足： **$\eta_{out} \propto 1/\sqrt{d}$**。

2.  **中间层 ($W_k$)**:
    *   在 $Var(W_{out}) \propto 1/d^2$ 的假设下，梯度 $\frac{\partial L}{\partial W_k}$ 的元素RMS为 $O(1/d)$。
    *   $\left\| \frac{\partial L}{\partial W_k} \right\|_F$ 是 $d^2$ 个 $O(1/d^2)$ 元素的平方和的平方根，其量级为 $\sqrt{d^2 \cdot O(1/d^2)} = \sqrt{O(1)} = O(1)$。
    *   因此，学习率无需随尺度改变： **$\eta_k \propto 1$** (常数)。

3.  **输入层 ($W_{in}$)**:
    *   梯度 $\frac{\partial L}{\partial W_{in}}$ 的元素RMS同样为 $O(1/d)$。
    *   $\left\| \frac{\partial L}{\partial W_{in}} \right\|_F$ 是 $d \times d_{in}$ 个 $O(1/d^2)$ 元素的平方和的平方根，其量级为 $\sqrt{d \cdot O(1/d^2)} = \sqrt{O(1/d)} = O(1/\sqrt{d})$。
    *   为了抵消这个影响，学习率反而需要放大： **$\eta_{in} \propto \sqrt{d}$**。

*(注：这里的 `Muon` 分析沿用了“$Var(W_{out}) \propto 1/d^2$”的结论，该结论的严格推导依赖于特征更新稳定性的约束。然而，该约束本身可能基于一个“更新量是逐元素的”假设，而 `Muon` 并非如此。因此，这里的分析是一种简化和类比，而非严格推导。)*

### 5. 结论汇总与展望

#### 5.1 结论汇总

我们将上述所有结论汇总在下表中，需要强调的是，表中的关系都是“正比于”($\propto$)，而非“等于”。

| 参数 | 初始化/学习率 | `SGD` | `Adam` | `Muon` |
| :--- | :--- | :---: | :---: | :---: |
| **$W_{in}$** | 方差 | $1/d_{in}$ | $1/d_{in}$ | $1/d_{in}$ |
| | 学习率 | $\propto d$ | $\propto 1$ | $\propto \sqrt{d}$ |
| **$W_k$** | 方差 | $1/d$ | $1/d$ | $1/d$ |
| | 学习率 | $\propto 1$ | $\propto 1/d$ | $\propto 1$ |
| **$W_{out}$**| 方差 | $1/d^2$ | $1/d^2$ | $1/d^2$ |
| | 学习率 | $\propto 1/d$ | $\propto 1/d$ | $\propto 1/\sqrt{d}$ |

在实践中，可以根据需求对这些规则进行微调。例如，当使用 `Muon` 优化器时，我们可能只在中间层使用它，而在输入和输出层仍然使用 `Adam`。这将导致学习率的缩放规则发生相应的变化。

#### 5.2 文章小结与展望

本文以尽可能简明清晰的方式介绍了μP（Maximal Update Parametrization），这是一套旨在研究超参数跨模型尺度迁移规律的理论框架。基于μP，我们可以在小模型上以相对较小的成本仔细搜索超参数（主要是学习率和初始化方案），然后将这些规律迁移到大模型上，从而显著降低大模型的训练成本。

客观来讲，这里的介绍和分析还比较初步。例如，我们忽略了偏置项（Bias）的分析，没有评估结论在 `MLP` 以外架构（如 `Transformer`）的通用性，也没有仔细考虑归一化层（Normalization）和残差连接（Residual Connection）的作用。

个人认为，其中最关键的待分析项是归一化层和残差连接。特别是归一化层，它能够在很大程度上解耦网络稳定性和权重初始化之间的强绑定关系，从而为参数化方案带来更大的自由度和可能性。这些都为未来的研究留下了广阔的空间。
