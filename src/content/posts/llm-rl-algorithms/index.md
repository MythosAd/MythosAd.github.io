---
title: "LLM强化学习算法思考"
date: 2025-08-27
lang: zh
topic: Reinforcement learning
description: "预训练、SFT 和强化学习微调的目标函数有什么不同，熵怎样解释它们的行为，以及两个改进猜想：非对称 KL 约束和信息瓶颈思维链。"
cover: ./cover.png
coverCaption: "同一组 26 个词元的 softmax 分布，自上而下温度逐行降低，熵随之减小。圆点面积表示概率。"
---

## 引言：LLM中的强化学习与传统RL的区别

大型语言模型（LLM）的训练范式通常包含三个核心阶段：预训练（Pre-training）、监督微调（Supervised Fine-tuning, SFT）和强化学习微调（Reinforcement Learning Fine-tuning, RLFT）。其中，RLFT阶段借鉴了强化学习的思想，但其应用方式与机器人控制或棋类游戏等传统领域中的强化学习存在显著差异。本文旨在梳理这三个阶段的目标函数，并深入探讨LLM强化学习的独特之处、最新研究发现及其对模型行为的影响。

## 第一阶段：预训练 (Pre-training) - 无监督的知识压缩

预训练是LLM获取世界知识和语言规律的基础。在这个阶段，模型在海量的文本数据上进行训练，其核心任务是预测下一个词元（token）。其损失函数是一个标准的交叉熵损失：

$$
L_{\text{pretrain}} = \sum_{i} -\log p(t_i | t_{<i})
$$

其中，$t_i$ 是序列中的当前词元，$t_{<i}$ 是其前面的所有词元。整个训练语料库中的所有词元都会被计算在内。

这个过程可以被巧妙地视为一种**算术压缩**。一个优秀的语言模型能够以高概率准确预测下一个词元，这意味着它捕捉到了数据中的冗余和模式。在信息论中，更可预测的事件可以用更少的比特来编码。同样，一个好的LLM相当于一个高效的数据压缩器：给定一段前文，它能以极高的压缩率（即高概率）“解压”出后续的文本。

正是基于这种联系，学术界早期就将语言模型视为“压缩器”，并使用**困惑度（Perplexity, PPL）** 作为衡量模型性能的关键指标。PPL可以被理解为模型在预测下一个词元时不确定性的量度，其定义为对数似然的指数：

$$
\text{PPL} = \exp\left( -\frac{1}{N} \sum_{i=1}^{N} \log p(t_i | t_{<i}) \right)
$$

PPL越低，代表模型的预测越准确，不确定性越小，其对语言规律的建模能力越强，压缩效果也越好。

## 第二阶段：监督微调 (Supervised Fine-tuning, SFT) - 对齐特定任务

SFT阶段的目标是让模型学会遵循指令、以特定的格式进行对话或完成特定任务。它使用一个规模小得多但质量更高的“指令-回答”数据集进行训练。

尽管任务目标变了，但其底层的损失函数在形式上与预训练阶段保持一致，依然是最大化序列的对数似然：

$$
L_{\text{SFT}} = \sum_{i=|P|}^{|P|+|A|} -\log p(t_i | t_{<i}, P)
$$

这里的关键区别在于，损失的计算只针对“回答”（Answer, A）部分的词元，而“指令”（Prompt, P）部分的词元则作为条件，不计入损失。这本质上是在学习一个**以指令为条件的概率分布**，旨在模仿高质量的范例回答。

## 第三阶段：强化学习微调 (Reinforcement Learning Fine-tuning, RLFT) - 超越模仿，优化偏好

RLFT阶段旨在根据人类偏好或特定标准（如事实准确性、代码正确性）来进一步优化模型，而不是简单地模仿数据集。

在LLM的强化学习框架中，各个概念的对应关系如下：
*   **状态 (State)**：Prompt加上模型已经生成的部分词元序列 $s_t = (P, t_1, ..., t_{t-1})$。
*   **动作 (Action)**：生成下一个词元 $a_t = t_t$。
*   **轨迹 (Trajectory)**：从输入Prompt开始，到生成完整回答结束的整个词元序列。

然而，LLM的生成过程与传统RL环境有根本不同。文本生成是一个**单向递增的序列**，状态空间极其庞大且不存在循环。这种“非遍历性”带来了两大挑战：
1.  **无法重访状态**：在一个轨迹中，每个状态都是独一无二的，不可能回到之前的状态进行重新采样。
2.  **信用分配难题**：奖励（Reward）通常在整个序列生成完毕后才能获得（例如，判断整个回答是否有用）。传统RL中的时序差分（TD）等算法依赖于对单个状态或状态-动作对价值的精确估计，但这在LLM中难以实现。我们很难判断最终的高奖励或低惩罚应该归功或归咎于生成过程中的哪一个具体词元。

### RLFT的目标函数

为了解决这些问题，当前主流的LLM强化学习算法（如PPO）采用了一种策略梯度方法，其核心思想是**为每个词元的对数概率分配一个权重**，这个权重反映了该词元对最终结果的贡献。简化后的损失函数可以表示为：

$$
L_{\text{RLFT}} = -\mathbb{E}_{(x,y) \sim \pi} [R(x, y) \log \pi(y|x)] \approx -\sum A(x,y) \log p(y|x)
$$

这里我们暂时忽略了重要性采样、K-L散度约束等复杂项。其中，$\log p$ 与SFT中的对数概率项一致，但它的权重不再是恒定的1，而是**优势函数 (Advantage, A)**。

*   当A由一个独立的**Critic模型**（价值模型）计算得出时，算法就演变成了**PPO**的形式。
*   当A由蒙特卡洛采样直接估算得出时，例如通过比较当前轨迹的奖励与一批样本的平均奖励，就构成了**GRPO (Group Relative Policy Optimization)** 类算法。其优势函数可以表示为：

$$
A(x, y_i) = \frac{r(x, y_i) - \text{mean}\{r(x, y_i)\}_{i=1}^{G}}{\text{std}\{r(x, y_i)\}_{i=1}^{G}}
$$

其中 $r(x, y_i)$ 是对生成序列$y_i$的奖励分数。这个公式的本质是，如果当前回答的奖励高于平均水平，则A为正，反之为负。

## RLFT如何影响模型行为？

近期的一系列研究揭示了SFT与RLFT在塑造模型能力上的深层差异。

#### 1. SFT是记忆，RLFT是泛化

SFT通过模仿高质量数据，更像是一种“记忆”或“行为克隆”。这种方式虽然能让模型快速学会特定格式和风格，但也可能带来“对齐税”（Alignment Tax），即过度拟合SFT数据的风格而损害了模型在预训练阶段学到的通用推理能力。相比之下，RLFT通过探索广阔的输出空间并根据奖励信号进行调整，展现出更强的泛化能力。它不是在“背诵”正确答案，而是在学习一个“通向”正确答案的策略。

#### 2. RLFT提升`pass@1`，但可能损害`pass@k`

一篇近期的研究论文指出，对于代码生成等任务，RLFT能够显著提升模型找到一个正确解的概率（`pass@1`）. 然而，它却无法提升，甚至会损害模型生成多个不同正确解的能力（`pass@k` for k > 1）. 尤其是在预训练语料中已包含大量代码的情况下，这种现象更为明显。这表明，RL算法倾向于将概率集中于少数几个它认为最优的解决方案上，从而降低了输出的多样性。([ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models](https://arxiv.org/pdf/2505.24864))

![九个任务上三个模型的 pass@k 曲线](./1.png "基座模型、训练中途和训练结束时的 pass@k，九个任务。来源：ProRL 论文图 4。")


#### 3. 从熵的视角理解SFT与RLFT

模型的输出多样性与其**词元分布的熵 (Entropy)** 息息相关。熵衡量了概率分布的不确定性。

*   **SFT的目标是熵减**：SFT的损失函数 $L = \sum -\log p$ 本质上是在最大化目标序列的概率。为了实现这一点，模型会将其概率分布向标准答案“收紧”，形成一个尖锐的峰值，从而降低该位置词元分布的熵 $H = -\sum p \log p$。

*   **RLFT的目标是动态调控熵**：RLFT的梯度更新 $\Delta\theta \propto A \cdot \nabla_{\theta} \log p$ 引入了优势函数A作为调节器。
    *   当**A为正值**（奖励高于平均值）时，更新方向与SFT相同，模型会提高该序列的概率，**降低局部熵**。
    *   当**A为负值**（奖励低于平均值，即“负样本”）时，更新方向相反。模型会主动降低该错误序列的概率。为了维持总概率为1，这些被“压制”的概率质量会重新分配给其他所有可能的词元，从而**增加了局部的熵**。

因此，当在RLFT中引入负样本时，模型学会的不仅仅是“要做什么”，更重要的是“不要做什么”。在一个稀疏的解空间中，避开已知的错误路径比死记硬背少数正确路径，能带来更好的泛化能力。

#### 4. 拒绝采样与Base Model的潜力

既然负样本在RLFT中扮演着提升泛化的关键角色，一个自然的问题是：我们能否用更简单的方式利用这个思想？一些早期研究发现，仅仅使用**拒绝采样微调 (Rejection Sampling Fine-tuning, RFT)**，即只用奖励模型筛选出的高质量正样本进行SFT式的训练，就能达到极高的样本效率，获得与完整RL相当甚至更好的效果。这证明了高质量的正样本和隐式的负样本信息（被拒绝的样本）对于模型优化的重要性。

这进一步引出一个直觉：如果SFT阶段可能引入“对齐税”，我们是否可以直接从预训练好的**Base Model**出发进行RLFT？虽然早期的实验（如DeepSeek-V2）并未发现显著差异，但最近一篇名为《Tricks or Traps? A Deep Dive into RL for LLM Reasoning》的论文通过详细分析后认为，**从Base Model直接开始RLFT可以获得最佳的推理性能**. 这暗示SFT引入的归纳偏见可能限制了RLFT所能达到的最终高度。([Part I: Tricks or Traps? A Deep Dive into RL for LLM Reasoning](https://arxiv.org/abs/2508.08221))


## 算法改进方向的两个猜想

基于前文的分析，我们可以提出两个潜在的算法改进方向，旨在更有效地利用强化学习来提升大型语言模型的性能。

### 猜想一：非对称KL散度约束 (Asymmetric KL Divergence Constraint)

**核心问题：**
在标准的PPO算法中，KL散度约束被同等地应用于所有样本，以防止模型策略偏离初始的参考模型（`π_ref`）太远。然而，正样本（高奖励）和负样本（低奖励）在优化过程中扮演的角色截然不同。对于负样本，梯度更新会降低其生成概率，并将这部分概率质量重新分配到词汇表中的所有其他词元上。由于正确答案的路径在巨大的输出空间中是极其稀疏的，这种重新分配很可能引入大量噪声，导致训练不稳定，减缓收敛速度。

**改进思路：**
我们可以设计一种**非对称的KL散度约束机制**：

1.  **对于负样本（Advantage < 0）：** 施加KL散度约束。当模型探索到一个错误的路径时，我们希望它“温和地”降低该路径的概率，而不是剧烈地改变其整体的概率分布。KL约束此时扮演着“稳定器”的角色，确保模型在“知错能改”的同时，不会破坏从预训练中学到的通用语言知识结构。

2.  **对于正样本（Advantage > 0）：** 放松甚至移除KL散度约束。当模型幸运地找到一条高奖励的正确路径时，我们希望它能够“大胆地”朝这个方向更新，最大化地吸收这次成功探索带来的信息。因为奖励信号是稀疏的，对难得的正样本进行更大幅度的强化，可能会显著提升学习效率。

通过这种方式，我们让模型在“犯错”时更加保守，避免引入噪声；在“做对”时更加激进，加速对稀疏奖励信号的学习。

### 猜想二：基于信息瓶颈理论的思维链（CoT）优化

**核心问题：**
当前的强化学习范式通常为整个生成序列提供一个单一的奖励分数，这对于优化长篇的、包含复杂推理步骤的思维链（Chain-of-Thought, CoT）来说，可能过于粗糙。我们不仅希望最终答案正确，更希望推理过程本身是高效、抽象且逻辑自洽的。

**改进思路：**
我们可以借鉴**信息瓶颈（Information Bottleneck, IB）理论**，将CoT的生成过程分解为两个阶段进行优化：**提问（Question, Q）-> 推理（Reasoning, R）-> 回答（Answer, A）**。

1.  **推理阶段 (Q -> R) 应鼓励“抽象”：** 推理链 `R` 应该是对问题 `Q` 的一个“最小化充分压缩”。它应当只包含与导出最终答案 `A` 相关的最核心信息，并丢弃无关细节。
    *   **优化目标：** 最小化 `Q` 和 `R` 之间的互信息 `I(Q; R)`，同时最大化 `R` 和 `A` 之间的互信息 `I(R; A)`。在实践中，这可以通过**最大化推理过程的条件熵 `H(R|Q)`** 来近似实现。高熵意味着模型在面对问题时，能够探索更多样化、更抽象的推理路径，而不是简单地复述或改写（paraphrase）问题中的词句。

2.  **回答阶段 (R -> A) 应鼓励“一致性”：** 最终答案 `A` 应该是推理链 `R` 的一个高概率推论。
    *   **优化目标：** **最大化条件概率 `p(A|R)`**，或者说最小化条件熵 `H(A|R)`。这要求模型的最终答案必须严格遵循其自己生成的推理逻辑，确保思维的连贯性和自洽性。

此外，这个框架可以进一步细化：在一个逐步生成的CoT推理链 `r_1, r_2, ..., r_k` 中，随着推理步骤的深入（`k` 增大），模型对后续步骤的置信度（log probability）应当逐渐升高。这反映了一个从发散探索到逻辑收敛的理想推理过程。这种基于信息论的精细化奖励设计，有望引导模型学会更鲁棒和更具泛化能力的推理能力。


## PPO 与 Advantage 的数学推导与伪代码（补充）

### 1. 策略梯度与优势函数

策略梯度定理（对参数 $\theta$）：
$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}\left[ \sum_{t} \nabla_\theta \log \pi_\theta(a_t|s_t)\,A_t \right]
$$
其中优势 $A_t$ 可采用回报减基线（$A_t = G_t - V_\phi(s_t)$），或使用广义优势估计（GAE）以降低方差。

### 2. PPO 的近似目标（剪切型 Surrogate）

重要性采样比：
$$
\rho_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)}
$$

剪切型代理目标（单步）：
$$
L^{\text{clip}}_t(\theta) = -\min\!\Big( \rho_t(\theta) A_t,\ \text{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon) A_t \Big)
$$
总体目标（加上可选熵与 KL 惩罚）：
$$
L(\theta) = \mathbb{E}_t\big[ L^{\text{clip}}_t(\theta) \big] + c_{KL}\, \mathrm{KL}[\pi_{\theta_\text{old}}\|\pi_\theta] - c_{H}\,\mathbb{E}_t[H(\pi_\theta(\cdot|s_t))]
$$

### 3. Advantage 的常用估计

蒙特卡洛回报：
$$
G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k,\quad A_t = G_t - V_\phi(s_t)
$$
GAE（参数 $\lambda$）：
$$
\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t),\quad
\hat A_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}
$$

### 4. 伪代码（简洁版，适用于 LLM 微调场景）

```python
for iter in range(I):
    # 1) 收集数据：对当前策略采样若干 prompt，得到多条序列和对应 reward
    trajectories = collect_trajectories(policy=pi_theta, prompts=Prompts, N=steps)
    # 2) 计算 Advantage（例如用 GAE 或批内标准化）
    for traj in trajectories:
        rewards = traj.rewards
        values = value_net.predict(traj.states)
        advantages = compute_gae(rewards, values, gamma, lam)
    # 3) 构建训练批次（包括 old_log_probs）
    batch = make_batch(trajectories)
    # 4) 多步优化策略网络（使用 clip 目标）
    for epoch in range(K_epochs):
        for minibatch in iterate_minibatches(batch):
            # 计算比率 rho = exp(new_logp - old_logp)
            rho = exp(pi_theta.log_prob(minibatch.actions, minibatch.states) - minibatch.old_logp)
            loss_clip = -mean( min(rho * minibatch.adv, clip(rho,1-eps,1+eps) * minibatch.adv) )
            loss_kl = c_kl * KL(pi_old || pi_theta)
            loss_entropy = -c_h * entropy(pi_theta, minibatch.states)
            loss = loss_clip + loss_kl + loss_entropy
            update(policy_net, loss)
    # 5) 更新价值网络（可多步）
    update(value_net, mse(value_net(states), returns))
    # 6) 替换 pi_old <- pi_theta
```
