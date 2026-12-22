---
title: "清华求真书院博资考题（节选）"
date: 2025-09-04
lang: zh
topic: Theory
description: "求真书院 2025 年秋季人工智能资格考试的机器学习理论热身题：泛化、VC 维、Rademacher 复杂度与 PAC 学习。"
cover: ./cover.png
coverCaption: "平面上的半空间可以打散三个点：八种标记方式都能用一条直线分开。"
---

> 这里只收录 A 部分的 8 道热身题，抄录时缺失的内容标为 [missing]。考试范围见求真书院公布的[人工智能方向大纲](https://qzc.tsinghua.edu.cn/__local/C/DE/B9/9EF99E74203F5C1E4B4A591DD4D_8424D1A5_1E832.pdf)。

QIUZHEN QUALIFY EXAM FOR ARTIFICIAL INTELLIGENCE

FALL 2025 Instructions

This exam consists of four sections, each with a total of 33 points. You are
required to choose three out of the four sections and answer the questions
in the selected sections. You will earn an additional point for writing your
name and student ID number on your answer sheet. The maximum possible
score you can achieve is 100.

Please clearly indicate your section choices at the very beginning of your
answer sheet. If you answer questions in more than three sections, only the
first three sections will be graded.

## A. Machine Learning Theory

### Part I: Warm-Up Questions [5 pts. + 1 bonus pts.]

This section contains multiple-choice questions. Please select only one answer for each question. No justification is required.

1. [0.5 pts.] Which of the following best describes the bias-variance tradeoff?

(a) Increasing model bias reduces variance but increases approximation error  
(b) Increasing model bias reduces both bias and variance  
(c) Variance is always independent of bias  
(d) The tradeoff only applies to neural networks

2. [0.5 pts.] Why does the No Free Lunch theorem matter in machine learning?

(a) Every algorithm performs optimally on all data sets  
(b) All learning tasks require exponential time  
(c) There is no universally superior learning algorithm across all tasks  
(d) Only smooth loss functions can be optimised

3. [0.5 pts.] Which of the following is true about Rademacher complexity?

(a) It measures how well a hypothesis class fits random labels  
(b) It always equals the VC dimension  
(c) It decreases with model complexity  
(d) It is independent of sample size

4. [0.5 pts.] In Empirical Risk Minimisation (ERM), what is being minimised?

(a) The true risk on unseen data  
(b) The average loss on the training sample  
(c) [missing]  
(d) The variance of the hypothesis

5. [1 pts.] Which statement is true about the VC dimension?

(a) A class with infinite VC dimension can never be PAC learnable  
(b) The VC dimension of halfspaces in $\mathbb{R}^d$ is exactly $d + 1$  
(c) VC dimension always equals the number of parameters of the hypothesis class  
(d) Finite VC dimension implies zero generalisation error

6. [1 pts.] In the agnostic PAC learning model, what changes compared to the realisable PAC model?

(a) The learner must always find a hypothesis with zero training error  
(b) The hypothesis class must contain the true labelling function  
(c) The goal is to compete with the best hypothesis in the class, even if labels are noisy  
(d) The sample complexity becomes independent of [missing]

7. [1 pts.] In stochastic gradient descent (SGD), why does using a decreasing learning rate help?

(a) It avoids overfitting completely  
(b) It ensures convergence under certain convexity assumptions  
(c) It increases variance in gradient estimates  
(d) It eliminates the need for backpropagation

8. [Optional: 1-Points Bonus!] What does Sauer's Lemma imply about a hypothesis class H with VC-dimension d?

(a) H can shatter any set of size larger than d  
(b) The growth function H(m) is bounded polynomially in m once m > d  
(c) The empirical risk minimiser achieves zero risk for m [missing] d  
(d) The sample complexity is independent of d
