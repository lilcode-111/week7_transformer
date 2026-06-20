# Week 7 Transformer 基础实现

## 1. 项目简介

本项目是 Week 7 的 Transformer 基础学习项目，目标是从代码和 shape 层面理解 Transformer Encoder 的核心组成。

本项目不是直接调用 PyTorch 官方 Transformer 模块，而是手写实现 Transformer 的关键组件，包括：

```text
Embedding + Position Encoding
Self-Attention
Multi-Head Attention
Transformer Encoder Block
```

通过本项目，需要掌握：

```text
1. Transformer 输入如何构造
2. Q、K、V 如何生成
3. Self-Attention 如何计算
4. Multi-Head Attention 如何拆分和合并 head
5. Residual Connection、LayerNorm、FeedForward 的作用
6. Encoder Block 的完整结构
```

---

## 2. 学习目标

本周目标是理解 Transformer Encoder 的基础结构，而不是训练大型模型。

完成本项目后，应该能够讲清楚：

```text
文本 token
↓
token id
↓
token embedding
↓
position embedding
↓
Transformer input x
↓
Self-Attention
↓
Multi-Head Attention
↓
Residual Connection + LayerNorm
↓
FeedForward Network
↓
Residual Connection + LayerNorm
↓
Transformer Encoder Block Output
```

---

## 3. 文件说明

```text
week7_transformer/
├── day1_cnn_to_transformer.md
├── day2_embedding_position.py
├── day3_self_attention.py
├── day3_summary.md
├── day4_multi_head_attention.py
├── day4_summary.md
├── day5_transformer_encoder_block.py
├── day5_summary.md
├── day6_summary.md
└── README.md
```

### day1_cnn_to_transformer.md

总结 MLP、CNN、RNN 和 Transformer 的区别。

重点包括：

```text
MLP 如何处理图像
CNN 如何提取局部特征
RNN 如何按顺序处理序列
Transformer 如何使用 Self-Attention 建模全局关系
```

---

### day2_embedding_position.py

实现 Token Embedding 和 Position Embedding。

核心代码：

```python
token_embedding = nn.Embedding(vocab_size, d_model)
position_embedding = nn.Embedding(seq_len, d_model)

x = token_emb + pos_emb
```

核心 shape：

```text
input_ids.shape = [batch_size, seq_len]
token_emb.shape = [batch_size, seq_len, d_model]
pos_emb.shape = [batch_size, seq_len, d_model]
x.shape = [batch_size, seq_len, d_model]
```

---

### day3_self_attention.py

手写单头 Self-Attention。

核心公式：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

核心代码：

```python
Q = W_q(x)
K = W_k(x)
V = W_v(x)

scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
weights = torch.softmax(scores, dim=-1)
out = torch.matmul(weights, V)
```

---

### day4_multi_head_attention.py

手写 Multi-Head Attention。

核心流程：

```text
Q/K/V Linear Projection
↓
split_heads
↓
每个 head 独立计算 Self-Attention
↓
combine_heads
↓
W_o 输出融合
```

核心 shape：

```text
x.shape       = [2, 5, 16]
Q/K/V         = [2, 5, 16]
split Q/K/V   = [2, 4, 5, 4]
weights       = [2, 4, 5, 5]
out per head  = [2, 4, 5, 4]
final out     = [2, 5, 16]
```

---

### day5_transformer_encoder_block.py

实现 Transformer Encoder Block。

核心结构：

```text
Multi-Head Attention
+ Residual Connection
+ LayerNorm
+ FeedForward
+ Residual Connection
+ LayerNorm
```

核心代码：

```python
attn_out, weights = self.attn(x)
x = self.norm1(x + attn_out)

ffn_out = self.ffn(x)
x = self.norm2(x + ffn_out)
```

---

### day6_summary.md

对 Week 7 的 Transformer 基础学习进行完整复盘。

内容包括：

```text
Transformer 输入流程
Self-Attention 总结
Multi-Head Attention 总结
Transformer Encoder Block 总结
核心 shape 总结
面试问答整理
下一步学习计划
```

---

## 4. 环境要求

本项目使用 Python 和 PyTorch。

建议环境：

```text
Python 3.10+
PyTorch
```

检查 PyTorch：

```bash
python -c "import torch; print(torch.__version__)"
```

---

## 5. 运行方式

进入项目目录：

```bash
cd ~/ai_roadmap/week7_transformer
```

运行 Day 2：

```bash
python day2_embedding_position.py
```

运行 Day 3：

```bash
python day3_self_attention.py
```

运行 Day 4：

```bash
python day4_multi_head_attention.py
```

运行 Day 5：

```bash
python day5_transformer_encoder_block.py
```

---

## 6. 核心参数

本项目中主要使用以下参数：

```python
batch_size = 2
seq_len = 5
vocab_size = 100
d_model = 16
num_heads = 4
head_dim = d_model // num_heads
d_ff = 64
```

对应含义：

```text
batch_size = 2：一次输入两个句子
seq_len = 5：每个句子 5 个 token
vocab_size = 100：词表大小为 100
d_model = 16：每个 token 用 16 维向量表示
num_heads = 4：Multi-Head Attention 中有 4 个 head
head_dim = 4：每个 head 内部维度为 4
d_ff = 64：FeedForward 中间隐藏层维度为 64
```

---

## 7. 核心 Shape 总结

```text
input_ids:     [2, 5]
token_emb:     [2, 5, 16]
pos_emb:       [2, 5, 16]
x:             [2, 5, 16]
Q/K/V:         [2, 5, 16]
split Q/K/V:   [2, 4, 5, 4]
scores:        [2, 4, 5, 5]
weights:       [2, 4, 5, 5]
attn per head: [2, 4, 5, 4]
attn_out:      [2, 5, 16]
ffn_out:       [2, 5, 16]
encoder_out:   [2, 5, 16]
```

最重要的是：

```text
Transformer Encoder Block 的输入输出 shape 保持一致：
[batch_size, seq_len, d_model] → [batch_size, seq_len, d_model]
```

---

## 8. Transformer 输入流程

输入 token ids：

```text
input_ids.shape = [batch_size, seq_len]
```

经过 Token Embedding：

```text
token_emb.shape = [batch_size, seq_len, d_model]
```

经过 Position Embedding：

```text
pos_emb.shape = [batch_size, seq_len, d_model]
```

最终 Transformer 输入：

```python
x = token_emb + pos_emb
```

得到：

```text
x.shape = [batch_size, seq_len, d_model]
```

一句话总结：

```text
Embedding 表示 token 是谁，Position Encoding 表示 token 在哪里。
```

---

## 9. Self-Attention 总结

Self-Attention 的公式：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

Q、K、V 的作用：

```text
Q：当前 token 想找什么
K：每个 token 能提供什么匹配信息
V：每个 token 真正提供的内容
```

核心理解：

```text
Q 和 K 决定看谁，V 决定拿什么，attention weights 决定拿多少。
```

Self-Attention 的本质：

```text
每个 token 根据相关性，从所有 token 的 V 中加权聚合信息，得到新的上下文表示。
```

---

## 10. Multi-Head Attention 总结

Multi-Head Attention 将 `d_model` 拆成多个 head。

```text
d_model = num_heads × head_dim
```

本项目中：

```text
16 = 4 × 4
```

每个 head 独立做 Self-Attention，然后再将多个 head 的结果合并。

核心流程：

```text
Linear 得到 Q/K/V
↓
split_heads
↓
每个 head 独立 Attention
↓
combine_heads
↓
W_o 融合输出
```

一句话总结：

```text
Multi-Head Attention = 多个 Self-Attention 并行计算 + concat heads + 输出线性融合。
```

---

## 11. Transformer Encoder Block 总结

Encoder Block 的结构：

```text
x
↓
Multi-Head Attention
↓
x + Attention(x)
↓
LayerNorm
↓
FeedForward
↓
x + FeedForward(x)
↓
LayerNorm
↓
out
```

核心代码：

```python
attn_out, weights = self.attn(x)
x = self.norm1(x + attn_out)

ffn_out = self.ffn(x)
x = self.norm2(x + ffn_out)
```

核心模块作用：

```text
Multi-Head Attention：建模 token 之间的关系
Residual Connection：保留原始信息并加入新信息
LayerNorm：稳定数值分布
FeedForward：对每个 token 的特征做非线性加工
```

---

## 12. Encoder 是什么？

Encoder 是多个 Encoder Block 堆叠起来的整体。

一个 Encoder Block 是一层：

```text
MHA + Residual + LayerNorm + FFN + Residual + LayerNorm
```

完整 Encoder 是：

```text
Embedding + Position Encoding
↓
Encoder Block 1
↓
Encoder Block 2
↓
Encoder Block 3
↓
...
↓
Encoder Output
```

作用：

```text
把输入序列转换成带上下文信息的 token 表示。
```

---

## 13. 面试问答

### Q1：Transformer 为什么需要 Position Encoding？

因为 Transformer 的 Attention 本身没有顺序信息。如果不加入位置编码，模型只知道有哪些 token，但不知道它们的顺序。

---

### Q2：Q、K、V 分别是什么？

```text
Q：当前 token 想找什么
K：每个 token 能提供什么匹配信息
V：每个 token 真正提供的内容
```

---

### Q3：Attention 为什么要除以 sqrt(d_k)？

为了避免 Q 和 K 的点积随维度增大而变得过大，导致 softmax 过于尖锐，从而影响训练稳定性。

---

### Q4：Multi-Head Attention 为什么要多个 head？

多个 head 可以从不同子空间学习 token 之间的关系，比单个 head 表达能力更强。

---

### Q5：Residual Connection 有什么作用？

Residual Connection 通过 `x + sublayer(x)` 保留原始输入信息，同时加入子层学到的新信息，并帮助深层网络训练。

---

### Q6：LayerNorm 有什么作用？

LayerNorm 对每个 token 的 `d_model` 维特征做归一化，稳定数值分布，让训练更稳定。

---

### Q7：FeedForward 有什么作用？

FeedForward 对每个 token 自己的特征做非线性加工。

---

### Q8：Attention 和 FeedForward 的区别是什么？

```text
Attention 负责 token 之间的信息交互。
FeedForward 负责每个 token 自己内部的特征加工。
```

---

## 14. 当前完成情况

本项目已经完成：

```text
1. Transformer 输入构造
2. Self-Attention 手写实现
3. Multi-Head Attention 手写实现
4. Transformer Encoder Block 手写实现
5. Week 7 Transformer 基础总结
```

当前已经能够从代码和 shape 层面解释 Transformer Encoder 的基本流程。

---

## 15. 后续计划

下一步可以继续学习：

```text
1. Transformer Decoder
2. Masked Self-Attention
3. Encoder-Decoder Attention
4. BERT 的 Encoder-only 架构
5. GPT 的 Decoder-only 架构
6. PyTorch 官方 nn.TransformerEncoder
7. 使用真实文本数据完成一个小型文本分类任务
```

---

## 16. 核心总结

本项目的核心收获是：

```text
Transformer Encoder 的核心是：
用 Attention 建模 token 之间的关系，
用 FFN 加工每个 token 的特征，
用 Residual 和 LayerNorm 保持信息流和训练稳定。
```

一句话总结：

```text
Attention 负责“看别人”，FeedForward 负责“加工自己”，Encoder Block 把二者组合成完整的 Transformer 编码层。
```
