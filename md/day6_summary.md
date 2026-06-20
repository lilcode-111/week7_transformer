# Week 7 Day 6 总结：Transformer 基础复盘

## 1. 今日目标

Day 6 是 Week 7 的收尾日，主要目标不是继续增加新的复杂模块，而是把本周学习过的 Transformer 基础内容完整串起来。

本周已经完成：

```text
Day 1：从 MLP / CNN / RNN 过渡到 Transformer
Day 2：Token、Embedding 和 Position Encoding
Day 3：Self-Attention
Day 4：Multi-Head Attention
Day 5：Transformer Encoder Block
```

Day 6 的任务是：

```text
1. 整理 Week 7 的学习主线
2. 复盘 Transformer 输入流程
3. 复盘 Self-Attention 和 Multi-Head Attention
4. 复盘 Transformer Encoder Block
5. 总结关键 shape
6. 整理面试问答
7. 为 README.md 做准备
```

---

## 2. Week 7 学习主线

本周的学习主线是：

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

也就是说，本周的重点不是训练大型模型，而是从代码和 shape 层面理解 Transformer Encoder 的基本组成。

---

## 3. Day 1 复盘：从 CNN/RNN 到 Transformer

Day 1 的重点是理解不同模型处理数据的方式。

### MLP

MLP 会把图像或序列展平成一维向量，然后用全连接层处理。

缺点是：

```text
展平后会破坏图像或序列的局部结构。
```

---

### CNN

CNN 使用卷积核提取局部特征。

核心特点：

```text
局部连接
参数共享
保留空间结构
```

CNN 更适合图像任务，因为它天然适合建模局部空间关系。

---

### RNN

RNN 按顺序处理序列。

它适合处理文本、语音、时间序列等数据，但存在问题：

```text
长距离依赖难以建模
顺序计算难以并行
信息可能在多步传递中衰减
```

---

### Transformer

Transformer 不依赖循环结构，而是使用 Self-Attention 让每个 token 直接关注序列中的其他 token。

核心优势：

```text
可以并行计算
可以直接建模长距离依赖
每个 token 可以根据相关性聚合全局信息
```

一句话总结：

```text
CNN 用卷积提取局部特征，Transformer 用 Attention 建模全局关系。
```

---

## 4. Day 2 复盘：Embedding 和 Position Encoding

Day 2 的重点是理解 Transformer 的输入是怎么构造的。

原始文本不能直接输入神经网络，需要先转换为 token id。

例如：

```python
input_ids = torch.tensor([
    [3, 15, 27, 42, 51],
    [8, 19, 23, 42, 60]
])
```

此时：

```text
input_ids.shape = [batch_size, seq_len]
```

在本周实验中：

```text
input_ids.shape = [2, 5]
```

---

### Token Embedding

Token Embedding 的作用是把 token id 转换成向量。

代码：

```python
token_embedding = nn.Embedding(vocab_size, d_model)
token_emb = token_embedding(input_ids)
```

shape 变化：

```text
[2, 5] → [2, 5, 16]
```

含义：

```text
2 = batch_size
5 = seq_len
16 = d_model
```

Token Embedding 负责告诉模型：

```text
这个 token 是谁。
```

---

### Position Encoding

Transformer 本身没有 RNN 那种天然顺序结构，所以需要额外加入位置信息。

代码：

```python
position_ids = torch.arange(seq_len)
position_ids = position_ids.unsqueeze(0).expand(batch_size, seq_len)

position_embedding = nn.Embedding(seq_len, d_model)
pos_emb = position_embedding(position_ids)
```

shape：

```text
pos_emb.shape = [2, 5, 16]
```

Position Encoding 负责告诉模型：

```text
这个 token 在第几个位置。
```

---

### Transformer 输入

最终输入是：

```python
x = token_emb + pos_emb
```

shape：

```text
x.shape = [2, 5, 16]
```

一句话总结：

```text
Embedding 表示 token 是谁，Position Encoding 表示 token 在哪里，二者相加后构成 Transformer 的输入。
```

---

## 5. Day 3 复盘：Self-Attention

Day 3 的重点是理解 Self-Attention 的计算流程。

核心公式：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

---

### Q、K、V 是什么？

Q、K、V 都来自同一个输入 x，但经过不同的线性层：

```python
Q = W_q(x)
K = W_k(x)
V = W_v(x)
```

含义：

```text
Q：Query，表示当前 token 想找什么
K：Key，表示每个 token 能提供什么匹配信息
V：Value，表示每个 token 真正提供的内容
```

最重要的一句话：

```text
Q 和 K 决定看谁，V 决定拿什么，attention weights 决定拿多少。
```

---

### Attention Scores

计算：

```python
scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
```

如果：

```text
Q.shape = [2, 5, 16]
K.shape = [2, 5, 16]
```

那么：

```text
K.transpose(-2, -1).shape = [2, 16, 5]
```

所以：

```text
scores.shape = [2, 5, 5]
```

含义：

```text
每个 token 对每个 token 的原始关注分数。
```

---

### Attention Weights

通过 softmax 得到权重：

```python
weights = torch.softmax(scores, dim=-1)
```

shape：

```text
weights.shape = [2, 5, 5]
```

含义：

```text
每一行表示一个 token 对所有 token 的关注分布。
```

---

### Attention Output

计算：

```python
out = torch.matmul(weights, V)
```

含义：

```text
每个 token 根据 attention weights，从所有 token 的 V 中加权聚合信息。
```

一句话总结：

```text
Self-Attention 的本质是：每个 token 根据相关性，从所有 token 的 V 中加权聚合信息，得到新的上下文表示。
```

---

## 6. Day 4 复盘：Multi-Head Attention

Day 4 的重点是把单头 Self-Attention 扩展为 Multi-Head Attention。

Multi-Head Attention 的核心思想是：

```text
多个 head 可以从不同子空间并行学习 token 之间的关系。
```

---

### 基本参数

本周实验中：

```python
d_model = 16
num_heads = 4
head_dim = d_model // num_heads
```

所以：

```text
head_dim = 4
```

满足：

```text
d_model = num_heads × head_dim
16 = 4 × 4
```

---

### split_heads

输入：

```text
[batch_size, seq_len, d_model]
```

例如：

```text
[2, 5, 16]
```

先通过 view：

```text
[2, 5, 16] → [2, 5, 4, 4]
```

再通过 transpose：

```text
[2, 5, 4, 4] → [2, 4, 5, 4]
```

最终得到：

```text
[batch_size, num_heads, seq_len, head_dim]
```

---

### 为什么要把 num_heads 放到前面？

因为 Attention 需要每个 head 独立处理完整序列。

也就是说，不是让一个 token 内部的多个 head 做 attention，而是：

```text
每个 head 分别对整句话的所有 token 做 attention。
```

---

### Multi-Head Attention 的 shape

在本周实验中：

```text
Q.shape = [2, 4, 5, 4]
K.shape = [2, 4, 5, 4]
V.shape = [2, 4, 5, 4]
```

计算 scores：

```text
[2, 4, 5, 4] @ [2, 4, 4, 5] = [2, 4, 5, 5]
```

所以：

```text
scores.shape = [2, 4, 5, 5]
weights.shape = [2, 4, 5, 5]
```

含义：

```text
每个 batch、每个 head，都有一张 5×5 的 attention matrix。
```

---

### combine_heads

每个 head 输出后：

```text
out.shape = [2, 4, 5, 4]
```

需要拼回：

```text
[2, 5, 16]
```

过程：

```text
[2, 4, 5, 4]
→ [2, 5, 4, 4]
→ [2, 5, 16]
```

combine_heads 的作用是：

```text
把多个 head 的输出拼回 d_model 维度。
```

---

### W_o 输出投影

combine_heads 只是简单拼接多个 head 的结果。

最后还需要：

```python
out = self.W_o(out)
```

作用是：

```text
对多个 head 的结果进行可学习融合。
```

一句话总结：

```text
Multi-Head Attention = 多个 Self-Attention 并行计算 + concat heads + 输出线性融合。
```

---

## 7. Day 5 复盘：Transformer Encoder Block

Day 5 的重点是把 Multi-Head Attention 包装成完整的 Transformer Encoder Block。

Encoder Block 的结构是：

```text
Multi-Head Attention
+ Residual Connection
+ LayerNorm
+ FeedForward
+ Residual Connection
+ LayerNorm
```

代码核心：

```python
attn_out, weights = self.attn(x)
x = self.norm1(x + attn_out)

ffn_out = self.ffn(x)
x = self.norm2(x + ffn_out)
```

---

### Residual Connection

残差连接是：

```python
x + sublayer(x)
```

在 Attention 后：

```python
x + attn_out
```

在 FFN 后：

```python
x + ffn_out
```

作用：

```text
保留原始输入信息，同时加入子层学到的新信息。
```

---

### LayerNorm

LayerNorm 是：

```python
nn.LayerNorm(d_model)
```

它对每个 token 的 d_model 维特征做归一化。

不改变 shape：

```text
[2, 5, 16] → [2, 5, 16]
```

作用：

```text
稳定数值分布，让训练更稳定。
```

---

### FeedForward Network

FFN 是：

```python
nn.Linear(d_model, d_ff)
nn.ReLU()
nn.Linear(d_ff, d_model)
```

本周实验中：

```text
16 → 64 → 16
```

作用：

```text
对每个 token 自己的特征做非线性加工。
```

Attention 和 FFN 的分工：

```text
Attention 负责 token 之间的信息交互。
FFN 负责每个 token 自己内部的特征加工。
```

一句话总结：

```text
Attention 负责“看别人”，FFN 负责“加工自己”。
```

---

## 8. Encoder 是什么？

Encoder 是多个 Encoder Block 堆叠起来的整体。

一个 Encoder Block 是：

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

Encoder 的作用是：

```text
把输入序列转换成带上下文信息的 token 表示。
```

重要区别：

```text
Encoder Block 是一层。
Encoder 是很多个 Encoder Block 堆叠起来。
```

---

## 9. 本周核心 shape 总结

本周实验统一使用：

```text
batch_size = 2
seq_len = 5
d_model = 16
num_heads = 4
head_dim = 4
d_ff = 64
```

核心 shape：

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
Encoder Block 输入输出 shape 保持一致：
[batch_size, seq_len, d_model] → [batch_size, seq_len, d_model]
```

---

## 10. 面试问答整理

### Q1：Transformer 为什么需要 Position Encoding？

因为 Transformer 的 Attention 本身没有顺序结构。如果不加入位置信息，模型只知道有哪些 token，但不知道 token 的顺序。

---

### Q2：Q、K、V 分别是什么？

```text
Q：当前 token 想找什么
K：每个 token 能提供什么匹配信息
V：每个 token 真正提供的内容
```

Q 和 K 用来计算相关性，V 用来被加权聚合。

---

### Q3：Attention 为什么要除以 sqrt(d_k)？

因为 Q 和 K 点积后数值可能随维度增大而变大。除以 `sqrt(d_k)` 可以避免 softmax 过于尖锐，让训练更稳定。

---

### Q4：Multi-Head Attention 为什么要多个 head？

多个 head 可以从不同子空间学习 token 之间的关系。一个 head 只能从一个角度看序列，多个 head 可以并行学习不同关系。

---

### Q5：为什么要 split_heads？

因为要把：

```text
[batch_size, seq_len, d_model]
```

变成：

```text
[batch_size, num_heads, seq_len, head_dim]
```

这样每个 head 可以独立对完整序列做 Attention。

---

### Q6：为什么要 combine_heads？

因为每个 head 输出后是：

```text
[batch_size, num_heads, seq_len, head_dim]
```

后续 Transformer 模块需要：

```text
[batch_size, seq_len, d_model]
```

所以要把多个 head 拼回 `d_model`。

---

### Q7：为什么需要 W_o？

combine_heads 只是简单拼接多个 head 的结果，`W_o` 可以对多个 head 的信息进行可学习融合。

---

### Q8：Residual Connection 是什么？

Residual Connection 是：

```python
x + sublayer(x)
```

作用是保留原始信息，同时加入子层学到的新信息，并帮助深层网络训练。

---

### Q9：LayerNorm 是什么？

LayerNorm 对每个 token 的 `d_model` 维特征做归一化。它不改变 shape，但可以稳定数值分布。

---

### Q10：FeedForward 是什么？

FeedForward 是对每个 token 独立执行的 MLP：

```text
d_model → d_ff → d_model
```

当前实验中是：

```text
16 → 64 → 16
```

---

### Q11：Attention 和 FFN 的区别是什么？

```text
Attention 负责 token 和 token 之间的信息交互。
FFN 负责每个 token 自己内部的特征加工。
```

---

### Q12：Encoder 是什么？

Encoder 是多个 Encoder Block 堆叠起来的整体。它的作用是把输入序列转换成带上下文信息的 token 表示。

---

## 11. 本周最终总结

Week 7 完成了 Transformer Encoder 基础模块的逐步实现。

首先，理解了为什么 Transformer 不同于 MLP、CNN 和 RNN。MLP 会破坏结构，CNN 擅长局部空间特征，RNN 按顺序处理序列，而 Transformer 使用 Self-Attention 直接建模 token 之间的关系。

然后，学习了 Transformer 输入的构造方式。Token Embedding 表示 token 是谁，Position Encoding 表示 token 在哪里，二者相加后得到 Transformer 输入。

接着，实现了 Self-Attention。Self-Attention 通过 Q、K、V 计算 token 之间的相关性，并根据 attention weights 从所有 token 的 V 中聚合信息。

之后，实现了 Multi-Head Attention。Multi-Head Attention 将 `d_model` 拆成多个 head，每个 head 独立做 Self-Attention，最后再将多个 head 的结果拼接并通过 `W_o` 融合。

最后，实现了 Transformer Encoder Block。Encoder Block 在 Multi-Head Attention 后加入 Residual Connection、LayerNorm 和 FeedForward，使模块能够稳定训练并支持多层堆叠。

本周最重要的理解是：

```text
Transformer Encoder 的核心是：
用 Attention 建模 token 之间的关系，
用 FFN 加工每个 token 的特征，
用 Residual 和 LayerNorm 保持信息流和训练稳定。
```

---

## 12. 下一步学习计划

Week 7 已经完成 Transformer Encoder 基础。

下一步可以继续学习：

```text
1. Transformer Decoder
2. Masked Self-Attention
3. Encoder-Decoder Attention
4. BERT 的 Encoder-only 架构
5. GPT 的 Decoder-only 架构
6. 使用 PyTorch 官方 nn.TransformerEncoder
7. 使用真实文本数据做小型分类任务
```

当前阶段最重要的是：

```text
能从 shape 和代码层面讲清楚 Transformer Encoder 的完整流程。
```
