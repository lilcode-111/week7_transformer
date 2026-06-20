# Week 7 Day 3 总结：Self-Attention 和 Q/K/V

## 1. 今日目标

今天学习了 Transformer 中最核心的模块：Self-Attention。

Self-Attention 的作用是：让每个 token 根据相关性，从序列中的其他 token 聚合信息，得到新的上下文表示。

核心公式是：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
```

---

## 2. 从 Day 2 到 Day 3 的衔接

Day 2 中，我已经得到了 Transformer 的输入：

```text
x = token_emb + pos_emb
```

其中：

```text
token_emb：表示 token 是谁
pos_emb：表示 token 在第几个位置
```

最终：

```text
x.shape = [batch_size, seq_len, d_model]
```

在本次实验中：

```text
x.shape = [2, 5, 16]
```

含义是：

```text
2  = batch_size，有 2 个句子
5  = seq_len，每个句子 5 个 token
16 = d_model，每个 token 是 16 维向量
```

---

## 3. Q、K、V 是什么？

Self-Attention 会从同一个输入 `x` 中生成三个不同的向量：

```python
Q = W_q(x)
K = W_k(x)
V = W_v(x)
```

其中：

```python
W_q = nn.Linear(d_model, d_k, bias=False)
W_k = nn.Linear(d_model, d_k, bias=False)
W_v = nn.Linear(d_model, d_k, bias=False)
```

虽然 Q、K、V 都来自同一个输入 `x`，但是它们经过了三套不同的线性层，因此结果不同。

可以这样理解：

```text
Q：Query，表示当前 token 想找什么信息
K：Key，表示每个 token 可以被怎样匹配
V：Value，表示每个 token 真正提供的信息
```

更简单地说：

```text
Q 和 K 用来决定“看谁”
V 用来提供“拿什么信息”
```

---

## 4. d_model 和 d_k 的关系

`d_model` 是每个 token 的总表示维度。

在本次代码中：

```python
d_model = 16
```

所以输入：

```text
x.shape = [2, 5, 16]
```

`d_k` 是 Q/K 向量的维度。

在本次代码中，为了简化：

```python
d_k = 16
```

所以：

```text
Q.shape = [2, 5, 16]
K.shape = [2, 5, 16]
V.shape = [2, 5, 16]
```

在单头 Attention 中，可以让：

```text
d_k = d_model
```

但是在多头 Attention 中，通常会有：

```text
d_k = d_model / num_heads
```

例如：

```text
d_model = 16
num_heads = 4
d_k = 4
```

---

## 5. nn.Linear 为什么会得到不同的 Q、K、V？

`nn.Linear` 本质上是一个可训练的线性变换：

```text
output = input @ weight.T + bias
```

由于设置了：

```python
bias=False
```

所以实际是：

```text
output = input @ weight.T
```

在代码中：

```python
W_q = nn.Linear(d_model, d_k, bias=False)
W_k = nn.Linear(d_model, d_k, bias=False)
W_v = nn.Linear(d_model, d_k, bias=False)
```

这三行创建了三个独立的 Linear 层。

它们的权重矩阵形状相同，但是参数值不同：

```text
W_q.weight ≠ W_k.weight ≠ W_v.weight
```

因此：

```text
Q ≠ K ≠ V
```

即使使用了：

```python
torch.manual_seed(42)
```

也只是让随机初始化可复现，并不是让所有 Linear 层参数相同。

固定 seed 的含义是：

```text
每次重新运行程序时，随机初始化结果可复现；
但同一次运行中，不同 Linear 层仍然会拿到不同的随机参数。
```

---

## 6. Attention Scores 是怎么计算的？

Attention scores 的计算代码是：

```python
scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
```

这对应公式：

```text
scores = QK^T / sqrt(d_k)
```

在本次代码中：

```text
Q.shape = [2, 5, 16]
K.shape = [2, 5, 16]
```

由于要做矩阵乘法，需要把 K 的最后两个维度转置：

```python
K.transpose(-2, -1)
```

转置后：

```text
K.transpose(-2, -1).shape = [2, 16, 5]
```

所以：

```text
[2, 5, 16] @ [2, 16, 5] = [2, 5, 5]
```

最终：

```text
scores.shape = [2, 5, 5]
```

其中：

```text
[batch_size, seq_len, seq_len]
```

表示每个 token 对所有 token 的原始关注分数。

---

## 7. transpose(-2, -1) 的含义

`K` 是一个三维张量：

```text
K.shape = [2, 5, 16]
```

三个维度分别是：

```text
第 0 维：batch_size
第 1 维：seq_len
第 2 维：d_k
```

也可以用负数表示：

```text
第 -3 维：batch_size
第 -2 维：seq_len
第 -1 维：d_k
```

所以：

```python
K.transpose(-2, -1)
```

表示交换最后两个维度：

```text
[2, 5, 16] → [2, 16, 5]
```

这样才能和 Q 做矩阵乘法。

---

## 8. torch.matmul 是什么？

`torch.matmul(A, B)` 表示矩阵乘法。

它和下面写法等价：

```python
A @ B
```

在本次代码中：

```python
torch.matmul(Q, K.transpose(-2, -1))
```

就是对每个 batch 内部做矩阵乘法：

```text
[5, 16] @ [16, 5] = [5, 5]
```

加上 batch 维度后就是：

```text
[2, 5, 16] @ [2, 16, 5] = [2, 5, 5]
```

---

## 9. 为什么要除以 sqrt(d_k)？

Q 和 K 做点积时，如果 `d_k` 较大，点积结果可能会变得很大。

如果 scores 太大，经过 softmax 后会变得非常极端，导致训练不稳定。

因此要除以：

```text
sqrt(d_k)
```

进行缩放，让数值更稳定。

---

## 10. Attention Weights 是什么？

Attention scores 经过 softmax 后得到 attention weights：

```python
weights = torch.softmax(scores, dim=-1)
```

在本次代码中：

```text
weights.shape = [2, 5, 5]
```

softmax 在最后一维执行，也就是对每个 token 关注所有 token 的分数做归一化。

归一化后，每一行的和接近 1。

也就是说：

```text
每一行表示当前 token 对所有 token 的关注比例
```

---

## 11. Attention Matrix 怎么理解？

代码中打印了：

```python
weights[0]
```

它表示第 1 个句子的 attention matrix。

第 1 个句子的 token 是：

```text
["我", "喜欢", "自动驾驶", "平台", "开发"]
```

所以：

```text
weights[0].shape = [5, 5]
```

可以理解成：

| 当前 token \ 被关注 token | 我 | 喜欢 | 自动驾驶 | 平台 | 开发 |
|---|---:|---:|---:|---:|---:|
| 我 | weight | weight | weight | weight | weight |
| 喜欢 | weight | weight | weight | weight | weight |
| 自动驾驶 | weight | weight | weight | weight | weight |
| 平台 | weight | weight | weight | weight | weight |
| 开发 | weight | weight | weight | weight | weight |

其中：

```text
行 = 谁在看
列 = 看谁
数字 = 看多少
```

---

## 12. Step 10 和 Step 11 的关系

Step 10 打印的是完整的 attention matrix：

```python
weights[0]
```

表示第 1 个句子中，所有 token 之间的关注关系。

Step 11 设置：

```python
target_index = 3
```

也就是选择 token：

```text
平台
```

然后打印：

```python
weights[0, 3]
```

它表示：

```text
“平台”这个 token 对所有 token 的关注权重
```

例如输出：

```text
平台 -> 我: 0.3307
平台 -> 喜欢: 0.0926
平台 -> 自动驾驶: 0.2125
平台 -> 平台: 0.3080
平台 -> 开发: 0.0562
```

这表示在更新“平台”这个 token 的表示时，它会按照这些权重从其他 token 的 V 中聚合信息。

---

## 13. Attention Output 是怎么得到的？

Attention 的最终输出是：

```python
out = torch.matmul(weights, V)
```

在本次代码中：

```text
weights.shape = [2, 5, 5]
V.shape       = [2, 5, 16]
```

所以：

```text
out.shape = [2, 5, 16]
```

对于“平台”这个 token，可以理解成：

```text
out[0, 3]
=
0.3307 * V[0, 0]
+ 0.0926 * V[0, 1]
+ 0.2125 * V[0, 2]
+ 0.3080 * V[0, 3]
+ 0.0562 * V[0, 4]
```

换成 token 名字就是：

```text
平台的新表示
=
0.3307 * 我 的 V
+ 0.0926 * 喜欢 的 V
+ 0.2125 * 自动驾驶 的 V
+ 0.3080 * 平台 的 V
+ 0.0562 * 开发 的 V
```

所以 Self-Attention 的本质是：

```text
每个 token 根据 attention weights，从所有 token 的 V 中加权聚合信息。
```

---

## 14. 为什么现在的 attention 权重不一定符合语义？

当前模型还没有训练。

代码中的：

```python
token_embedding
position_embedding
W_q
W_k
W_v
```

都是随机初始化的。

所以现在算出来的 attention weights 只是随机参数下的结果，不能直接解释成模型真的理解了“平台”和“自动驾驶”的语义关系。

当前阶段重点是理解计算流程和 shape，不要过度解读权重的语义。

模型经过训练后，attention weights 才可能学到更合理的关注模式。

---

## 15. 今日代码核心流程

今日代码核心流程如下：

```python
token_emb = token_embedding(input_ids)
pos_emb = position_embedding(position_ids)

x = token_emb + pos_emb

Q = W_q(x)
K = W_k(x)
V = W_v(x)

scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

weights = torch.softmax(scores, dim=-1)

out = torch.matmul(weights, V)
```

对应流程是：

```text
input_ids
  ↓
token embedding
  ↓
position embedding
  ↓
x
  ↓
Q / K / V
  ↓
QK^T / sqrt(d_k)
  ↓
softmax
  ↓
attention weights
  ↓
weights @ V
  ↓
attention output
```

---

## 16. 今日必须掌握的问题

### 1. Q、K、V 分别是什么？

Q 是 Query，表示当前 token 想找什么信息。

K 是 Key，表示每个 token 可以被怎样匹配。

V 是 Value，表示每个 token 真正提供的信息。

---

### 2. 为什么 Q、K、V 不一样？

因为它们虽然都来自同一个输入 `x`，但分别经过了三个独立的 Linear 层：

```python
W_q
W_k
W_v
```

这三个层有不同的参数，所以输出不同。

---

### 3. `nn.Linear` 每次都是随机初始化的吗？

是的。每创建一个新的 `nn.Linear`，都会随机初始化一组参数。

`torch.manual_seed(42)` 只是让随机初始化结果可复现，不是让所有 Linear 层参数相同。

---

### 4. `K.transpose(-2, -1)` 是什么？

它表示交换 K 的最后两个维度：

```text
[batch_size, seq_len, d_k]
变成
[batch_size, d_k, seq_len]
```

这样才能和 Q 做矩阵乘法。

---

### 5. `torch.matmul` 是什么？

`torch.matmul` 是矩阵乘法。

在本次代码中：

```text
[2, 5, 16] @ [2, 16, 5] = [2, 5, 5]
```

---

### 6. scores 的 shape 为什么是 `[2, 5, 5]`？

因为 batch 中有 2 个句子，每个句子有 5 个 token。

每个 token 都要和其他 5 个 token 计算关注分数。

所以每个句子得到一个：

```text
5 × 5
```

的 attention matrix。

---

### 7. softmax 的作用是什么？

softmax 把原始 attention scores 归一化成 attention weights，使每一行的和接近 1。

每一行表示当前 token 对所有 token 的关注比例。

---

### 8. `out = weights @ V` 是什么含义？

它表示根据 attention weights，从所有 token 的 V 中加权聚合信息，得到每个 token 的新表示。

---

## 17. 今日总结

今天我学习了 Self-Attention 的完整计算流程。

首先，从 Transformer 输入 `x` 通过三个不同的线性层得到 Q、K、V。虽然 Q、K、V 都来自同一个 `x`，但是由于 `W_q`、`W_k`、`W_v` 是三套不同参数，所以 Q、K、V 不一样。

然后，用 Q 和 K 的转置做矩阵乘法，计算每个 token 对所有 token 的原始关注分数。由于 Q 和 K 的维度是 `d_k`，所以需要除以 `sqrt(d_k)` 进行缩放，防止点积结果过大。

接着，对 scores 的最后一维做 softmax，得到 attention weights。每一行的权重和接近 1，表示当前 token 对所有 token 的关注比例。

最后，用 attention weights 乘以 V，得到新的 token 表示。这个输出融合了当前 token 自身信息以及它从其他 token 聚合来的上下文信息。

今天最重要的理解是：

```text
Q 和 K 决定“看谁”，V 决定“拿什么”，attention weights 决定“拿多少”。
```

Self-Attention 的本质是：

```text
每个 token 根据相关性，从所有 token 的 V 中加权聚合信息，得到新的上下文表示。
```