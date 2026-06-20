# Week 7 Day 4 总结：Multi-Head Attention

## 1. 今日目标

今天学习了 Transformer 中的 Multi-Head Attention。

Day 3 中已经实现了单头 Self-Attention。Day 4 的目标是在单头 Attention 的基础上，把 `d_model` 拆成多个 head，让每个 head 在自己的子空间中独立计算 attention，最后再把多个 head 的结果拼接并融合回 `d_model` 维度。

Multi-Head Attention 的核心思想是：

```text
一个 head 只能从一个角度看 token 之间的关系；
多个 head 可以从多个子空间同时建模 token 之间的关系。
```

---

## 2. 基本参数

本次实验使用的参数是：

```python
batch_size = 2
seq_len = 5
vocab_size = 100
d_model = 16
num_heads = 4
head_dim = d_model // num_heads
```

其中：

```text
d_model = 16
num_heads = 4
head_dim = 4
```

也就是：

```text
d_model = num_heads × head_dim
16 = 4 × 4
```

这里的 `head_dim` 就是每个 head 内部的 `d_k`。

---

## 3. 从 Day 3 到 Day 4 的区别

### Day 3：单头 Attention

Day 3 中只有一个 attention head。

核心 shape 是：

```text
Q.shape       = [batch_size, seq_len, d_k]
K.shape       = [batch_size, seq_len, d_k]
V.shape       = [batch_size, seq_len, d_k]
scores.shape  = [batch_size, seq_len, seq_len]
weights.shape = [batch_size, seq_len, seq_len]
out.shape     = [batch_size, seq_len, d_k]
```

在实验中：

```text
Q.shape = [2, 5, 16]
scores.shape = [2, 5, 5]
```

---

### Day 4：多头 Attention

Day 4 中有 4 个 attention head。

核心 shape 是：

```text
Q.shape       = [batch_size, num_heads, seq_len, head_dim]
K.shape       = [batch_size, num_heads, seq_len, head_dim]
V.shape       = [batch_size, num_heads, seq_len, head_dim]
scores.shape  = [batch_size, num_heads, seq_len, seq_len]
weights.shape = [batch_size, num_heads, seq_len, seq_len]
out.shape     = [batch_size, num_heads, seq_len, head_dim]
```

在实验中：

```text
Q.shape = [2, 4, 5, 4]
scores.shape = [2, 4, 5, 5]
weights.shape = [2, 4, 5, 5]
```

这表示：

```text
2 个句子
4 个 head
每个句子 5 个 token
每个 head 内部每个 token 是 4 维
```

---

## 4. Multi-Head Attention 的整体流程

Multi-Head Attention 的计算流程是：

```text
输入 x
  ↓
Linear 得到 Q / K / V
  ↓
split_heads
  ↓
每个 head 单独做 Self-Attention
  ↓
得到每个 head 的输出
  ↓
combine_heads
  ↓
输出线性层 W_o
  ↓
最终输出 out
```

对应代码是：

```python
Q = self.W_q(x)
K = self.W_k(x)
V = self.W_v(x)

Q = self.split_heads(Q)
K = self.split_heads(K)
V = self.split_heads(V)

scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

weights = torch.softmax(scores, dim=-1)

out = torch.matmul(weights, V)

out = self.combine_heads(out)

out = self.W_o(out)
```

---

## 5. 为什么 `Linear(16, 16)` 有意义？

代码中使用了：

```python
self.W_q = nn.Linear(d_model, d_model, bias=False)
self.W_k = nn.Linear(d_model, d_model, bias=False)
self.W_v = nn.Linear(d_model, d_model, bias=False)
```

在本次实验中就是：

```python
nn.Linear(16, 16)
```

虽然输入和输出都是 16 维，但它并不是没有作用。

`nn.Linear(16, 16)` 内部是一个可学习的 16×16 权重矩阵。它会把输入的 16 维 token 表示重新组合成新的 16 维表示。

所以：

```text
Linear(16,16) 不改变维度，但会改变表示空间。
```

在 Attention 中：

```text
W_q 把 x 投影成 Query 表示
W_k 把 x 投影成 Key 表示
W_v 把 x 投影成 Value 表示
```

Q、K、V 都来自同一个输入 x，但经过了三套不同的 Linear 层，因此它们的值不同，功能也不同。

---

## 6. split_heads 的作用

`split_heads` 的代码是：

```python
def split_heads(self, x):
    batch_size, seq_len, d_model = x.shape
    x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
    x = x.transpose(1, 2)
    return x
```

输入 shape 是：

```text
[batch_size, seq_len, d_model]
```

在本次实验中：

```text
[2, 5, 16]
```

首先通过 `view` 把 `d_model` 拆成 `num_heads × head_dim`：

```text
[2, 5, 16] → [2, 5, 4, 4]
```

含义是：

```text
2 = batch_size
5 = seq_len
4 = num_heads
4 = head_dim
```

然后通过：

```python
x = x.transpose(1, 2)
```

交换 `seq_len` 和 `num_heads` 维度：

```text
[2, 5, 4, 4] → [2, 4, 5, 4]
```

最终得到：

```text
[batch_size, num_heads, seq_len, head_dim]
```

---

## 7. 为什么要把 num_heads 放到前面？

`view` 之后的 shape 是：

```text
[batch_size, seq_len, num_heads, head_dim]
```

也就是从 token 的角度组织数据：

```text
每个 token 被拆成多个 head。
```

但是 Attention 计算时，需要每个 head 独立处理完整序列。

所以我们希望变成：

```text
[batch_size, num_heads, seq_len, head_dim]
```

也就是从 head 的角度组织数据：

```text
每个 head 都拿到完整句子的所有 token。
```

这样每个 head 都可以独立计算：

```text
Q @ K^T
```

所以需要：

```python
x = x.transpose(1, 2)
```

最关键的理解是：

```text
Multi-Head Attention 不是让一个 token 内部的 4×4 做 attention，
而是让每个 head 分别对整句话的所有 token 做 attention。
```

---

## 8. Attention Scores 的计算

在 Multi-Head Attention 中：

```text
Q.shape = [2, 4, 5, 4]
K.shape = [2, 4, 5, 4]
```

执行：

```python
K.transpose(-2, -1)
```

得到：

```text
K.transpose(-2, -1).shape = [2, 4, 4, 5]
```

然后：

```python
scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
```

对应 shape：

```text
[2, 4, 5, 4] @ [2, 4, 4, 5] = [2, 4, 5, 5]
```

所以：

```text
scores.shape = [batch_size, num_heads, seq_len, seq_len]
```

在本次实验中：

```text
scores.shape = [2, 4, 5, 5]
```

这表示：

```text
每个句子、每个 head，都有一张 5×5 的 attention score matrix。
```

---

## 9. Attention Weights

对 scores 的最后一维做 softmax：

```python
weights = torch.softmax(scores, dim=-1)
```

得到：

```text
weights.shape = [2, 4, 5, 5]
```

含义是：

```text
[batch_size, num_heads, seq_len, seq_len]
```

其中：

```text
weights[b, h, i, j]
```

表示：

```text
第 b 个句子中，
第 h 个 head 里，
第 i 个 token 对第 j 个 token 的关注权重。
```

本次实验中，检查了：

```python
row_sum = weights.sum(dim=-1)
```

输出：

```text
row_sum.shape = [2, 4, 5]
```

其中：

```text
row_sum[0, 0] = tensor([1., 1., 1., 1., 1.])
```

说明第 1 个句子、第 1 个 head 中，每个 token 对所有 token 的 attention 权重和都接近 1。

这说明 softmax 的维度是正确的。

---

## 10. Attention Output Per Head

通过：

```python
out = torch.matmul(weights, V)
```

计算每个 head 的输出。

此时：

```text
weights.shape = [2, 4, 5, 5]
V.shape       = [2, 4, 5, 4]
```

所以：

```text
out.shape = [2, 4, 5, 4]
```

含义是：

```text
每个句子
每个 head
每个 token
都有一个 head_dim 维的新表示
```

也就是：

```text
[batch_size, num_heads, seq_len, head_dim]
```

---

## 11. combine_heads 的作用

每个 head 得到输出后，shape 是：

```text
[2, 4, 5, 4]
```

但是 Transformer 后面的模块希望输入仍然是：

```text
[batch_size, seq_len, d_model]
```

也就是：

```text
[2, 5, 16]
```

所以需要把多个 head 拼回去：

```text
4 个 head × 每个 head 4 维 = 16 维
```

对应代码是：

```python
out = self.combine_heads(out)
```

其中：

```python
x = x.transpose(1, 2)
x = x.contiguous()
x = x.view(batch_size, seq_len, self.d_model)
```

shape 变化是：

```text
[2, 4, 5, 4]
→ [2, 5, 4, 4]
→ [2, 5, 16]
```

所以：

```text
combine_heads 的作用是恢复 shape，把多个 head 的输出拼回 d_model 维度。
```

---

## 12. contiguous 的作用

在 `combine_heads` 中有：

```python
x = x.contiguous()
```

这是因为：

```python
x = x.transpose(1, 2)
```

之后，张量的内存布局可能不是连续的。

而后面要使用：

```python
x = x.view(batch_size, seq_len, self.d_model)
```

`view` 要求张量在内存中是连续的。

所以需要：

```python
x = x.contiguous()
```

它的作用是：

```text
整理内存布局，让后面的 view 可以安全执行。
```

`contiguous()` 不改变 shape，也不改变数值，只是让内存变成连续布局。

---

## 13. 为什么还要输出线性层 W_o？

combine_heads 之后，输出已经变成：

```text
[2, 5, 16]
```

但是此时它只是把多个 head 的结果简单拼接在一起。

例如：

```text
head0_result + head1_result + head2_result + head3_result
```

拼接并不等于融合。

所以还需要：

```python
out = self.W_o(out)
```

其中：

```python
self.W_o = nn.Linear(d_model, d_model, bias=False)
```

它的作用是：

```text
对多个 head 拼接后的结果进行可学习融合。
```

也就是说：

```text
combine_heads 负责恢复形状；
W_o 负责融合多个 head 的信息。
```

---

## 14. 最终输出

最终输出为：

```text
out.shape = [2, 5, 16]
weights.shape = [2, 4, 5, 5]
```

其中：

```text
out 是 Multi-Head Attention 的输出，会传给后续 Transformer 模块。
weights 是 attention 权重矩阵，用于观察和调试每个 head 的关注分布。
```

二者 shape 不同是正常的：

```text
out.shape     = [batch_size, seq_len, d_model]
weights.shape = [batch_size, num_heads, seq_len, seq_len]
```

---

## 15. 查看某个 head 的 attention matrix

代码中选择：

```python
batch_index = 0
head_index = 0
target_index = 0
```

含义是：

```text
查看第 1 个句子
查看第 1 个 head
查看第 1 个 token，也就是“我”
```

打印：

```python
weights[batch_index, head_index]
```

得到：

```text
weights[0, 0].shape = [5, 5]
```

这表示：

```text
第 1 个句子、第 1 个 head 的完整 attention matrix。
```

其中：

```text
行 = 谁在看
列 = 看谁
数字 = 关注权重
```

又打印：

```python
weights[batch_index, head_index, target_index]
```

得到的是：

```text
“我”这个 token 在第 1 个 head 中，对所有 token 的关注分布。
```

输出示例：

```text
我 -> 我: 0.0650
我 -> 喜欢: 0.3691
我 -> 自动驾驶: 0.0873
我 -> 平台: 0.2777
我 -> 开发: 0.2009
```

这表示：

```text
在第 1 个 head 中，“我”这个 token 更新自己的表示时，
分别从其他 token 的 V 中拿多少信息。
```

当前模型还没有训练，所以这些 attention 权重不一定符合语义，只用于理解计算流程。

---

## 16. 今日代码核心模块

### MultiHeadAttention 类

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
```

### split_heads

```python
def split_heads(self, x):
    batch_size, seq_len, d_model = x.shape
    x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
    x = x.transpose(1, 2)
    return x
```

### combine_heads

```python
def combine_heads(self, x):
    batch_size, num_heads, seq_len, head_dim = x.shape

    x = x.transpose(1, 2)
    x = x.contiguous()
    x = x.view(batch_size, seq_len, self.d_model)

    return x
```

### forward

```python
def forward(self, x):
    Q = self.W_q(x)
    K = self.W_k(x)
    V = self.W_v(x)

    Q = self.split_heads(Q)
    K = self.split_heads(K)
    V = self.split_heads(V)

    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

    weights = torch.softmax(scores, dim=-1)

    out = torch.matmul(weights, V)

    out = self.combine_heads(out)

    out = self.W_o(out)

    return out, weights
```

---

## 17. 今日必须掌握的问题

### 1. Multi-Head Attention 是什么？

Multi-Head Attention 是把 `d_model` 拆成多个 head，每个 head 独立做 Self-Attention，最后再把多个 head 的结果拼接并融合回 `d_model`。

---

### 2. `num_heads` 是什么？

`num_heads` 是 attention head 的数量。

本次实验中：

```text
num_heads = 4
```

表示同时计算 4 个 attention head。

---

### 3. `head_dim` 是什么？

`head_dim` 是每个 head 内部的特征维度。

计算方式是：

```python
head_dim = d_model // num_heads
```

本次实验中：

```text
head_dim = 16 // 4 = 4
```

---

### 4. 为什么要求 `d_model % num_heads == 0`？

因为要把 `d_model` 平均拆给多个 head。

如果不能整除，就无法 reshape 成：

```text
[num_heads, head_dim]
```

---

### 5. 为什么 `Linear(16,16)` 有意义？

因为它虽然不改变维度，但会用一个可学习的 16×16 矩阵重新组合特征，把输入投影成 Q/K/V 所需要的表示空间。

---

### 6. 为什么要 `split_heads`？

因为要把：

```text
[batch_size, seq_len, d_model]
```

变成：

```text
[batch_size, num_heads, seq_len, head_dim]
```

让每个 head 可以独立对完整序列做 attention。

---

### 7. 为什么要 `transpose(1,2)`？

因为 `view` 之后是：

```text
[batch_size, seq_len, num_heads, head_dim]
```

这是从 token 角度组织数据。

Attention 需要每个 head 独立处理所有 token，所以要变成：

```text
[batch_size, num_heads, seq_len, head_dim]
```

---

### 8. 为什么 `weights.shape = [2, 4, 5, 5]`？

因为：

```text
2 = batch_size
4 = num_heads
5 = query token 数量
5 = key token 数量
```

每个句子、每个 head 都有一张 5×5 的 attention matrix。

---

### 9. 为什么要 `combine_heads`？

因为每个 head 输出后，shape 是：

```text
[batch_size, num_heads, seq_len, head_dim]
```

需要拼回：

```text
[batch_size, seq_len, d_model]
```

才能传给后续 Transformer 模块。

---

### 10. 为什么还要 `W_o`？

因为 combine_heads 只是简单拼接多个 head 的结果，`W_o` 可以对多个 head 的信息进行可学习融合。

---

## 18. 今日总结

今天我完成了 Multi-Head Attention 的手写实现。

首先，从输入 `x` 通过三个线性层得到 Q、K、V。虽然 Linear 的输入输出维度都是 `d_model`，但它会通过可学习矩阵重新组合特征，将输入投影成 Q、K、V 三种不同表示。

然后，通过 `split_heads` 把 Q、K、V 从：

```text
[batch_size, seq_len, d_model]
```

变成：

```text
[batch_size, num_heads, seq_len, head_dim]
```

这样每个 head 都可以独立对完整序列做 Self-Attention。

接着，每个 head 内部计算：

```text
QK^T / sqrt(head_dim)
```

得到 attention scores，再经过 softmax 得到 attention weights。

随后，用：

```text
weights @ V
```

得到每个 head 的输出：

```text
[batch_size, num_heads, seq_len, head_dim]
```

然后通过 `combine_heads` 把多个 head 的结果拼回：

```text
[batch_size, seq_len, d_model]
```

最后经过输出线性层 `W_o`，对多个 head 的信息进行融合，得到最终输出。

今天最重要的理解是：

```text
Multi-Head Attention 不是让一个 token 内部的多个 head 做 attention，
而是让每个 head 分别对整句话的所有 token 做 attention。
```

一句话总结：

```text
Multi-Head Attention = 多个 Self-Attention 并行计算 + concat heads + 输出线性融合。
```