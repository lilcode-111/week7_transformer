# Week 7 Day 5 总结：Transformer Encoder Block

## 1. 今日目标

今天学习并实现了 Transformer Encoder Block。

前几天已经完成：

```text
Day 2：Embedding + Position Encoding
Day 3：Self-Attention
Day 4：Multi-Head Attention
```

Day 5 的目标是把 Day 4 的 Multi-Head Attention 放进一个完整的 Transformer Encoder Block 中，并理解：

```text
1. Residual Connection 是什么
2. LayerNorm 是什么
3. FeedForward Network 是什么
4. Encoder Block 的整体结构
5. 为什么 Encoder Block 输入输出 shape 保持一致
```

---

## 2. 从 Day 4 到 Day 5

### Day 4 做了什么？

Day 4 的核心是 Multi-Head Attention：

```python
attn_out, weights = mha(x)
```

也就是：

```text
x
↓
Multi-Head Attention
↓
attn_out
```

Day 4 重点理解：

```text
Q / K / V
split_heads
attention scores
attention weights
weights @ V
combine_heads
W_o 输出投影
```

---

### Day 5 新增了什么？

Day 5 在 Multi-Head Attention 外面加上了完整的 Encoder Block 结构：

```python
attn_out, weights = self.attn(x)
x = self.norm1(x + attn_out)

ffn_out = self.ffn(x)
x = self.norm2(x + ffn_out)
```

相比 Day 4，Day 5 新增了：

```text
1. Residual Connection：残差连接
2. LayerNorm：层归一化
3. FeedForward Network：前馈网络
```

完整结构是：

```text
Input x
  ↓
Multi-Head Attention
  ↓
Residual Connection + LayerNorm
  ↓
FeedForward Network
  ↓
Residual Connection + LayerNorm
  ↓
Output
```

---

## 3. Transformer Encoder Block 整体结构

一个简化版 Transformer Encoder Block 可以写成：

```python
attn_out, weights = self.attn(x)

x = self.norm1(x + attn_out)

ffn_out = self.ffn(x)

x = self.norm2(x + ffn_out)
```

对应结构：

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

本质上是：

```text
Transformer Encoder Block =
Multi-Head Attention
+ Residual Connection
+ LayerNorm
+ FeedForward
+ Residual Connection
+ LayerNorm
```

---

## 4. 今日代码中的主要参数

本次实验使用：

```python
batch_size = 2
seq_len = 5
vocab_size = 100
d_model = 16
num_heads = 4
head_dim = 4
d_ff = 64
```

其中：

```text
d_model = 16
num_heads = 4
head_dim = d_model // num_heads = 4
d_ff = 64
```

含义：

```text
batch_size = 2：一次输入两个句子
seq_len = 5：每个句子 5 个 token
d_model = 16：每个 token 用 16 维向量表示
num_heads = 4：Multi-Head Attention 中有 4 个 head
head_dim = 4：每个 head 内部是 4 维
d_ff = 64：FeedForward 中间隐藏层维度是 64
```

---

## 5. Residual Connection 残差连接

代码中：

```python
x = self.norm1(x + attn_out)
```

其中：

```python
x + attn_out
```

就是残差连接。

这里的 `x` 不是最原始的 input_ids，而是当前子层的输入表示。

在第一处残差连接中：

```text
x = Attention 之前的输入表示
attn_out = Multi-Head Attention 的输出
```

所以：

```python
x + attn_out
```

表示：

```text
保留原始 token 表示，同时加入 Attention 学到的上下文信息。
```

残差连接的作用：

```text
1. 保留原始输入信息
2. 避免子层输出完全覆盖原始表示
3. 让深层网络更容易训练
4. 帮助梯度传播
```

一句话总结：

```text
Residual Connection 负责“保留原信息 + 加入新信息”。
```

---

## 6. LayerNorm 层归一化

代码中：

```python
self.norm1 = nn.LayerNorm(d_model)
self.norm2 = nn.LayerNorm(d_model)
```

当前：

```python
d_model = 16
```

所以：

```python
nn.LayerNorm(16)
```

表示对每个 token 的 16 维特征做归一化。

输入 shape：

```text
[batch_size, seq_len, d_model]
```

例如：

```text
[2, 5, 16]
```

LayerNorm 不改变 shape：

```text
[2, 5, 16] → [2, 5, 16]
```

它的作用是：

```text
稳定每个 token 的特征分布，让训练更稳定。
```

在代码中：

```python
x = self.norm1(x + attn_out)
```

执行顺序是：

```text
先做 x + attn_out
再对相加结果做 LayerNorm
```

所以这不是把 LayerNorm 加上去，而是：

```text
先残差相加，再归一化。
```

一句话总结：

```text
LayerNorm 负责“把加完后的数值整理稳定”。
```

---

## 7. FeedForward Network 前馈网络

今日新增了 FeedForward 模块：

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)
```

当前参数是：

```text
d_model = 16
d_ff = 64
```

所以 FFN 的结构是：

```text
16 → 64 → ReLU → 16
```

也就是：

```text
先升维
再经过非线性激活
再降回 d_model
```

---

## 8. FeedForward 的作用

Multi-Head Attention 负责 token 之间的信息交流。

例如：

```text
“平台”可以关注“自动驾驶”
“开发”可以关注“平台”
```

而 FeedForward 负责对每个 token 自己的特征做进一步加工。

所以二者分工是：

```text
Attention：负责 token 和 token 之间交流
FeedForward：负责每个 token 自己内部的特征变换
```

一句话理解：

```text
Attention 负责“看别人”，FeedForward 负责“加工自己”。
```

---

## 9. 为什么 FFN 要先升维再降维？

FFN 使用：

```python
nn.Linear(d_model, d_ff)
nn.ReLU()
nn.Linear(d_ff, d_model)
```

也就是：

```text
16 → 64 → 16
```

其中：

```text
16 → 64
```

表示把 token 的特征扩展到更大的隐藏空间，让模型可以提取更多中间特征。

中间的：

```python
nn.ReLU()
```

引入非线性。如果没有 ReLU，两层 Linear 本质上仍然可以合并成一层 Linear。

所以真正提升表达能力的是：

```text
升维 + 非线性激活 + 降维
```

最后：

```text
64 → 16
```

是为了把输出降回 `d_model`，这样后面才能做残差连接：

```python
x + ffn_out
```

因为残差连接要求：

```text
x.shape == ffn_out.shape
```

一句话总结：

```text
升维让模型有更多中间特征可以学习，ReLU 提供非线性，降维让输出回到 d_model，方便残差连接和后续堆叠。
```

---

## 10. Shape 流程总结

输入 token ids：

```text
input_ids.shape = [2, 5]
```

经过 Token Embedding：

```text
token_emb.shape = [2, 5, 16]
```

经过 Position Embedding：

```text
pos_emb.shape = [2, 5, 16]
```

Transformer 输入：

```python
x = token_emb + pos_emb
```

得到：

```text
x.shape = [2, 5, 16]
```

进入 Encoder Block：

```text
Input x.shape = [2, 5, 16]
```

经过 Multi-Head Attention：

```text
attn_out.shape = [2, 5, 16]
weights.shape  = [2, 4, 5, 5]
```

第一次残差连接和 LayerNorm：

```python
x = self.norm1(x + attn_out)
```

shape 仍然是：

```text
x.shape = [2, 5, 16]
```

经过 FeedForward：

```text
ffn_out.shape = [2, 5, 16]
```

第二次残差连接和 LayerNorm：

```python
x = self.norm2(x + ffn_out)
```

最终输出：

```text
out.shape = [2, 5, 16]
```

所以 Encoder Block 的输入输出 shape 一样：

```text
[batch_size, seq_len, d_model] → [batch_size, seq_len, d_model]
```

---

## 11. 为什么 Encoder Block 输入输出 shape 要一样？

因为 Transformer 通常会堆叠多个 Encoder Block。

例如：

```text
x
↓
Encoder Block 1
↓
Encoder Block 2
↓
Encoder Block 3
↓
...
```

如果每一层输入输出 shape 不一样，就很难继续堆叠。

所以每个 Encoder Block 都保持：

```text
输入 shape = 输出 shape = [batch_size, seq_len, d_model]
```

这也是为什么：

```text
Multi-Head Attention 最后要输出 d_model
FeedForward 最后也要输出 d_model
```

否则无法做残差连接，也无法继续堆叠下一层。

---

## 12. 今日核心代码

### Multi-Head Attention

```python
attn_out, weights = self.attn(x)
```

输出：

```text
attn_out.shape = [batch_size, seq_len, d_model]
weights.shape = [batch_size, num_heads, seq_len, seq_len]
```

---

### 第一次残差连接 + LayerNorm

```python
x = self.norm1(x + attn_out)
```

含义：

```text
保留原始 x，同时加入 Attention 的输出，再做 LayerNorm。
```

---

### FeedForward

```python
ffn_out = self.ffn(x)
```

含义：

```text
对每个 token 的 d_model 维特征做非线性变换。
```

---

### 第二次残差连接 + LayerNorm

```python
x = self.norm2(x + ffn_out)
```

含义：

```text
保留 FFN 之前的 x，同时加入 FFN 的输出，再做 LayerNorm。
```

---

## 13. TransformerEncoderBlock 代码结构

```python
class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff) -> None:
        super().__init__()

        self.attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = FeedForward(d_model=d_model, d_ff=d_ff)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_out, weights = self.attn(x)

        x = self.norm1(x + attn_out)

        ffn_out = self.ffn(x)

        x = self.norm2(x + ffn_out)

        return x, weights
```

---

## 14. 今日必须掌握的问题

### 1. Day 5 相比 Day 4 新增了什么？

新增了：

```text
Residual Connection
LayerNorm
FeedForward Network
```

Day 4 只实现了 Multi-Head Attention。Day 5 把 Multi-Head Attention 包装成了完整的 Transformer Encoder Block。

---

### 2. Residual Connection 是什么？

Residual Connection 就是：

```python
x + sublayer(x)
```

在 Attention 后面是：

```python
x + attn_out
```

在 FFN 后面是：

```python
x + ffn_out
```

作用是保留原始输入信息，同时加入子层学到的新信息。

---

### 3. LayerNorm 是什么？

LayerNorm 是对每个 token 的 `d_model` 维特征做归一化，让数值分布更加稳定。

它不改变 shape：

```text
[batch_size, seq_len, d_model] → [batch_size, seq_len, d_model]
```

---

### 4. FeedForward 是什么？

FeedForward 是一个对每个 token 独立执行的 MLP：

```text
d_model → d_ff → d_model
```

当前实验中是：

```text
16 → 64 → 16
```

它负责对每个 token 自己的特征进行非线性加工。

---

### 5. Attention 和 FFN 的区别是什么？

Attention 负责：

```text
token 和 token 之间的信息交互
```

FFN 负责：

```text
每个 token 自己内部的特征加工
```

一句话：

```text
Attention 负责“看别人”，FFN 负责“加工自己”。
```

---

### 6. 为什么 FFN 要先升维再降维？

升维是为了提供更大的中间特征空间，ReLU 提供非线性，降维是为了回到 `d_model`，方便残差连接和后续层堆叠。

---

### 7. 为什么 Encoder Block 输入输出 shape 一样？

因为要支持残差连接和多层堆叠。

如果输入输出 shape 不一样，就无法直接做：

```python
x + attn_out
x + ffn_out
```

也无法方便地堆叠多个 Encoder Block。

---

## 15. 今日最终总结

今天完成了 Transformer Encoder Block 的手写实现。

相比 Day 4 的 Multi-Head Attention，Day 5 在外面增加了完整的 Encoder Block 结构：

```text
Multi-Head Attention
+ Residual Connection
+ LayerNorm
+ FeedForward
+ Residual Connection
+ LayerNorm
```

Multi-Head Attention 用来建模 token 之间的关系。

Residual Connection 用来保留原始输入信息，避免子层输出完全覆盖原表示。

LayerNorm 用来稳定每个 token 的特征分布，让训练更稳定。

FeedForward 用来对每个 token 的特征进行非线性加工，结构是：

```text
d_model → d_ff → d_model
```

当前实验中是：

```text
16 → 64 → 16
```

最终 Encoder Block 的输入输出 shape 都是：

```text
[batch_size, seq_len, d_model]
```

在本次实验中：

```text
[2, 5, 16]
```

一句话总结：

```text
Transformer Encoder Block 的本质是：
先用 Multi-Head Attention 让 token 之间交流，
再用 FeedForward 加工每个 token 自己的特征，
并通过 Residual 和 LayerNorm 保持信息和训练稳定。
```

---

## 16. 今日核心记忆

```text
Day 4：只做 Multi-Head Attention。
Day 5：把 Multi-Head Attention 包装成完整 Transformer Encoder Block。
```

```text
Residual = 保留原信息 + 加入新信息
LayerNorm = 稳定数值分布
FeedForward = 加工每个 token 自己的特征
```

```text
Attention 负责“看别人”，FeedForward 负责“加工自己”。
```