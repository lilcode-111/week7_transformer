# Week 8 Day 2 总结：Decoder 生成逻辑与 Causal Mask

## 1. 今日目标

今天学习了 Decoder / GPT 中最核心的机制之一：

```text
Causal Mask / Masked Self-Attention
```

Day 1 已经学习了 Encoder、Decoder、BERT 和 GPT 的结构区别。Day 2 的目标是进一步理解：

```text
1. Decoder 为什么不能看到未来 token
2. GPT 为什么需要 Causal Mask
3. Causal Mask 是怎么构造的
4. Mask 是怎么作用在 attention scores 上的
5. 为什么 masked 的位置要填成 -1e9
6. softmax 如何把 masked 位置变成 0
7. 为什么先算完整 scores 再 mask 不是作弊
```

今天完成了 `day2_causal_mask_demo.py`，用 PyTorch 手写并验证了 causal mask。

---

## 2. Encoder 和 Decoder 的区别

Encoder 的任务是理解完整输入。

例如输入：

```text
我 喜欢 自动驾驶 平台 开发
```

Encoder 可以让每个 token 看完整句子。

也就是说，“自动驾驶”可以看：

```text
我、喜欢、自动驾驶、平台、开发
```

所以 Encoder 是：

```text
双向理解
```

适合做：

```text
分类
匹配
理解
命名实体识别
文本表示学习
```

---

Decoder / GPT 的任务不是理解完整输入，而是根据已有 token 预测下一个 token。

例如当前已有：

```text
我 喜欢 自动驾驶
```

模型要预测下一个 token：

```text
平台
```

这时模型不能提前看到：

```text
平台、开发
```

否则就是偷看答案。

所以 Decoder 是：

```text
只能看自己和前面的 token，不能看未来 token。
```

一句话总结：

```text
Encoder 看全局是为了理解，Decoder 遮住未来是为了生成。
```

---

## 3. Decoder 的生成逻辑

GPT / Decoder-only 模型的生成过程是自回归的。

也就是：

```text
根据已有 token，预测下一个 token；
把预测出的 token 拼回输入；
继续预测下一个 token。
```

例如：

```text
输入：我 喜欢 自动驾驶
预测：平台
```

然后变成：

```text
输入：我 喜欢 自动驾驶 平台
预测：开发
```

最终得到：

```text
我 喜欢 自动驾驶 平台 开发
```

所以 GPT 不是一次性生成完整句子，而是：

```text
一个 token 一个 token 往后生成。
```

---

## 4. 什么是 Causal Mask？

Causal Mask 是一个下三角矩阵。

假设序列是：

```text
我 喜欢 自动驾驶 平台 开发
```

共有 5 个 token，那么 causal mask 是：

```text
1 0 0 0 0
1 1 0 0 0
1 1 1 0 0
1 1 1 1 0
1 1 1 1 1
```

含义是：

```text
1 = 可以看
0 = 不能看
```

所以每个 token 能看的范围是：

| 当前 token | 可以看到 |
|---|---|
| 我 | 我 |
| 喜欢 | 我、喜欢 |
| 自动驾驶 | 我、喜欢、自动驾驶 |
| 平台 | 我、喜欢、自动驾驶、平台 |
| 开发 | 我、喜欢、自动驾驶、平台、开发 |

这就保证了：

```text
每个位置只能看自己和之前的 token。
```

---

## 5. Causal Mask 的 PyTorch 写法

代码：

```python
causal_mask = torch.tril(torch.ones(seq_len, seq_len))
```

如果：

```python
seq_len = 5
```

得到：

```text
causal_mask.shape = [5, 5]
```

内容：

```text
tensor([[1., 0., 0., 0., 0.],
        [1., 1., 0., 0., 0.],
        [1., 1., 1., 0., 0.],
        [1., 1., 1., 1., 0.],
        [1., 1., 1., 1., 1.]])
```

其中：

```text
torch.tril
```

表示保留下三角，包括对角线。

---

## 6. 为什么要 unsqueeze？

原始 causal mask 的 shape 是：

```text
[seq_len, seq_len]
```

也就是：

```text
[5, 5]
```

但是 attention scores 的 shape 是：

```text
[batch_size, num_heads, seq_len, seq_len]
```

在本次实验中：

```text
scores.shape = [1, 1, 5, 5]
```

所以需要把 causal mask 变成：

```text
[1, 1, 5, 5]
```

代码：

```python
causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
```

shape 变化：

```text
[5, 5]
→ [1, 5, 5]
→ [1, 1, 5, 5]
```

其中：

```text
unsqueeze(0)
```

表示在第 0 维增加一个大小为 1 的维度。

如果需要变成：

```text
[2, 2, 5, 5]
```

可以写：

```python
causal_mask = torch.tril(torch.ones(seq_len, seq_len))
causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
causal_mask = causal_mask.expand(2, 2, seq_len, seq_len)
```

---

## 7. Attention Scores 是什么？

代码：

```python
scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
```

其中：

```text
Q.shape = [batch_size, num_heads, seq_len, head_dim]
K.shape = [batch_size, num_heads, seq_len, head_dim]
```

在本次实验中：

```text
Q.shape = [1, 1, 5, 4]
K.shape = [1, 1, 5, 4]
```

所以：

```text
K.transpose(-2, -1).shape = [1, 1, 4, 5]
```

计算后：

```text
scores.shape = [1, 1, 5, 5]
```

含义：

```text
每个 token 对每个 token 的原始关注分数。
```

这个时候还没有加 mask，所以每个 token 都可以看到所有 token。

---

## 8. 为什么需要 masked_fill？

原始 scores 包含所有 token 两两之间的分数，包括未来 token。

例如当前 token 是：

```text
自动驾驶
```

原始 scores 可能是：

```text
自动驾驶 -> 我:        0.2
自动驾驶 -> 喜欢:      1.3
自动驾驶 -> 自动驾驶: -0.5
自动驾驶 -> 平台:      2.0
自动驾驶 -> 开发:      0.7
```

但是在 Decoder 中，“自动驾驶”不能看未来的：

```text
平台、开发
```

所以要用 causal mask 把未来 token 的位置屏蔽掉。

代码：

```python
masked_scores = scores.masked_fill(causal_mask == 0, -1e9)
```

含义：

```text
causal_mask == 0 的位置代表未来 token，不能看；
这些位置在 scores 中被填成 -1e9。
```

---

## 9. 为什么填 -1e9，而不是 0？

这是今天的重要问题。

不能填 0，因为 softmax 之后，0 仍然会产生非零概率。

softmax 公式：

```text
softmax(x_i) = exp(x_i) / sum(exp(x_j))
```

如果被 mask 的位置填成 0，那么：

```text
exp(0) = 1
```

它仍然会参与 softmax，并得到一定权重。

所以不能填 0。

必须填一个非常小的负数，例如：

```text
-1e9
```

因为：

```text
exp(-1e9) ≈ 0
```

这样 softmax 后，未来 token 的 attention weight 就会变成 0。

一句话总结：

```text
mask 位置不能填 0，要填极小负数，让 softmax 后对应权重变成 0。
```

---

## 10. softmax 是做什么的？

softmax 的作用是：

```text
把一组原始分数转换成一组概率/权重。
```

转换后：

```text
每个值都在 0 到 1 之间；
所有值加起来等于 1。
```

在 Attention 中：

```python
weights = torch.softmax(masked_scores, dim=-1)
```

表示：

```text
把 masked scores 转换成 attention weights。
```

例如：

```text
masked_scores = [0.2, 1.3, -0.5, -1e9, -1e9]
```

softmax 后可能是：

```text
weights = [0.22, 0.66, 0.12, 0.00, 0.00]
```

说明：

```text
未来 token 的权重变成 0。
```

一句话总结：

```text
softmax = 把分数变成加起来等于 1 的关注比例。
```

---

## 11. 为什么先算完整 scores 再 mask 不是作弊？

这是今天最容易误解的地方。

代码确实是先算完整 scores：

```python
scores = Q @ K.T
```

这会临时算出所有 token 两两之间的分数，包括未来 token。

但是，真正进入 softmax 的不是原始 scores，而是：

```python
masked_scores
```

流程是：

```python
scores = Q @ K.T
masked_scores = scores.masked_fill(causal_mask == 0, -1e9)
weights = torch.softmax(masked_scores, dim=-1)
out = weights @ V
```

也就是说：

```text
未来位置的 scores 虽然临时被算出来了，
但在 softmax 之前就被替换成 -1e9，
softmax 后权重变成 0，
最终不会进入 out。
```

所以：

```text
算出来 ≠ 被使用。
```

先算完整 scores 是为了 GPU 并行计算效率。

mask 的作用是保证：

```text
未来 token 的信息不会流入当前 token 的输出表示。
```

一句话总结：

```text
先算全部，是为了快；再 mask，是为了保证不能偷看未来。
```

---

## 12. Masked Attention Output

在得到 masked attention weights 后，计算：

```python
out = torch.matmul(weights_masked, V)
```

含义是：

```text
只从允许看的 token 的 V 中加权聚合信息。
```

例如对“自动驾驶”来说：

```text
自动驾驶只能从 我、喜欢、自动驾驶 的 V 中拿信息；
不能从 平台、开发 的 V 中拿信息。
```

因为：

```text
自动驾驶 -> 平台: 0.0000
自动驾驶 -> 开发: 0.0000
```

所以未来 token 不会影响当前 token 的输出。

---

## 13. 本次代码核心流程

本次代码文件是：

```text
day2_causal_mask_demo.py
```

核心流程：

```python
Q = torch.randn(batch_size, num_heads, seq_len, head_dim)
K = torch.randn(batch_size, num_heads, seq_len, head_dim)
V = torch.randn(batch_size, num_heads, seq_len, head_dim)

scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)

weights_no_mask = torch.softmax(scores, dim=-1)

causal_mask = torch.tril(torch.ones(seq_len, seq_len))
causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

masked_scores = scores.masked_fill(causal_mask == 0, -1e9)

weights_masked = torch.softmax(masked_scores, dim=-1)

out = torch.matmul(weights_masked, V)
```

---

## 14. 核心 Shape 总结

本次实验中：

```text
batch_size = 1
num_heads = 1
seq_len = 5
head_dim = 4
```

所以：

```text
Q.shape = [1, 1, 5, 4]
K.shape = [1, 1, 5, 4]
V.shape = [1, 1, 5, 4]
```

计算 scores：

```text
scores.shape = [1, 1, 5, 5]
```

causal mask：

```text
causal_mask.shape = [5, 5]
```

unsqueeze 后：

```text
causal_mask.shape = [1, 1, 5, 5]
```

masked scores：

```text
masked_scores.shape = [1, 1, 5, 5]
```

masked weights：

```text
weights_masked.shape = [1, 1, 5, 5]
```

最终输出：

```text
out.shape = [1, 1, 5, 4]
```

---

## 15. 查看某个 token 的 masked attention

本次代码中：

```python
target_index = 2
```

对应 token：

```text
自动驾驶
```

输出类似：

```text
自动驾驶 -> 我:        非零
自动驾驶 -> 喜欢:      非零
自动驾驶 -> 自动驾驶:  非零
自动驾驶 -> 平台:      0.0000
自动驾驶 -> 开发:      0.0000
```

这说明：

```text
自动驾驶只能看自己和之前的 token，不能看未来 token。
```

---

## 16. 当前代码还没有做什么？

当前 Day 2 的代码完成了：

```text
Masked Self-Attention
```

但是还没有完成：

```text
lm_head
logits
next-token prediction
generate 循环
```

也就是说，当前代码还没有真正预测下一个 token。

真正预测下一个 token 还需要：

```python
lm_head = nn.Linear(d_model, vocab_size)
logits = lm_head(hidden_states)
last_logits = logits[:, -1, :]
probs = torch.softmax(last_logits, dim=-1)
next_token_id = torch.argmax(probs, dim=-1)
```

本日重点是理解 causal mask，下一步才是把 hidden state 接到 lm_head 上，做 next-token prediction。

---

## 17. 今日必须掌握的问题

### 1. 什么是 causal mask？

Causal mask 是下三角矩阵，用来保证每个 token 只能看自己和之前的 token，不能看未来 token。

---

### 2. 为什么 Decoder 需要 causal mask？

因为 Decoder / GPT 是根据已有 token 预测下一个 token。如果它能看到未来 token，就等于提前看到了答案。

---

### 3. 为什么 mask 是下三角？

因为第 i 个 token 只能看第 0 到第 i 个 token，不能看 i 后面的 token。

---

### 4. 为什么 mask 位置填 -1e9？

因为 softmax 后，极小的负数会变成接近 0 的权重。这样被 mask 的未来 token 就不会参与信息聚合。

---

### 5. 为什么不能填 0？

因为 `exp(0) = 1`，softmax 后仍然会有概率。填 0 无法真正屏蔽未来 token。

---

### 6. softmax 做什么？

softmax 把原始 scores 转换成一组 attention weights。每个权重在 0 到 1 之间，并且每一行加起来等于 1。

---

### 7. 先算完整 scores 再 mask 是不是作弊？

不是。完整 scores 只是临时中间结果。未来位置会在 softmax 前被替换成 -1e9，softmax 后权重为 0，最终不会影响输出。这样做是为了并行计算更高效。

---

### 8. 当前代码有没有预测下一个 token？

没有。当前代码只完成了 masked attention，下一步还需要加 `lm_head` 才能预测下一个 token。

---

## 18. 今日核心总结

今天学习了 Decoder / GPT 中的 Causal Mask。

Encoder 可以看完整输入，因为 Encoder 的任务是理解。

Decoder 不能看未来 token，因为 Decoder 的任务是生成。未来 token 是模型要预测的答案，如果提前看到，就等于作弊。

Causal Mask 是一个下三角矩阵，用来屏蔽未来位置。它通过 `masked_fill` 把未来 token 的 attention scores 填成 `-1e9`，使这些位置在 softmax 后权重变成 0。

虽然代码中会先计算完整 scores，但真正进入 softmax 和后续输出的是 masked scores。未来 token 的权重为 0，因此不会影响当前 token 的输出。这种做法是为了并行训练，同时保证模型不能偷看未来。

一句话总结：

```text
Encoder 可以看全局，是为了理解；
Decoder 必须遮住未来，是为了学会生成；
Causal Mask 就是防止 Decoder 偷看答案的机制。
```

---

## 19. 下一步学习内容

下一步可以继续学习：

```text
hidden state → lm_head → logits → next token
```

也就是从 masked attention output 进一步走到：

```text
真正的 next-token prediction
```

下一节重点：

```text
如何用最后一个 hidden state 预测下一个 token。
```