# Week 8 Day 3 核心总结：Toy Next-Token Prediction

## 1. 今日目标

Day 3 的目标是理解：

```text
hidden state → lm_head → logits → probs → next_token_id
```

也就是：

```text
Decoder 如何根据当前输入预测下一个 token。
```

---

## 2. 整体流程

本次 toy 代码流程：

```text
input_ids
↓
token embedding
↓
position embedding
↓
masked self-attention
↓
decoder block
↓
hidden_states
↓
lm_head
↓
logits
↓
softmax
↓
next_token_id
↓
generated_ids
```

核心一句话：

```text
Attention 负责生成 hidden state，lm_head 负责把 hidden state 转成词表概率。
```

---

## 3. 输入与 Embedding

输入：

```python
input_tokens = ["我", "喜欢", "自动驾驶"]
input_ids = tensor([[0, 1, 2]])
```

shape：

```text
input_ids.shape = [1, 3]
```

含义：

```text
1 = batch_size，表示 1 条输入
3 = seq_len，表示 3 个 token
```

Token Embedding：

```python
token_embedding = nn.Embedding(vocab_size, d_model)
token_emb = token_embedding(input_ids)
```

输出：

```text
token_emb.shape = [1, 3, 16]
```

含义：

```text
把 token id 转成 16 维向量。
```

Position Embedding：

```python
position_ids = torch.arange(seq_len).unsqueeze(0)
pos_emb = position_embedding(position_ids)
```

输出：

```text
pos_emb.shape = [1, 3, 16]
```

最后：

```python
x = token_emb + pos_emb
```

得到：

```text
x.shape = [1, 3, 16]
```

含义：

```text
每个 token 同时包含“自己是谁”和“自己在第几个位置”。
```

---

## 4. Causal Mask

输入有 3 个 token：

```text
我 喜欢 自动驾驶
```

causal mask 是：

```text
1 0 0
1 1 0
1 1 1
```

含义：

```text
我        只能看 我
喜欢      可以看 我、喜欢
自动驾驶  可以看 我、喜欢、自动驾驶
```

所以虽然最后一个 token 可以看全部当前输入，但前面的 token 不能看后面的 token。

核心：

```text
Causal Mask 防止每个位置偷看右边的未来 token。
```

---

## 5. Attention 输出

Masked Multi-Head Attention 输出：

```text
attn_out.shape = [1, 3, 16]
```

经过 Decoder Block 后：

```text
hidden_states.shape = [1, 3, 16]
```

含义：

```text
每个 token 都得到一个带上下文信息的 hidden state。
```

---

## 6. lm_head 是什么？

代码：

```python
lm_head = nn.Linear(d_model, vocab_size)
```

本次参数：

```text
d_model = 16
vocab_size = 10
```

所以：

```python
lm_head = nn.Linear(16, 10)
```

作用：

```text
把 16 维 hidden state 转成 10 个词表 token 的预测分数。
```

也就是：

```text
hidden state → vocab logits
```

---

## 7. logits 和 probs

代码：

```python
logits = lm_head(hidden_states)
```

输出：

```text
logits.shape = [1, 3, 10]
```

含义：

```text
每个位置都对 10 个候选 token 打分。
```

取最后一个位置：

```python
last_logits = logits[:, -1, :]
```

输出：

```text
last_logits.shape = [1, 10]
```

含义：

```text
用“自动驾驶”这个位置预测下一个 token。
```

转成概率：

```python
probs = torch.softmax(last_logits, dim=-1)
```

输出：

```text
probs.shape = [1, 10]
```

含义：

```text
词表中每个 token 作为下一个 token 的概率。
```

---

## 8. Top-k 和 next_token_id

Top-k：

```python
top_probs, top_ids = torch.topk(probs, k=5, dim=-1)
```

作用：

```text
查看概率最高的 5 个候选 token。
```

选择概率最高的 token：

```python
next_token_id = torch.argmax(probs, dim=-1)
```

这叫：

```text
Greedy Decoding
```

含义：

```text
永远选择概率最高的 token。
```

---

## 9. 拼接生成结果

代码：

```python
generated_ids = torch.cat(
    [input_ids, next_token_id.unsqueeze(1)],
    dim=1
)
```

例子：

```text
input_ids = [[0, 1, 2]]
next_token_id = [2]
```

拼接后：

```text
generated_ids = [[0, 1, 2, 2]]
```

转回 token：

```text
['我', '喜欢', '自动驾驶', '自动驾驶']
```

注意：

```text
当前模型没有训练，所以生成结果没有语义意义。
```

---

## 10. 关键 Shape 总结

```text
input_ids.shape      = [1, 3]
token_emb.shape      = [1, 3, 16]
pos_emb.shape        = [1, 3, 16]
x.shape              = [1, 3, 16]
attention scores     = [1, 4, 3, 3]
hidden_states.shape  = [1, 3, 16]
logits.shape         = [1, 3, 10]
last_logits.shape    = [1, 10]
probs.shape          = [1, 10]
generated_ids.shape  = [1, 4]
```

---

## 11. 今日核心概念

### seq_len 和 vocab_size

```text
seq_len = 当前输入有几个 token
vocab_size = 词表里有几个候选 token
```

所以：

```text
x.shape = [1, 3, 16]
logits.shape = [1, 3, 10]
```

---

### Attention softmax 和 vocab softmax

Attention softmax：

```text
在输入 token 之间分配注意力。
```

Vocab softmax：

```text
在整个词表中分配下一个 token 的概率。
```

---

### lm_head

```text
lm_head = Linear(d_model, vocab_size)
```

作用：

```text
hidden state → 每个词表 token 的预测分数
```

---

## 12. 今日结论

Day 3 跑通了 toy 版 GPT 生成流程。

最核心的理解是：

```text
Decoder 先用 masked attention 得到 hidden state；
lm_head 再把 hidden state 转成词表 logits；
softmax 得到每个 token 的概率；
argmax 选出 next_token_id；
最后把 next_token_id 拼回输入序列。
```

一句话：

```text
GPT 生成的本质，就是不断重复“根据当前上下文预测下一个 token，然后把它接回输入”。
```

---

## 13. 下一步

Day 4 建议学习：

```text
Tokenizer + Context Window
```

要解决的问题：

```text
真实 LLM 中，文本如何变成 input_ids？
什么是 tokenizer？
什么是 context window？
```
