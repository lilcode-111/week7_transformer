# Week 8 Day 4 总结：Tokenizer 与 Context Window

## 1. 今日目标

Day 4 学习大模型输入输出前后的处理流程：

```text
文本 → tokens → input_ids → 模型 → output_ids → 文本
```

核心问题是：

```text
大模型不能直接处理原始文字，必须先通过 Tokenizer 转成数字 id。
```

---

## 2. Tokenizer 是什么？

Tokenizer 负责把文本转换成 token，再把 token 转成模型能处理的数字 id。

例如：

```text
我 喜欢 自动驾驶
```

经过 toy tokenizer 后：

```text
tokens = ["我", "喜欢", "自动驾驶"]
input_ids = [2, 3, 4]
```

也就是：

```text
text → tokens → input_ids
```

在真实 LLM 中，Tokenizer 可能使用 BPE、SentencePiece、WordPiece、byte-level tokenizer 等方式，不一定按空格切分。

---

## 3. encode 和 decode

### encode

encode 是把文本转成 id：

```text
"我 喜欢 自动驾驶"
↓
[2, 3, 4]
```

代码核心：

```python
ids = [token_to_id.get(token, unk_id) for token in tokens]
```

含义：

```text
如果 token 在词表里，就取对应 id；
如果 token 不在词表里，就用 <unk> 的 id。
```

### decode

decode 是把 id 转回 token / 文本：

```text
[2, 3, 4]
↓
["我", "喜欢", "自动驾驶"]
↓
"我 喜欢 自动驾驶"
```

---

## 4. `<unk>` 是什么？

`<unk>` 表示 unknown token，也就是词表中不存在的 token。

例如 toy 词表里没有：

```text
机器人
```

输入：

```text
我 喜欢 机器人
```

可能变成：

```text
[2, 3, 1]
```

其中：

```text
1 = <unk>
```

真实大模型通常会用子词或字节级 tokenizer，尽量减少 `<unk>` 的出现。

---

## 5. `<pad>` 是什么？

`<pad>` 是 padding token，用来把不同长度的句子补齐到相同长度，方便组成 batch。

例如：

```text
我 喜欢 自动驾驶
我 喜欢
```

补齐后：

```text
input_ids:
[2, 3, 4, 0, 0]
[2, 3, 0, 0, 0]
```

其中：

```text
0 = <pad>
```

`<pad>` 只是占位，不是真实内容。

---

## 6. attention_mask 是什么？

`attention_mask` 告诉模型哪些位置是真实 token，哪些位置是 padding。

例如：

```text
input_ids:      [2, 3, 4, 0, 0]
attention_mask: [1, 1, 1, 0, 0]
```

含义：

```text
1 = 真实 token
0 = padding token
```

如果没有 attention_mask，模型可能会把 `<pad>` 当成真实内容参与 attention，影响结果。

---

## 7. truncation 是什么？

truncation 是截断。

当输入 token 数超过 `max_length` 或 context window 时，必须截断。

例如：

```text
我 喜欢 自动驾驶 平台 开发 学习 模型 系统 算法 数据
```

如果：

```text
context_window = 5
```

并且 `keep_last=True`，则保留最后 5 个 token：

```text
学习 模型 系统 算法 数据
```

`keep_last=True` 适合生成/对话任务，因为最近上下文通常更重要。

`keep_last=False` 则保留最前面的 token，适合理解、分类等任务。

---

## 8. context window 是什么？

context window 表示模型一次最多能看到多少 token。

如果模型的 context window 是 5，那么一次最多只能输入 5 个 token。

输入超过限制时，必须：

```text
截断
压缩
总结
或分段处理
```

真实 LLM 中常见的 8k、32k、128k tokens，本质都是 context window 大小。

---

## 9. Day 4 和 Day 3 的关系

Day 3 学的是：

```text
input_ids → Decoder → lm_head → next_token_id
```

Day 4 补上的是：

```text
text → tokenizer → input_ids
next_token_id → decode → text
```

合起来就是完整 LLM 推理流程：

```text
用户文本
↓
Tokenizer
↓
input_ids + attention_mask
↓
LLM / Decoder
↓
lm_head
↓
output_ids
↓
Tokenizer decode
↓
输出文本
```

---

## 10. 今日核心代码

```python
def simple_tokenize(text):
    return text.strip().split()
```

```python
ids = [token_to_id.get(token, unk_id) for token in tokens]
```

```python
attention_mask = [1] * len(ids)
```

```python
if max_length is not None and padding and len(ids) < max_length:
    pad_len = max_length - len(ids)
    tokens = tokens + ["<pad>"] * pad_len
    ids = ids + [pad_id] * pad_len
    attention_mask = attention_mask + [0] * pad_len
```

```python
input_ids = torch.tensor([ids], dtype=torch.long)
attention_mask = torch.tensor([attention_mask], dtype=torch.long)
```

其中 `torch.long` 表示 int64 类型，适合用作 `nn.Embedding` 的索引。

---

## 11. 今日必须掌握

1. Tokenizer 把文本变成 `input_ids`。
2. `decode` 把 token id 转回文本。
3. `<unk>` 表示未知 token。
4. `<pad>` 用来补齐不同长度的输入。
5. `attention_mask` 中 1 表示真实 token，0 表示 padding。
6. context window 限制模型最多能看多少 token。
7. truncation 表示输入超长时截断。
8. 真实 LLM 的输入通常是 `input_ids` 和 `attention_mask`。

---

## 12. 一句话总结

Day 4 学的是大模型的输入输出接口：Tokenizer 把文本转成 `input_ids`，`attention_mask` 标记有效 token，context window 限制最大输入长度，decode 再把模型输出的 ids 转回文本。
