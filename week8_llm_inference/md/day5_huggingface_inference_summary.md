# Week 8 Day 5 总结：HuggingFace 小模型推理

## 1. 今日目标

Day 5 的目标是用 HuggingFace 跑通一个真实 causal language model 的推理流程。

前几天的关系：

```text
Day 2: Causal Mask
Day 3: hidden state -> lm_head -> next token
Day 4: text -> tokenizer -> input_ids
Day 5: 用 HuggingFace 把真实推理流程跑通
```

完整流程：

```text
text
-> tokenizer
-> input_ids / attention_mask
-> AutoModelForCausalLM
-> logits
-> model.generate()
-> generated_ids
-> tokenizer.decode()
-> generated text
```

---

## 2. 使用的模型

本次使用：

```python
model_name = "sshleifer/tiny-gpt2"
```

这是一个很小的 GPT-2 测试模型，适合学习流程，不适合看生成质量。

加载方式：

```python
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    local_files_only=True
)
```

`local_files_only=True` 表示只从本地缓存加载，不再联网下载。

---

## 3. pad_token 和 eos_token

输出中看到：

```text
pad_token: <|endoftext|>
eos_token: <|endoftext|>
pad_token_id: 50256
eos_token_id: 50256
```

含义：

```text
eos_token = end of sequence，表示文本结束符
pad_token = padding token，表示补齐用的 token
```

GPT-2 原本没有单独的 pad token，所以代码中设置：

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
```

也就是临时用 `<|endoftext|>` 作为 padding token。

---

## 4. Tokenizer Encode

输入文本：

```python
prompt = "I like autonomous driving"
```

经过 tokenizer：

```python
inputs = tokenizer(prompt, return_tensors="pt")

input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
```

含义：

```text
input_ids: 文本对应的 token id
attention_mask: 哪些位置是真实 token
```

这一步对应 Day 4 的内容：

```text
text -> input_ids
```

---

## 5. Model Forward 和 logits

模型前向推理：

```python
with torch.no_grad():
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

logits = outputs.logits
```

logits 的 shape：

```text
[batch_size, seq_len, vocab_size]
```

含义：

```text
每个位置都会对整个词表中的所有 token 打分。
```

取最后一个位置：

```python
last_logits = logits[:, -1, :]
probs = torch.softmax(last_logits, dim=-1)
```

含义：

```text
用最后一个 token 的 logits 预测下一个 token。
```

---

## 6. Top-k 候选 token

代码：

```python
top_probs, top_ids = torch.topk(probs, k=5, dim=-1)
```

作用：

```text
查看模型认为最可能的前 5 个 next token。
```

这一步不是必须的，主要用于观察模型预测分布。

---

## 7. Greedy Decoding

手动选下一个 token：

```python
next_token_id = torch.argmax(probs, dim=-1)
```

含义：

```text
选择概率最高的 token。
```

这叫：

```text
greedy decoding
```

特点：

```text
稳定、确定，但容易重复。
```

---

## 8. model.generate()

HuggingFace 的生成函数：

```python
generated_ids = model.generate(
    input_ids=input_ids,
    attention_mask=attention_mask,
    max_new_tokens=30,
    do_sample=False,
    pad_token_id=tokenizer.pad_token_id,
)
```

它内部会自动执行：

```text
预测下一个 token
-> 拼回输入
-> 再预测下一个 token
-> 重复生成
```

`max_new_tokens=30` 表示最多新生成 30 个 token。

`do_sample=False` 表示 greedy decoding，每一步都选概率最高的 token。

本次结果出现了：

```text
factors factors factors ...
```

这是合理的。原因是：

```text
tiny-gpt2 模型很小，生成质量差；
greedy decoding 每一步都选最高概率 token，容易重复。
```

---

## 9. Sampling

采样生成：

```python
sampled_ids = model.generate(
    input_ids=input_ids,
    attention_mask=attention_mask,
    max_new_tokens=30,
    do_sample=True,
    temperature=0.8,
    top_k=50,
    pad_token_id=tokenizer.pad_token_id,
)
```

含义：

```text
do_sample=True: 不总是选最高概率 token，而是按概率随机采样
temperature=0.8: 控制随机程度
top_k=50: 只在概率最高的 50 个候选 token 中采样
```

Greedy 和 Sampling 区别：

| 方法 | 特点 |
|---|---|
| Greedy | 每次选最高概率，稳定但容易重复 |
| Sampling | 按概率随机选，更有多样性 |

---

## 10. Decode

生成结果是 token id：

```python
generated_ids
sampled_ids
```

需要用 tokenizer 转回文本：

```python
generated_text = tokenizer.decode(
    generated_ids[0],
    skip_special_tokens=True,
)
```

这一步对应 Day 4 的：

```text
ids -> text
```

---

## 11. 今日核心总结

Day 5 跑通了真实 HuggingFace LLM 推理流程：

```text
文本输入
-> tokenizer 编码成 input_ids
-> model 前向计算 logits
-> 取最后位置预测 next token
-> model.generate() 自动循环生成
-> tokenizer.decode() 转回文本
```

最重要的一句话：

```text
HuggingFace 的 model.generate() 本质上就是自动重复执行 next-token prediction。
```

Day 5 的重点不是生成质量，而是看懂真实 LLM 推理的数据流。
