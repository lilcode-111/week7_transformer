# Week 8: LLM Inference Basics

本周学习 Transformer Decoder、GPT 生成机制、Tokenizer、Context Window，以及 HuggingFace 小模型推理流程。

本周目标不是训练大模型，而是理解：

```text
文本如何进入大模型；
大模型如何预测下一个 token；
model.generate() 内部大概做了什么；
模型输出的 token id 如何变回文本。
```

---

## 1. 学习目标

完成 Week 8 后，应能讲清楚：

```text
1. Encoder、Decoder、GPT 的区别
2. Decoder 为什么需要 Causal Mask
3. hidden state 如何通过 lm_head 变成 logits
4. logits 如何预测 next token
5. Tokenizer 如何把文本变成 input_ids
6. attention_mask、padding、context window 的作用
7. HuggingFace 中 model.generate() 的基本推理流程
8. Greedy decoding 和 sampling 的区别
```

---

## 2. 文件结构

```text
week8_llm_inference/
├── README.md
├── day1_encoder_decoder_gpt.md
├── day2_causal_mask_demo.py
├── day2_causal_mask_summary.md
├── day3_toy_next_token_prediction.py
├── day3_next_token_prediction_summary.md
├── day4_tokenizer_context_window.py
├── day4_tokenizer_context_window_summary.md
├── day5_huggingface_inference_demo.py
└── day5_huggingface_inference_summary.md
```

---

## 3. Day 1: Encoder / Decoder / GPT

Day 1 学习了 Transformer 三种常见结构：

```text
Encoder-only: BERT
Decoder-only: GPT
Encoder-Decoder: 原始 Transformer / T5 / BART
```

核心理解：

```text
Encoder 负责理解输入；
Decoder 负责生成输出；
GPT 是 Decoder-only 模型。
```

Decoder 和 Encoder 的关键区别是：

```text
Encoder 可以看完整输入；
Decoder 不能看未来 token。
```

---

## 4. Day 2: Causal Mask

Day 2 手写了 Causal Mask，理解 Decoder 为什么不能偷看未来 token。

对于输入：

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
第 1 个 token 只能看自己；
第 2 个 token 可以看自己和前面；
第 3 个 token 可以看当前全部输入。
```

核心代码：

```python
causal_mask = torch.tril(torch.ones(seq_len, seq_len))
causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

masked_scores = scores.masked_fill(causal_mask == 0, -1e9)
weights = torch.softmax(masked_scores, dim=-1)
```

核心理解：

```text
先计算完整 scores 是为了并行效率；
mask 会在 softmax 前把未来位置变成 -1e9；
softmax 后未来 token 的权重变成 0。
```

---

## 5. Day 3: Toy Next-Token Prediction

Day 3 学习了 next-token prediction 的完整 toy 流程。

流程：

```text
input_ids
-> token embedding
-> position embedding
-> masked self-attention
-> hidden_states
-> lm_head
-> logits
-> probs
-> next_token_id
```

核心代码：

```python
lm_head = nn.Linear(d_model, vocab_size)

logits = lm_head(hidden_states)
last_logits = logits[:, -1, :]
probs = torch.softmax(last_logits, dim=-1)
next_token_id = torch.argmax(probs, dim=-1)
```

核心理解：

```text
Attention scores 不是词表预测分数；
attention 负责生成 hidden state；
lm_head 负责把 hidden state 转成 vocab logits；
logits 才表示每个 token 作为下一个 token 的分数。
```

---

## 6. Day 4: Tokenizer and Context Window

Day 4 手写了 toy tokenizer，理解真实 LLM 输入前的数据处理。

流程：

```text
text
-> tokens
-> input_ids
-> attention_mask
```

核心概念：

```text
input_ids: token 对应的数字 id
attention_mask: 标记哪些是真实 token，哪些是 padding
padding: 把不同长度的句子补齐
truncation: 输入太长时截断
context window: 模型一次最多能看的 token 数
```

示例：

```text
input_ids:       [2, 3, 4, 0, 0]
attention_mask:  [1, 1, 1, 0, 0]
```

含义：

```text
1 = 真实 token
0 = padding token
```

---

## 7. Day 5: HuggingFace LLM Inference

Day 5 使用 HuggingFace 跑通真实小模型推理。

使用模型：

```python
model_name = "sshleifer/tiny-gpt2"
```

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

完整推理流程：

```text
prompt
-> tokenizer(prompt)
-> input_ids / attention_mask
-> model(input_ids)
-> logits
-> last_logits
-> next token
-> model.generate()
-> generated_ids
-> tokenizer.decode()
-> generated text
```

核心代码：

```python
inputs = tokenizer(prompt, return_tensors="pt")

outputs = model(
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
)

logits = outputs.logits
last_logits = logits[:, -1, :]
```

使用 `model.generate()` 自动生成：

```python
generated_ids = model.generate(
    input_ids=input_ids,
    attention_mask=attention_mask,
    max_new_tokens=30,
    do_sample=False,
    pad_token_id=tokenizer.pad_token_id,
)
```

---

## 8. Greedy Decoding vs Sampling

### Greedy Decoding

```python
do_sample=False
```

含义：

```text
每一步都选择概率最高的 token。
```

特点：

```text
稳定、确定，但容易重复。
```

本次实验中出现：

```text
factors factors factors ...
```

这是正常现象，因为 `tiny-gpt2` 很小，且 greedy decoding 容易重复。

---

### Sampling

```python
do_sample=True
temperature=0.8
top_k=50
```

含义：

```text
不总是选择最高概率 token；
而是在高概率候选中按概率随机采样。
```

特点：

```text
生成更有变化，但结果可能更随机。
```

---

## 9. Week 8 核心流程总结

最终 LLM 推理流程可以总结为：

```text
文本输入
-> tokenizer 编码成 input_ids
-> embedding 转成向量
-> decoder block 使用 causal mask 建模上下文
-> hidden state 进入 lm_head
-> 得到 vocab logits
-> 选择 next token
-> 把 next token 拼回输入
-> 重复生成
-> decode 成文本
```

最重要的一句话：

```text
LLM 生成文本的本质，是不断重复 next-token prediction。
```

---

## 10. 如何运行

进入目录：

```bash
cd ~/ai_roadmap/week7_transformer/week8_llm_inference
```

运行 Day 2：

```bash
python day2_causal_mask_demo.py
```

运行 Day 3：

```bash
python day3_toy_next_token_prediction.py
```

运行 Day 4：

```bash
python day4_tokenizer_context_window.py
```

运行 Day 5：

```bash
python day5_huggingface_inference_demo.py
```

如果模型已经缓存到本地，Day 5 可以使用：

```python
local_files_only=True
```

如果第一次下载 HuggingFace 模型时网络不通，可以临时使用镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com python day5_huggingface_inference_demo.py
```

---

## 11. 本周总结

Week 8 从 Transformer Decoder 基础出发，逐步完成了 LLM 推理链路：

```text
Decoder 结构
-> Causal Mask
-> Next-token Prediction
-> Tokenizer
-> Context Window
-> HuggingFace model.generate()
```

本周的核心收获是：

```text
能够从代码和 shape 的角度讲清楚 GPT / LLM 是如何根据输入文本一步步生成输出文本的。
```