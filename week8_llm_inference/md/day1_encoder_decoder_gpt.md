# Week 8 Day 1 总结：Encoder、Decoder 和 GPT 结构

今天学习了 Transformer 的三种常见结构：Encoder-only、Decoder-only 和 Encoder-Decoder。

Encoder 的作用是理解输入序列，把每个 token 转换成带上下文信息的表示。Encoder 通常可以双向看完整输入，适合理解类任务，例如文本分类、句子匹配和命名实体识别。BERT 是典型的 Encoder-only 模型。

Decoder 的作用是根据已有 token 逐步生成新的 token。Decoder 在生成时不能看到未来 token，因此需要使用 Causal Mask 或 Masked Self-Attention。GPT 是典型的 Decoder-only 模型，它根据 prompt 中已有的上下文，一个 token 一个 token 地生成后续内容。

Encoder-Decoder 结构同时使用 Encoder 和 Decoder。Encoder 先理解输入，Decoder 再根据 Encoder 的输出生成目标序列。原始 Transformer、T5 和 BART 都属于 Encoder-Decoder 架构，常用于翻译、摘要、改写等任务。

今天最重要的理解是：BERT 更偏向理解，GPT 更偏向生成。Encoder 负责读懂输入，Decoder 负责生成输出。GPT 虽然被称为 Decoder-only，但它没有原始 Transformer Decoder 中的 Encoder-Decoder Cross-Attention，因为 GPT 没有 Encoder。

一句话总结：

Encoder 负责理解输入，Decoder 负责生成输出；BERT 是 Encoder-only，GPT 是 Decoder-only，原始 Transformer 是 Encoder-Decoder。


原始 Transformer Decoder Block
Decoder Input
↓
Masked Self-Attention
↓
Residual + LayerNorm
↓
Cross-Attention to Encoder Output   //GPT的Decoder没有这个
↓
Residual + LayerNorm
↓
FeedForward
↓
Residual + LayerNorm
↓
Decoder Output


1.Encoder-only:

Input Tokens
↓
Embedding + Position
↓
Encoder Block × N
↓
Contextual Representations
↓
Classification / Understanding


2.Decoder-only:

Prompt Tokens
↓
Embedding + Position
↓
Masked Decoder Block × N
↓
Next Token Prediction
↓
Generate Token by Token

3.Encoder-Decoder:

Source Tokens
↓
Encoder
↓
Encoder Output
↓
Decoder Cross-Attention
↓
Target Tokens Generated One by One
