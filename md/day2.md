# Week 7 Day 2 总结：Embedding 和 Position Encoding

今天我学习了 Transformer 的输入表示。

Transformer 不能直接处理文本，需要先把文本转成 token id。token id 本身只是编号，没有语义，因此需要通过 `nn.Embedding(vocab_size, d_model)` 转成向量。

在代码中，`input_ids.shape = [2, 5]`，表示 batch 中有 2 个句子，每个句子有 5 个 token。经过 token embedding 后，得到 `token_emb.shape = [2, 5, 16]`，表示每个 token 被映射成 16 维向量。

由于 Transformer 本身不按顺序递归处理 token，所以还需要加入位置信息。我使用 `torch.arange(seq_len)` 构造了位置 id `[0, 1, 2, 3, 4]`，并扩展成 `[2, 5]`。然后使用 `nn.Embedding(seq_len, d_model)` 得到 position embedding，shape 也是 `[2, 5, 16]`。

最后，将 token embedding 和 position embedding 相加：

```python
x = token_emb + pos_emb


1. token 是什么？
token 是模型处理文本时的基本单位，可以是一个字、一个词，也可以是一个子词。

2. token id 是什么？
token id 是 token 在词表中的编号。模型不能直接处理文字，所以需要把 token 转成数字 id。

3. vocab_size 是什么？
vocab_size 是词表大小，表示模型一共认识多少个 token。

4. Embedding 是什么？
Embedding 是把 token id 映射成向量的过程。在 PyTorch 里可以用 nn.Embedding(vocab_size, d_model) 实现。

5. d_model 是什么？
d_model 是每个 token 向量的维度。例如 d_model = 16，表示每个 token 被表示成 16 维向量。

6. seq_len 是什么？
seq_len 是序列长度，也就是一句话中 token 的数量。

7. Position Encoding 为什么必要？
因为 Transformer 本身不按顺序递归处理 token，它同时看所有 token，所以需要额外加入位置信息，让模型知道 token 的顺序。

8. Transformer 的输入 shape 为什么是 [batch_size, seq_len, d_model]？
因为一次可以输入多个句子，每个句子有多个 token，每个 token 又被表示成一个 d_model 维向量。