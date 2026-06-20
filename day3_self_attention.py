import math 
import os

import torch
import torch.nn as nn

def main():
    torch.manual_seed(42)

    batch_size = 2
    seq_len = 5
    vocab_size = 100
    d_model = 16
    d_k = 16

    print("===== Step 1: Basic Config =====")
    print("batch_size:", batch_size)
    print("seq_len:", seq_len)
    print("vocab_size:", vocab_size)
    print("d_model:", d_model)
    print("d_k:", d_k)
    print()

    input_ids = torch.tensor([
        [3, 15, 27, 42, 51],
        [8, 19, 23, 42, 60]
    ])

    print("===== Step 2: Input Token IDs =====")
    print("input_ids:")
    print(input_ids)
    print("input_ids.shape:", input_ids.shape)
    print("含义: [batch_size, seq_len]")
    print()

    token_embedding = nn.Embedding(vocab_size,d_model)

    token_emb = token_embedding(input_ids)

    print("====Step 3: token Embedding ====")
    print("token_emb.shape:",token_emb.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()

    position_ids = torch.arange(seq_len)
    position_ids = position_ids.unsqueeze(0).expand(batch_size,seq_len)

    position_embedding = nn.Embedding(seq_len,d_model)
    pos_emb = position_embedding(position_ids)
    
    print("===== Step 4: Position Embedding =====")
    print("position_ids:")
    print(position_ids)
    print("pos_emb.shape:", pos_emb.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()

    x = token_emb+pos_emb
    print("===== Step 5: Transformer Input =====")
    print("x.shape:", x.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()

    # =========================
    # 6. 定义 Wq, Wk, Wv
    # =========================
    # 这里用 Linear 来表示矩阵乘法：
    # Q = X Wq
    # K = X Wk
    # V = X Wv


    W_q = nn.Linear(d_model,d_k,bias=False)
    W_k = nn.Linear(d_model,d_k,bias=False)
    W_v = nn.Linear(d_model, d_k, bias=False)   

    Q = W_q(x)
    K = W_k(x)
    V = W_v(x)

    print("===== Step 6: Q / K / V =====")
    print("Q.shape:", Q.shape)
    print("K.shape:", K.shape)
    print("V.shape:", V.shape)
    print("含义: [batch_size, seq_len, d_k]")
    print()

    scores = torch.matmul(Q,K.transpose(-2,-1))/ math.sqrt(d_k)  

    print("===== Step 7: Attention Scores =====")
    print("K.transpose(-2, -1).shape:", K.transpose(-2, -1).shape)
    print("scores.shape:", scores.shape)
    print("含义: [batch_size, seq_len, seq_len]")
    print()

    weights = torch.softmax(scores,dim=-1)

    print("===== Step 8: Attention Weights =====")
    print("weights.shape:", weights.shape)
    print("含义: [batch_size, seq_len, seq_len]")
    print()


    row_sum = weights.sum(dim = -1)
    print("weights 每一行求和:")
    print(row_sum)
    print("每一行都应该接近 1")
    print()

    out=torch.matmul(weights,V)

    print("===== Step 9: Attention Output =====")
    print("out.shape:", out.shape)
    print("含义: [batch_size, seq_len, d_k]")
    print()


    # =========================
    # 10. 查看第一个句子的 attention matrix
    # =========================
    print("===== Step 10: Attention Matrix of Sentence 1 =====")
    print("weights[0].shape:", weights[0].shape)
    print("weights[0]:")
    print(weights[0])
    print()

    token_names = ["我", "喜欢", "自动驾驶", "平台", "开发"]

    target_index = 3
    print("===== Step 11: Attention Distribution for One Token =====")
    print("当前 token:", token_names[target_index])
    print("它对所有 token 的关注权重:")

    for i,weight in enumerate(weights[0,target_index]):
        print(f"{token_names[target_index]}->{token_names[i]}:{weight.item():.4f}")

    print()

if __name__ == "__main__":
    main()