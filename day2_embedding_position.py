import torch
import torch.nn as nn

def main():

    batch_size = 2
    seq_len = 5
    vocab_size = 100
    d_model = 16


    input_ids = torch.tensor([
        [3,15,27,42,51],
        [8,19,23,42,60]
    ])

    print("===== Step 1: Input Token IDs =====")
    print("input_ids:")
    print(input_ids)
    print("input_ids.shape:", input_ids.shape)
    print()


    token_embedding = nn.Embedding(vocab_size,d_model)

    token_emb = token_embedding(input_ids)

    print("====Step 2: token Embedding ====")
    print("token_emb.shape:",token_emb.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()

    position_ids = torch.arange(seq_len)


    print("===== Step 3: Position IDs Before Expand =====")
    print("position_ids:")
    print(position_ids)
    print("position_ids.shape:", position_ids.shape)
    print()


    position_ids = position_ids.unsqueeze(0).expand(batch_size,seq_len)

    print("===== Step 4: Position IDs After Expand =====")
    print("position_ids:")
    print(position_ids)
    print("position_ids.shape:", position_ids.shape)
    print()

    position_embedding = nn.Embedding(seq_len,d_model)

    pos_emb = position_embedding(position_ids)

    print("===== Step 5: Position Embedding =====")
    print("pos_emb.shape:", pos_emb.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()


    x = token_emb+pos_emb
    print("===== Step 6: Final Transformer Input =====")
    print("x.shape:", x.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()


    # =========================
    # 7. 查看其中一个 token 的向量
    # =========================
    print("===== Step 7: Example Vector =====")
    print("第 1 个句子的第 1 个 token id:", input_ids[0, 0].item())
    print("它的 token embedding shape:", token_emb[0, 0].shape)
    print("它的 position embedding shape:", pos_emb[0, 0].shape)
    print("它最终输入 Transformer 的向量 shape:", x[0, 0].shape)
    print()


    print("第 1 个句子的第 1 个 token 最终向量:")
    print(x[0, 0])

if __name__ == "__main__":
    main()