import torch
import math

def main():
    torch.manual_seed(42)


    batch_size = 1
    num_heads = 1
    seq_len = 5
    head_dim = 4

    token_names = ["我", "喜欢", "自动驾驶", "平台", "开发"]

    print("===== Step 1: Basic Config =====")
    print("batch_size:", batch_size)
    print("num_heads:", num_heads)
    print("seq_len:", seq_len)
    print("head_dim:", head_dim)
    print()

    Q = torch.randn(batch_size,num_heads,seq_len,head_dim)
    K = torch.randn(batch_size,num_heads,seq_len,head_dim)
    V = torch.randn(batch_size,num_heads,seq_len,head_dim)

    print("===== Step 2: Fake Q / K / V =====")
    print("Q.shape:", Q.shape)
    print("K.shape:", K.shape)
    print("V.shape:", V.shape)
    print("含义: [batch_size, num_heads, seq_len, head_dim]")
    print()

    scores = torch.matmul(Q,K.transpose(-2,-1))/math.sqrt(head_dim)

    print("===== Step 3: Raw Attention Scores =====")
    print("scores.shape:", scores.shape)
    print("含义: [batch_size, num_heads, seq_len, seq_len]")
    print("scores[0, 0]:")
    print(scores[0, 0])
    print()

    # =========================
    # 4. 不加 mask 的 attention weights
    # =========================

    weights_no_mask = torch.softmax(scores,dim = -1)
    print("===== Step 4: Attention Weights Without Mask =====")
    print("weights_no_mask.shape:", weights_no_mask.shape)
    print("weights_no_mask[0, 0]:")
    print(weights_no_mask[0, 0])
    print("说明: 不加 mask 时，每个 token 可以关注所有 token。")
    print()

    row_sum_no_mask = weights_no_mask.sum(dim=-1)
    print("weights_no_mask 每一行求和:")
    print(row_sum_no_mask[0, 0])
    print("每一行都应该接近 1")
    print()

    # =========================
    # 构造 causal mask
    # =========================
    # torch.tril 会保留下三角，包括对角线

    causal_mask = torch.tril(torch.ones(seq_len,seq_len))

    print("===== Step 5: Causal Mask =====")
    print("causal_mask.shape:", causal_mask.shape)
    print("causal_mask:")
    print(causal_mask)
    print("含义: 1 表示可以看,0 表示不能看未来 token")
    print()

    # 为了和 scores 的 shape 对齐，扩展成:
    # [batch_size, num_heads, seq_len, seq_len]
    
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    print("After unsqueeze:")
    print("causal_mask.shape:", causal_mask.shape)
    print("含义: [1, 1, seq_len, seq_len]")
    print()

    # =========================
    # 6. 把未来 token 的 scores 屏蔽掉
    # =========================
    # causal_mask == 0 的位置代表未来 token，不能看。
    # 把这些位置填成一个非常小的数，softmax 后会接近 0。

    masked_scores = scores.masked_fill(causal_mask == 0,-1e9)
    print("===== Step 6: Masked Attention Scores =====")
    print("masked_scores.shape:", masked_scores.shape)
    print("masked_scores[0, 0]:")
    print(masked_scores[0, 0])
    print("说明: 未来 token 的位置被填成 -1e9。")
    print()

    # =========================
    # 7. 对 masked_scores 做 softmax
    # =========================

    weights_masked = torch.softmax(masked_scores,dim=-1)
    print("===== Step 7: Attention Weights With Causal Mask =====")
    print("weights_masked.shape:", weights_masked.shape)
    print("weights_masked[0, 0]:")
    print(weights_masked[0, 0])
    print("说明: 未来 token 的 attention weight 会变成 0。")
    print()

    row_sum_masked = weights_masked.sum(-1)

    print("weights_masked 每一行求和:")
    print(row_sum_masked[0, 0])
    print("每一行仍然应该接近 1")
    print()

    # =========================
    # 8. masked attention weights 乘 V
    # =========================

    out=torch.matmul(weights_masked,V)

    print("===== Step 8: Masked Attention Output =====")
    print("out.shape:", out.shape)
    print("含义: [batch_size, num_heads, seq_len, head_dim]")
    print()

    # =========================
    # 9. 查看某个 token 的 masked attention 分布
    # =========================
    target_index = 2

    print("===== Step 9: Attention Distribution For One Token =====")
    print("当前 token:", token_names[target_index])
    print("它在 causal mask 下对所有 token 的关注权重:")

    for i, weight in enumerate(weights_masked[0, 0, target_index]):
        print(f"{token_names[target_index]} -> {token_names[i]}: {weight.item():.4f}")

    print()
    print("解释:")
    print("自动驾驶只能看 我、喜欢、自动驾驶")
    print("自动驾驶不能看 平台、开发")
    print("所以后两个位置的权重应该是 0")
    print()


if __name__ == "__main__":
    main()