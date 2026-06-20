import math
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads) -> None:
        super().__init__()
    
        assert d_model%num_heads == 0 , "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model//num_heads

        self.W_q = nn.Linear(d_model,d_model,bias=False)
        self.W_k = nn.Linear(d_model,d_model,bias=False)
        self.W_v = nn.Linear(d_model,d_model,bias=False)

        self.W_o = nn.Linear(d_model,d_model,bias=False)

    def split_heads(self,x):
        """
        输入:
            x.shape = [batch_size, seq_len, d_model]

        输出:
            x.shape = [batch_size, num_heads, seq_len, head_dim]
        """
        batch_size, seq_len, d_model = x.shape
        x = x.view(batch_size,seq_len,self.num_heads,self.head_dim)
        x = x.transpose(1,2)
        return x
    
    def combine_heads(self,x):
        """
        输入:
            x.shape = [batch_size, num_heads, seq_len, head_dim]

        输出:
            x.shape = [batch_size, seq_len, d_model]
        """
        batch_size, num_heads, seq_len, head_dim = x.shape

        x = x.transpose(1,2)

        x = x.contiguous()

        x = x.view(batch_size, seq_len, self.d_model)

        return x
    
    def forward(self,x):
        """
        输入:
            x.shape = [batch_size, seq_len, d_model]

        输出:
            out.shape = [batch_size, seq_len, d_model]
            weights.shape = [batch_size, num_heads, seq_len, seq_len]
        """
        print("===== Inside MultiHeadAttention =====")
        print("Input x.shape:", x.shape)
        print()

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        print("Step 1: After Linear Projection")
        print("Q.shape:", Q.shape)
        print("K.shape:", K.shape)
        print("V.shape:", V.shape)
        print("含义: [batch_size, seq_len, d_model]")
        print()

        # 2. 拆成多个 head
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        print("Step 2: After Split Heads")
        print("Q.shape:", Q.shape)
        print("K.shape:", K.shape)
        print("V.shape:", V.shape)
        print("含义: [batch_size, num_heads, seq_len, head_dim]")
        print()

        # 3. 每个 head 内部做 Self-Attention
        scores = torch.matmul(Q,K.transpose(-2,-1))/math.sqrt(self.head_dim)

        print("Step 3: Attention Scores")
        print("K.transpose(-2, -1).shape:", K.transpose(-2, -1).shape)
        print("scores.shape:", scores.shape)
        print("含义: [batch_size, num_heads, seq_len, seq_len]")
        print()

        weights = torch.softmax(scores, dim=-1)
        print("===== Step 4: Attention Weights =====")
        print("weights.shape:", weights.shape)
        print("含义: [batch_size, num_heads, seq_len, seq_len]")
        print()

        row_sum = weights.sum(dim = -1)
        print("weights 每一行求和:",row_sum.shape)
        print("row_sum[0, 0]:")
        print(row_sum[0,0])                             #这个写法对吗
        print("每一行都应该接近 1")
        print()

        # 4. attention weights 乘 V
        out = torch.matmul(weights, V)

        print("Step 5: Attention Output Per Head")
        print("out.shape:", out.shape)
        print("含义: [batch_size, num_heads, seq_len, head_dim]")
        print()

        # 5. 多个 head 拼回 d_model
        out = self.combine_heads(out)

        print("Step 6: After Combine Heads")
        print("out.shape:", out.shape)
        print("含义: [batch_size, seq_len, d_model]")
        print()

        # 6. 输出线性层
        out = self.W_o(out)

        print("Step 7: Final Output After W_o")
        print("out.shape:", out.shape)
        print("含义: [batch_size, seq_len, d_model]")
        print()

        return out,weights
    
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model,d_ff),
            nn.ReLU(),
            nn.Linear(d_ff,d_model)
        )

    def forward(self,x):
        """
        输入:
            x.shape = [batch_size, seq_len, d_model]

        输出:
            out.shape = [batch_size, seq_len, d_model]
        """
        return self.net(x)



class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff)-> None:
        super().__init__()

        self.attn = MultiHeadAttention(d_model=d_model,num_heads=num_heads)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = FeedForward(d_model=d_model,d_ff=d_ff)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        输入:
            x.shape = [batch_size, seq_len, d_model]

        输出:
            x.shape = [batch_size, seq_len, d_model]
            weights.shape = [batch_size, num_heads, seq_len, seq_len]
        """
        print("===== Inside TransformerEncoderBlock =====")
        print("Input x.shape:", x.shape)
        print()

        attn_out,weights = self.attn(x)

        print("Step 1: Multi-Head Attention Output")
        print("attn_out.shape:", attn_out.shape)
        print("weights.shape:", weights.shape)
        print("含义:")
        print("attn_out: [batch_size, seq_len, d_model]")
        print("weights:  [batch_size, num_heads, seq_len, seq_len]")
        print()

        x = self.norm1(x+attn_out)

        print("Step 2: After Residual Connection + LayerNorm")
        print("x.shape:", x.shape)
        print("含义: [batch_size, seq_len, d_model]")
        print()

        ffn_out = self.ffn(x)
        print("Step 3: Feed Forward Output")
        print("ffn_out.shape:", ffn_out.shape)
        print("含义: [batch_size, seq_len, d_model]")
        print()

        x = self.norm2(x+ffn_out)

        print("Step 4: Final Encoder Block Output")
        print("x.shape:", x.shape)
        print("含义: [batch_size, seq_len, d_model]")
        print()

        return x, weights


def main():
    torch.manual_seed(42)

    batch_size = 2
    seq_len = 5
    vocab_size = 100
    d_model = 16
    num_heads = 4
    head_dim = d_model // num_heads
    d_ff = 64

    print("===== Step 1: Basic Config =====")
    print("batch_size:", batch_size)
    print("seq_len:", seq_len)
    print("vocab_size:", vocab_size)
    print("d_model:", d_model)
    print("num_heads:", num_heads)
    print("head_dim:", head_dim)
    print("d_ff:", d_ff)
    print()


    input_ids = torch.tensor([
        [3, 15, 27, 42, 51],
        [8, 19, 23, 42, 60]
    ])

    print("===== Step 2: Input Token IDs =====")
    print("input_ids:")
    print(input_ids)
    print("input_ids.shape:", input_ids.shape)
    print()

    token_embedding = nn.Embedding(vocab_size,d_model)
    token_emb = token_embedding(input_ids)

    print("====Step 3: token Embedding ====")
    print("token_emb.shape:",token_emb.shape)
    print()

    position_ids = torch.arange(seq_len)
    position_ids = position_ids.unsqueeze(0).expand(batch_size,seq_len)

    position_embedding = nn.Embedding(seq_len,d_model)
    pos_emb = position_embedding(position_ids)

    print("===== Step 4: Position Embedding =====")
    print("position_ids:")
    print(position_ids)
    print("pos_emb.shape:", pos_emb.shape)
    print()

    x = token_emb+pos_emb
    print("===== Step 5: Transformer Input =====")
    print("x.shape:", x.shape)
    print()


    encoder_block = TransformerEncoderBlock(d_model=d_model,num_heads =num_heads,d_ff = d_ff)

    out,weights=encoder_block(x)

    print("===== Step 6: Final Result =====")
    print("out.shape:", out.shape)
    print("weights.shape:", weights.shape)
    print()

    print("最终输出 out 仍然保持:")
    print("[batch_size, seq_len, d_model]")
    print()

    # =========================
    # 7. 查看一个 head 的 attention matrix
    # =========================

    token_names = ["我", "喜欢", "自动驾驶", "平台", "开发"]

    batch_index = 0
    head_index = 0
    target_index =3

    print("===== Step 7: Attention Matrix of One Head =====")
    print("查看第 1 个句子，第 1 个 head 的 attention matrix")
    print("weights[batch_index, head_index].shape:", weights[batch_index, head_index].shape)
    print(weights[batch_index, head_index])
    print()

    print("===== Step 8: Attention Distribution for One Token in One Head =====")
    print("当前 head:", head_index)
    print("当前 token:", token_names[target_index])
    print("它对所有 token 的关注权重:")

    for i, weight in enumerate(weights[batch_index, head_index, target_index]):
        print(f"{token_names[target_index]} -> {token_names[i]}: {weight.item():.4f}")

    print()


if __name__ == "__main__":
    main()


       

