import torch

import math
import torch.nn as nn


class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads) -> None:
        super().__init__()

        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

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
    
    def build_causal_mask(self,seq_len,device):
        causal_mask = torch.tril(torch.ones(seq_len,seq_len,device=device))
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        return causal_mask

    def forward(self,x):
        batch_size, seq_len,d_model = x.shape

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

        # 4. causal mask
        causal_mask = self.build_causal_mask(seq_len,x.device) 

        print("Step 4: Causal Mask")
        print("causal_mask.shape:", causal_mask.shape)
        print(causal_mask[0, 0])
        print("含义: 1 可以看,0 不能看未来 token")
        print()

        # 5. apply mask
        masked_scores = scores.masked_fill(causal_mask == 0,-1e9)

        print("Step 5: Masked Scores")
        print("masked_scores.shape:", masked_scores.shape)
        print()

        weights = torch.softmax(masked_scores, dim=-1)
        print("Step 6: Masked Attention Weights")
        print("weights.shape:", weights.shape)
        print("weights[0, 0]:")
        print(weights[0, 0])
        print()

        row_sum = weights.sum(dim=-1)

        print("weights 每一行求和:")
        print(row_sum[0, 0])
        print("每一行都应该接近 1")
        print()

        out = torch.matmul(weights,V)

        print("Step 7: Attention Output Per Head")
        print("out.shape:", out.shape)
        print("含义: [batch_size, num_heads, seq_len, head_dim]")
        print()

        out = self.combine_heads(out)

        print("Step 8: After Combine Heads")
        print("out.shape:", out.shape)
        print("含义: [batch_size, seq_len, d_model]")
        print()

        out = self.W_o(out)

        print("Step 9: Final MHA Output")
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



class ToyDecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads,d_ff) -> None:
        super().__init__()

        self.attn = MaskedMultiHeadAttention(d_model = d_model,num_heads = num_heads)
        self.normal1 = nn.LayerNorm(d_model)

        self.ffn = FeedForward(d_model=d_model,d_ff=d_ff)
        self.normal2 = nn.LayerNorm(d_model)

    def forward(self,x):
        """
        输入:
            x.shape = [batch_size, seq_len, d_model]

        输出:
            x.shape = [batch_size, seq_len, d_model]
            weights.shape = [batch_size, num_heads, seq_len, seq_len]
        """
        print("===== Inside ToyDecoderBlock =====")
        print("Input x.shape:", x.shape)
        print()

        # 1. Masked Multi-Head Self-Attention
        attn_out,weights = self.attn(x)
        print("Step 1: Multi-Head Attention Output")
        print("attn_out.shape:", attn_out.shape)
        print("weights.shape:", weights.shape)
        print("含义:")

        # 2. Residual + LayerNorm
        x = self.normal1(x+attn_out)
        print("Step 2: After Residual + LayerNorm")
        print("x.shape:", x.shape)
        print()

        ffn_out = self.ffn(x)
        print("Step 3: Feed Forward Output")
        print("ffn_out.shape:", ffn_out.shape)
        print()

        # 4. Residual + LayerNorm
        x = self.normal2(x+ffn_out)
        print("Step 4: Decoder Block Output")
        print("x.shape:", x.shape)
        print()

        return x, weights


def ids_to_tokens(ids,id_to_token):
    return [id_to_token[int(i)] for i in ids]


def main():
    torch.manual_seed(42)

    id_to_token = {
        0: "我",
        1: "喜欢",
        2: "自动驾驶",
        3: "平台",
        4: "开发",
        5: "学习",
        6: "模型",
        7: "系统",
        8: "算法",
        9: "数据",
    }

    token_to_id = {token: idx for idx,token in id_to_token.items()}

    vocab_size = len(id_to_token)

    batch_size = 1
    seq_len = 3
    d_model = 16
    num_heads = 4
    d_ff = 64
    max_seq_len = 16

    print("===== Step 1: Basic Config =====")
    print("batch_size:", batch_size)
    print("seq_len:", seq_len)
    print("vocab_size:", vocab_size)
    print("d_model:", d_model)
    print("num_heads:", num_heads)
    print("head_dim:", d_model // num_heads)
    print("d_ff:", d_ff)
    print()

    input_tokens = ["我","喜欢","自动驾驶"]

    input_ids = torch.tensor([[token_to_id[token] for token in input_tokens]])

    print("===== Step 2: Input Prompt =====")
    print("input_tokens:", input_tokens)
    print("input_ids:")
    print(input_ids)
    print("input_ids.shape:", input_ids.shape)
    print()

    token_embedding = nn.Embedding(vocab_size,d_model)
    token_emb = token_embedding(input_ids)

    print("===== Step 3: Token Embedding =====")
    print("token_emb.shape:", token_emb.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()

    position_ids = torch.arange(seq_len).unsqueeze(0)

    position_embedding = nn.Embedding(max_seq_len,d_model)
    pos_emb = position_embedding(position_ids)

    print("===== Step 4: Position Embedding =====")
    print("position_ids:")
    print(position_ids)
    print("pos_emb.shape:", pos_emb.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()

    x = token_emb+pos_emb

    print("===== Step 5: Decoder Input =====")
    print("x.shape:", x.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()

    # =========================
    # 7. Toy Decoder Block
    # =========================

    decoder_block = ToyDecoderBlock(
        d_model = d_model,
        num_heads = num_heads,
        d_ff = d_ff
    )

    hidden_states,weights=decoder_block(x)

    print("===== Step 6: Hidden States From Decoder Block =====")
    print("hidden_states.shape:", hidden_states.shape)
    print("含义: [batch_size, seq_len, d_model]")
    print()


    # =========================
    # 8. lm_head: hidden state -> vocab logits
    # =========================
    lm_head = nn.Linear(d_model,vocab_size)

    logits = lm_head(hidden_states)

    print("===== Step 7: LM Head Output Logits =====")
    print("logits.shape:", logits.shape)
    print("含义: [batch_size, seq_len, vocab_size]")
    print()

    # =========================
    # 9. 取最后一个位置预测下一个 token
    # =========================
    last_logits = logits[:, -1, :]
    print("===== Step 8: Last Position Logits =====")
    print("last_logits.shape:", last_logits.shape)
    print("含义: [batch_size, vocab_size]")
    print("说明: 用最后一个 token 的 hidden state 来预测下一个 token")
    print()

    probs = torch.softmax(last_logits,dim=-1)
    print("===== Step 9: Next Token Probabilities =====")
    print("probs.shape:", probs.shape)
    print("含义: [batch_size, vocab_size]")
    print("probs:")
    print(probs)
    print()

    # =========================
    # 10. Top-k 候选 token
    # =========================
    top_k = 5
    top_probs, top_ids = torch.topk(probs, k=top_k, dim=-1)

    print("===== Step 10: Top-k Candidate Tokens =====")
    for rank in range(top_k):
        token_id = int(top_ids[0,rank])
        token = id_to_token[token_id]
        prob = top_probs[0, rank].item()
        print(f"Top {rank + 1}: token_id={token_id}, token={token}, prob={prob:.4f}")

    print()

    # =========================
    # 11. 选择概率最高的 token
    # =========================
    next_token_id = torch.argmax(probs,dim=-1)

    next_token = id_to_token[int(next_token_id[0])]

    print("===== Step 11: Predicted Next Token =====")
    print("next_token_id:", next_token_id)
    print("next_token:", next_token)
    print()

    # =========================
    # 12. 拼回输入，形成新的序列
    # =========================
    generated_ids = torch.cat(
        [input_ids,next_token_id.unsqueeze(0)],
        dim = 1
    )

    generated_tokens = ids_to_tokens(generated_ids[0],id_to_token)

    print("===== Step 12: Generated Sequence =====")
    print("generated_ids:")
    print(generated_ids)
    print("generated_tokens:")
    print(generated_tokens)
    print()

    print("注意:")
    print("当前模型是随机初始化的，没有训练。")
    print("所以预测出来的 token 没有真实语义意义。")
    print("这份代码的目标是理解 next-token prediction 的流程。")
    print()




if __name__ == "__main__":
    main()