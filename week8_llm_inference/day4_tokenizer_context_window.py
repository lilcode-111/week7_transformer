from ast import And
from pyparsing import original_text_for
import torch

def simple_tokenize(text):
    """
    Toy tokenizer:
    这里为了简单，用空格切分。
    真实 LLM tokenizer 不一定按空格切分,可能按子词、字节、BPE 等方式切分。
    """
    return text.strip().split()

def encode_text(text,token_to_id,max_length = None,padding=False,truncation = False,keep_last = True):
    """
    把文本转成 input_ids 和 attention_mask。

    参数:
        text: 输入文本，例如 "我 喜欢 自动驾驶"
        token_to_id: token 到 id 的映射
        max_length: 最大长度，也可以理解成 toy context window
        padding: 是否补 pad
        truncation: 是否截断
        keep_last: 超长时是否保留最后 max_length 个 token

    返回:
        tokens: 分词后的 token 列表
        input_ids: shape = [1, seq_len]
        attention_mask: shape = [1, seq_len]
        original_len: 截断前 token 数
    """

    pad_id = token_to_id["<pad>"]
    unk_id = token_to_id["<unk>"]

    tokens = simple_tokenize(text)
    ids = [token_to_id.get(token,unk_id) for token in tokens]

    original_len = len(ids)

    # 1. truncation: 超过 max_length 时截断
    if max_length is not None and truncation and len(ids) > max_length:
        if keep_last:
            tokens = tokens[-max_length:]
            ids = ids[-max_length:]
        else:
            tokens = tokens[:max_length]
            ids = ids[:max_length]
        
    attention_mask = [1]*len(ids)

    if max_length is not None and padding and len(ids) < max_length:
        pad_len = max_length - len(ids)

        ids = ids + [pad_id]*pad_len
        tokens = tokens + ["<pad>"]*pad_len   
        attention_mask = attention_mask + [0]*pad_len

    input_ids = torch.tensor([ids],dtype=torch.long)
    attention_mask = torch.tensor([attention_mask],dtype = torch.long)

    return tokens,input_ids,attention_mask,original_len


def decode_ids(ids,id_to_token,skip_special_tokens = True):
    """
    把 token id 转回 token 列表和文本。
    """
    if torch.is_tensor(ids):
        ids = ids.tolist()
    
    tokens = []

    for idx in ids:
        token = id_to_token.get(int(idx),"<unk>")

        if skip_special_tokens and token in ["<pad>"]:
            continue

        tokens.append(token)

    text = " ".join(tokens)

    return tokens,text


def batch_encode(texts,token_to_id,max_length,padding=True,truncation=True,keep_last=True):
    """
    批量 encode。
    为了让 batch 能组成 tensor,需要 padding 到同样长度。
    """
    all_tokens = []
    all_input_ids = []
    all_attention_masks = []

    for text in texts:
        tokens,input_ids,attention_mask,_ = encode_text(
            text=text,
            token_to_id= token_to_id,
            max_length= max_length,
            padding=padding,
            truncation=truncation,
            keep_last=keep_last,
        )

        all_tokens.append(tokens)
        all_input_ids.append(input_ids)
        all_attention_masks.append(attention_mask)

    input_ids = torch.stack(all_input_ids,dim=0)
    attention_mask = torch.stack(all_attention_masks,dim=0)

    return all_tokens,input_ids,attention_mask




def main():
    token_to_id = {
        "<pad>": 0,    #这个是干嘛的
        "<unk>": 1,    #unknown token
        "我": 2,
        "喜欢": 3,
        "自动驾驶": 4,
        "平台": 5,
        "开发": 6,
        "学习": 7,
        "模型": 8,
        "系统": 9,
        "算法": 10,
        "数据": 11,
    }

    id_to_token = {idx:token for token,idx in token_to_id.items()}

    print("===== Step 1: Toy Vocabulary =====")
    print("token_to_id:")
    print(token_to_id)
    print()

    # =========================
    # 2. Basic Encode
    # =========================
    text = "我 喜欢 自动驾驶"
    print("===== Step 2: Basic Encode =====")
    print("text:", text)

    tokens,input_ids,attention_mask,original_len = encode_text(text = text,token_to_id = token_to_id)

    print("tokens:", tokens)
    print("input_ids:")
    print(input_ids)
    print("input_ids.shape:", input_ids.shape)
    print("attention_mask:")
    print(attention_mask)
    print("attention_mask.shape:", attention_mask.shape)
    print()

    # =========================
    # 3. Decode
    # =========================
    print("===== Step 3: Decode =====")
    decoded_tokens,decoded_text = decode_ids(
        input_ids[0],
        id_to_token = id_to_token
    )
    
    print("decoded_tokens:", decoded_tokens)
    print("decoded_text:", decoded_text)
    print()

    # =========================
    # 4. Unknown Token
    # =========================
    unknown_text = "我 喜欢 机器人"
    print("===== Step 4: Unknown Token =====")
    print("unknown_text:", unknown_text)

    tokens, input_ids, attention_mask, original_len = encode_text(
        text=unknown_text,
        token_to_id=token_to_id,
    )

    print("tokens:", tokens)
    print("input_ids:")
    print(input_ids)
    print("说明: 机器人 不在词表中，所以会变成 <unk> 的 id")
    print()


    decoded_tokens, decoded_text = decode_ids(
        input_ids[0],
        id_to_token=id_to_token,
    )

    print("decoded_tokens:", decoded_tokens)
    print("decoded_text:", decoded_text)
    print()


    # =========================
    # 5. Padding + Attention Mask
    # =========================
    print("===== Step 5: Padding + Attention Mask =====")

    text = "我 喜欢 自动驾驶"
    max_length = 6

    tokens,input_ids,attention_mask,original_len = encode_text(
        text = text,token_to_id=token_to_id,max_length=max_length,padding=True)
    
    print("text:", text)
    print("max_length:", max_length)
    print("tokens:", tokens)
    print("input_ids:")
    print(input_ids)
    print("attention_mask:")
    print(attention_mask)
    print("说明:")
    print("input_ids 里 0 是 <pad>")
    print("attention_mask 里 1 表示真实 token,0 表示 padding")
    print()

    decoded_tokens, decoded_text = decode_ids(
        input_ids[0],
        id_to_token=id_to_token,
    )

    print("decoded_tokens:", decoded_tokens)
    print("decoded_text:", decoded_text)
    print()

    # =========================
    # 6. Batch Encode
    # =========================
    print("===== Step 6: Batch Encode =====")

    texts = [
        "我 喜欢 自动驾驶",
        "我 喜欢",
        "自动驾驶 平台 开发",
    ]

    max_length = 5

    all_tokens, batch_input_ids, batch_attention_mask = batch_encode(
        texts = texts,
        token_to_id = token_to_id,
        max_length = max_length,
        padding = True,
        truncation = True
    )

    print("texts:")
    for item in texts:
        print(item)

    print()
    print("all_tokens:")
    print(all_tokens)
    print("batch_input_ids:")
    print(batch_input_ids)
    print("batch_input_ids.shape:", batch_input_ids.shape)
    print("batch_attention_mask:")
    print(batch_attention_mask)
    print("batch_attention_mask.shape:", batch_attention_mask.shape)
    print()

     # =========================
    # 7. Context Window + Truncation
    # =========================
    print("===== Step 7: Context Window + Truncation =====")

    long_text = "我 喜欢 自动驾驶 平台 开发 学习 模型 系统 算法 数据"
    context_window = 5

    print("long_text:", long_text)
    print("context_window:", context_window)

    tokens, input_ids, attention_mask, original_len = encode_text(
        text=long_text,
        token_to_id=token_to_id,
        max_length=context_window,
        padding=False,
        truncation=True,
        keep_last=True,
    )

    print("original token length:", original_len)
    print("tokens after truncation:", tokens)
    print("input_ids after truncation:")
    print(input_ids)
    print("attention_mask:")
    print(attention_mask)
    print("说明:")
    print("输入超过 context_window,只保留最后 context_window 个 token")
    print()

    decoded_tokens, decoded_text = decode_ids(
        input_ids[0],
        id_to_token=id_to_token,
    )

    print("decoded_tokens:", decoded_tokens)
    print("decoded_text:", decoded_text)
    print()

    # =========================
    # 8. Final Summary
    # =========================
    print("===== Step 8: Final Summary =====")
    print("Tokenizer: 文本 -> token -> input_ids")
    print("Decode: input_ids -> token -> 文本")
    print("attention_mask: 1 表示真实 token,0 表示 padding")
    print("context_window: 模型最多能看的 token 数")
    print("truncation: 输入超过 context_window 时进行截断")
    print()



if __name__ == "__main__":
    main()