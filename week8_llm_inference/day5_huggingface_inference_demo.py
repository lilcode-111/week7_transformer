import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def print_tensor_info(name,tensor):
    print(f"{name}:")
    print(tensor)
    print(f"{name}.shape:", tensor.shape)
    print()

def main():
    torch.manual_seed(42)

    model_name = "sshleifer/tiny-gpt2"

    print("===== Step 1: Load Tokenizer and Model =====")
    print("model_name:", model_name)
    print()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        local_files_only=True
    )

    print("tokenizer class:", tokenizer.__class__.__name__)
    print("model class:", model.__class__.__name__)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("pad_token:", tokenizer.pad_token)
    print("eos_token:", tokenizer.eos_token)
    print("pad_token_id:", tokenizer.pad_token_id)
    print("eos_token_id:", tokenizer.eos_token_id)
    print()


    # =========================
    # 2. Tokenizer Encode
    # =========================

    prompt = "I like autonomous driving"

    print("===== Step 2: Tokenizer Encode =====")
    print("prompt:", prompt)
    print()

    inputs = tokenizer(
        prompt,
        return_tensors = "pt"
    )

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    print_tensor_info("input_ids", input_ids)

    print_tensor_info("attention_mask", attention_mask)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

    print("tokens:")
    print(tokens)
    print()

    # =========================
    # 3. Model Forward: logits
    # =========================
    print("===== Step 3: Model Forward =====")

    model.eval()

    with torch.no_grad():
        outputs = model(
            input_ids = input_ids,
            attention_mask = attention_mask,
        )
    
    logits = outputs.logits

    print("logits.shape:", logits.shape)
    print("含义: [batch_size, seq_len, vocab_size]")
    print()

    # =========================
    # 4. Last Position Logits
    # =========================
    last_logits = logits[:,-1,:]

    print("===== Step 4: Last Position Logits =====")
    print("last_logits.shape:", last_logits.shape)
    print("含义: [batch_size, vocab_size]")
    print("说明: 用最后一个 token 的 logits 预测下一个 token")
    print()

    probs = torch.softmax(last_logits,dim=-1)
    print("probs.shape:", probs.shape)
    print("含义: [batch_size, vocab_size]")
    print()

    # =========================
    # 5. Top-k Next Token Candidates
    # =========================
    print("===== Step 5: Top-k Next Token Candidates =====")

    top_k = 5
    top_probs, top_ids = torch.topk(probs,k=top_k,dim=-1)

    for rank in range(top_k):
        token_id = top_ids[0,rank].item()
        token_text = tokenizer.decode([token_id])
        prob = top_probs[0,rank].item()

        print(
            f"Top {rank + 1}: "
            f"token_id={token_id}, "
            f"token={repr(token_text)}, "
            f"prob={prob:.6f}"
        )

    print()

    print("===== Step 6: Greedy Next Token =====")

    next_token_id = torch.argmax(probs,dim = -1)
    next_token_text = tokenizer.decode(next_token_id.item())

    print("next_token_id:", next_token_id)
    print("next_token_text:", repr(next_token_text))
    print()

    generated_ids_one_step = torch.cat(
        [input_ids,next_token_id.unsqueeze(1)],
        dim = 1,
    )

    print_tensor_info("generated_ids_one_step", generated_ids_one_step)

    one_step_text = tokenizer.decode(
        generated_ids_one_step[0],
        skip_special_tokens = True
    )

    print("one_step_text:", repr(one_step_text))
    print()

    # =========================
    # 7. model.generate(): Greedy Decoding
    # =========================
    print("===== Step 7: model.generate() Greedy Decoding =====")

    with torch.no_grad():
        generated_ids = model.generate(  # type: ignore[attr-defined]
            input_ids = input_ids,
            attention_mask = attention_mask,
            max_new_tokens = 30,
            do_sample = False,
            pad_token_id = tokenizer.pad_token_id,
        )

    print_tensor_info("generated_ids", generated_ids)

    generated_text = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True,
    )

    print("generated_text:")
    print(generated_text)
    print()

    # =========================
    # 8. model.generate(): Sampling
    # =========================
    print("===== Step 8: model.generate() Sampling =====")

    torch.manual_seed(42)
    with torch.no_grad():
        sampled_ids = model.generate(  # type: ignore[attr-defined]
            input_ids = input_ids,
            attention_mask = attention_mask,
            max_new_tokens = 30,
            do_sample = True,
            temperature = 0.8,
            top_k = 50,
            pad_token_id = tokenizer.pad_token_id,
        )

    print_tensor_info("sampled_ids", sampled_ids)

    sampled_text = tokenizer.decode(
        sampled_ids[0],
        skip_special_tokens = True,
    )

    print("sampled_text:")
    print(sampled_text)
    print()

    # =========================
    # 9. Final Summary
    # =========================
    print("===== Step 9: Final Summary =====")
    print("Day 5 跑通了真实 HuggingFace LLM 推理流程:")
    print("text -> tokenizer -> input_ids / attention_mask")
    print("input_ids -> model -> logits")
    print("last_logits -> next_token")
    print("model.generate() -> generated_ids")
    print("tokenizer.decode() -> generated text")
    print()

if __name__ == "__main__":
    main()