"""
Inference engine for the Malayalam Decoder Chatbot.

Usage (interactive):
  python chat.py --checkpoint checkpoints/best_model.pt \
                 --tokenizer  checkpoints/tokenizer.json

Usage (single query):
  python chat.py --checkpoint checkpoints/best_model.pt \
                 --tokenizer  checkpoints/tokenizer.json \
                 --query "നിങ്ങളുടെ പേര് എന്താണ്?"
"""

import argparse
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from .tokenizer import MalayalamTokenizer
from .model import MalayalamDecoder


# ─────────────────────────────────────────────
#  Load model from checkpoint
# ─────────────────────────────────────────────
def load_model(checkpoint_path: str, tokenizer: MalayalamTokenizer, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    args = ckpt["args"]

    sent_model = SentenceTransformer(
        args.get("sent_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        device=str(device),
    )
    embed_dim = sent_model.get_sentence_embedding_dimension()

    model = MalayalamDecoder(
        vocab_size  = tokenizer.vocab_size,
        d_model     = args.get("d_model",    256),
        num_heads   = args.get("num_heads",  8),
        num_layers  = args.get("num_layers", 4),
        d_ff        = args.get("d_ff",       512),
        max_len     = args.get("max_len",    256),
        dropout     = 0.0,
        embed_dim   = embed_dim,
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[Chat] Loaded checkpoint (epoch {ckpt.get('epoch', '?')}, val_loss {ckpt.get('val_loss', '?'):.4f})")
    return model, sent_model


# ─────────────────────────────────────────────
#  Generation strategies
# ─────────────────────────────────────────────
@torch.no_grad()
def greedy_generate(
    model: MalayalamDecoder,
    sent_model: SentenceTransformer,
    tokenizer: MalayalamTokenizer,
    question: str,
    max_new_tokens: int = 100,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Simple greedy decoding."""
    ctx = sent_model.encode([question], convert_to_tensor=True, device=device)

    # Seed with: BOS + question_tokens + SEP
    prefix = (
        [tokenizer.bos_id]
        + tokenizer.encode(question)
        + [tokenizer.sep_id]
    )
    ids = prefix[:]

    for _ in range(max_new_tokens):
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(input_tensor, ctx)       # (1, S, V)
        next_token_logits = logits[0, -1, :]   # (V,)
        next_id = next_token_logits.argmax(-1).item()

        if next_id == tokenizer.eos_id:
            break
        ids.append(next_id)

    # Decode only the answer portion (after SEP)
    sep_pos = ids.index(tokenizer.sep_id) if tokenizer.sep_id in ids else len(prefix) - 1
    answer_ids = ids[sep_pos + 1:]
    return tokenizer.decode(answer_ids)


@torch.no_grad()
def sample_generate(
    model: MalayalamDecoder,
    sent_model: SentenceTransformer,
    tokenizer: MalayalamTokenizer,
    question: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.92,
    device: torch.device = torch.device("cpu"),
) -> str:
    """
    Nucleus (top-p) sampling with temperature and top-k for
    more natural, varied Malayalam responses.
    """
    ctx = sent_model.encode([question], convert_to_tensor=True, device=device)

    prefix = (
        [tokenizer.bos_id]
        + tokenizer.encode(question)
        + [tokenizer.sep_id]
    )
    ids = prefix[:]

    for _ in range(max_new_tokens):
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(input_tensor, ctx)[0, -1, :]

        # Temperature scaling
        logits = logits / max(temperature, 1e-8)

        # Top-k filter
        if top_k > 0:
            topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_topk = topk_vals[-1]
            logits = logits.masked_fill(logits < min_topk, float("-inf"))

        # Top-p (nucleus) filter
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits[sorted_remove] = float("-inf")
        logits[sorted_indices] = sorted_logits

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()

        if next_id == tokenizer.eos_id:
            break
        ids.append(next_id)

    sep_pos = ids.index(tokenizer.sep_id) if tokenizer.sep_id in ids else len(prefix) - 1
    answer_ids = ids[sep_pos + 1:]
    return tokenizer.decode(answer_ids)


# ─────────────────────────────────────────────
#  Interactive chat loop
# ─────────────────────────────────────────────
def chat_loop(
    model: MalayalamDecoder,
    sent_model: SentenceTransformer,
    tokenizer: MalayalamTokenizer,
    device: torch.device,
    strategy: str = "sample",
):
    

    print(model)
    print(SentenceTransformer)
    print(MalayalamTokenizer)



    print("\n" + "═" * 50)
    print("  Malayalam Chatbot  |  മലയാളം ചാറ്റ്ബോട്ട്")
    print("  Type 'quit' or 'exit' to stop.")
    print("═" * 50 + "\n")

    while True:
        try:
            question = input("നിങ്ങൾ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! ശുഭ യാത്ര!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye! ശുഭ യാത്ര!")
            break

        if strategy == "greedy":
            answer = greedy_generate(model, sent_model, tokenizer, question, device=device)
        else:
            print("Likhil")
            answer = sample_generate(model, sent_model, tokenizer, question, device=device)

        print(f"ബോട്ട്: {answer}\n")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
def abcdmain(query):
    
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--checkpoint", default="C:\\Users\\LENOVO\\Desktop\\files (4)\\checkpoints\\best_model.pt" ,type=str)
    # parser.add_argument("--tokenizer",  type=str,default="C:\\Users\\LENOVO\\Desktop\\files (4)\\checkpoints\\tokenizer.json")
    # parser.add_argument("--query",      type=str, default="", help="Single query mode")
    # parser.add_argument("--strategy",   type=str, default="sample",
    #                     choices=["greedy", "sample"])
    # parser.add_argument("--temperature", type=float, default=0.8)
    # parser.add_argument("--top_k",       type=int,   default=50)
    # parser.add_argument("--top_p",       type=float, default=0.92)
    # parser.add_argument("--max_tokens",  type=int,   default=100)
    # args = parser.parse_args()
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(f"[Chat] Device: {device}")

    tokenizer = MalayalamTokenizer.load(r"kill\tokenizer.json")  #(args.tokenizer)



    model, sent_model = load_model(r"kill\best_model.pt", tokenizer, 'cpu')

    # if args.query:

    # query=""
    # if args.strategy == "greedy":
    #     ans = greedy_generate(model, sent_model, tokenizer, query,
    #                             max_new_tokens=args.max_tokens, device=device)
    # else:
    ans = sample_generate(model, sent_model, tokenizer, query,
                            max_new_tokens=100,
                            temperature=0.8,
                            top_k=50,
                            top_p=0.92,
                            device='cpu')
    # print(f"Question: {args.query}")
    print(f"Answer:   {ans}")

    return ans
    # else:
    #     chat_loop(model, sent_model, tokenizer, device, strategy=args.strategy)


# if __name__ == "__main__":
    
#     query="ജൈവ കൃഷി മനുഷ്യജീവിതത്തെ എങ്ങനെ സ്വാധീനിക്കുന്നു"
#     abcdmain(query)
