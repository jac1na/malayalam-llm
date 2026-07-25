"""
chat.py — Malayalam Chatbot inference with retrieval-augmented fallback.

How it works:
  1. SentenceTransformer encodes the user question.
  2. Cosine similarity is computed against ALL questions in the dataset.
  3. If the best match score >= --retrieval_threshold  →  return that answer
     directly (fast, accurate even with small datasets).
  4. If no good match is found  →  fall back to the decoder model to generate
     a novel answer.

This hybrid approach gives correct answers for known questions immediately,
while still using the neural decoder for unseen questions.

Usage (interactive):
  python chat.py --checkpoint checkpoints/best_model.pt \
                 --tokenizer  checkpoints/tokenizer.json \
                 --data        sample_data.json

Single query:
  python chat.py --checkpoint checkpoints/best_model.pt \
                 --tokenizer  checkpoints/tokenizer.json \
                 --data        sample_data.json \
                 --query "കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്?"
"""

import argparse
import json
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from myapp.tokenizer import MalayalamTokenizer
from myapp.model import MalayalamDecoder


# ─────────────────────────────────────────────
#  Retrieval engine
# ─────────────────────────────────────────────
class RetrievalEngine:
    """
    Finds the closest Q&A pair from the dataset using cosine similarity
    on multilingual sentence embeddings.
    """

    def __init__(
        self,
        data_path: str,
        sent_model: SentenceTransformer,
        device: torch.device,
    ):
        with open(data_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.questions = [
            item.get("question", item.get("Question", "")) for item in raw
        ]
        self.answers = [
            item.get("answer", item.get("Answer", "")) for item in raw
        ]
        self.device = device

        print(f"[Retrieval] Encoding {len(self.questions)} questions...")
        with torch.no_grad():
            self.q_embeddings = sent_model.encode(
                self.questions,
                convert_to_tensor=True,
                device=device,
                show_progress_bar=False,
            )  # (N, embed_dim)
            # Pre-normalise for fast cosine similarity
            self.q_embeddings = F.normalize(self.q_embeddings, dim=-1)
        print("[Retrieval] Ready.")

    def find_best(
        self,
        query: str,
        sent_model: SentenceTransformer,
        top_k: int = 3,
    ):
        """
        Returns (score, question, answer) for the best matching entry.
        Also returns top_k candidates for transparency.
        """
        with torch.no_grad():
            q_vec = sent_model.encode(
                [query],
                convert_to_tensor=True,
                device=self.device,
                show_progress_bar=False,
            )
            q_vec = F.normalize(q_vec, dim=-1)          # (1, D)

        scores = (self.q_embeddings @ q_vec.T).squeeze(-1)  # (N,)
        top_scores, top_idx = torch.topk(scores, min(top_k, len(self.questions)))

        best_idx   = top_idx[0].item()
        best_score = top_scores[0].item()

        candidates = [
            {
                "score":    top_scores[i].item(),
                "question": self.questions[top_idx[i].item()],
                "answer":   self.answers[top_idx[i].item()],
            }
            for i in range(len(top_idx))
        ]

        return best_score, self.questions[best_idx], self.answers[best_idx], candidates


# ─────────────────────────────────────────────
#  Load decoder model
# ─────────────────────────────────────────────
def load_model(
    checkpoint_path: str,
    tokenizer: MalayalamTokenizer,
    device: torch.device,
):
    ckpt = torch.load(checkpoint_path, map_location=device)
    args = ckpt["args"]

    sent_model = SentenceTransformer(
        args.get(
            "sent_model",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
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
    print(
        f"[Model] Loaded checkpoint  "
        f"epoch={ckpt.get('epoch','?')}  "
        f"val_loss={ckpt.get('val_loss', 0):.4f}"
    )
    return model, sent_model


# ─────────────────────────────────────────────
#  Generation (decoder fallback)
# ─────────────────────────────────────────────
@torch.no_grad()
def generate(
    model: MalayalamDecoder,
    sent_model: SentenceTransformer,
    tokenizer: MalayalamTokenizer,
    question: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.92,
    device: torch.device = torch.device("cpu"),
) -> str:
    ctx = sent_model.encode(
        [question], convert_to_tensor=True,
        device=device, show_progress_bar=False
    ).clone()

    prefix = (
        [tokenizer.bos_id]
        + tokenizer.encode(question)
        + [tokenizer.sep_id]
    )
    ids = prefix[:]

    for _ in range(max_new_tokens):
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(input_tensor, ctx)[0, -1, :]

        logits = logits / max(temperature, 1e-8)

        if top_k > 0:
            topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < topk_vals[-1], float("-inf"))

        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits[remove] = float("-inf")
        logits[sorted_idx] = sorted_logits

        probs   = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()

        if next_id == tokenizer.eos_id:
            break
        ids.append(next_id)

    sep_pos    = ids.index(tokenizer.sep_id) if tokenizer.sep_id in ids else len(prefix) - 1
    answer_ids = ids[sep_pos + 1:]
    return tokenizer.decode(answer_ids)


# ─────────────────────────────────────────────
#  Hybrid respond function
# ─────────────────────────────────────────────
def respond(
    question: str,
    retrieval: RetrievalEngine,
    model: MalayalamDecoder,
    sent_model: SentenceTransformer,
    tokenizer: MalayalamTokenizer,
    device: torch.device,
    retrieval_threshold: float,
    max_new_tokens: int,
    temperature: float,
    verbose: bool,
) -> str:
    # ── Step 1: retrieval ────────────────────
    score, matched_q, matched_a, candidates = retrieval.find_best(
        question, sent_model
    )

    if verbose:
        print(f"\n  [Retrieval] Best match  score={score:.3f}")
        print(f"             Question  : {matched_q}")
        for c in candidates[1:]:
            print(f"             Alt ({c['score']:.3f}): {c['question']}")

    if score >= retrieval_threshold:
        tag = f"[retrieval  score={score:.2f}]" if verbose else ""
        return matched_a + (f"  {tag}" if tag else "")

    # ── Step 2: decoder fallback ─────────────
    if verbose:
        print(f"  [Decoder] No close match (threshold={retrieval_threshold}), generating...")

    answer = generate(
        model, sent_model, tokenizer, question,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
    )
    tag = "[decoder]" if verbose else ""
    return answer + (f"  {tag}" if tag else "")


# ─────────────────────────────────────────────
#  Interactive loop
# ─────────────────────────────────────────────
def chat_loop(
    retrieval, model, sent_model, tokenizer, device, args
):
    print("\n" + "═" * 54)
    print("  Malayalam Chatbot  |  മലയാളം ചാറ്റ്ബോട്ട്")
    print(f"  Retrieval threshold : {args.retrieval_threshold}")
    print(f"  Type 'quit' to exit | 'verbose' to toggle debug")
    print("═" * 54 + "\n")

    verbose = args.verbose

    while True:
        try:
            question = input("നിങ്ങൾ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nശുഭ യാത്ര!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("ശുഭ യാത്ര!")
            break
        if question.lower() == "verbose":
            verbose = not verbose
            print(f"  [Debug mode {'ON' if verbose else 'OFF'}]\n")
            continue

        answer = respond(
            question, retrieval, model, sent_model, tokenizer, device,
            retrieval_threshold=args.retrieval_threshold,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            verbose=verbose,
        )
        print(f"ബോട്ട്: {answer}\n")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

tokenizer = MalayalamTokenizer.load(
    r"kill\tokenizer.json"
)

def executecode(s):
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--checkpoint",          type=str, default="C:\\royalml\\kill\\best_model.pt")
    # parser.add_argument("--tokenizer",           type=str,default="C:\\royalml\\kill\\tokenizer.json")




    # parser.add_argument("--data",                type=str,  default="C:\\royalml\\kill\\sample_data.json",
    #                     help="JSON dataset (same file used for training)")
    # parser.add_argument("--query",               type=str,   default=s)
    # parser.add_argument("--retrieval_threshold", type=float, default=0.70,
    #                     help="Cosine similarity cutoff for retrieval (0–1). "
    #                          "Lower = retrieval answers more questions. "
    #                          "Raise to 0.85+ for stricter matching.")
    # parser.add_argument("--temperature",         type=float, default=0.7)
    # parser.add_argument("--max_tokens",          type=int,   default=100)
    # parser.add_argument("--verbose",             action="store_true",
    #                     help="Show retrieval scores and mode used")
    # args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Chat] Device: {device}")

    # tokenizer              = MalayalamTokenizer.load(args.tokenizer)
    model, sent_model      = load_model(r"kill\best_model.pt", tokenizer, device)
    retrieval              = RetrievalEngine(r"kill\sample_data.json", sent_model, device)

    # if args.query:

    answer = respond(
        s, retrieval, model, sent_model, tokenizer, device,
        retrieval_threshold=0.70,
        max_new_tokens=100,
        temperature=0.7,
        verbose=True,
    )
    print(f"\nQuestion : {s}")
    print(f"Answer   : {answer}")

    answer = answer.split("  [")[0].strip()  # Remove debug tags if present

    return answer
    # else:

    #     chat_loop(retrieval, model, sent_model, tokenizer, device, args)


# if __name__ == "__main__":
#     main()
