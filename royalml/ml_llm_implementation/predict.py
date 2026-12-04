import torch
import sentencepiece as spm
from model import MalayalamLLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sp = spm.SentencePieceProcessor()
sp.load("ml.model")

model = MalayalamLLM(sp.vocab_size()).to(DEVICE)
model.load_state_dict(torch.load("malayalam_llm.pth"))
model.eval()

def generate(prompt, max_len=50):
    ids = sp.encode(prompt, out_type=int)
    x = torch.tensor(ids).unsqueeze(0).to(DEVICE)

    for _ in range(max_len):
        with torch.no_grad():
            logits = model(x)[:,-1,:]
        next_id = torch.argmax(logits, dim=-1)
        x = torch.cat([x, next_id.unsqueeze(0)], dim=1)

    return sp.decode(x[0].tolist())

print(generate("കേരളം"))
