import torch
import sentencepiece as spm
from model import MalayalamLLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_LEN = 64
BATCH = 8
EPOCHS = 10

sp = spm.SentencePieceProcessor()
sp.load("ml.model")

with open("dataset.txt", encoding="utf-8") as f:
    text = f.read()

tokens = sp.encode(text, out_type=int)

def batch():
    i = torch.randint(0, len(tokens)-SEQ_LEN-1, (BATCH,))
    x = torch.stack([torch.tensor(tokens[j:j+SEQ_LEN]) for j in i])
    y = torch.stack([torch.tensor(tokens[j+1:j+SEQ_LEN+1]) for j in i])
    return x.to(DEVICE), y.to(DEVICE)

model = MalayalamLLM(sp.vocab_size()).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss_fn = torch.nn.CrossEntropyLoss()

for e in range(EPOCHS):
    x,y = batch()
    logits = model(x)
    loss = loss_fn(logits.view(-1, sp.vocab_size()), y.view(-1))
    loss.backward()
    opt.step()
    opt.zero_grad()
    print(f"Epoch {e+1} Loss {loss.item():.4f}")

torch.save(model.state_dict(),"malayalam_llm.pth")
