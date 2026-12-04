import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ---------- RMSNorm ----------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

# ---------- RoPE ----------
def apply_rope(x):
    seq_len = x.size(-2)
    dim = x.size(-1)
    pos = torch.arange(seq_len, device=x.device)
    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2) / dim))
    sinusoid = torch.einsum("i,j->ij", pos, inv)
    sin, cos = sinusoid.sin(), sinusoid.cos()

    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)

# ---------- Attention ----------
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, dim*3, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(B,T,self.h,C//self.h).transpose(1,2)
        k = k.view(B,T,self.h,C//self.h).transpose(1,2)
        v = v.view(B,T,self.h,C//self.h).transpose(1,2)

        q = apply_rope(q)
        k = apply_rope(k)

        att = (q @ k.transpose(-2,-1)) / math.sqrt(C//self.h)
        att = att.softmax(dim=-1)

        out = (att @ v).transpose(1,2).reshape(B,T,C)
        return self.o(out)

# ---------- FeedForward ----------
class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w1 = nn.Linear(dim, dim*4, bias=False)
        self.w2 = nn.Linear(dim*4, dim, bias=False)
        self.w3 = nn.Linear(dim, dim*4, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

# ---------- Block ----------
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = Attention(dim, heads)
        self.ffn = FeedForward(dim)
        self.n1 = RMSNorm(dim)
        self.n2 = RMSNorm(dim)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return x

# ---------- Full LLM ----------
class MalayalamLLM(nn.Module):
    def __init__(self, vocab, dim=512, layers=6, heads=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.norm = RMSNorm(dim)
        self.out = nn.Linear(dim, vocab, bias=False)

    def forward(self, x):
        x = self.embed(x)
        for b in self.blocks:
            x = b(x)
        return self.out(self.norm(x))
