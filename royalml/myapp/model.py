"""
Malayalam Chatbot - Decoder-based Transformer Model
Built from scratch using PyTorch and SentenceTransformers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────
#  Positional Encoding
# ─────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────
#  Multi-Head Self-Attention
# ─────────────────────────────────────────────
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model) → (batch, heads, seq, d_k)
        B, S, _ = x.shape
        x = x.view(B, S, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape

        Q = self.split_heads(self.W_q(x))
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = self.dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn, V)  # (B, heads, S, d_k)

        context = context.transpose(1, 2).contiguous().view(B, S, self.d_model)
        return self.W_o(context)


# ─────────────────────────────────────────────
#  Feed-Forward Network
# ─────────────────────────────────────────────
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────
#  Decoder Block
# ─────────────────────────────────────────────
class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Pre-norm architecture (more stable training)
        x = x + self.dropout(self.self_attn(self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


# ─────────────────────────────────────────────
#  Malayalam Decoder Transformer
# ─────────────────────────────────────────────
class MalayalamDecoder(nn.Module):
    """
    Decoder-only Transformer for Malayalam Q&A.
    Uses semantic embeddings from SentenceTransformer as
    a rich continuous input representation.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 512,
        max_len: int = 256,
        dropout: float = 0.1,
        embed_dim: int = 384,   # SentenceTransformer output dim
    ):
        super().__init__()
        self.d_model = d_model

        # Token embedding
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)

        # Project SentenceTransformer semantic vector → d_model
        # Used to condition the decoder on the question context
        self.context_proj = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)

        self.layers = nn.ModuleList(
            [DecoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)

        # Weight tying for better generalization
        self.output_proj.weight = self.token_embed.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular causal mask (batch=1, heads=1, S, S)."""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,          # (B, S)
        context_embed: torch.Tensor,      # (B, embed_dim)  ← sentence embedding
    ) -> torch.Tensor:
        B, S = input_ids.shape
        device = input_ids.device

        # Token embeddings scaled by sqrt(d_model)
        x = self.token_embed(input_ids) * math.sqrt(self.d_model)

        # Add positional encoding
        x = self.pos_enc(x)

        # Inject semantic context as a bias at every position
        ctx = self.context_proj(context_embed).unsqueeze(1)  # (B, 1, d_model)
        x = x + ctx

        # Causal self-attention mask
        mask = self.make_causal_mask(S, device)

        for layer in self.layers:
            x = layer(x, mask)

        x = self.norm(x)
        logits = self.output_proj(x)   # (B, S, vocab_size)
        return logits
