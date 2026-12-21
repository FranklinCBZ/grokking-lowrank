import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankLinear(nn.Module):
    """W = U @ V where U is (d_in, r) and V is (r, d_out). Falls back to nn.Linear if rank is None."""
    def __init__(self, d_in: int, d_out: int, rank: int = None, bias: bool = True):
        super().__init__()
        self.rank = rank
        if rank is None:
            self.linear = nn.Linear(d_in, d_out, bias=bias)
        else:
            self.u = nn.Linear(d_in, rank, bias=False)
            self.v = nn.Linear(rank, d_out, bias=bias)

    def forward(self, x):
        if self.rank is None:
            return self.linear(x)
        return self.v(self.u(x))

    def effective_weight(self):
        if self.rank is None:
            return self.linear.weight
        return self.v.weight @ self.u.weight


class LowRankEmbedding(nn.Module):
    """E = U @ V where U is (vocab, r) and V is (r, d_model). Falls back to nn.Embedding if rank is None."""
    def __init__(self, vocab_size: int, d_model: int, rank: int = None):
        super().__init__()
        self.rank = rank
        if rank is None:
            self.embed = nn.Embedding(vocab_size, d_model)
        else:
            self.u = nn.Embedding(vocab_size, rank)
            self.v = nn.Linear(rank, d_model, bias=False)

    def forward(self, x):
        if self.rank is None:
            return self.embed(x)
        return self.v(self.u(x))

    def effective_weight(self):
        if self.rank is None:
            return self.embed.weight
        return self.u.weight @ self.v.weight.t()  # (vocab_size, d_model)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, mlp_rank: int = None, use_ln: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_ln = use_ln

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.mlp_in = LowRankLinear(d_model, d_mlp, rank=mlp_rank, bias=True)
        self.mlp_out = LowRankLinear(d_mlp, d_model, rank=mlp_rank, bias=True)

        if use_ln:
            self.ln1 = nn.LayerNorm(d_model)
            self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, causal_mask):
        B, T, C = x.shape

        # Self-Attention
        h = self.ln1(x) if self.use_ln else x
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each: (B, T, n_heads, d_head)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = attn.masked_fill(causal_mask[:T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(out)

        # MLP
        h = self.ln2(x) if self.use_ln else x
        x = x + self.mlp_out(F.relu(self.mlp_in(h)))
        return x


class GrokTransformer(nn.Module):
    def __init__(
        self,
        p: int = 97,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_mlp: int = 512,
        seq_len: int = 4,
        embed_rank: int = None,
        mlp_rank: int = None,
        use_ln: bool = False,
    ):
        super().__init__()
        self.p = p
        self.vocab_size = p + 2
        self.token_embed = LowRankEmbedding(self.vocab_size, d_model, rank=embed_rank)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_mlp, mlp_rank=mlp_rank, use_ln=use_ln)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model) if use_ln else nn.Identity()
        self.unembed = nn.Linear(d_model, p, bias=False)

        self.register_buffer("causal_mask", torch.tril(torch.ones(seq_len, seq_len)))

    def forward(self, x):
        h = self.token_embed(x) + self.pos_embed[:, : x.size(1), :]
        for block in self.blocks:
            h = block(h, self.causal_mask)
        h = self.ln_f(h)
        return self.unembed(h)

    def count_parameters(self):
        return sum(param.numel() for param in self.parameters() if param.requires_grad)