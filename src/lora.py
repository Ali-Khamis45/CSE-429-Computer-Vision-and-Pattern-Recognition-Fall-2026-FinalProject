"""LoRA for the attention layers of the CLIP image encoder (Model C).

LoRA ("low-rank adaptation") keeps every original weight frozen. Next to a frozen
weight matrix W it trains two small matrices, `down` (rank x d) and `up` (d x rank):

    output = W x + (alpha / rank) * up(down(x))

`up` starts at zero, so at the start the model gives exactly the original CLIP
embedding. Training then only moves the small matrices: with rank 8 that is
0.26% of the weights of ViT-L/14.

We add LoRA to the query and the value projection of the attention in every
block (the usual choice, from the LoRA paper).
"""
import math

import torch
import torch.nn.functional as F


class LoRAAttention(torch.nn.Module):
    """Replaces one nn.MultiheadAttention of CLIP: the same frozen weights, plus LoRA on query and value.

    nn.MultiheadAttention keeps query, key and value in ONE weight matrix
    (in_proj_weight), so it cannot take LoRA on two of the three. This module
    does the same computation step by step and adds the LoRA terms.
    """

    def __init__(self, attn, rank, alpha):
        super().__init__()
        d = attn.embed_dim
        self.heads = attn.num_heads
        # the original weights (frozen by the caller)
        self.in_proj_weight, self.in_proj_bias, self.out_proj = attn.in_proj_weight, attn.in_proj_bias, attn.out_proj
        self.scale = alpha / rank
        # the trained LoRA weights, one pair for the query and one for the value
        self.q_down = torch.nn.Parameter(torch.empty(rank, d))
        self.q_up = torch.nn.Parameter(torch.zeros(d, rank))
        self.v_down = torch.nn.Parameter(torch.empty(rank, d))
        self.v_up = torch.nn.Parameter(torch.zeros(d, rank))
        torch.nn.init.kaiming_uniform_(self.q_down, a=math.sqrt(5))   # the usual LoRA start values
        torch.nn.init.kaiming_uniform_(self.v_down, a=math.sqrt(5))
        # only for the heatmaps (attention rollout, src/heatmaps.py): when switched on,
        # the attention weights of the last call are kept in self.attention
        self.keep_attention = False
        self.attention = None

    def forward(self, x, key=None, value=None, need_weights=False, attn_mask=None):
        """x: (images, tokens, d). Called by open_clip exactly like nn.MultiheadAttention."""
        assert attn_mask is None, "the image encoder uses no attention mask"
        b, n, d = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q + F.linear(F.linear(x, self.q_down), self.q_up) * self.scale
        v = v + F.linear(F.linear(x, self.v_down), self.v_up) * self.scale
        # split into heads: (images, heads, tokens, d / heads)
        q, k, v = (t.view(b, n, self.heads, d // self.heads).transpose(1, 2) for t in (q, k, v))
        if self.keep_attention:
            # the same attention, written out, so the weights can be kept:
            # weights[image, head, i, j] = how much token i looks at token j
            weights = (q @ k.transpose(-2, -1) / math.sqrt(d // self.heads)).softmax(dim=-1)
            self.attention = weights.float().mean(dim=1)       # average over the heads
            out = weights @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.out_proj(out), None


def add_lora(visual, rank, alpha):
    """Freeze the CLIP image encoder and put LoRA on the attention of every block."""
    for p in visual.parameters():
        p.requires_grad_(False)
    for block in visual.transformer.resblocks:
        block.attn = LoRAAttention(block.attn, rank, alpha)   # its LoRA weights are trainable


class TrainableWeights:
    """Only the trained weights of a model (LoRA + head), for small checkpoints.

    A checkpoint of the whole model would be 1.2 GB; the trained weights are 3 MB.
    Has state_dict / load_state_dict, so src/trainer.py can save and load it.
    """

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        return {name: p.detach().cpu().clone()
                for name, p in self.model.named_parameters() if p.requires_grad}

    def load_state_dict(self, state):
        expected = set(self.state_dict())
        assert set(state) == expected, "the checkpoint does not match the model's trained weights"
        self.model.load_state_dict(state, strict=False)   # strict=False: the frozen weights are not in it
