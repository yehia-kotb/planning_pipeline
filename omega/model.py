"""Ω: requirement-to-task decomposition model (paper Section V-B).

    X --Flan-T5 encoder--> H (l x d)
    Q (K learnable task queries) --query decoder (cross-attends to H)--> Z (K x d)
    Head A: y_hat_k = sigmoid(w^T z_k)                   task presence
    Head B: v_k     = W_attr z_k                         attributes (log story points)
    Head C: GRU conditioned on z_k generates statement S_k

The T5 decoder is causal and autoregressive, so it cannot take K unordered
task queries as input. The K queries are therefore decoded by a small
non-causal Transformer decoder (self-attention among queries and
cross-attention to H), as in set-prediction models such as DETR.
Head C is a GRU (paper Section V-B).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
def load_backbone(name: str, corpus: list[str] | None = None, save_dir: str | None = None):
    """Return (tokenizer, encoder). `tiny-random` builds a 2-layer random T5
    and a word-level tokenizer from `corpus`, for offline smoke tests only."""
    from transformers import AutoTokenizer, T5EncoderModel

    if name != "tiny-random":
        return AutoTokenizer.from_pretrained(name), T5EncoderModel.from_pretrained(name)

    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(corpus or ["empty"], trainers.WordLevelTrainer(
        special_tokens=["<pad>", "</s>", "<unk>"], min_frequency=1))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    if save_dir:
        tokenizer.save_pretrained(save_dir)
    return tokenizer, T5EncoderModel(tiny_t5_config(len(tokenizer)))


def tiny_t5_config(vocab_size: int):
    from transformers import T5Config
    return T5Config(vocab_size=vocab_size, d_model=64, d_kv=16, d_ff=128, num_layers=2, num_heads=4,
                    pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class OmegaModel(nn.Module):
    def __init__(self, encoder, K: int, vocab_size: int, cfg: dict):
        super().__init__()
        self.encoder = encoder
        d = encoder.config.d_model
        self.K, self.d = K, d

        self.queries = nn.Parameter(torch.randn(K, d) * 0.02)          # Q in R^{K x d}
        layer = nn.TransformerDecoderLayer(d, cfg["query_heads"] if d % cfg["query_heads"] == 0 else 4,
                                           dim_feedforward=4 * d, dropout=cfg["dropout"],
                                           batch_first=True, norm_first=True)
        self.query_decoder = nn.TransformerDecoder(layer, cfg["query_layers"])
        self.norm = nn.LayerNorm(d)

        self.head_presence = nn.Linear(d, 1)                            # Head A
        self.head_attr = nn.Linear(d, cfg["attr_dim"])                  # Head B

        H = cfg["gen_hidden"]                                           # Head C
        self.gen_emb = nn.Embedding(vocab_size, H)  # id 0 doubles as BOS, so no padding_idx
        self.gen_init = nn.Linear(d, H)
        self.gen_ctx = nn.Linear(d, H)
        self.gen_rnn = nn.GRU(2 * H, H, batch_first=True)
        self.gen_out = nn.Linear(H, vocab_size)
        self.drop = nn.Dropout(cfg["dropout"])

    # -- encoder + K-query decoder ------------------------------------------
    def encode(self, input_ids, attention_mask):
        Hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        Q = self.queries.unsqueeze(0).expand(input_ids.size(0), -1, -1)
        Z = self.query_decoder(Q, Hs, memory_key_padding_mask=~attention_mask.bool())
        return self.norm(Z)                                             # (B, K, d)

    def forward(self, input_ids, attention_mask):
        Z = self.encode(input_ids, attention_mask)
        return {
            "Z": Z,
            "presence_logits": self.head_presence(self.drop(Z)).squeeze(-1),   # (B, K)
            "attr": self.head_attr(self.drop(Z)),                              # (B, K, p)
        }

    # -- Head C ----------------------------------------------------------------
    def gen_logits(self, z, tgt_in):
        """z: (N, d) selected slot vectors; tgt_in: (N, L) teacher-forced inputs."""
        h0 = torch.tanh(self.gen_init(z)).unsqueeze(0)
        ctx = self.gen_ctx(z).unsqueeze(1).expand(-1, tgt_in.size(1), -1)
        out, _ = self.gen_rnn(torch.cat([self.gen_emb(tgt_in), ctx], -1), h0)
        return self.gen_out(self.drop(out))

    @torch.no_grad()
    def generate(self, z, bos_id: int, eos_id: int, max_len: int):
        N = z.size(0)
        h = torch.tanh(self.gen_init(z)).unsqueeze(0)
        ctx = self.gen_ctx(z).unsqueeze(1)
        tok = torch.full((N, 1), bos_id, dtype=torch.long, device=z.device)
        outs, done = [], torch.zeros(N, dtype=torch.bool, device=z.device)
        for _ in range(max_len):
            o, h = self.gen_rnn(torch.cat([self.gen_emb(tok), ctx], -1), h)
            tok = self.gen_out(o).argmax(-1)
            outs.append(tok)
            done |= tok.squeeze(1) == eos_id
            if done.all():
                break
        return torch.cat(outs, 1)


# ---------------------------------------------------------------------------
# Loss (paper Eqs. loss_presence, loss_attr, loss_gen, loss_omega)
# ---------------------------------------------------------------------------
def omega_loss(model, out, batch, cfg, pos_weight=None):
    y = batch["y"]
    L_pres = F.binary_cross_entropy_with_logits(out["presence_logits"], y, pos_weight=pos_weight)

    # Head B: only slots that are present AND have a known value.
    m = batch["attr_mask"]
    if m.sum() > 0:
        diff = (out["attr"][..., 0] - batch["attr"]) ** 2
        L_attr = (diff * m).sum() / m.sum()
    else:
        L_attr = out["attr"].sum() * 0.0

    # Head C: only present slots (teacher forcing).
    if batch["gen_b"].numel() > 0:
        z = out["Z"][batch["gen_b"], batch["gen_k"]]
        logits = model.gen_logits(z, batch["gen_in"])
        tok_loss = F.cross_entropy(logits.transpose(1, 2), batch["gen_out"], ignore_index=-100, reduction="none")
        n_tok = (batch["gen_out"] != -100).sum(1).clamp(min=1)
        L_gen = (tok_loss.sum(1) / n_tok).mean()
    else:
        L_gen = L_pres * 0.0

    total = cfg["lambda_presence"] * L_pres + cfg["lambda_attr"] * L_attr + cfg["lambda_gen"] * L_gen
    return total, {"presence": L_pres.item(), "attr": L_attr.item(), "gen": L_gen.item()}
