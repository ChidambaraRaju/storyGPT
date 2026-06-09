import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.dropout = config.dropout

        self.qkv_projection = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.output_projection = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)

        # This mask prevents each token from looking at future tokens.
        causal_mask = torch.tril(torch.ones(config.context_length, config.context_length))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, config.context_length, config.context_length))

    def forward(self, x):
        batch_size, sequence_length, embedding_dim = x.shape

        queries, keys, values = self.qkv_projection(x).chunk(3, dim=-1)

        queries = self._split_heads(queries, batch_size, sequence_length)
        keys = self._split_heads(keys, batch_size, sequence_length)
        values = self._split_heads(values, batch_size, sequence_length)

        if hasattr(F, "scaled_dot_product_attention"):
            attention_output = F.scaled_dot_product_attention(
                queries,
                keys,
                values,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            attention_scores = queries @ keys.transpose(-2, -1)
            attention_scores = attention_scores / math.sqrt(self.head_size)
            attention_scores = attention_scores.masked_fill(
                self.causal_mask[:, :, :sequence_length, :sequence_length] == 0,
                float("-inf"),
            )
            attention_weights = F.softmax(attention_scores, dim=-1)
            attention_weights = self.attention_dropout(attention_weights)
            attention_output = attention_weights @ values

        attention_output = self._merge_heads(attention_output, batch_size, sequence_length, embedding_dim)
        return self.output_dropout(self.output_projection(attention_output))

    def _split_heads(self, x, batch_size, sequence_length):
        x = x.view(batch_size, sequence_length, self.n_head, self.head_size)
        return x.transpose(1, 2)

    def _merge_heads(self, x, batch_size, sequence_length, embedding_dim):
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, sequence_length, embedding_dim)

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.first_linear = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.activation = nn.GELU()
        self.second_linear = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.first_linear(x)
        x = self.activation(x)
        x = self.second_linear(x)
        return self.dropout(x)

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.context_length, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.final_layer_norm = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        batch_size, sequence_length = idx.shape
        if sequence_length > self.config.context_length:
            raise ValueError(
                f"Cannot forward sequence of length {sequence_length}; "
                f"context length is {self.config.context_length}"
            )

        positions = torch.arange(sequence_length, dtype=torch.long, device=device)

        token_embeddings = self.token_embedding(idx)
        position_embeddings = self.position_embedding(positions)

        x = self.dropout(token_embeddings + position_embeddings)
        for block in self.blocks:
            x = block(x)
        x = self.final_layer_norm(x)
        logits = self.lm_head(x)

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            return logits, loss

        return logits, None

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_token_id=None):
        """
        Generate tokens given a conditioning sequence.
        idx: Tensor of shape (B, T)
        """
        if idx.size(1) > self.config.context_length:
            print(
                f"Warning: Prompt length {idx.size(1)} exceeds context length "
                f"{self.config.context_length}. Truncating."
            )
            idx = idx[:, -self.config.context_length:]

        for _ in range(max_new_tokens):
            seq_len = idx.size(1)

            if seq_len > self.config.context_length:
                idx = idx[:, -self.config.context_length:]

            logits, _ = self(idx)

            # Use only the final token's predictions to sample the next token.
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            if eos_token_id is not None and (idx_next == eos_token_id).all():
                break

            idx = torch.cat((idx, idx_next), dim=1)

        return idx
