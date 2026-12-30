"""Encoder used for cell embedding inference.

Attribute names match the released checkpoint (``bert.*`` and ``cell_cls.*``).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig
from transformers.activations import ACT2FN
from transformers.models.bert.modeling_bert import (
    BertAttention,
    BertEncoder,
    BertIntermediate,
    BertLayer,
    BertModel,
    BertOutput,
    BertPreTrainedModel,
    BertSelfAttention,
    BertSelfOutput,
)


class BertPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states[:, 0]


class EncoderEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.tf_class_embeddings = nn.Embedding(1, config.hidden_size, scale_grad_by_freq=True)
        self.tf_superclass_embeddings = nn.Embedding(1, config.hidden_size, scale_grad_by_freq=True)
        self.expbin_embeddings = nn.Embedding(
            1, config.hidden_size, scale_grad_by_freq=True, padding_idx=config.pad_token_id
        )
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.position_embedding_type = getattr(config, "position_embedding_type", "absolute")
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)).contiguous())

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, past_key_values_length=0):
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]
        seq_length = input_shape[1]
        if position_ids is None:
            position_ids = self.position_ids[:, past_key_values_length : seq_length + past_key_values_length]
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        zeros = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)
        embeddings = inputs_embeds
        embeddings = embeddings + self.tf_class_embeddings(zeros)
        embeddings = embeddings + self.tf_superclass_embeddings(zeros)
        embeddings = embeddings + self.expbin_embeddings(zeros)
        if self.position_embedding_type == "absolute":
            embeddings = embeddings + self.position_embeddings(position_ids)
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class EncoderSelfAttention(BertSelfAttention):
    def __init__(self, config, position_embedding_type=None):
        super().__init__(config, position_embedding_type=position_embedding_type)


class EncoderAttention(BertAttention):
    def __init__(self, config, position_embedding_type=None):
        nn.Module.__init__(self)
        self.self = EncoderSelfAttention(config, position_embedding_type=position_embedding_type)
        self.output = BertSelfOutput(config)
        self.pruned_heads = set()


class EncoderLayer(BertLayer):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention = EncoderAttention(config)
        self.is_decoder = config.is_decoder
        self.add_cross_attention = config.add_cross_attention
        if self.add_cross_attention:
            if not self.is_decoder:
                raise ValueError(f"{self} should be used as a decoder model if cross attention is added")
            self.crossattention = EncoderAttention(config, position_embedding_type="absolute")
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)


class EncoderStack(BertEncoder):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.layer = nn.ModuleList([EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False


class EncoderBackbone(BertModel):
    def __init__(self, config, add_pooling_layer=True):
        BertPreTrainedModel.__init__(self, config)
        self.config = config
        self.embeddings = EncoderEmbeddings(config)
        self.encoder = EncoderStack(config)
        self.pooler = BertPooler(config) if add_pooling_layer else None
        self.attn_implementation = config._attn_implementation
        self.position_embedding_type = config.position_embedding_type
        self.post_init()


class CellProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense_1 = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.transform_act_fn = ACT2FN[config.hidden_act]
        self.dense_2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.hidden_size))
        self.dense_2.bias = self.bias

    def forward(self, hidden_states):
        hidden_states = self.dense_1(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        return hidden_states


class CellProjectionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.predictions = CellProjection(config)

    def forward(self, sequence_output):
        return self.predictions(sequence_output)


class LUNGVerseEncoder(nn.Module):
    """Encoder plus the cell-embedding projection."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.tau = config.tau
        self.pooling_mode = getattr(config, "pooling_mode", "cls")
        self.bert = EncoderBackbone(config, add_pooling_layer=False)
        self.cell_cls = CellProjectionHead(config)

    @classmethod
    def from_pretrained(cls, weights_dir: str | Path, device: str = "cpu") -> "LUNGVerseEncoder":
        weights_dir = Path(weights_dir)
        config_dict = json.loads((weights_dir / "config.json").read_text())
        config = BertConfig(**config_dict)
        model = cls(config)
        state = torch.load(weights_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        allowed = {"bert.embeddings.position_ids"}
        bad_missing = [key for key in missing if key not in allowed]
        bad_unexpected = [key for key in unexpected if key not in allowed]
        if bad_missing or bad_unexpected:
            raise RuntimeError(f"checkpoint mismatch missing={bad_missing} unexpected={bad_unexpected}")
        model.to(device)
        model.eval()
        return model

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            sequence_output = outputs[0]
            h_all = self.cell_cls(sequence_output)
            if self.pooling_mode == "cls":
                hidden = h_all[:, 0, :]
            else:
                gene_tokens = h_all[:, 1:, :]
                mask = attention_mask[:, 1:].unsqueeze(-1).float()
                hidden = (gene_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            tau = torch.tensor(self.tau, device=hidden.device, dtype=hidden.dtype)
            return F.normalize(hidden, p=2, dim=-1) / torch.sqrt(tau)
