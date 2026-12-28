"""Pretrained causal language backbone + geometry prefix + discrete HOI vocabulary."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .. import MODES
from .sequence import SequenceBuilder, Vocabulary
from .object_condition import ObjectMotionEncoder


class TokenHOI(nn.Module):
    def __init__(self, backbone, vocab, *, stride=2):
        super().__init__()
        self.backbone, self.vocab = backbone, vocab
        hidden = backbone.config.hidden_size
        if 1024 % vocab.geometry_tokens:
            raise ValueError("geometry_tokens must divide the 1024 BPS anchors")
        self.motion_embeddings = nn.Embedding(vocab.size, hidden)
        self.motion_head = nn.Linear(hidden, vocab.size, bias=False)
        self.geometry = nn.Sequential(nn.Linear(3072 // vocab.geometry_tokens, 512), nn.GELU(),
                                      nn.Linear(512, hidden))
        self.geometry_positions = nn.Parameter(torch.randn(vocab.geometry_tokens, hidden) * .02)
        self.gradient_checkpointing = False
        self.object_encoder = ObjectMotionEncoder(hidden, stride, vocab.codebook_size)

    def configure_training(self, scope="full", last_layers=4, gradient_checkpointing=True):
        if scope not in ("full", "last_layers", "frozen"):
            raise ValueError("train_scope must be full, last_layers or frozen; no task-specific adapters")
        self.backbone.requires_grad_(scope == "full")
        if scope == "last_layers":
            layers = getattr(self.backbone, "layers", None)
            if layers is None or not 1 <= last_layers <= len(layers):
                raise ValueError("Backbone has no supported layers or last_layers is invalid")
            for layer in layers[-last_layers:]:
                layer.requires_grad_(True)
            if getattr(self.backbone, "norm", None) is not None:
                self.backbone.norm.requires_grad_(True)
        self.backbone.config.use_cache = False
        self.gradient_checkpointing = gradient_checkpointing
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def embeddings(self, input_ids, object_bps=None, condition=None):
        return self._inputs(input_ids, object_bps, condition)[0]

    def _inputs(self, input_ids, object_bps, condition):
        memory = None
        is_motion = input_ids >= self.vocab.text_size
        words = self.backbone.get_input_embeddings()(input_ids.masked_fill(is_motion, 0))
        ids = (input_ids - self.vocab.text_size).masked_fill(~is_motion, self.vocab.pad)
        motions = self.motion_embeddings(ids).to(words.dtype)
        result = torch.where(is_motion[..., None], motions, words)
        if object_bps is not None:
            geometry_mask = input_ids == self.vocab.token(self.vocab.geometry)
            if not (geometry_mask.sum(-1) == self.vocab.geometry_tokens).all():
                raise ValueError("Geometry prefix slots missing or duplicated")
            points = object_bps.reshape(len(input_ids), self.vocab.geometry_tokens, -1)
            geometry = self.geometry(points.to(self.geometry[0].weight.dtype)) + self.geometry_positions
            result = result.clone()
            result[geometry_mask] = geometry.to(result.dtype).reshape(-1, result.shape[-1])
            # Frame slots are distinct from discrete codes. Only 101 may carry them.
            slots = input_ids == self.vocab.token(self.vocab.object_frame)
            observed = (input_ids == self.vocab.token(self.vocab.mode_start + MODES.index("101"))).any(1)
            if condition is None:
                if (slots.any(1) | observed).any():
                    raise ValueError("Missing continuous object condition for 101")
                if self.training:
                    # DDP ranks without 101 samples still participate in gradient reduction.
                    zero = sum(p.reshape(-1)[0] * 0 for p in self.object_encoder.parameters())
                    result = result + zero.to(result.dtype)
            else:
                features, lengths = condition
                prefix = (input_ids == self.vocab.token(self.vocab.target)).cumsum(1) == 0
                counts = lengths.expand(len(input_ids))
                invalid = (slots & ~prefix).any(1) | (observed != (counts > 0)) | (slots.sum(1) != counts)
                if invalid.any():
                    raise ValueError("Expected one prefix slot per observed object frame in 101 only")
                frames, memory = self.object_encoder(features, lengths)
                if len(features) == 1 and len(input_ids) > 1:
                    frames = frames.repeat(len(input_ids), 1)
                    memory = tuple(t.expand(len(input_ids), -1, *t.shape[2:]) for t in memory)
                result[slots] = frames.to(result.dtype)
        elif condition is not None:
            raise ValueError("Continuous object frames require the full geometry prefix")
        return result, memory

    def _aligned_logits(self, hidden, ids, memory, lengths):
        """Teacher forcing and GRPO replay. At TARGET predict C0, at C0 predict H0, etc."""
        v = self.vocab
        head = self.object_encoder.aligned
        logits = self.motion_head(hidden.to(self.motion_head.weight.dtype))
        marker = ids == v.token(v.target)
        if not (marker.sum(1) == 1).all():
            raise ValueError("Expected one target marker per example")
        starts = marker.long().argmax(1)
        step = torch.arange(ids.shape[1], device=ids.device)[None] - starts[:, None]
        bins = (lengths.expand(len(ids)) + head.stride - 1) // head.stride
        # Padding, other tasks and the final EOS prediction use the ordinary head.
        rows, pos = ((step >= 0) & (step < 2 * bins[:, None])).nonzero(as_tuple=True)
        action = step[rows, pos]
        human = action % 2 == 1
        current = ids[rows, pos]
        start = torch.where(human, v.token(v.offset("contact")), v.token(v.offset("human")))
        local = current - start
        if ((action > 0) & ((local < 0) | (local >= head.size))).any():
            raise ValueError("Mode 101 requires contact then human in each time bin")
        contact = torch.where(human, local, head.size)
        selected = tuple(t[rows, action // 2] for t in memory)
        bias = head(hidden[rows, pos], *selected, contact)
        offsets = torch.where(human, v.offset("human"), v.offset("contact"))
        cols = offsets[:, None] + torch.arange(head.size, device=ids.device)
        logits[rows[:, None], pos[:, None], cols] += bias.to(logits.dtype)
        return logits

    def forward(self, input_ids=None, attention_mask=None, object_bps=None, labels=None, *, generation=None,
                condition=None):
        # FSDP materializes root parameters only inside forward. Generation reads the
        # embedding tables directly, so callers under FSDP pass them through here.
        if generation is not None:
            return self.generate_codes(*generation)
        if input_ids is None or attention_mask is None:
            raise ValueError("AR forward needs input_ids and attention_mask")
        inputs, memory = self._inputs(input_ids, object_bps, condition)
        output = self.backbone(inputs_embeds=inputs,
                               attention_mask=attention_mask, use_cache=False, return_dict=True)
        hidden = output.last_hidden_state
        logits = None
        if memory is not None:
            logits = self._aligned_logits(hidden, input_ids, memory, condition[1])
        if labels is None:
            return {"logits": logits if logits is not None else self.motion_head(hidden.to(self.motion_head.weight.dtype))}
        valid = labels[:, 1:] != -100
        if not valid.any():
            raise ValueError("No generated-token labels")
        # Avoid allocating full language-vocabulary logits (150k+) for motion-only targets.
        if logits is None:
            logits = self.motion_head(hidden[:, :-1][valid].to(self.motion_head.weight.dtype))
        else:
            logits = logits[:, :-1][valid]
        loss_sum = F.cross_entropy(logits.float(), labels[:, 1:][valid], reduction="sum")
        return {"loss": loss_sum / valid.sum(), "loss_sum": loss_sum, "token_count": valid.sum()}

    @torch.no_grad()
    def generate_codes(self, prefix, order, object_bps, seed=42, temperature=1., top_k=50, condition=None):
        codes, _ = self.generate_group(prefix, order, object_bps, seed, temperature, top_k, 1, condition)
        return {k: v[0].tolist() for k, v in codes.items()}

    @torch.no_grad()
    def generate_group(self, prefix, order, object_bps, seed, temperature, top_k, group, condition=None):
        if not math.isfinite(temperature) or temperature < 0 or top_k < 0:
            raise ValueError("Invalid temperature/top_k")
        self.eval()
        device = self.motion_embeddings.weight.device
        ids = torch.tensor([prefix], dtype=torch.long, device=device)
        ids = ids.expand(group, -1)
        object_bps = object_bps.expand(group, *object_bps.shape[1:])
        logps = []
        attention = torch.ones_like(ids)
        generator = torch.Generator(device=device).manual_seed(seed)
        codes = {k: [] for k in ("human", "object", "contact")}
        past = None
        embedding, memory = self._inputs(ids, object_bps, condition)
        if memory is not None:
            stride = self.object_encoder.aligned.stride
            bins = (condition[1] + stride - 1) // stride
            # An explicitly padded window may contain extra, entirely invalid bins.
            if order != SequenceBuilder.order("101", len(order) // 2) or (bins != len(order) // 2).any():
                raise ValueError("Expected one contact-human pair per observed object bin")
        for step, key in enumerate(order):
            if step:
                embedding = self.embeddings(ids)
            result = self.backbone(inputs_embeds=embedding, attention_mask=attention,
                                   past_key_values=past, use_cache=True, return_dict=True)
            state = result.last_hidden_state[:, -1]
            logits = self.motion_head(state.to(self.motion_head.weight.dtype))
            start = self.vocab.offset(key)
            logits = logits[:, start:start + self.vocab.codebook_size]
            if memory is not None:
                head = self.object_encoder.aligned
                contact = codes["contact"][-1][:, 0] if key == "human" else ids.new_full((group,), head.size)
                bias = head(state, *(t[:, step // 2] for t in memory), contact)
                logits = logits + bias.to(logits.dtype)
            logits = logits.float()
            if temperature == 0:
                index = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    threshold = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, -torch.inf)
                index = torch.multinomial(logits.softmax(-1), 1, generator=generator)
                logps.append(logits.log_softmax(-1).gather(1, index))
            codes[key].append(index)
            ids = self.vocab.token(start + index)
            attention = torch.cat((attention, torch.ones_like(ids)), -1)
            past = result.past_key_values
        return ({k: torch.cat(v, 1) if v else ids[:, :0] for k, v in codes.items()},
                torch.cat(logps, 1) if logps else None)


def build_model(config, codec_config, backbone_config=None, pretrained=True):
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    if backbone_config is not None:
        kind = backbone_config["model_type"]
        hf_config = AutoConfig.for_model(kind, **{k: v for k, v in backbone_config.items() if k != "model_type"})
        tokenizer = None
    else:
        name = config["backbone"]
        revision = config.get("backbone_revision")
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
        hf_config = AutoConfig.from_pretrained(name, revision=revision, trust_remote_code=False)

    # Official Qwen3.5 releases contain a vision encoder and an auxiliary MTP module.
    # HOI uses its pretrained text backbone with our own geometry prefix and output head.
    composite = hf_config.model_type == "qwen3_5"
    if composite:
        hf_config = hf_config.text_config
    dtype = getattr(torch, config.get("load_dtype", "float32"))
    attention = config.get("attention_backend", "sdpa")
    if backbone_config is None and pretrained:
        kwargs = {}
        if composite:
            kwargs["key_mapping"] = {r"^model\.language_model\.": "", r"^language_model\.": ""}
        backbone, loading = AutoModel.from_pretrained(
            name, config=hf_config, revision=revision, dtype=dtype, attn_implementation=attention,
            trust_remote_code=False, output_loading_info=True, **kwargs)
        # A wrong multimodal-to-text mapping must never silently train random weights.
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise ValueError(f"Incomplete pretrained backbone: {loading}")
    else:
        backbone = AutoModel.from_config(hf_config, attn_implementation=attention, dtype=dtype)
    vocab = Vocabulary(backbone.get_input_embeddings().num_embeddings, codec_config.codebook_size,
                       config.get("geometry_tokens", 8))
    if config.get("max_sequence_tokens", 1024) > backbone.config.max_position_embeddings:
        raise ValueError("Requested context exceeds backbone context")
    return TokenHOI(backbone, vocab, stride=codec_config.stride), tokenizer
