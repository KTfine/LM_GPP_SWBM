"""The shared encoder-decoder. Training, greedy decoding and beam search use one tokenizer."""
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import BATCH_SIZE, LENGTH_PENALTY, MAX_TOKENS, MODELS, SEED
from method.constraints import action_encodings, make_constraint, physical_pieces


def setup_device(deterministic=False):
    """The project launcher exposes the assigned device as cuda:0."""
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Start this experiment with scripts/run-gpu")
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.use_deterministic_algorithms(deterministic)


class GridModel:
    def __init__(self, key, checkpoint=None):
        repo, revision = MODELS[key]
        cache = os.getenv("P6_WEIGHTS")
        source = Path(cache) / key if cache else repo
        options = {"local_files_only": True} if cache else {"revision": revision}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.network = AutoModelForSeq2SeqLM.from_pretrained(source, **options).cuda()
        if checkpoint is not None:
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.network.load_state_dict(weights)
        self.network.eval()
        self.encodings = None

    def encode(self, texts, targets=False):
        args = {"text_target" if targets else "text": texts}
        ids = self.tokenizer(**args, truncation=False, padding=False)["input_ids"]
        limit = MAX_TOKENS if targets else min(512, self.tokenizer.model_max_length)
        if any(len(row) > limit for row in ids):
            raise ValueError(f"Sequence exceeds {limit} tokens")
        return ids

    def batch(self, sequences, pad=None):
        """Use a multiple of eight for BF16 kernels. Targets use -100 as the ignore index."""
        if pad is None:
            pad = self.tokenizer.pad_token_id
        width = math.ceil(max(map(len, sequences)) / 8) * 8
        padded = [row + [pad] * (width - len(row)) for row in sequences]
        return torch.tensor(padded, device="cuda")

    def constraint(self, rule, world):
        if rule == "plain":
            return None
        if self.encodings is None:
            self.encodings = action_encodings(self.tokenizer)
            self.pieces = physical_pieces(self.tokenizer)
        return make_constraint(rule, world, self.tokenizer, self.encodings, self.pieces)

    @torch.inference_mode()
    def generate(self, inputs, rule="plain", world=None, width=1):
        self.network.eval()
        batch = self.batch(inputs)
        processor = self.constraint(rule, world)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.network.generate(
                input_ids=batch,
                attention_mask=batch.ne(self.tokenizer.pad_token_id),
                logits_processor=[processor] if processor else [],
                num_beams=width,
                num_return_sequences=width,
                max_new_tokens=MAX_TOKENS,
                min_length=0,
                do_sample=False,
                length_penalty=LENGTH_PENALTY,
                early_stopping=False,
                no_repeat_ngram_size=0,
                repetition_penalty=1.0,
                forced_bos_token_id=None,
                forced_eos_token_id=None,
                return_dict_in_generate=width > 1,
                output_scores=width > 1,
                renormalize_logits=False,
            )

    def decode(self, tokens):
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)

    def predict(self, prompts):
        inputs = self.encode(prompts)
        answers = []
        for start in range(0, len(inputs), BATCH_SIZE):
            answers.extend(self.decode(self.generate(inputs[start:start + BATCH_SIZE])))
        return answers

    def greedy(self, prompt, world=None, rule="plain"):
        tokens = self.generate(self.encode([prompt]), rule, world)
        return self.decode(tokens)[0]

    def beam_search(self, prompt, world, rule, width):
        """Transformers expands the beams. Length penalty 1 gives mean log probability."""
        raw = self.generate(self.encode([prompt]), rule, world, width)
        texts = self.decode(raw.sequences)
        scores = raw.sequences_scores.tolist()
        # A beam index of -1 marks padding. Token zero is the decoder start.
        candidates = []
        for i, parents in enumerate(raw.beam_indices.tolist()):
            count = sum(parent >= 0 for parent in parents)
            alive = count > 0 and parents[0] == 0 and math.isfinite(scores[i])
            eos = raw.sequences[i, count].item() == self.tokenizer.eos_token_id
            candidates.append(dict(
                text=texts[i], alive=alive, sequence_score=scores[i] if alive else None,
                return_index=i + 1, termination=("eos" if eos else "limit") if alive else "dead",
            ))
        return candidates
