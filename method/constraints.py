"""Token masks for Table 4.

Grammar handles the full method as well as the grammar and combined ablations.
Physical is a separate ablation that still permits arbitrary non-direction text.
"""
from functools import lru_cache

from method.grid import DELTAS as MOVES


def action_encodings(tok):
    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    first = {word: encode(word) for word in MOVES}
    after = {word: encode("up " + word)[len(first["up"]) :] for word in MOVES}
    # T5 and BART may tokenize the first word and a word after a space differently.
    for a in MOVES:
        for b in MOVES:
            assert decode(first[a] + after[b]).split() == [a, b]
    return {"initial": first, "continuation": after}


def physical_pieces(tok):
    """Identify whole-word and fragment completions in SentencePiece and byte-level BPE."""
    starts = {a: [] for a in MOVES}
    tails = {}
    specials = set(tok.all_special_ids)
    for piece, token_id in tok.get_vocab().items():
        if token_id in specials:
            continue
        # A word-initial marker separates a new action even if the previous fragment was a full word.
        word = piece.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
        if word[:1].isspace() and word.lstrip() in starts:
            starts[word.lstrip()].append(token_id)
        elif word and not any(ch.isspace() for ch in word):
            for action in MOVES:
                if action.endswith(word):
                    tails.setdefault(action[: -len(word)], []).append((action, token_id))
        elif any(x in MOVES for x in word.split()):
            raise ValueError(f"Unverified multiword action token: {piece!r}")
    return starts, tails


def steps(world):
    """For each cell, precompute the legal directions and their destinations."""
    walls = set(map(tuple, world["obstacles"]))
    table = {}
    for row in range(6):
        for col in range(6):
            moves = {}
            for action, (dr, dc) in MOVES.items():
                target = row + dr, col + dc
                inside = 0 <= target[0] < 6 and 0 <= target[1] < 6
                if inside and target not in walls:
                    moves[action] = target
            table[row, col] = moves
    return table


class Physical:
    """Block collisions only. The language model can still produce non-direction text."""

    def __init__(self, world, tok, pieces):
        self.tok = tok
        self.starts, self.tails = pieces
        self.start = tuple(world["start"])
        self.steps = steps(world)
        self.cached = lru_cache(maxsize=1024)(self.blocked)

    def blocked(self, text):
        """A new token may finish the last word or start a new one."""
        words = text.split()
        fragment = words.pop() if words and not text[-1].isspace() else ""
        position = self.start
        for word in words:
            position = self.steps[position].get(word)
            if position is None:
                # The physical rule has no defined position after malformed text.
                return ()

        legal = self.steps[position]
        banned = [token for action, token in self.tails.get(fragment, ()) if action not in legal]

        # A leading space makes the preceding fragment a complete action.
        after_word = legal.get(fragment) if fragment else position
        if after_word is not None:
            for action, token_ids in self.starts.items():
                if action not in self.steps[after_word]:
                    banned.extend(token_ids)
        return tuple(banned)

    def __call__(self, input_ids, scores):
        texts = self.tok.batch_decode(
            input_ids.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        beams, tokens = [], []
        for beam, text in enumerate(texts):
            blocked = self.cached(text)
            beams.extend([beam] * len(blocked))
            tokens.extend(blocked)
        if tokens:
            scores[beams, tokens] = float("-inf")
        return scores


class Grammar:
    """Allow direction words, optionally checking movement and the end position."""

    def __init__(self, rule, world, enc, eos):
        self.enc = enc
        self.eos = eos
        self.start = tuple(world["start"])
        self.goal = tuple(world["goal"]) if rule == "goal_eos" else None
        self.steps = None if rule == "grammar" else steps(world)

    def state(self, prefix):
        """Return (at word boundary, allowed next token IDs) for one beam."""
        position = self.start
        offset = 0
        while True:
            spelling = self.enc["initial" if offset == 0 else "continuation"]
            actions = spelling if self.steps is None else self.steps[position]
            if offset == len(prefix):
                allowed = {spelling[action][0] for action in actions}
                if self.goal is None or position == self.goal:
                    allowed.add(self.eos)
                return True, allowed

            # A direction can span tokens. Move only after matching the whole word.
            next_tokens = set()
            remaining = len(prefix) - offset
            for action in actions:
                tokens = spelling[action]
                if tokens == prefix[offset : offset + len(tokens)]:
                    offset += len(tokens)
                    if self.steps is not None:
                        position = self.steps[position][action]
                    break
                if remaining < len(tokens) and tokens[:remaining] == prefix[offset:]:
                    next_tokens.add(tokens[remaining])
            else:
                # No complete word matched. An empty set means an invalid prefix.
                return False, next_tokens

    def __call__(self, input_ids, scores):
        import torch

        beams, tokens = [], []
        # Column zero contains the decoder start token, never a direction.
        for beam, prefix in enumerate(input_ids[:, 1:].tolist()):
            _, allowed = self.state(prefix)
            beams.extend([beam] * len(allowed))
            tokens.extend(allowed)
        masked = torch.full_like(scores, float("-inf"))
        if tokens:
            masked[beams, tokens] = scores[beams, tokens]
        return masked


def make_constraint(rule, world, tokenizer, encodings, pieces):
    if rule == "plain":
        return None
    if rule == "physical":
        return Physical(world, tokenizer, pieces)
    if rule in ("grammar", "both", "goal_eos"):
        return Grammar(rule, world, encodings, tokenizer.eos_token_id)
    raise ValueError(f"Unknown decoding rule {rule}")
