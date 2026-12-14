"""Grid and action-word constraints on the active tokenizer; no reference route input."""

import math
import time
from functools import lru_cache


MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ARMS = ("plain4", "physical4", "plain16", "physical16", "grammar4", "both4", "goal_eos4")


def action_encodings(tok):
    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    first = {word: encode(word) for word in MOVES}
    after = {word: encode("up " + word)[len(first["up"]) :] for word in MOVES}
    for a in MOVES:
        assert decode(first[a]).split() == [a]
        for b in MOVES:
            ids = first[a] + after[b]
            assert encode(a + " " + b) == ids and decode(ids).split() == [a, b]
    for mapping in (first, after):
        assert all(seq and not set(seq).intersection(tok.all_special_ids) for seq in mapping.values())
        assert all(
            not (x != y and mapping[y][: len(mapping[x])] == mapping[x]) for x in MOVES for y in MOVES
        )
    return {"initial": first, "continuation": after}


def physical_pieces(tok):
    """Identify whole-word and fragment completions in SentencePiece and byte-level BPE."""
    starts = {a: [] for a in MOVES}
    tails = {}
    specials = set(tok.all_special_ids)
    for piece, i in tok.get_vocab().items():
        if i in specials:
            continue
        # A word-initial marker separates a new action even if the previous fragment was a full word.
        word = piece.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
        if word[:1].isspace() and word.lstrip() in starts:
            starts[word.lstrip()].append(i)
        elif word and not any(ch.isspace() for ch in word):
            for action in MOVES:
                if action.endswith(word):
                    tails.setdefault(action[: -len(word)], []).append((action, i))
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

    def __init__(self, arm, world, enc, eos):
        self.enc = enc
        self.eos = eos
        self.start = tuple(world["start"])
        self.goal = tuple(world["goal"]) if arm == "goal_eos4" else None
        self.steps = None if arm == "grammar4" else steps(world)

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


def constraint(arm, world, tokenizer, encodings, pieces):
    """Choose the token rule independently of the number of beams."""
    if arm.startswith("plain"):
        return None
    if arm.startswith("physical"):
        return Physical(world, tokenizer, pieces)
    return Grammar(arm, world, encodings, tokenizer.eos_token_id)


def check_rules(tok, enc, pieces, execute):
    world = dict(start=[0, 0], goal=[1, 0], obstacles=[[0, 1]])
    evidence = []
    for arm in ("grammar4", "both4", "goal_eos4"):
        policy = Grammar(arm, world, enc, tok.eos_token_id)
        for words in ([], ["down"], ["down", "up"]):
            prefix = tok.encode(" ".join(words), add_special_tokens=False)
            complete, allowed = policy.state(prefix)
            assert complete
            seqs = enc["continuation" if words else "initial"]
            for word, seq in seqs.items():
                if arm != "grammar4" and not execute(world, words + [word])["feasible"]:
                    continue
                for j, i in enumerate(seq):
                    assert i in policy.state(prefix + seq[:j])[1]
                assert policy.state(prefix + seq)[0]
            assert (tok.eos_token_id in allowed) == (arm != "goal_eos4" or execute(world, words)["success"])
            evidence.append(dict(arm=arm, prefix=prefix, allowed=sorted(allowed)))
    physical = Physical(world, tok, pieces)
    for word, seq in enc["initial"].items():
        pre = tok.decode(seq[:-1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        assert (seq[-1] in physical.blocked(pre)) != execute(world, [word])["feasible"]
    return evidence


def nonfinite_null(x):
    return x if math.isfinite(x) else None


def generate_routes(experiment, prompt, width, rule, options):
    """Run beam search once and keep the scores needed to audit its choices."""
    import torch

    tokenizer = experiment.tokenizer
    inputs, lengths = experiment.encode([{"input": prompt}])
    batch = experiment.batch(inputs, [0], tokenizer.pad_token_id)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = experiment.model.generate(
            input_ids=batch,
            attention_mask=batch.ne(tokenizer.pad_token_id),
            logits_processor=[rule] if rule else None,
            num_beams=width,
            num_return_sequences=width,
            return_dict_in_generate=True,
            output_scores=True,
            renormalize_logits=False,
            **options,
        )
    sequences = raw.sequences.tolist()
    texts = tokenizer.batch_decode(sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return raw, sequences, texts, lengths["max"]


def beam_status(ancestry, scores, sequence_score, tokens, eos_id, options, width):
    """Recover real generation steps. The library pads unused beam indices with -1."""
    count = sum(parent >= 0 for parent in ancestry)
    assert all(0 <= parent < width for parent in ancestry[:count])
    assert all(parent == -1 for parent in ancestry[count:])
    scores = scores[:count]
    alive = bool(
        count
        and ancestry[0] == 0
        and math.isfinite(sequence_score)
        and all(math.isfinite(value) for value in scores)
    )
    if alive:
        expected = sum(scores) / count ** options["length_penalty"]
        alive = math.isclose(expected, sequence_score, rel_tol=2e-5, abs_tol=2e-5)

    # tokens[0] is the decoder start. The last generated token is tokens[count].
    eos = alive and tokens[count] == eos_id
    at_limit = alive and not eos and count == options["max_new_tokens"]
    if alive:
        assert (eos or at_limit) and eos_id not in tokens[1:count]
    return dict(
        generated_tokens=count,
        alive=alive,
        eos=eos,
        at_limit=at_limit,
        termination="eos" if eos else "limit" if at_limit else "dead",
        step_scores=[nonfinite_null(value) for value in scores],
    )


def check_boundary(rule, tokens, status, execution):
    """Check that the grammar also accepts the sequence the model returned."""
    if not status["alive"] or not isinstance(rule, Grammar):
        return None
    directions = status["generated_tokens"] - int(status["eos"])
    boundary, allowed = rule.state(tokens[1 : 1 + directions])
    assert boundary or (allowed and status["at_limit"])
    if status["eos"]:
        assert boundary and rule.eos in allowed
    if rule.steps is not None and boundary:
        assert execution["feasible"]
    return boundary


def evaluate_routes(model, raw, sequences, texts, world, execute, rule, eos_id, options, width):
    """Follow beam ancestry to recover token scores, then walk each decoded route."""
    transitions = model.compute_transition_scores(
        raw.sequences, raw.scores, raw.beam_indices, normalize_logits=False
    ).tolist()
    candidates = zip(
        sequences, texts, raw.beam_indices.tolist(), raw.sequences_scores.tolist(), transitions, strict=True
    )
    pool = []
    for index, (tokens, text, ancestry, score, steps) in enumerate(candidates, 1):
        status = beam_status(ancestry, steps, score, tokens, eos_id, options, width)
        execution = execute(world, text.split())
        boundary = check_boundary(rule, tokens, status, execution)
        pool.append(
            dict(
                text=text,
                return_index=index,
                sequence_score=nonfinite_null(score),
                token_ids=tokens,
                beam_indices=ancestry,
                **status,
                complete_action_boundary=boundary,
                execution=execution,
            )
        )
    assert len(pool) == width
    return pool


def rank_and_select(pool):
    """Rank by model score first. Select the first successful live route, if any."""

    def ranking(candidate):
        score = candidate["sequence_score"]
        descending = -score if score is not None else math.inf
        return not candidate["alive"], descending, candidate["return_index"]

    pool.sort(key=ranking)
    assert pool[0]["alive"], "All hypotheses lost"
    first_success = None
    for rank, candidate in enumerate(pool, 1):
        candidate["rank"] = rank
        if first_success is None and candidate["alive"] and candidate["execution"]["success"]:
            first_success = rank
    return dict(pool=pool, first_success=first_success, selected=first_success or 1)


def decode(experiment, prompt, world, arm, enc, pieces, options, execute):
    """Generate candidates, evaluate them on the map, then submit one route."""
    import torch

    width = 16 if arm.endswith("16") else 4
    tokenizer = experiment.tokenizer
    with torch.inference_mode():
        torch.cuda.synchronize()
        start = time.perf_counter()
        rule = constraint(arm, world, tokenizer, enc, pieces)
        raw, sequences, texts, length = generate_routes(experiment, prompt, width, rule, options)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        pool = evaluate_routes(
            experiment.model,
            raw,
            sequences,
            texts,
            world,
            execute,
            rule,
            tokenizer.eos_token_id,
            options,
            width,
        )

    rounds = len(raw.scores)
    return dict(
        **rank_and_select(pool),
        rounds=rounds,
        beam_slots=width * rounds,
        seconds=seconds,
        input_tokens=length,
        live_count=sum(c["alive"] for c in pool),
    )
