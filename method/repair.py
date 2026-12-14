"""Algorithm 1. Keep a successful draft or repair it once under executor guidance."""
from config import BEAM_WIDTH
from method.grid import execute
from method.prompts import feedback, parse_diagnosis, render


def repair_prompt(world, draft, diagnosis):
    """The self-check and executor branches use exactly the same rewrite template."""
    label, step, reason = parse_diagnosis(diagnosis)
    if label != "invalid":
        return None
    error = dict(success=False, step=step, reason=reason)
    return render(dict(world, task="repair", candidate=draft.split(), execution=error))


def rank_and_select(world, candidates):
    """Score order determines rank. Actual execution determines which route we submit."""
    def ranking(candidate):
        score = candidate["sequence_score"]
        descending = -score if score is not None else float("inf")
        return not candidate["alive"], descending, candidate["return_index"]

    pool = sorted(candidates, key=ranking)
    if not pool or not pool[0]["alive"]:
        raise ValueError("Beam search returned no live candidates")
    for rank, candidate in enumerate(pool, 1):
        candidate["rank"] = rank

    for candidate in pool:
        if candidate["alive"] and execute(world, candidate["text"].split())["success"]:
            return dict(selected=candidate["rank"], pool=pool)
    return dict(selected=1, pool=pool)


def repair(model, world, draft, rule="goal_eos", width=BEAM_WIDTH):
    """Keep a successful draft. Otherwise decode once and submit the best executable route."""
    outcome = execute(world, draft.split())
    diagnosis = feedback(outcome)
    if outcome["success"]:
        return dict(final=draft, feedback=diagnosis, prompt=None, rank=None, pool=[])

    prompt = repair_prompt(world, draft, diagnosis)
    candidates = model.beam_search(prompt, world, rule, width)
    ranked = rank_and_select(world, candidates)
    rank = ranked["selected"]
    final = ranked["pool"][rank - 1]["text"]
    return dict(final=final, feedback=diagnosis, prompt=prompt, rank=rank, pool=ranked["pool"])
