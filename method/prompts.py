"""The model learns three tasks through prefixes on the same map description."""
import re

REASONS = ("obstacle", "boundary", "illegal_action", "wrong_goal")
DIAGNOSIS = re.compile(r"invalid\s*\|\s*step\s*=\s*([1-9][0-9]*)\s*\|\s*reason\s*=\s*(" + "|".join(REASONS) + ")")


def parse_diagnosis(text):
    text = text.strip()
    if text == "valid":
        return "valid", None, None
    match = DIAGNOSIS.fullmatch(text)
    if match:
        return "invalid", int(match[1]), match[2]
    return "unparseable", None, None


def feedback(exe):
    if exe["success"]:
        return "valid"
    return f"invalid | step={exe['step']} | reason={exe['reason']}"


def render(row):
    def cell(coord):
        return f"({coord[0]}, {coord[1]})"

    map_text = (
        f"6 by 6 grid. Start {cell(row['start'])}. Goal {cell(row['goal'])}. "
        + "Obstacles "
        + ", ".join(map(cell, row["obstacles"]))
        + "."
    )
    task = row["task"]
    text = task + ": " + map_text
    if task != "generate":
        text += " Candidate: " + " ".join(row["candidate"]) + "."
    if task == "repair":
        text += " Feedback: " + feedback(row["execution"]) + "."
    return text


def complete(row):
    row["input"] = render(row)
    row["target"] = feedback(row["execution"]) if row["task"] == "verify" else " ".join(row["reference"])
    return row
