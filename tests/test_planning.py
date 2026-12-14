"""Small cases for explaining movement, repair decisions and constrained search."""
import unittest
from types import SimpleNamespace

from advanced.decode import Grammar, Physical, beam_status, rank_and_select
from part2.run import repair
from supplementary.map_audit import grade, shortest


WORLD = {"start": [0, 0], "goal": [1, 0], "obstacles": [[0, 1]]}
# Two actions share their first token. The next word uses a separate spelling.
WORDS = {
    "initial": {"down": [1, 2], "right": [1, 3], "left": [4], "up": [5]},
    "continuation": {"down": [6], "right": [7], "left": [8], "up": [9]},
}


class PlanningTests(unittest.TestCase):
    def test_arriving_early_does_not_end_execution(self):
        self.assertEqual(shortest(WORLD), ["down"])
        self.assertTrue(grade(WORLD, "down")["success"])
        result = grade(WORLD, "down left")
        self.assertEqual((result["reason"], result["step"]), ("boundary", 2))

    def test_first_error_wins(self):
        self.assertEqual(grade(WORLD, "right left stop")["reason"], "obstacle")
        self.assertEqual(grade(WORLD, "down up")["reason"], "wrong_goal")
        self.assertEqual(grade(WORLD, "jump")["reason"], "illegal_action")

    def test_keep_or_repair_once(self):
        calls = []

        def generate(role, prompt):
            calls.append((role, prompt))
            return {"output": "down"}

        api = SimpleNamespace(parse=lambda label: (label, 1, "obstacle"), render=lambda row: row["task"])
        for label in ("valid", "unparseable"):
            self.assertEqual(repair(api, generate, WORLD, "right", label, "self")["final"], "right")
        self.assertFalse(calls)
        self.assertEqual(repair(api, generate, WORLD, "right", "invalid", "self")["final"], "down")
        self.assertEqual(calls, [("self", "repair")])

    def test_fragment_does_not_move_the_agent(self):
        grammar = Grammar("grammar4", WORLD, WORDS, eos=0)
        physical = Grammar("both4", WORLD, WORDS, eos=0)
        self.assertEqual(grammar.state([1]), (False, {2, 3}))
        self.assertEqual(physical.state([1]), (False, {2}))
        self.assertEqual(physical.state([1, 3]), (False, set()))

    def test_goal_allows_stop_and_continuation(self):
        policy = Grammar("goal_eos4", WORLD, WORDS, eos=0)
        self.assertEqual(policy.state([]), (True, {1}))
        self.assertEqual(policy.state([1, 2]), (True, {0, 6, 7, 9}))
        self.assertNotIn(0, policy.state([1, 2, 9])[1])

    def test_physical_rule_checks_whole_words_and_suffixes(self):
        pieces = ({"right": [3], "down": [2]}, {"ri": [("right", 8)]})
        policy = Physical(WORLD, None, pieces)
        self.assertEqual(policy.blocked(""), (3,))
        self.assertEqual(policy.blocked("ri"), (8,))
        self.assertEqual(policy.blocked("down "), ())

    def test_padding_is_not_a_generation_step(self):
        options = {"length_penalty": 1.0, "max_new_tokens": 2}
        status = beam_status([0, -1], [-0.5, 0], -0.5, [0, 9, 0], 9, options, 4)
        self.assertEqual((status["termination"], status["generated_tokens"]), ("eos", 1))
        limited = beam_status([0, 1], [-1, -2], -1.5, [0, 3, 5], 9, options, 4)
        self.assertEqual(limited["termination"], "limit")

    def test_model_order_and_fallback(self):
        def candidate(index, score, success, alive=True):
            return dict(return_index=index, sequence_score=score, alive=alive, execution={"success": success})

        pool = [candidate(3, -2, True), candidate(1, -1, False), candidate(2, -1, False)]
        self.assertEqual(rank_and_select(pool)["selected"], 3)
        self.assertEqual([c["return_index"] for c in pool], [1, 2, 3])
        pool[2]["alive"] = False
        result = rank_and_select(pool)
        self.assertIsNone(result["first_success"])
        self.assertEqual(result["selected"], 1)


if __name__ == "__main__":
    unittest.main()
