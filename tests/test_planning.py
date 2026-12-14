"""Small cases for explaining movement, repair decisions and constrained search."""
import unittest
from unittest.mock import Mock

from method.constraints import Grammar, Physical
from method.grid import grade, shortest
from method.repair import rank_and_select, repair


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
        model = Mock()
        result = repair(model, WORLD, "down")
        self.assertEqual(result["final"], "down")
        model.beam_search.assert_not_called()

        model.beam_search.return_value = [
            dict(return_index=1, sequence_score=-0.1, text="down up", alive=True),
            dict(return_index=2, sequence_score=-0.3, text="down", alive=True),
        ]
        result = repair(model, WORLD, "right")
        self.assertIn("step=1 | reason=obstacle", result["prompt"])
        model.beam_search.assert_called_once_with(result["prompt"], WORLD, "goal_eos", 4)
        self.assertEqual((result["rank"], result["final"]), (2, "down"))

    def test_fragment_does_not_move_the_agent(self):
        grammar = Grammar("grammar", WORLD, WORDS, eos=0)
        physical = Grammar("both", WORLD, WORDS, eos=0)
        self.assertEqual(grammar.state([1]), (False, {2, 3}))
        self.assertEqual(physical.state([1]), (False, {2}))
        self.assertEqual(physical.state([1, 3]), (False, set()))

    def test_goal_allows_stop_and_continuation(self):
        policy = Grammar("goal_eos", WORLD, WORDS, eos=0)
        self.assertEqual(policy.state([]), (True, {1}))
        self.assertEqual(policy.state([1, 2]), (True, {0, 6, 7, 9}))
        self.assertNotIn(0, policy.state([1, 2, 9])[1])

    def test_physical_rule_checks_whole_words_and_suffixes(self):
        pieces = ({"right": [3], "down": [2]}, {"ri": [("right", 8)]})
        policy = Physical(WORLD, None, pieces)
        self.assertEqual(policy.blocked(""), (3,))
        self.assertEqual(policy.blocked("ri"), (8,))
        self.assertEqual(policy.blocked("down "), ())

    def test_fallback_keeps_the_highest_scoring_live_route(self):
        candidates = [
            dict(return_index=1, sequence_score=None, text="down", alive=False),
            dict(return_index=2, sequence_score=-2.0, text="right", alive=True),
            dict(return_index=3, sequence_score=-1.0, text="down up", alive=True),
        ]
        result = rank_and_select(WORLD, candidates)
        self.assertEqual(result["selected"], 1)
        self.assertEqual(result["pool"][0]["text"], "down up")


if __name__ == "__main__":
    unittest.main()
