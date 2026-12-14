"""Settings used in Same Weights, Better Moves. Paths are relative to the checkout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"  # New runs never overwrite the paper's results/.

# Sections 3 and 4. Each model sees the same mixed set of 4,000 examples.
SEED = 405106
MODELS = {
    "small": ("google/flan-t5-small", "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"),
    "base": ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"),
    "bart": ("facebook/bart-base", "aadd2ab0ae0c8268c7c9693540e9904811f36177"),
}
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 2e-4
CLIP_NORM = 1.0

# Algorithm 1 and Table 4. Top-1 and selected use the same pool.
MAX_TOKENS = 64
BEAM_WIDTH = 4
LENGTH_PENALTY = 1.0
RULES = ("plain", "grammar", "physical", "both", "goal_eos")
WIDE_RULES = ("plain", "physical")
WIDE_WIDTH = 16

# Table 3. The holdout and its random-walk baseline have separate seeds.
HOLDOUT_SEED = 20261205
WALK_TRIALS = 200
WALKS_PER_TRIAL = 4
