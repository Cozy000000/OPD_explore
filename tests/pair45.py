"""Long-horizon trials on physical GPUs 4 and 5 only. Use a fresh process."""
from opd import runtime
runtime.select_pair("4,5")

from .long_math import Long
from .pair_check import Hardware
