"""Independent decoder runs on physical GPUs 2 and 3 only. Use a fresh process."""
from opd import runtime
runtime.select_pair("2,3")

from .deployment import Restart
from .pair_check import Hardware
