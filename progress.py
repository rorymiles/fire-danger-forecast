"""Small whole-run progress bar (printed at the start of each stage)."""
from __future__ import annotations

import time


def hms(sec) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


class Progress:
    """
    Stages have rough weights (big downloads count most). show() prints the bar for the work done so far
    and the stage that is starting; step() records finished work. The time left is only a rough guess.
    """

    def __init__(self, total: float):
        self.total, self.done, self.t0 = float(total), 0.0, time.time()

    def step(self, w: float):
        self.done += w

    def show(self, label: str):
        frac = min(1.0, self.done / self.total) if self.total else 1.0
        n = 30
        filled = int(round(frac * n))
        el = time.time() - self.t0
        eta = f", roughly {hms(el * (1 - frac) / frac)} left" if 0.08 < frac < 1 and el > 120 else ""
        print(f"\n▶ [{'█' * filled}{'░' * (n - filled)}] {frac * 100:3.0f}%  {label}  (elapsed {hms(el)}{eta})")
