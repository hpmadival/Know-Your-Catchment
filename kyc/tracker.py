"""One progress bar for a job made of several steps (from SWAT Saathi), plus how long each step took.

Each step has a rough expected length in seconds. The bar shows the step, the current message, the overall
percentage and the time left; at the end it says how long the whole job took."""
import time


def nice_time(seconds):
    if seconds < 15:
        return "a few seconds"
    if seconds < 50:
        return f"about {int(round(seconds / 10.0) * 10)} seconds"
    if seconds < 90:
        return "about a minute"
    return f"about {round(seconds / 60)} minutes"


def took(seconds):
    s = int(round(seconds))
    return f"{s // 60} min {s % 60} s" if s >= 60 else f"{s} s"


class Tracker:
    def __init__(self, steps, where):
        self.steps = [(k, label, max(float(sec), 1.0)) for k, label, sec in steps]
        self.total = sum(sec for _, _, sec in self.steps)
        self.start = time.time()
        self.bar = where.progress(0.0, text="Starting…")
        self.last = 0.0
        self.current, self.step_start = None, time.time()
        self.finished_est, self.finished_real = 0.0, 0.0
        self.times = {}

    def update(self, key, frac, message):
        now = time.time()
        keys = [k for k, _, _ in self.steps]
        if key not in keys:
            return
        n = keys.index(key)
        if key != self.current:
            if self.current is not None:
                prev = keys.index(self.current)
                self.finished_est += self.steps[prev][2]
                self.finished_real += now - self.step_start
                self.times[self.steps[prev][1]] = now - self.step_start
            self.current, self.step_start = key, now
        sec = self.steps[n][2]
        sf = min(max(frac, 0.0), 1.0)
        f = max((sum(x[2] for x in self.steps[:n]) + sec * sf) / self.total, self.last)
        self.last = f
        step_el = now - self.step_start
        speed = min(max((self.finished_real / self.finished_est) if self.finished_est > 0 else 1.0, 0.4), 3.0)
        cur_left = step_el * (1 - sf) / sf if (sf > 0.08 and step_el > 2) else sec * speed * (1 - sf)
        left_s = cur_left + sum(x[2] for x in self.steps[n + 1:]) * speed
        left = "almost done" if f >= 0.995 or left_s < 3 else f"{nice_time(left_s)} left"
        self.bar.progress(min(f, 1.0), text=f"Step {n + 1} of {len(self.steps)} · {self.steps[n][1]}: {message} · "
                                            f"**{f * 100:.0f}%** · {left} · {took(now - self.start)} so far")

    def step(self, key):
        """progress(fraction, message) for a step that knows how far it is."""
        return lambda f, m: self.update(key, f, m)

    def text(self, key):
        """progress(message) for a step that only reports messages: the fraction is guessed from time."""
        t0 = {}

        def say(m):
            t0.setdefault("t", time.time())
            sec = dict((k, s) for k, _, s in self.steps).get(key, 10)
            self.update(key, min(0.95, (time.time() - t0["t"]) / sec), m)
        return say

    def done(self):
        now = time.time()
        if self.current is not None:
            label = dict((k, l) for k, l, _ in self.steps)[self.current]
            self.times[label] = now - self.step_start
        total = now - self.start
        self.bar.progress(1.0, text=f"**Finished in {took(total)}**")
        return total, dict(self.times)
