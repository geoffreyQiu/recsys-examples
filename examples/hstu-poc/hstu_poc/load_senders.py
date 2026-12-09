"""B=1 request sources for the verified in-process serving benchmark."""
import numpy as np


class ImmediateRefill:
    """Each client creates its first request at zero and its next at the host-observed reply."""
    def __init__(self, clients):
        if clients < 1:
            raise ValueError('at least one client is required')
        self.clients = clients

    def start(self, warmup, duration, seed):
        self.stop = warmup + duration
        return [0.0] * self.clients

    def replacements(self, completed_at, count):
        return [completed_at] * count if completed_at < self.stop else ()


class Paced:
    """Issue at absolute, evenly spaced times independently of completions, including under overload."""
    def __init__(self, rate):
        if rate <= 0:
            raise ValueError('rate must be positive')
        self.rate = rate

    def start(self, warmup, duration, seed):
        phase = np.random.default_rng(seed).uniform(0, 1)
        n = int(np.ceil((warmup + duration) * self.rate - phase))
        return (np.arange(n) + phase) / self.rate

    def replacements(self, completed_at, count):
        return ()


class AnticipatoryRefill:
    """Schedule one B=1 successor shortly before the predicted completion, with at most two clients live."""
    def __init__(self, initial_period, lead_fraction):
        if initial_period <= 0 or not 0 < lead_fraction < 1:
            raise ValueError('invalid service period or lead fraction')
        self.initial_period = initial_period
        self.lead_fraction = lead_fraction

    def start(self, warmup, duration, seed):
        self.stop = warmup + duration
        self.live = 1
        self.last_completion = None
        self.period = self.initial_period
        self.due = self.period * (1 - self.lead_fraction)
        return [0.]

    def poll(self, now):
        if self.live == 1 and self.due <= now and self.due < self.stop:
            self.live += 1
            return (self.due,)
        return ()

    def replacements(self, completed_at, count):
        if count != 1:
            raise ValueError('completion predictor requires singleton execution')
        self.live -= 1
        births = ()
        if self.live == 0:
            due = min(self.due, completed_at)
            if due < self.stop:
                births = (due,)
                self.live = 1
        if self.last_completion is not None:
            observed = completed_at - self.last_completion
            self.period = .8 * self.period + .2 * observed
        self.last_completion = completed_at
        self.due = completed_at + self.period * (1 - self.lead_fraction)
        return births
