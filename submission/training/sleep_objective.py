"""Training-fold classification costs for the two single-window sleep heads."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from torch.nn import functional as F


_CONFIG = ContextVar("sleep_objective", default=None)


@contextmanager
def configured(settings):
    token = _CONFIG.set(settings)
    try:
        yield
    finally:
        _CONFIG.reset(token)


class SleepObjective:
    def __init__(self, labels, groups, training, device):
        self.settings = _CONFIG.get() or {}
        y = labels[training]
        self.classes = int(y.max()) + 1
        counts = np.bincount(y, minlength=self.classes)
        if (counts == 0).any():
            raise ValueError("The sleep training fold must contain each class")
        self.margin = None
        if self.settings.get("margin"):
            ratio = (counts.min() / counts) ** self.settings["power"]
            self.margin = torch.as_tensor(ratio * self.settings["margin"], dtype=torch.float32, device=device)
        self.pair = self.settings.get("pair_weight", 0)
        self.temperature = self.settings.get("temperature", 1.)
        self.subject_weights = None
        if self.settings.get("subject_balance"):
            _, group = np.unique(groups[training], return_inverse=True)
            cells = np.bincount(group * self.classes + y, minlength=(group.max() + 1) * self.classes)
            cells = cells.reshape(-1, self.classes)
            # Place a uniform-class pseudo-count proportional to this participant's
            # duration. This limits the weight of very sparse subject/class cells.
            prior = self.settings["prior"] * cells.sum(1, keepdims=True) / self.classes
            by_row = 1. / (cells + prior)[group, y]
            by_class = np.bincount(y, weights=by_row, minlength=self.classes)
            self.subject_weights = by_row / by_class[y] / self.classes

    def sampling(self, original):
        if self.subject_weights is None:
            return original
        strength = self.settings["subject_balance"]
        weight = (1. - strength) * original + strength * self.subject_weights
        return weight / weight.sum()

    def loss(self, logits, target, label_smoothing):
        if self.margin is None and not self.pair:
            return F.cross_entropy(logits, target, label_smoothing=label_smoothing)
        truth = F.one_hot(target, self.classes).bool()
        adjusted = logits if self.margin is None else logits - self.margin * truth
        loss = F.cross_entropy(adjusted, target, label_smoothing=label_smoothing)
        if self.pair:
            positive = logits.gather(1, target[:, None])
            cost = self.temperature * F.softplus((logits - positive) / self.temperature)
            pair = cost.masked_fill(truth, 0.).sum(1).mean() / (self.classes - 1)
            loss = (1. - self.pair) * loss + self.pair * pair
        return loss
