"""Average late epochs from one supervised fit, including source batch-normalization statistics."""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch


_ACTIVE = ContextVar('training_trajectory', default=None)


@contextmanager
def averaging(mode):
    if mode not in (None, 'tail', 'longtail'):
        raise ValueError('Unsupported single-trajectory average')
    value = None if mode is None else {'mode':mode, 'sums':{}, 'count':0}
    token = _ACTIVE.set(value)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def duration(epochs):
    state = _ACTIVE.get()
    return max(epochs+1, round(epochs*1.4)) if state and state['mode']=='longtail' else epochs


@torch.no_grad()
def finish_epoch(model, epoch, total):
    state = _ACTIVE.get()
    if state is None or epoch < max(1, math.ceil(total*.55)):
        return
    tensors = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    tensors.extend((n,b) for n,b in model.named_buffers() if n.endswith(('running_mean','running_var')))
    state['count'] += 1
    for n,p in tensors:
        if n not in state['sums']:
            state['sums'][n] = p.detach().clone()
        else:
            state['sums'][n].add_(p)
        if epoch == total:
            p.copy_(state['sums'][n] / state['count'])
