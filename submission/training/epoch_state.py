"""Persist CPU epoch boundaries for the frozen emotion montage R-Drop fit."""
import json
from pathlib import Path

import torch

epoch_offset = 0
update_offset = 0


def restore(dest, model, optimizer, rng, steps, training):
    global epoch_offset, update_offset
    checkpoint = Path(dest)/"epoch_state.pt"
    if not checkpoint.is_file():
        epoch_offset,update_offset = 0,0
        return 0
    saved = torch.load(checkpoint,weights_only=True,map_location="cpu")
    if training != saved["training"]:
        raise ValueError("Resume provenance differs from the current model, split, mode, or seed")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    rng.bit_generator.state = json.loads(saved["rng"])
    torch.set_rng_state(saved["torch_rng"])
    from trajectory import _ACTIVE
    trajectory = _ACTIVE.get()
    if trajectory["mode"] != saved["trajectory"]["mode"]:
        raise ValueError("Training trajectory mismatch")
    trajectory.update(saved["trajectory"])
    epoch_offset = saved["completed_epochs"]
    update_offset = epoch_offset*steps
    return epoch_offset


def snapshot(dest, model, optimizer, rng, completed, training):
    from trajectory import _ACTIVE
    checkpoint = Path(dest)/"epoch_state.pt"
    pending = checkpoint.with_suffix(".pending")
    torch.save(dict(training=training,completed_epochs=completed,model=model.state_dict(),
                    optimizer=optimizer.state_dict(),rng=json.dumps(rng.bit_generator.state),
                    torch_rng=torch.get_rng_state(),trajectory=_ACTIVE.get()),pending)
    pending.replace(checkpoint)
