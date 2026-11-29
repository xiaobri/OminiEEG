"""Spindle and slow-wave features on measured and same-reference bipolar sleep EEG channels."""
import re

import torch
from torch import nn

from sleep_events import EventFrames


class BipolarSleepFrames(nn.Module):
    def __init__(self, info):
        super().__init__()
        electrodes = {}
        for i, raw_name in enumerate(info['channel_names']):
            name = raw_name.upper().replace('EEG', '').replace(' ', '')
            match = re.fullmatch(r'([FCO])(\d+)-([A-Z]+\d+)', name)
            if match:
                location, number, reference = match.groups()
                electrodes[location, int(number) % 2, reference] = i
        pairs = []
        for (location, side, reference), a in electrodes.items():
            following = {'F':'C', 'C':'O'}.get(location)
            b = electrodes.get((following, side, reference))
            if b is not None:
                pairs.append((a, b))
        if not pairs:
            raise ValueError('This recipe requires same-reference frontal/central/occipital derivations')
        self.register_buffer('first', torch.tensor([a for a, _ in pairs]))
        self.register_buffer('second', torch.tensor([b for _, b in pairs]))
        channels, length = info['input_shapes'][0]
        self.channels = channels + len(pairs)
        self.events = EventFrames({**info, 'input_shapes':[[self.channels, length]]})
        self.frames = self.events.frames
        self.feature_count = self.events.feature_count

    def forward(self, raw, mask):
        good = mask[:, self.first] & mask[:, self.second]
        difference = (raw[:, self.first] - raw[:, self.second]) * good[:, :, None]
        valid = torch.cat((mask, good), dim=1)
        x = torch.cat((raw, difference), dim=1)
        return self.events(x, valid) * valid[:, :, None, None]
