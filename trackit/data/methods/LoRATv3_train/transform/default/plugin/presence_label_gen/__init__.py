from typing import Sequence, Mapping
import torch
from trackit.data.protocol.train_input import TrainData


class PresenceLabelGenerator:
    """The target of the presence output: label 1 for a positive sample, 0 for a negative one (the target is not in
    the search region); a positive crop whose target center is outside the crop (the target partly visible at the
    border) has weight 0 (left out of the loss)"""
    def __call__(self, training_tuplet, context: dict, data: dict, _, length_z: int, length_x: int):
        assert length_x == 1
        if context['is_positive']:
            data['presence_label'], data['presence_weight'] = 1., float(context['x_0_target_center_in_crop'])
        else:
            data['presence_label'], data['presence_weight'] = 0., 1.


def presence_label_collator(batch: Sequence[Mapping], collated: TrainData, max_z: int, max_x: int):
    weight = torch.tensor([data['presence_weight'] for data in batch], dtype=torch.float32)
    collated.target.update({'presence_label': torch.tensor([data['presence_label'] for data in batch], dtype=torch.float32),
                            'presence_weight': weight,
                            'num_presence_samples': weight.sum().reshape(1)})
