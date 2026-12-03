from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from trackit.criteria import CriterionOutput
from trackit.criteria.modules.iou_loss import bbox_overlaps
from trackit.miscellanies.torch.distributed.reduce_mean import reduce_mean_


class LoRATv3Criteria(nn.Module):
    def __init__(self, cls_loss: nn.Module, bbox_reg_loss: nn.Module,
                 iou_aware_classification_score: bool,
                 cls_loss_weight: float, bbox_reg_loss_weight: float,
                 cls_loss_display_name: str, bbox_reg_loss_display_name: str,
                 ignore_negative_samples: bool = False, presence_loss_weight: Optional[float] = None,
                 negative_sample_diagnostics: bool = False, aux_output_weight: float = 1.):
        super().__init__()
        self.cls_loss = cls_loss
        self.bbox_reg_loss = bbox_reg_loss
        self.iou_aware_classification_score = iou_aware_classification_score
        self.cls_loss_weight = cls_loss_weight
        self.bbox_reg_loss_weight = bbox_reg_loss_weight
        self.cls_loss_display_name = cls_loss_display_name
        self.bbox_reg_loss_display_name = bbox_reg_loss_display_name
        self._across_all_nodes_normalization = True
        # ignore_negative_samples: the classification loss covers the samples whose search region holds the target
        # (the positive_sample_mask of each output); presence_loss_weight: the BCE of the model's presence_logit
        # (None: the model has no presence output); negative_sample_diagnostics: Diag/* metrics (no gradient)
        self.ignore_negative_samples = ignore_negative_samples
        self.presence_loss_weight = presence_loss_weight
        self.negative_sample_diagnostics = negative_sample_diagnostics
        # aux_output_weight: the weight of every output but the last (the template chunks' auxiliary outputs) in the
        # total loss; 0 supervises the search output only (the template chunks still get the search output's gradient
        # through their keys / values). The zero-weighted losses stay in the graph on purpose: the auxiliary heads get
        # exact-zero gradients, not None, so DDP (find_unused_parameters False) still sees every parameter used; under
        # AdamW they only decay. The per-output losses are logged unweighted; with a weight other than 1 those of the
        # auxiliary outputs go to the extra metrics, and their weighted sum is logged as Loss/aux, so the metrics still
        # add up to the optimized loss (the trainer logs their sum as 'loss')
        self.aux_output_weight = aux_output_weight

    def forward(self, outputs: dict, targets: dict):
        total_loss = 0
        loss_terms = []  # (cls_loss, reg_loss, bbox_reg_loss_weight) per output, read back to the host once at the end
        # a presence head without its loss would be an unused parameter under DDP; a loss without a head: a config error
        has_presence = 'presence_logit' in outputs[-1]
        assert has_presence == (self.presence_loss_weight is not None), \
            'the presence loss (criteria.presence) and the model\'s presence_head go together'

        # one all_reduce for the positive sample counts of all outputs (and the presence sample count)
        all_num_positive_samples = []
        for i in range(len(outputs)):
            num_positive_samples = targets[f'num_positive_samples_{i}']
            assert isinstance(num_positive_samples, torch.Tensor)
            all_num_positive_samples.append(num_positive_samples)
        if has_presence:
            all_num_positive_samples.append(targets['num_presence_samples'])
        all_num_positive_samples = torch.stack(all_num_positive_samples)
        reduce_mean_(all_num_positive_samples)
        all_num_positive_samples.clamp_(min=1.)

        for i, output in enumerate(outputs):
            num_positive_samples = all_num_positive_samples[i]

            predicted_score_map = output['score_map'].to(torch.float)
            predicted_bboxes = output['boxes'].to(torch.float)
            groundtruth_bboxes = targets[f'boxes_{i}']

            N, H, W = predicted_score_map.shape

            # shape: (num_positive_samples, )
            positive_sample_batch_dim_index = targets[f'positive_sample_batch_dim_indices_{i}']
            # shape: (num_positive_samples, )
            positive_sample_feature_map_dim_index = targets[f'positive_sample_map_dim_indices_{i}']

            has_positive_samples = positive_sample_batch_dim_index is not None

            if has_positive_samples:
                predicted_bboxes = predicted_bboxes.view(N, H * W, 4)
                try:
                    predicted_bboxes = predicted_bboxes[positive_sample_batch_dim_index, positive_sample_feature_map_dim_index]
                except IndexError as e:
                    raise IndexError(
                        f'IndexError: positive_sample_batch_dim_index.shape={positive_sample_batch_dim_index.shape}, '
                        f'positive_sample_feature_map_dim_index.shape={positive_sample_feature_map_dim_index.shape}, '
                        f'predicted_bboxes.shape={predicted_bboxes.shape}, '
                        f'num_positive_samples={num_positive_samples}') from e
                groundtruth_bboxes = groundtruth_bboxes[positive_sample_batch_dim_index]

            with torch.no_grad():
                groundtruth_response_map = torch.zeros((N, H * W),  dtype=torch.float32, device=predicted_score_map.device)
                if has_positive_samples:  # a rank's batch without a positive sample (negative samples: p = 0.2 ** 64)
                    if self.iou_aware_classification_score:
                        groundtruth_response_map.index_put_(
                            (positive_sample_batch_dim_index, positive_sample_feature_map_dim_index),
                            bbox_overlaps(groundtruth_bboxes, predicted_bboxes, is_aligned=True))
                    else:
                        groundtruth_response_map[positive_sample_batch_dim_index, positive_sample_feature_map_dim_index] = 1.

            cls_loss = self.cls_loss(predicted_score_map.view(N, -1), groundtruth_response_map)
            if self.ignore_negative_samples:  # the classification covers the samples the target is in
                cls_loss = cls_loss * targets[f'positive_sample_mask_{i}'].view(N, 1)
            cls_loss = cls_loss.sum() / num_positive_samples

            if has_positive_samples:
                reg_loss = self.bbox_reg_loss(predicted_bboxes, groundtruth_bboxes).sum() / num_positive_samples
            else:
                reg_loss = predicted_bboxes.mean() * 0

            if self.cls_loss_weight != 1.:
                cls_loss = cls_loss * self.cls_loss_weight

            bbox_reg_loss_weight = self.bbox_reg_loss_weight
            if bbox_reg_loss_weight != 1.:
                reg_loss = reg_loss * bbox_reg_loss_weight

            loss_terms.append((cls_loss, reg_loss, bbox_reg_loss_weight))

            if i < len(outputs) - 1 and self.aux_output_weight != 1.:
                total_loss += (cls_loss + reg_loss) * self.aux_output_weight
            else:
                total_loss += cls_loss
                total_loss += reg_loss

        extra_values = {}  # more logged values, in the same host copy
        if has_presence:
            # the global mean over the samples with a presence label: local sum / all-reduced mean count (DDP's
            # gradient averaging then gives the global sum / the global count)
            presence_logit = outputs[-1]['presence_logit'].to(torch.float)
            presence_loss = (F.binary_cross_entropy_with_logits(presence_logit, targets['presence_label'], reduction='none')
                             * targets['presence_weight']).sum() / all_num_positive_samples[-1]
            if self.presence_loss_weight != 1.:
                presence_loss = presence_loss * self.presence_loss_weight
            total_loss += presence_loss
            extra_values['Loss/presence'] = presence_loss
        if self.negative_sample_diagnostics:
            extra_values.update(self._diagnostics(outputs[-1], targets, len(outputs) - 1, has_presence))

        # a single device -> host copy for all logged losses
        loss_values = torch.stack([loss.detach().to(torch.float32).reshape(())
                                   for cls_loss, reg_loss, _ in loss_terms for loss in (cls_loss, reg_loss)] +
                                  [value.detach().to(torch.float32).reshape(()) for value in extra_values.values()]).cpu().tolist()
        metrics = {}
        extra_metrics = {}
        weighted_aux_outputs = self.aux_output_weight != 1. and len(loss_terms) > 1
        aux_loss = 0.
        for i, (_, _, bbox_reg_loss_weight) in enumerate(loss_terms):
            cls_loss_cpu, reg_loss_cpu = loss_values[2 * i], loss_values[2 * i + 1]
            output_losses = {f'Loss/{self.cls_loss_display_name}_{i}': cls_loss_cpu, f'Loss/{self.bbox_reg_loss_display_name}_{i}': reg_loss_cpu}
            if weighted_aux_outputs and i < len(loss_terms) - 1:
                extra_metrics.update(output_losses)
                aux_loss += (cls_loss_cpu + reg_loss_cpu) * self.aux_output_weight
            else:
                metrics.update(output_losses)
            extra_metrics.update({f'Loss/{self.cls_loss_display_name}_unscale_{i}': cls_loss_cpu / self.cls_loss_weight, f'Loss/{self.bbox_reg_loss_display_name}_unscale_{i}': reg_loss_cpu / bbox_reg_loss_weight})
        if weighted_aux_outputs:
            metrics['Loss/aux'] = aux_loss
        for name, value in zip(extra_values.keys(), loss_values[2 * len(loss_terms):]):
            if name == 'Loss/presence':
                metrics[name] = value
                extra_metrics['Loss/presence_unscale'] = value / self.presence_loss_weight
            else:
                extra_metrics[name] = value

        return CriterionOutput(total_loss, metrics, extra_metrics)

    @torch.no_grad()
    def _diagnostics(self, output: dict, targets: dict, index: int, has_presence: bool) -> dict:
        """Local (this rank's batch) means: the peak classification score of the positive / negative samples (the
        confidence on a frame without the target) and, with a presence output, its probability on the samples with
        label 1 / 0 and its accuracy at 0.5 (weighted as the loss); NaN-safe (a mean over no sample is 0)"""
        positive = targets[f'positive_sample_mask_{index}'].to(torch.float)
        peak = output['score_map'].detach().to(torch.float).flatten(1).max(1)[0].sigmoid()
        values = {'Diag/cls_peak_positive': (peak * positive).sum() / positive.sum().clamp(min=1.),
                  'Diag/cls_peak_negative': (peak * (1 - positive)).sum() / (1 - positive).sum().clamp(min=1.)}
        if has_presence:
            probability = output['presence_logit'].detach().to(torch.float).sigmoid()
            label, weight = targets['presence_label'], targets['presence_weight']
            present, absent = weight * label, weight * (1 - label)
            values['Diag/presence_positive'] = (probability * present).sum() / present.sum().clamp(min=1.)
            values['Diag/presence_negative'] = (probability * absent).sum() / absent.sum().clamp(min=1.)
            values['Diag/presence_accuracy'] = (((probability >= 0.5).to(torch.float) == label).to(torch.float) * weight).sum() / \
                weight.sum().clamp(min=1.)
        return values

