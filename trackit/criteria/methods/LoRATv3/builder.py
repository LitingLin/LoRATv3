from torch import nn

from trackit.miscellanies.printing import pretty_format


def build_LoRATv3_criteria(criteria_config: dict):
    print('criteria config:\n' + pretty_format(criteria_config))
    classification_config = criteria_config['classification']
    if classification_config['type'] == 'binary_cross_entropy':
        cls_loss = nn.BCEWithLogitsLoss(reduction='none')
        cls_loss_name = 'bce'
    else:
        raise NotImplementedError(f"Classification type {classification_config['type']} is not implemented")
    iou_aware_classification_score = classification_config['iou_aware_classification_score']
    cls_loss_weight = classification_config['weight']

    bbox_regression_config = criteria_config['bbox_regression']
    assert 'warmup_epochs' not in bbox_regression_config, \
        'criteria.bbox_regression: warmup_epochs is not supported (the regression loss has no warmup)'
    if bbox_regression_config['type'] == 'GIoU':
        from ...modules.iou_loss import GIoULoss
        bbox_reg_loss = GIoULoss()
        bbox_reg_loss_name = 'iou'
    else:
        raise NotImplementedError(f"BBox regression type {bbox_regression_config['type']} is not implemented")
    bbox_reg_loss_weight = bbox_regression_config['weight']

    # negative samples: ignore_negative_samples (the classification loss on the positive samples only), the presence
    # output's BCE (the model's presence_head), Diag/* metrics
    ignore_negative_samples = classification_config.get('ignore_negative_samples', False)
    presence_loss_weight = None
    if 'presence' in criteria_config:
        unknown = set(criteria_config['presence'].keys()) - {'weight'}
        assert len(unknown) == 0, f'criteria.presence: unknown keys {sorted(unknown)}'
        presence_loss_weight = criteria_config['presence']['weight']
    negative_sample_diagnostics = criteria_config.get('negative_sample_diagnostics', False)
    # criteria.aux_output_weight: the weight of the auxiliary (template chunk) outputs' losses, default 1
    aux_output_weight = float(criteria_config.get('aux_output_weight', 1.))

    from . import LoRATv3Criteria
    return LoRATv3Criteria(cls_loss, bbox_reg_loss, iou_aware_classification_score,
                           cls_loss_weight, bbox_reg_loss_weight, cls_loss_name, bbox_reg_loss_name,
                           ignore_negative_samples=ignore_negative_samples, presence_loss_weight=presence_loss_weight,
                           negative_sample_diagnostics=negative_sample_diagnostics,
                           aux_output_weight=aux_output_weight)
