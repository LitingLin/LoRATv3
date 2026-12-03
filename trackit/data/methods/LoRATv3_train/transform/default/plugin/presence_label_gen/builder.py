def build_presence_label_generator(config: dict):
    from . import PresenceLabelGenerator, presence_label_collator
    unknown = set(config.keys()) - {'type'}
    assert len(unknown) == 0, f'presence_label_generation: unknown keys {sorted(unknown)}'
    return PresenceLabelGenerator(), presence_label_collator
