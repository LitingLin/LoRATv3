import torch
from torchvision.io import decode_jpeg, ImageReadMode

from trackit.data.protocol.eval_input import TrackerEvalData
from trackit.miscellanies.image.io import decode_image


def decode_image_bytes(data: TrackerEvalData, device: torch.device):
    """Tracked frames shipped as JPEG bytes by the evaluation transform (option decode_on_device,
    input_data['image_bytes']) are decoded here, all of them in one batched nvjpeg call when `device` is a CUDA
    device, and stored as the (C, H, W) uint8 tensor input_data['image'] the pipelines expect otherwise. Frames nvjpeg
    rejects are decoded on the CPU (libjpeg-turbo) and uploaded. A batch without image bytes is left alone."""
    pending = []
    for task in data.tasks:
        context = task.tracker_do_tracking_context
        if context is not None and 'image' not in context.input_data and 'image_bytes' in context.input_data:
            pending.append(context.input_data)
    if not pending:
        return
    encoded = [torch.frombuffer(bytearray(input_data['image_bytes']), dtype=torch.uint8) for input_data in pending]
    try:
        decoded = decode_jpeg(encoded, mode=ImageReadMode.RGB, device=device)
    except RuntimeError:  # one bad file fails the whole batch: redo them one by one with a CPU fallback
        decoded = [_decode_one(tensor, input_data['image_bytes'], device) for tensor, input_data in zip(encoded, pending)]
    for input_data, image in zip(pending, decoded):
        input_data['image'] = image
        del input_data['image_bytes']


def _decode_one(encoded: torch.Tensor, raw: bytes, device: torch.device) -> torch.Tensor:
    try:
        return decode_jpeg(encoded, mode=ImageReadMode.RGB, device=device)
    except RuntimeError:
        return torch.from_numpy(decode_image(raw)).permute(2, 0, 1).contiguous().to(device)
