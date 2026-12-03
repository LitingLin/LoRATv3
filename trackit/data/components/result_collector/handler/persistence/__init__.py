import os.path
from typing import Sequence
from trackit.data.protocol.eval_output import SequenceEvaluationResult_SOT
from trackit.core.operator.numpy.bbox.rasterize import bbox_rasterize
from ...progress_tracer import EvaluationProgress
from ..utils.writer import ZipfileWriter
from ..utils.manifest import dump_result_manifest
from .. import EvaluationResultHandler
from .dump import dump_sequence_evaluation_result


class EvaluationResultPersistence(EvaluationResultHandler):
    def __init__(self, tracker_name: str, output_folder: str, file_name: str, rasterize_bbox: bool):
        self._tracker_name = tracker_name
        self._folder_writer = ZipfileWriter(os.path.join(output_folder, file_name + '.zip'))
        self._rasterize_bbox = rasterize_bbox
        self._manifest_entries = []

    def accept(self, evaluation_results: Sequence[SequenceEvaluationResult_SOT], evaluation_progresses: Sequence[EvaluationProgress]) -> None:
        for evaluation_result, evaluation_progress in zip(evaluation_results, evaluation_progresses):
            repeat_index = evaluation_progress.repeat_index
            if evaluation_progress.this_dataset is not None:
                if evaluation_progress.this_dataset.total_repeat_times == 1:
                    repeat_index = None
            predicted_target_bounding_boxes = evaluation_result.output_box
            if self._rasterize_bbox:
                predicted_target_bounding_boxes = bbox_rasterize(predicted_target_bounding_boxes)
            dump_sequence_evaluation_result(self._folder_writer, self._tracker_name, repeat_index,
                                            evaluation_result.sequence_info.dataset_full_name,
                                            evaluation_result.sequence_info.sequence_name,
                                            evaluation_result.evaluated_frame_indices,
                                            evaluation_result.output_confidence,
                                            predicted_target_bounding_boxes,
                                            evaluation_result.time_cost)
            self._manifest_entries.append((evaluation_result.id, repeat_index,
                                           evaluation_result.sequence_info.dataset_full_name,
                                           evaluation_result.sequence_info.sequence_name))

    def close(self) -> None:
        dump_result_manifest(self._folder_writer, self._tracker_name, self._manifest_entries)
        self._folder_writer.close()
