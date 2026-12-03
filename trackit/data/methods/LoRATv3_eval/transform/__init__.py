from trackit.data.protocol.eval_input import TrackerEvalData_TaskDesc
from .. import TrackerEvalDataWorker_Task


class TrackerEval_DataTransform:
    def __call__(self, task: TrackerEvalDataWorker_Task) -> TrackerEvalData_TaskDesc:
        raise NotImplementedError()
