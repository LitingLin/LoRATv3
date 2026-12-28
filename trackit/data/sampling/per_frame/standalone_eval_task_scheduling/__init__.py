from typing import Optional


class StandaloneEvaluationTaskScheduler:
    """Schedules the evaluation tasks of a run with one rank, without a server. Each data loader worker has a copy, and
    every copy goes through all iterations in order, so an iteration has the same batch in every copy (None after the
    last task). Each pass of the data loader starts at iteration 0."""
    def __init__(self, task_scheduler, batch_size: int):
        """task_scheduler: a DistributedTrackerEvaluationTaskDynamicScheduler made for world size 1"""
        self._task_scheduler = task_scheduler
        self._batch_size = batch_size
        self._task_scheduler.reset()
        self._iteration = 0  # the iteration the task scheduler gives next

    def get_next_batch(self, rank_id: int, rank_iteration: int) -> Optional[tuple]:
        if rank_iteration < self._iteration:  # a new pass of the data loader
            self._task_scheduler.reset()
            self._iteration = 0
        while True:
            batch = self._task_scheduler.get_next_batch(rank_id, self._iteration, self._batch_size)
            self._iteration += 1
            if batch is None or self._iteration > rank_iteration:
                return batch
