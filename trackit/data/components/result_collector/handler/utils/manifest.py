import csv
from typing import Optional, Sequence, Tuple
from .writer import FolderWriter


def dump_result_manifest(folder_writer: FolderWriter, tracker_name: str,
                         entries: Sequence[Tuple[int, Optional[int], str, str]]):
    """{tracker_name}_manifest.csv at the root of folder_writer: one row per sequence result written there, in task id
    order: the task id, the folder (tracker_name, or tracker_name_NNN for repeat NNN), the dataset and the sequence."""
    with folder_writer.open_text_file_handle((f'{tracker_name}_manifest.csv',)) as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('task_id', 'folder', 'dataset', 'sequence'))
        for task_id, repeat_index, dataset_name, sequence_name in sorted(entries, key=lambda entry: entry[0]):
            folder = tracker_name if repeat_index is None else f'{tracker_name}_{repeat_index:03d}'
            writer.writerow((task_id, folder, dataset_name, sequence_name))
