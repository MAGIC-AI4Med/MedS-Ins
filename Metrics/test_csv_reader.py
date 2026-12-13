import csv
import tempfile
import unittest
from pathlib import Path

from utils import csv_to_list


class EvaluationCSVTest(unittest.TestCase):
    def test_eval_writer_columns_and_empty_prediction(self):
        fields = ['task_id', 'input', 'GT', 'output']
        rows = [['task130', 'line one,\nline two', 'NA', ''],
                ['task16', 'example', '0', '1']]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'predictions.csv'
            with path.open('w', newline='') as stream:
                csv.writer(stream).writerows([fields] + rows)
            self.assertEqual(csv_to_list(path), [dict(zip(fields, r)) for r in rows])
