import unittest
from abgroloop.contracts import retained_ids, select_low_rank_ids, validate_config
from abgroloop.config import load_json

class ContractTests(unittest.TestCase):
    def test_default(self):
        value = validate_config(load_json('configs/default.json'))
        self.assertEqual(value['raw_draws'], 100)
        self.assertEqual(value['inner_rounds'], 2)
    def test_low_rank(self):
        rows = [{'record_id': f'r{i}', 'rank': i} for i in range(1,5)]
        self.assertEqual(select_low_rank_ids(rows, 0.5), ['r3','r4'])
    def test_retention(self):
        history = [{'a':1,'b':2,'c':3,'d':4}, {'a':2,'b':1,'c':3,'d':4}]
        self.assertEqual(retained_ids(history, .5, .5, 'persistent'), {'a','b'})

if __name__ == '__main__': unittest.main()
