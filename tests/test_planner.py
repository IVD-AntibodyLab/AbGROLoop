import unittest
from abgroloop.config import load_json
from abgroloop.planner import build_plan

class PlannerTests(unittest.TestCase):
    def test_generate_rank(self):
        self.assertEqual(build_plan(load_json('configs/default.json'))['status'], 'READY_FOR_GENERATION_OR_RANKING_REVIEW')
    def test_full_loop_gate(self):
        config = load_json('configs/default.json'); config['mode'] = 'full_loop'
        self.assertEqual(build_plan(config)['status'], 'BLOCKED_PENDING_ABRANKLIFT_GATES')

if __name__ == '__main__': unittest.main()
