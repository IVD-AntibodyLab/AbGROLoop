import unittest
from abgroloop.adapters.selabgen import read_sequence
from abgroloop.errors import DeploymentGateError

class AdapterTests(unittest.TestCase):
    def test_bad_sequence_is_rejected(self):
        with self.assertRaises(DeploymentGateError): read_sequence(__file__)

if __name__ == '__main__': unittest.main()
