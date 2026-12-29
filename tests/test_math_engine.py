import unittest
from src.math_engine import MathEngine


class TestMathEngine(unittest.TestCase):
    def test_original_question(self):
        query = ("Using Amdahl's Law, calculate the theoretical speedup when 80% "
                 "of a program is parallelizable and 4 processors are used. "
                 "Show the formula and calculation.")
        self.assertIn("2.5×", MathEngine().answer(query))

    def test_serial(self):
        self.assertEqual(MathEngine().solve_query("Amdahl’s law 20% serial 4 cores")["speedup"], 2.5)

    def test_boundaries(self):
        for fraction, expected in [(0, 1), (1, 8), (0.5, 16/9)]:
            self.assertAlmostEqual(MathEngine.amdahl_speedup(fraction, 8), expected)

    def test_invalid(self):
        for args in [(-1, 2), (1.1, 3), (0.2, 0), (1, 1.5)]:
            with self.assertRaises(ValueError):
                MathEngine.amdahl_speedup(*args)

    def test_ambiguous(self):
        for details in ["80% parallel 4 or 8 cores", "101% parallel 4 cores",
                        "50% parallel 0 cores", "parallel computing", "80% parallel 2.5 cores"]:
            self.assertIsNone(MathEngine().answer("Amdahl's law " + details))
