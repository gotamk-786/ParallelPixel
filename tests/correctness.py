"""Integration tests for CLI, convolution, MPI halos, and coordinated errors."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


KERNELS = {
    "blur": (1,) * 9,
    "edge": (0, -1, 0, -1, 4, -1, 0, -1, 0),
    "sharpen": (0, -1, 0, -1, 5, -1, 0, -1, 0),
}


def pgm(width, height, pixels):
    return f"P5\n{width} {height}\n255\n".encode() + bytes(pixels)


def expected(width, height, pixels, name):
    result = bytearray()
    for y in range(height):
        for x in range(width):
            neighborhood = [
                pixels[min(height - 1, max(0, y + dy)) * width
                       + min(width - 1, max(0, x + dx))]
                for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            ]
            value = sum(pixel * weight for pixel, weight in zip(neighborhood, KERNELS[name]))
            if name == "blur":
                value = (value + 4) // 9
            elif name == "edge":
                value = abs(value)
            result.append(min(255, max(0, value)))
    return pgm(width, height, result)


class Correctness(unittest.TestCase):
    def run_image(self, source, dest, name, ranks=None, threads=1, succeeds=True):
        command = [settings.exe, "--mode", "sequential" if ranks is None else "hybrid",
                   "--input", str(source), "--filter", name,
                   "--threads", str(threads), "--output", str(dest)]
        if ranks is not None:
            command = [settings.launcher, settings.np_flag, str(ranks), *command]
        environment = {**os.environ, "OMP_DYNAMIC": "FALSE"}
        run = subprocess.run(command, text=True, capture_output=True, timeout=12, env=environment)
        if not succeeds:
            self.assertNotEqual(run.returncode, 0, run.stdout)
            self.assertIn("Error:", run.stderr)
            return run.stderr

        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        met = json.loads(run.stdout.strip())
        self.assertEqual(met["ranks"], ranks or 1)
        self.assertEqual(met["threads_min"], threads)
        self.assertEqual(met["threads_max"], threads)
        if ranks is not None:
            self.assertIn(met["phase_rank"], range(ranks))
            phases = met["phases_sec"]
            self.assertEqual(set(phases), {"setup", "scatter", "halo", "filter", "gather"})
            self.assertTrue(all(math.isfinite(value) and value >= 0 for value in phases.values()))
            self.assertTrue(math.isclose(sum(phases.values()), met["elapsed_sec"], rel_tol=1e-9))
        return dest.read_bytes()

    def test_filters_and_rank_boundaries(self):
        cases = [
            (3, 3, (0, 0, 0, 0, 99, 0, 0, 0, 0), [(1, 1), (2, 2)]),
            (4, 5, (97,) * 20, [(2, 1)]),
            (7, 11, tuple((i * 73 + (i // 7) ** 2 * 29) % 256 for i in range(77)),
             [(1, 4), (2, 1), (2, 2), (3, 2), (4, 2)]),
            (8, 1, (10, 35, 255, 23, 0, 25, 41, 96), [(1, 2)]),
            (1, 5, (10, 35, 255, 23, 0), [(2, 2)]),
        ]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input.pgm"
            dest = Path(temp) / "result.pgm"
            for width, height, pixels, parallel_configs in cases:
                source.write_bytes(pgm(width, height, pixels))
                for name in KERNELS:
                    with self.subTest(width=width, height=height, filter=name):
                        baseline = self.run_image(source, dest, name)
                        self.assertEqual(baseline, expected(width, height, pixels, name))
                        for ranks, threads in parallel_configs:
                            with self.subTest(ranks=ranks, threads=threads):
                                self.assertEqual(self.run_image(source, dest, name, ranks, threads),
                                                 baseline)

    def test_pgm_header_preserves_binary_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input.pgm"
            dest = Path(temp) / "result.pgm"
            pixels = bytes((10, 35, 255, 32))
            source.write_bytes(b"P5\r\n# comment\r\n4 1\r\n255\r\n" + pixels)
            self.assertEqual(self.run_image(source, dest, "edge"), expected(4, 1, pixels, "edge"))
            source.write_bytes(b"P5\n4 1\n255\r" + pixels)
            self.assertEqual(self.run_image(source, dest, "edge"), expected(4, 1, pixels, "edge"))

    def test_invalid_inputs_exit_coherently(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input.pgm"
            dest = Path(temp) / "result.pgm"
            self.assertIn("Cannot open input", self.run_image(source, dest, "blur",
                                                               ranks=2, succeeds=False))
            source.write_bytes(b"P5\n3 3\n255\n\x01")
            self.assertIn("raster size", self.run_image(source, dest, "blur",
                                                         ranks=2, succeeds=False))
            source.write_bytes(pgm(3, 1, (1, 2, 3)))
            self.assertIn("cannot exceed image height", self.run_image(source, dest, "blur",
                                                                        ranks=2, succeeds=False))
            source.write_bytes(pgm(3, 2, (1, 2, 3, 4, 5, 6)))
            self.assertIn("Cannot write output", self.run_image(source, dest / "missing", "blur",
                                                                ranks=2, succeeds=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    parser.add_argument("--launcher", default="mpirun")
    parser.add_argument("--np-flag", default="-np")
    settings, unittest_args = parser.parse_known_args()
    unittest.main(argv=[__file__, *unittest_args], verbosity=2)
