import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from linbo3.artifacts import read_json, write_json
from linbo3.cli.comsol_run import Job, _run, _worker_command
from linbo3.comsol_eta import FACTOR, LINEAR, append_progress, estimate, read_queue_timings


class EtaTests(unittest.TestCase):
    def setUp(self):
        self.points = [[1800, 70, FACTOR], [1850, 71, FACTOR], [1900, 72, FACTOR],
                       [1950, 73, FACTOR], [2000, 74, FACTOR]]
        self.history = [dict(points=self.points + [[2800, 90, FACTOR], [3000, 100, LINEAR]], duration=3260)]

    def test_final_progress_keeps_time_for_linear_solve(self):
        final = self.points + [[3000, 100, LINEAR]]
        eta = estimate(final, 3020, self.history)
        self.assertEqual(eta["scope"], "solve")
        self.assertLess(eta["low_s"], 240)
        self.assertGreater(eta["high_s"], 240)

    def test_duplicate_percent_does_not_reset_stall_clock(self):
        append_progress(self.points, 2100, 74, FACTOR)
        self.assertEqual(len(self.points), 5)
        self.assertTrue(estimate(self.points, 2200, self.history)["stale"])

    def test_unknown_solver_tail_only_estimates_next_milestone(self):
        self.assertEqual(estimate(self.points, 2005, [])["target"], 90)
        self.assertIsNone(estimate(self.points + [[3000, 100, LINEAR]], 3000, []))

    def test_pardiso_without_history_scales_on_another_machine(self):
        half = estimate([[t / 2, p, phase] for t, p, phase in self.points], 1000, [], solver="pardiso")
        twice = estimate([[t * 2, p, phase] for t, p, phase in self.points], 4000, [], solver="pardiso")
        self.assertEqual(half["scope"], "solve")
        self.assertAlmostEqual(twice["high_s"], 4 * half["high_s"], delta=3)
        finish = estimate([[5840, 100, LINEAR]], 5860, [], solver="pardiso")
        self.assertGreater(finish["high_s"], 0)

    def test_legacy_parser_excludes_unfinished_attempts(self):
        lines = ["=== out-te ===", "решатель работает 1700 с", "Current Progress: 70 % - Matrix factorization",
                 "=== out-tm ===", "решатель работает 3000 с", "Current Progress: 100 % - Solving linear system",
                 "EWFD_SOLVE_FINISHED 3270.3 s"]
        loaded = list(read_queue_timings(lines))
        self.assertEqual(loaded, [("out-tm", dict(points=[[3000., 100, LINEAR]], duration=3270.3))])


class QueueTests(unittest.TestCase):
    def test_subprocess_emits_checkpoint_and_export_separately(self):
        events = [dict(event="solve-started", log="comsol.log"),
                  dict(event="progress", elapsed=80, phase=LINEAR, percent=100),
                  dict(event="solve-finished", elapsed=120),
                  dict(event="checkpoint-ready", path="solved.mph"),
                  dict(event="export-started")]
        command = [sys.executable, "-c", f"print({''.join('LNOI_PROGRESS ' + json.dumps(e) + chr(10) for e in events)!r})"]
        task = {"points": []}
        stages = []
        self.assertEqual(_worker_command(command, task, lambda: stages.append(task["stage"]), []), 0)
        self.assertEqual((task["checkpoint"], task["duration"]), ("solved.mph", 120))
        self.assertEqual(stages[:5], ["solve", "solve", "save", "save", "export"])

    def test_queue_skips_cache_and_runs_after_a_failure(self):
        planned = [Job("cached", [], "cached"), Job("out-te", [], "pending"), Job("in-te", [], "recoverable")]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run"
            write_json(path / "status.json", dict(status="starting", tasks=[]))
            write_json(path / "request.json", dict(action="solve"))
            write_json(path / "config.json", {})
            with (patch("linbo3.cli.comsol_run._plan", return_value=(planned, "sbend")),
                  patch("linbo3.cli.comsol_run._worker_command", side_effect=[9, 0]) as worker):
                self.assertEqual(_run(path, None), 1)
            self.assertEqual(worker.call_count, 2)
            state = read_json(path / "status.json")
            self.assertEqual([task["status"] for task in state["tasks"]], ["cached", "failed", "solved"])
            self.assertEqual(state["failures"], ["out-te"])
