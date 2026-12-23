"""A model load that a request waits for starts the engine without its warm passes."""
from __future__ import annotations

import threading
import unittest
from unittest import mock

from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine
from serve.tests import test_router


class HurriedStart(test_router.Base):
    def test_a_waiting_request_starts_the_engine_without_its_warm_passes(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual([self.engines[n].hurry for n in "AB"], [True, True])
        self.assertIsNone(self.router._swap(None, self.router.service_for("A"), 0))   # a load no request waits for
        self.assertFalse(self.engines["A"].hurry)

    def test_a_hurried_start_passes_the_flag_once(self):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.slot_cv = threading.Condition()
        for hurry, args, want in ((False, [], 0), (True, [], 1), (True, ["--no-warm-start"], 1)):
            engine.hurry = hurry
            with mock.patch("serve.engine.process.lifeline.popen", side_effect=OSError("stop")) as popen, self.assertRaises(EngineStartError):
                engine._launch("basalt", args, None, None, None)
            self.assertEqual(popen.call_args.args[0].count("--no-warm-start"), want)


if __name__ == "__main__":
    unittest.main()
