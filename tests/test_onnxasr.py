# SPDX-License-Identifier: GPL-3.0-or-later
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gi.repository import GLib

import sttonnxasrmodelmanagers as managers
from sttonnxasrmodel import STTOnnxAsrModel


@unittest.skipUnless(os.getenv('GSETTINGS_BACKEND') == 'memory', 'use tests/run')
class DownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for attr, value in [('HF_CACHE_DIR', Path(tmp.name)),
                            ('_GLOBAL_LOCAL_MANAGER', None),
                            ('_GLOBAL_ONLINE_MANAGER', None)]:
            mock = patch.object(managers, attr, value)
            mock.start()
            self.addCleanup(mock.stop)

        # Don't let an incidental directory event fix up the chooser's state.
        managers.stt_onnxasr_local_model_manager()._monitor.cancel()
        online = managers.stt_onnxasr_online_model_manager()
        self.desc = online.get_model_description('nemo-parakeet-tdt-0.6b-v3')
        self.repo = managers._repo_cache_path(self.desc.repo_id)
        self.model = STTOnnxAsrModel('en_US')
        self.addCleanup(self.model.destroy)
        self.model.set_name(self.desc.name)
        self.changes = []
        self.model.connect('changed', lambda m: self.changes.append(m.available()))

    def until(self, condition):
        # The timeout bounds failures; synchronization uses the actual events.
        context = GLib.MainContext.default()
        expired = []
        timer = GLib.timeout_add_seconds(5, lambda: expired.append(True))
        while not condition() and not expired:
            context.iteration(True)
        self.assertFalse(expired, 'Timed out waiting for a model event')
        GLib.source_remove(timer)

    def snapshot(self):
        revision = self.repo / 'snapshots' / 'revision'
        revision.mkdir(parents=True, exist_ok=True)
        (revision / 'model.onnx').touch()

    def download(self, loader):
        with patch.dict(sys.modules, onnx_asr=SimpleNamespace(load_model=loader)):
            self.desc.start_downloading()
            self.until(lambda: self.desc.download_progress == managers.STTDownloadState.STOPPED)

    def test_completion_and_removal(self):
        # The engine has its own manager and receives only filesystem events.
        engine = managers.STTOnnxAsrLocalModelManager()
        added = []
        engine.connect('added', lambda manager, name, path: added.append(name))
        started = threading.Event()
        finish = threading.Event()

        def load(name):
            self.snapshot()
            started.set()
            if not finish.wait(5):
                raise TimeoutError('download not released')

        with patch.dict(sys.modules, onnx_asr=SimpleNamespace(load_model=load)):
            self.desc.start_downloading()
            try:
                self.assertTrue(started.wait(5))
                self.until(lambda: self.desc.repo_id in engine._repo_monitors)
                self.assertFalse(self.model.available())
                self.assertFalse(added)
            finally:
                finish.set()
            self.until(lambda: self.model.available() and added)

        self.assertEqual(self.desc.paths, [str(self.repo)])
        self.assertEqual(self.model.get_path(), self.desc.name)
        self.assertEqual(added, [self.desc.name])
        self.desc.delete_paths()
        self.until(lambda: not engine.path_available(self.desc.name))
        self.assertEqual(self.changes, [True, False])
        self.assertFalse(self.desc.paths)

    def test_failure_and_cancellation_allow_retry(self):
        def fail(name):
            self.snapshot()
            raise OSError('interrupted')

        with self.assertLogs(managers.LOG_MSG, 'ERROR'):
            self.download(fail)
        self.assertTrue(self.desc.download_failed)
        self.assertFalse(self.model.available())
        self.assertFalse(managers._is_repo_cached(self.desc.repo_id))
        self.download(lambda name: self.desc.stop_downloading())
        self.assertFalse(self.desc.download_failed)
        self.assertFalse(self.changes)
        self.download(lambda name: self.snapshot())
        self.assertEqual(self.changes, [True])
