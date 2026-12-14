# SPDX-License-Identifier: GPL-3.0-or-later
import os
import socket
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gi
gi.require_version('IBus', '1.0')
gi.require_version('Gst', '1.0')
from gi.repository import Gio, Gst, IBus

import sttgstfactory
from sttgstbase import STTGstBase


class TestPipeline(STTGstBase):
    """Use the real pipeline lifetime and signals without an audio source."""
    def __init__(self):
        super().__init__('pipeline name=test')

    def set_use_partial_results(self, active):
        self.partial = active


class Whisper(TestPipeline):
    pass


class Onnx(TestPipeline):
    pass


@unittest.skipUnless(os.getenv('GSETTINGS_BACKEND') == 'memory', 'use tests/run')
class BackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Gst.init(None)
        IBus.init()
        cls.settings = Gio.Settings.new('org.freedesktop.ibus.engine.stt')
        cls.settings.set_string('locale', 'en_US')
        from sttengine import STTEngine
        cls.engine_class = STTEngine

    def setUp(self):
        self.settings.set_string('backend', 'whisper')
        self.settings.set_boolean('preload', False)
        self.addCleanup(self.settings.set_boolean, 'preload', False)
        for mock in (patch.dict(sys.modules,
                                sttgstwhisper=SimpleNamespace(STTGstWhisper=Whisper),
                                sttgstonnxasr=SimpleNamespace(STTGstOnnxAsr=Onnx)),
                     patch.object(sttgstfactory, 'stt_backend_is_available', return_value=True)):
            mock.start()
            self.addCleanup(mock.stop)
        self.factory = sttgstfactory.stt_gst_factory_default()

    def context(self):
        # Export the real IBus engine on a private peer, not the desktop bus.
        local, peer = socket.socketpair()
        self.addCleanup(peer.close)
        sock = Gio.Socket.new_from_fd(local.detach())
        connection = Gio.DBusConnection.new_sync(sock.connection_factory_create_connection(),
                                                 None, Gio.DBusConnectionFlags.NONE)
        self.addCleanup(connection.close_sync)
        context = self.engine_class(SimpleNamespace(get_connection=lambda: connection), '/test')
        self.addCleanup(context.destroy)
        return context

    def test_switch_live_contexts_and_preload(self):
        self.settings.set_boolean('preload', True)
        active, inactive = self.context(), self.context()
        active.do_enable()
        old = active._engine
        self.assertIsInstance(old, Whisper)
        self.assertIs(old, inactive._engine)
        self.assertEqual(old._users_num, 3)

        with patch.object(active, '_update_state') as update:
            self.settings.set_string('backend', 'onnxasr')
            new = active._engine
            self.assertIsInstance(new, Onnx)
            self.assertIs(new, inactive._engine)
            self.assertIsNone(old.pipeline)
            self.assertEqual(new._users_num, 3)
            self.assertFalse(new.is_running())
            self.assertEqual(new.partial, active._preedit_text)
            self.assertFalse(inactive._engine_connected)
            update.assert_called_once()
            update.reset_mock()
            old.emit('model-changed')
            update.assert_not_called()
            new.emit('model-changed')
            update.assert_called_once()

        self.settings.set_boolean('preload', False)
        self.assertEqual(new._users_num, 2)
        self.settings.set_string('backend', 'whisper')
        self.assertIsNone(new.pipeline)
        self.assertIsInstance(active._engine, Whisper)
        self.assertEqual(active._engine._users_num, 2)

    def test_switch_without_contexts(self):
        with patch('sttgstonnxasr.STTGstOnnxAsr', wraps=Onnx) as create:
            self.settings.set_string('backend', 'onnxasr')
            create.assert_not_called()
            self.settings.set_boolean('preload', True)
            create.assert_called_once()
            old = self.factory._preload
            self.settings.set_string('backend', 'whisper')
            self.assertIsNone(old.pipeline)
            self.assertIsInstance(self.factory._preload, Whisper)
            self.assertEqual(self.factory._preload._users_num, 1)

    def test_resume_only_with_a_model(self):
        context = self.context()
        context.do_enable()
        context._engine.pipeline.set_state(Gst.State.PLAYING)
        with patch.object(Onnx, 'run') as resume:
            self.settings.set_string('backend', 'onnxasr')
            resume.assert_called_once()
        context._engine.pipeline.set_state(Gst.State.PLAYING)
        with patch.object(Whisper, 'has_model', return_value=False), \
             patch.object(Whisper, 'run') as resume:
            self.settings.set_string('backend', 'whisper')
            resume.assert_not_called()

    def test_unavailable_replacement_keeps_working_engine(self):
        context = self.context()
        old = context._engine
        with patch('sttgstonnxasr.STTGstOnnxAsr', side_effect=RuntimeError('cannot start')), \
             self.assertLogs(sttgstfactory.LOG_MSG, 'ERROR'):
            self.settings.set_string('backend', 'onnxasr')
        self.assertIs(context._engine, old)
        self.assertIsNotNone(old.pipeline)
        self.assertEqual(old._users_num, 1)
