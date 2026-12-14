# vim:set et sts=4 sw=4:
#
# ibus-stt - Speech To Text engine for IBus
# Copyright (C) 2022 Philippe Rouquier <bonfire-app@wanadoo.fr>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import logging
import weakref

from gi.repository import GObject
from gi.repository import Gio

from sttutils import *

from sttbackenddeps import (stt_backend_display_name,
                            stt_backend_install_command,
                            stt_backend_is_available)

LOG_MSG=logging.getLogger()

class STTGstFactory(GObject.GObject):
    __gtype_name__ = "STTGstFactory"
    __gsignals__ = {
        "backend-changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self):
        super().__init__()

        self._current_engine=None
        self._preload=None
        self._backend=None

        self.__settings=Gio.Settings.new("org.freedesktop.ibus.engine.stt")
        self.__settings.connect("changed::backend", self.__backend_changed)
        self.__settings.connect("changed::preload", self.__preload_changed)
        self.__update_preloaded_engine()

    def new_engine(self):
        engine = None if self._current_engine is None else self._current_engine()
        if engine is not None and engine.pipeline is None:
            LOG_MSG.debug("cached engine was already destroyed, creating a new one")
            engine = None
        if engine is None:
            LOG_MSG.debug("new engine")
            requested = self.__settings.get_string("backend")
            backend = requested
            if not stt_backend_is_available(backend):
                LOG_MSG.error("%s backend is selected but not installed. "
                              "Install it with: %s",
                              stt_backend_display_name(backend),
                              stt_backend_install_command(backend))
                LOG_MSG.error("falling back to the Vosk backend")
                backend = "vosk"
            if backend == "whisper":
                LOG_MSG.info("Using Whisper backend")
                from sttgstwhisper import STTGstWhisper
                engine=STTGstWhisper()
            elif backend == "onnxasr":
                LOG_MSG.info("Using onnx-asr backend")
                from sttgstonnxasr import STTGstOnnxAsr
                engine=STTGstOnnxAsr()
            elif backend == "moonshine":
                LOG_MSG.info("Using Moonshine backend")
                from sttgstmoonshine import STTGstMoonshine
                engine=STTGstMoonshine()
            else:
                LOG_MSG.info("Using Vosk backend")
                from sttgstvosk import STTGstVosk
                engine=STTGstVosk()
            self._backend = requested
            self._current_engine=weakref.ref(engine)
        else:
            engine.hold()

        return engine

    def __backend_changed(self, settings, key):
        previous = self._current_engine() if self._current_engine else None
        if previous is None or previous.pipeline is None or settings.get_string(key) == self._backend:
            return

        # Construct one replacement before detaching any of the IBus contexts.
        # If initialization fails, they still have their original engine.
        self._current_engine = None
        try:
            replacement = self.new_engine()
        except Exception:
            self._current_engine = weakref.ref(previous)
            LOG_MSG.exception("Cannot switch to %s", settings.get_string(key))
            return

        try:
            running = previous.is_running()
            previous.discard_pending()
            if self.has_preload:
                self.drop_preload()
                self.__update_preloaded_engine()
            self.emit("backend-changed")
            if running and replacement.has_model():
                replacement.run()
        finally:
            # The preload and each live context now own their own references.
            replacement.release()

    def __update_preloaded_engine(self):
        preload=self.__settings.get_boolean("preload")
        if preload == (self._preload is not None):
            return

        if preload is True:
            # This adds a reference if it exists
            self._preload=self.new_engine()

            LOG_MSG.info("preloading engine")
            self._preload.preload()
        else:
            LOG_MSG.info("unloading engine")
            self._preload.release()
            self._preload=None

    def __preload_changed(self, settings, key):
        self.__update_preloaded_engine()

    @property
    def has_preload(self):
        return self._preload is not None

    def drop_preload(self):
        if self._preload is None:
            return

        LOG_MSG.info("dropping preloaded engine")
        self._preload.release()
        self._preload=None

_GLOBAL_FACTORY = None

def stt_gst_factory_default() :
    global _GLOBAL_FACTORY

    if _GLOBAL_FACTORY == None:
        _GLOBAL_FACTORY = STTGstFactory()

    return _GLOBAL_FACTORY
