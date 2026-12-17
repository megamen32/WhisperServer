import os
import sys
import types

import numpy as np
import pytest


@pytest.fixture
def provider(monkeypatch, tmp_path):
    monkeypatch.setenv('WHISPER_DIARIZATION_SPOOL', str(tmp_path))
    monkeypatch.setenv('WHISPER_COMPUTE_URL', 'http://example.test')
    monkeypatch.setenv('WHISPER_COMPUTE_TOKEN', 'token')
    state = types.SimpleNamespace(events=[], closed=False, request=None)
    class Options:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    class Audio:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    class StreamAudio:
        def __init__(self, audio, language, *, vad_filter, cache):
            self.audio = audio
    class Client:
        def __init__(self, options):
            state.options = options
        def transcribe_stream(self, request):
            state.request = request
            async def stream():
                try:
                    state.pcm = (tmp_path / (request.audio.data.decode('ascii') + '.pcm')).read_bytes()
                    state.mode = os.stat(tmp_path / (request.audio.data.decode('ascii') + '.pcm')).st_mode & 0o777
                    for event in state.events:
                        yield event
                finally:
                    state.closed = True
            return stream()
    monkeypatch.setitem(sys.modules, 'compute_client', types.SimpleNamespace(HTTPOptions=Options, HTTPClient=Client, Audio=Audio, StreamAudio=StreamAudio))
    return state, tmp_path


def test_success(provider):
    from mesh_diarization import RemoteDiarizer
    from runtime_support import PHASE_TIMEOUTS
    state, path = provider
    state.events = [{'type': 'diarization.progress', 'step': 'embed', 'total': 2, 'completed': 1},
                    {'type': 'transcript.text.done', 'served_model': 'whisper-community-1', 'turns': [{'start': 0.0, 'end': 1.0, 'speaker': 'SPEAKER_00'}], 'device': 'cpu'}]
    progress = []
    model = RemoteDiarizer()
    assert model.diarize(np.array([1, -0.5], dtype='>f4'), hook=lambda *args, **kw: progress.append((args, kw))) == state.events[-1]['turns']
    assert state.pcm == np.array([1, -0.5], dtype='<f4').tobytes()
    assert state.mode == 0o600 and state.closed and not list(path.iterdir())
    assert state.request.audio.filename == 'request.bin'
    assert state.request.audio.model == 'whisper-community-1'
    assert state.options.timeout_seconds == PHASE_TIMEOUTS['diarization']
    assert len(state.request.audio.data) == 32
    assert progress == [(('embed',), {'total': 2, 'completed': 1})]
    assert model.device == 'cpu'


@pytest.mark.parametrize('event', [None, {'type': 'transcript.text.done', 'served_model': 'wrong', 'turns': [], 'device': 'cpu'}, {'type': 'transcript.text.done', 'served_model': 'whisper-community-1', 'turns': [{'start': 2, 'end': 1, 'speaker': 'x'}], 'device': 'cpu'}])
def test_invalid_response_cleans_up(provider, event):
    from mesh_diarization import RemoteDiarizer
    state, path = provider
    state.events = [event] if event else []
    with pytest.raises(RuntimeError):
        RemoteDiarizer().diarize(np.zeros(4, dtype='f4'))
    assert state.closed and not list(path.iterdir())


def test_cancel_cleans_up(provider):
    from mesh_diarization import RemoteDiarizer
    state, path = provider
    state.events = [{'type': 'diarization.progress', 'step': 'x', 'total': 1, 'completed': 0}]
    def cancel():
        if state.request is not None:
            raise ValueError('cancelled')
    with pytest.raises(ValueError, match='cancelled'):
        RemoteDiarizer(cancel_check=cancel).diarize(np.zeros(4, dtype='f4'))
    assert state.closed and not list(path.iterdir())
