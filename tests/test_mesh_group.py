import re
import sys
import types

import pytest


@pytest.mark.parametrize('group', [None, 'group-one'])
def test_whisper_chunk_placement_group(monkeypatch, tmp_path, group):
    from mesh_whisper import RemoteWhisperModel, MESH_WHISPER_MODEL

    captured = []
    class Audio:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
    class StreamAudio:
        def __init__(self, audio, language, *, vad_filter, cache, options, **kwargs):
            captured.append(kwargs)
    class Client:
        async def transcribe_stream(self, request):
            yield {'type': 'transcript.text.done', 'text': '', 'served_model': MESH_WHISPER_MODEL, 'language': 'en', 'language_probability': 1.0}
    monkeypatch.setitem(sys.modules, 'compute_client', types.SimpleNamespace(Audio=Audio, StreamAudio=StreamAudio))
    chunk = tmp_path / 'chunk.wav'
    chunk.write_bytes(b'audio')
    model = RemoteWhisperModel(Client())
    if group is not None:
        model.placement_group = group
    for _ in range(2):
        list(model._chunk_events(str(chunk), None, False, {}))
    groups = [kwargs['placement_group'] for kwargs in captured]
    if group is not None:
        assert groups == [group] * 2
    else:  # each request lets the gateway pick a GPU node again
        assert len(set(groups)) == 2
        assert all(re.fullmatch('[0-9a-f]{32}', value) for value in groups)
