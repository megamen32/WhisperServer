"""One global diarization pass through the compute mesh."""
import math
import os
import uuid

import numpy as np

from diarization_backend import MAX_PCM_BYTES
from mesh_whisper import _stream_events, MESH_INPUT_LIMIT_BYTES, MESH_RESPONSE_LIMIT_BYTES
from runtime_support import PHASE_TIMEOUTS


MODEL = 'whisper-community-1'


class RemoteDiarizer:
    def __init__(self, cancel_check=None):
        self.cancel_check = cancel_check or (lambda: None)
        self.device = None

    def diarize(self, samples, hook=None):
        from compute_client import Audio, HTTPClient, HTTPOptions, StreamAudio

        check = self.cancel_check
        check()
        if getattr(samples, 'ndim', None) != 1 or len(samples) * 4 > MAX_PCM_BYTES:
            raise ValueError('Invalid or oversized diarization audio')
        spool = os.environ['WHISPER_DIARIZATION_SPOOL']
        base_url = os.environ['WHISPER_COMPUTE_URL']
        token = os.environ['WHISPER_COMPUTE_TOKEN']
        if not base_url or not token:
            raise ValueError('Missing compute credentials')
        identifier = uuid.uuid4().hex
        path = os.path.join(spool, identifier + '.pcm')
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, 'wb') as target:
                for offset in range(0, len(samples), 262144):
                    check()
                    target.write(np.asarray(samples[offset:offset + 262144], dtype='<f4').tobytes())
            check()
            client = HTTPClient(HTTPOptions(base_url=base_url, api_key=token,
                timeout_seconds=PHASE_TIMEOUTS['diarization'], max_input_bytes=MESH_INPUT_LIMIT_BYTES,
                max_response_bytes=MESH_RESPONSE_LIMIT_BYTES))
            audio = Audio(filename='request.bin', model=MODEL, data=identifier.encode('ascii'))
            request = StreamAudio(audio, None, vad_filter=False, cache=False)
            async def consume():
                stream = client.transcribe_stream(request)
                try:
                    async for event in stream:
                        yield event
                finally:
                    await stream.aclose()
            events = _stream_events(consume(), check)
            done = None
            try:
                for event in events:
                    if not isinstance(event, dict) or done is not None:
                        raise RuntimeError('Invalid diarization response')
                    if event.get('type') == 'diarization.progress':
                        step, total, completed = event.get('step'), event.get('total'), event.get('completed')
                        if not isinstance(step, str) or not step or any(type(x) is not int or x < 0 for x in (total, completed)) or completed > total:
                            raise RuntimeError('Invalid diarization progress')
                        if hook:
                            hook(step, total=total, completed=completed)
                    elif event.get('type') == 'transcript.text.done':
                        done = event
                    else:
                        raise RuntimeError('Invalid diarization response')
            finally:
                events.close()
            if not done or done.get('served_model') != MODEL or done.get('device') not in ('cpu', 'cuda') or not isinstance(done.get('turns'), list):
                raise RuntimeError('Incomplete diarization response')
            for turn in done['turns']:
                if not isinstance(turn, dict) or not isinstance(turn.get('speaker'), str) or not turn['speaker']:
                    raise RuntimeError('Invalid diarization turn')
                start, end = turn.get('start'), turn.get('end')
                if any(type(x) not in (int, float) or not math.isfinite(x) for x in (start, end)) or start < 0 or end < start:
                    raise RuntimeError('Invalid diarization turn')
            self.device = done['device']
            return done['turns']
        finally:
            os.unlink(path)
