"""Opt-in UserIO full-turn canary. No slicing, no SDK retries."""
import audioop
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import wave

from openai import OpenAI


def fixture():
    source = Path(__file__).with_name('fixtures') / 'gigaam-two-sentences.wav'
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(source), '-ar', '8000', '-f', 's16le', 'pipe:1'])
    assert hashlib.sha256(pcm).hexdigest() == '2d1b5268927f7dddb00e699f8f1c6ab6725e42bc440dbdb1450428286be13dd6'
    output = io.BytesIO()
    with wave.open(output, 'wb') as f:
        f.setparams((1, 2, 48000, 0, 'NONE', ''))
        f.writeframes(audioop.ratecv(pcm, 2, 1, 8000, 48000, None)[0])
    audio = output.getvalue()
    assert hashlib.sha256(audio).hexdigest() == '8acc2fcc9bec5599cb2efedf555981beb5ab27ffb0cbf467c7e2fc10fbd5c7eb'
    return audio


if __name__ == '__main__':
    audio = fixture()
    expected = ['Москва — столица России.', 'Сегодня хорошая погода.']
    client = OpenAI(base_url=sys.argv[1] + '/v1', api_key='qa', max_retries=0, timeout=80)
    create = client.audio.transcriptions.create
    args = dict(model='gigaam-v3', language='ru', file=('call.wav', audio, 'audio/wav'),
                response_format='json', extra_body={'cache': 'false', 'vad_filter': 'true'})
    result = create(**args)
    assert result.text == ' '.join(expected), result.text
    events = list(create(**args, stream=True))
    assert [e.type for e in events] == ['transcript.text.delta'] * 2 + ['transcript.text.done'], events
    assert [e.delta.strip() for e in events[:-1]] == expected and events[-1].text == result.text, events
    print('full narrowband JSON and SSE:', result.text)
