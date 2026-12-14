"""Run against isolated standalone and mesh URLs with the same eSpeak WAV."""
import hashlib
import sys
from pathlib import Path

import requests
from openai import OpenAI


audio = Path(__file__).with_name('fixtures').joinpath('gigaam-two-sentences.wav').read_bytes()
assert hashlib.sha256(audio).hexdigest() == '53e60942afe52288f52ce6ef344c30729ba871c057cd1911af6b7fea25d7c131'
sentences = ['Москва — столица России.', 'Сегодня хорошая погода.']
expected = ' '.join(sentences)
requests.get(sys.argv[1] + '/health', timeout=5).raise_for_status()
for url in sys.argv[1:]:
    client = OpenAI(base_url=url + '/v1', api_key='qa', max_retries=0, timeout=60)
    for vad in ('false', 'true'):
        args = dict(model='gigaam-v3', language='ru', file=('qa.wav', audio, 'audio/wav'),
                    extra_body={'cache': 'false', 'vad_filter': vad})
        create = client.audio.transcriptions.create
        text = create(**args).text
        assert text == expected, (url, vad, text)
        verbose = create(**args, response_format='verbose_json')
        assert [s.text for s in verbose.segments] == sentences
        first, last = verbose.segments
        assert first.start == 0 and 1.30 <= first.end == last.start <= 1.78 and last.end >= 3.22
        events = list(create(**args, stream=True))
        assert [e.type for e in events] == ['transcript.text.delta'] * 2 + ['transcript.text.done'], events
        assert [e.delta.strip() for e in events[:-1]] == sentences and events[-1].text == expected, events
        print(url, vad, first.start, first.end, last.end, text)
