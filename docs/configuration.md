# Configuration

Конфигурация читается из `.env` через `python-dotenv` и из переменных окружения процесса.

## Основные переменные

| Переменная | Значение по умолчанию | Описание |
|---|---|---|
| `API_KEY` | пусто / disabled | ключ для OpenAI-compatible endpoint и внутренних клиентов |
| `MODEL` | `gigaam-v3` | модель по умолчанию для `/transcribe` |
| `OPENAI_DEFAULT_MODEL` | `gigaam-v3` | fallback-модель для умного alias `whisper-1`, если ничего не загружено |
| `WHISPER_METRICS_JSONL` | `whisper_metrics.jsonl` | путь к JSONL-телеметрии каждой транскрибации; пустое значение отключает запись |
| `WHISPER_VAD_ENABLED` | `1` | включить VAD по умолчанию |
| `WHISPER_VAD_THRESHOLD` | `0.50` | порог Silero VAD |
| `WHISPER_VAD_MIN_SPEECH_MS` | `250` | минимальная длительность речи |
| `WHISPER_VAD_MIN_SILENCE_MS` | `700` | пауза, после которой закрывается speech chunk |
| `WHISPER_VAD_SPEECH_PAD_MS` | `200` | padding вокруг speech chunk |
| `WEBUI_SESSION_TTL_SECONDS` | `7200` | срок жизни web UI session/csrf token |
| `WHISPER_EARLY_TEXT_ENABLED` | `1` | предварительный текст одного короткого фрагмента перед диаризацией в заданиях GigaAM web UI |
| `WHISPER_PCM_CACHE_TTL_SECONDS` | `86400` | срок хранения неиспользуемого PCM и контекстных планов; активные задания защищены от удаления |

## Telegram bot

| Переменная | Описание |
|---|---|
| `TG_BOT_ENABLED` | `1/true/yes/on` включает запуск `telegram_bot.py` из `main.py` |
| `TG_BOT_TOKEN` | token Telegram bot API |
| `TG_BOT_SERVER_URL` | endpoint сервера, обычно `http://127.0.0.1:7653/transcribe` |
| `TG_BOT_API_KEY` | ключ, который бот передаёт серверу; если пусто, используется `API_KEY` |
| `TG_BOT_MODEL` | модель для бота |
| `TG_BOT_LANG` | язык для бота, например `ru` |
| `TG_BOT_MAX_SIZE_MB` | максимальный размер файла |
| `TG_BOT_CONCURRENCY` | параллельные обработки |
| `TG_BOT_HTTP_PROXY` | proxy для Telegram API |

## CUDA broker

| Переменная | Значение по умолчанию | Описание |
|---|---|---|
| `CUDABROKER_CLIENT_ID` | `whisper` | id клиента в broker |
| `MESHCOMPUTE_MODELS` | пусто | файл настроек моделей: где держать, можно ли вытеснять, держать ли веса в памяти, кто отвечает на время загрузки; формат в cudabroker `docs/model-settings.md` |
| `CUDABROKER_VRAM_MB_<MODEL>` | встроенная таблица | override оценки VRAM для модели |
| `CUDABROKER_CPU_CAPABLE_<MODEL>` | встроенная таблица | можно ли безопасно выполнить модель на CPU |

## GPU admission and long recordings

The broker only accounts for the leases it issued, so WhisperServer checks the
physical card itself before loading a model.

| Переменная | Значение по умолчанию | Описание |
|---|---|---|
| `WHISPER_RETRY_BEAM_SIZE` | `1` | размер пучка поиска при повторной попытке после `CUDA out of memory`: пучок 1 заметно сжимает рабочую память декодера |
| `WHISPER_VRAM_HEADROOM_MB` | `768` | запас свободной VRAM сверх оценки модели при проверке перед загрузкой |
| `WHISPER_DIARIZATION_DEVICE` | `cuda` | устройство диаризации: `cuda` (через брокер), `cpu` или `auto` (cuda, если на карте есть место) |

`CUDA out of memory` больше не превращается в сырую 500: запрос повторяется с
уменьшенным пучком поиска, а если памяти всё равно нет — клиент получает `503` с
`Retry-After` и кодом `gpu_out_of_memory`.

faster-whisper 1.2.1 декодирует окна по 30 секунд последовательно, поэтому
память растёт не с длиной записи, а с размером пучка поиска и с тем, сколько
VRAM занято другими потребителями карты.

`.env.example` безопасен для git. Реальный `.env` должен оставаться локальным и уже исключён через `.gitignore`.
