"""Model-only document processing; no Harness imports or auxiliary detection rules."""
import asyncio

from .chunks import iter_chunks
from .protocol import InferenceError, validate_entities
from .rendering import redact


class ModelClient:
    def __init__(self, backend, *, max_chunk_chars=2000, overlap=200, max_parallel_chunks=2,
                 timeout_seconds=180, max_request_chars=200000):
        if type(max_chunk_chars) is not int or not 2 <= max_chunk_chars <= 2000:
            raise ValueError('Direct-head max_chunk_chars must be between 2 and 2000')
        iter_chunks('', max_chunk_chars, overlap)
        if type(max_parallel_chunks) is not int or max_parallel_chunks < 1:
            raise ValueError('max_parallel_chunks must be positive')
        if timeout_seconds <= 0 or max_request_chars < 1:
            raise ValueError('Timeout and request limit must be positive')
        self.backend = backend
        self.max_chunk_chars, self.overlap = max_chunk_chars, overlap
        self.max_parallel_chunks = max_parallel_chunks
        self.timeout_seconds, self.max_request_chars = timeout_seconds, max_request_chars
        self.closed = False

    async def recognize(self, text):
        if self.closed:
            raise InferenceError('Model client is closed')
        if not isinstance(text, str):
            raise TypeError('text must be a string')
        if len(text) > self.max_request_chars:
            raise ValueError('Input text exceeds configured limit')
        if not text:
            return []
        semaphore = asyncio.Semaphore(self.max_parallel_chunks)
        async def run(offset, chunk):
            async with semaphore:
                try:
                    entities = await asyncio.wait_for(self.backend.predict_chunk(chunk), self.timeout_seconds)
                except TimeoutError:
                    raise InferenceError('Model inference timed out') from None
                return offset, validate_entities(chunk, entities)
        tasks = [asyncio.create_task(run(a, b)) for a, b in iter_chunks(text, self.max_chunk_chars, self.overlap)]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        unique = {}
        for offset, entities in results:
            for e in entities:
                item = dict(e, start=e['start'] + offset, end=e['end'] + offset)
                unique[item['start'], item['end'], item['label']] = item
        return [value for _, value in sorted(unique.items())]

    async def redact(self, text):
        return redact(text, await self.recognize(text))

    async def close(self):
        if not self.closed:
            self.closed = True
            await self.backend.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
