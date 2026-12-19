import uuid
import httpx

from .protocol import InferenceError, validate_entities


async def request_entities(client, text, *, base_url, model, api_key=None, timeout_seconds=180):
    rid = uuid.uuid4().hex
    headers = {'content-type': 'application/json'}
    if api_key:
        headers['authorization'] = f'Bearer {api_key}'
    for attempt in range(2):
        try:
            response = await client.post(f'{base_url.rstrip("/")}/entities',
                json={'text': text, 'request_id': rid}, headers=headers, timeout=timeout_seconds)
            response.raise_for_status()
            body = response.json()
            break
        except httpx.HTTPStatusError as exc:
            if attempt or not (exc.response.status_code == 429 or exc.response.status_code >= 500):
                raise InferenceError('Local span inference request failed') from None
        except httpx.RequestError:
            if attempt:
                raise InferenceError('Local span inference request failed') from None
        except (ValueError, TypeError):
            raise InferenceError('Local span output validation failed') from None
    if (not isinstance(body, dict) or body.get('model') != model
            or body.get('request_id') != rid or not isinstance(body.get('entities'), list)):
        raise InferenceError('Local span output identity or schema is invalid')
    return validate_entities(text, body['entities']), rid


class APIBackend:
    def __init__(self, base_url, model, *, api_key=None, timeout_seconds=180, client=None):
        if not isinstance(base_url, str) or not base_url.startswith(('http://', 'https://')):
            raise ValueError('API backend requires an http(s) base_url ending at /v1')
        if not isinstance(model, str) or not model.strip():
            raise ValueError('API model identifier is required')
        self.base_url, self.model = base_url, model
        self.api_key, self.timeout_seconds = api_key, timeout_seconds
        self.client, self.owns_client = client, client is None

    async def predict_chunk(self, text):
        if self.client is None:
            self.client = httpx.AsyncClient(timeout=self.timeout_seconds, trust_env=False)
        entities, _ = await request_entities(self.client, text, base_url=self.base_url,
            model=self.model, api_key=self.api_key, timeout_seconds=self.timeout_seconds)
        return entities

    async def close(self):
        if self.owns_client and self.client is not None:
            await self.client.aclose(); self.client = None
