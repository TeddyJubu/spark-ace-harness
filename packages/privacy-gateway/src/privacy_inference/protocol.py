"""Lightweight model contract shared by HTTP, embedded inference, and the Harness."""
LABELS = ('person', 'organization', 'contact', 'address', 'identifier',
          'account', 'secret', 'amount', 'ratio', 'date')


class InferenceError(RuntimeError):
    """A public error with no raw input or secret-bearing exception text."""


class SpanAPIError(RuntimeError):
    """Classified remote failure without upstream error details."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def validate_entities(text, entities, *, flat=True):
    if not isinstance(text, str) or not isinstance(entities, list):
        raise InferenceError('Local span output validation failed')
    seen, occupied, result = set(), [], []
    for item in entities:
        if not isinstance(item, dict) or set(item) != {'start', 'end', 'text', 'label'}:
            raise InferenceError('Local span output validation failed')
        start, end, label, value = item['start'], item['end'], item['label'], item['text']
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(text)
                or not isinstance(label, str) or label not in LABELS
                or not isinstance(value, str) or text[start:end] != value):
            raise InferenceError('Local span offsets, type or original value is invalid')
        key = start, end, label
        if key in seen or (flat and any(start < b and end > a for a, b in occupied)):
            raise InferenceError('Local span output contains duplicate or overlapping spans')
        seen.add(key); occupied.append((start, end)); result.append(dict(item))
    return result
