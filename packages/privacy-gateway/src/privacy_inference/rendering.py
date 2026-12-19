"""Pure span rendering, with no detection rules, publicness policy or type correction."""
import re
from .protocol import validate_entities


def redact(text, entities):
    original = validate_entities(text, entities, flat=False)
    spans = []
    for item in sorted(original, key=lambda e: (e['start'], e['end'])):
        start, end = item['start'], item['end']
        if spans and start < spans[-1][1]:
            spans[-1] = spans[-1][0], max(end, spans[-1][1])
        else:
            spans.append((start, end))
    mapping, rendered, cursor, ordinal = {}, [], 0, 0
    for start, end in spans:
        while True:
            ordinal += 1
            token = f'<SENSITIVE:{ordinal}>'
            if token not in text and token not in mapping:
                break
        mapping[token] = text[start:end]
        rendered.extend((text[cursor:start], token)); cursor = end
    rendered.append(text[cursor:])
    return dict(entities=original, redacted_text=''.join(rendered), replacement_map=mapping,
                mask_spans=[dict(start=a, end=b) for a, b in spans])


def restore(text, replacement_map):
    if not isinstance(text, str) or not isinstance(replacement_map, dict) or any(
            not isinstance(k, str) or not k or not isinstance(v, str) for k, v in replacement_map.items()):
        raise ValueError('Restore requires text and a string-to-string replacement map')
    if not replacement_map:
        return text
    pattern = re.compile('|'.join(re.escape(k) for k in sorted(replacement_map, key=len, reverse=True)))
    return pattern.sub(lambda match: replacement_map[match.group()], text)
