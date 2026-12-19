"""Map token offsets and window predictions to Unicode code point spans."""
import math

from ..protocol import LABELS

MAX_PREFIX_TOKENS = 8192


def character_record(ids, offsets, begin, length):
    if len(ids) > MAX_PREFIX_TOKENS:
        raise ValueError("Input exceeds the validated token budget; no truncation performed")
    token_index, char_index, relative = [], [], []
    hits = [0] * length
    for index, (start, end) in enumerate(offsets):
        for absolute in range(max(start, begin), min(end, begin + length)):
            character, width = absolute - begin, end - start
            token_index.append(index)
            char_index.append(character)
            hits[character] += 1
            relative.append([float(absolute == start), float(absolute == end - 1),
                             (absolute - start) / max(width - 1, 1), 1 / math.log2(width + 1)])
    if not all(hits):
        raise ValueError("Native tokenizer failed to cover every original character")
    return dict(input_ids=ids, prefix_length=len(ids), body_range=[begin, begin + length],
                token_index=token_index, char_index=char_index, relative=relative,
                hits=hits, n=length, answer_in_prefix=False)


def merge_entities(text, windows):
    """Map local half-open offsets back to the document and remove exact repeats."""
    grouped = {}
    for offset, entities in windows:
        for item in entities:
            start, end, label = item["start"] + offset, item["end"] + offset, item["label"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ValueError("Invalid original-text entity range")
            if label not in LABELS or text[start:end] != item["text"]:
                raise ValueError("Entity value does not match its original-text range")
            grouped[start, end, label] = dict(start=start, end=end, label=label, text=item["text"])
    return [item for _, item in sorted(grouped.items())]
