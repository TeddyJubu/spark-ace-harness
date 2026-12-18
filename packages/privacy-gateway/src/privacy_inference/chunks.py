"""The pinned new_lora semantic splitter; offsets are Python Unicode code points."""


def iter_chunks(text, max_chars=2000, overlap=200):
    if not isinstance(text, str):
        raise TypeError('text must be a string')
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError('max_chars must be a positive integer')
    if type(overlap) is not int or overlap < 0:
        raise ValueError('overlap must be a nonnegative integer')
    if len(text) <= max_chars:
        return [(0, text)]
    overlap = min(overlap, max_chars // 4)
    chunks, start = [], 0
    separators = ('\n', '。', '！', '？', '. ', '! ', '? ', '; ')
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            floor = start + max_chars // 2
            split = max(text.rfind(s, floor, end) for s in separators)
            if split >= floor:
                end = split + 1
        chunks.append((start, text[start:end]))
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks
