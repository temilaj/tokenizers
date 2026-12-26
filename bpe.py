"""Byte encoding and pre-tokenization for the from-scratch BPE baseline."""

from unicodedata import category


BOS_ID = 0
EOS_ID = 1
BYTE_OFFSET = 2


def encode_bytes(data: bytes) -> list[int]:
    return [byte + BYTE_OFFSET for byte in data]


def decode_bytes(ids: list[int]) -> bytes:
    """Decode raw byte IDs. Reserved IDs and learned merge IDs are out of range."""
    return bytes(token_id - BYTE_OFFSET for token_id in ids)


def encode(text: str) -> list[int]:
    return encode_bytes(text.encode("utf-8"))


def decode(ids: list[int]) -> str:
    return decode_bytes(ids).decode("utf-8")


def _character_kind(char: str) -> str:
    if char in "\r\n":
        return "newline"
    if char.isspace():
        return "space"
    letter_class = category(char)[0]
    if letter_class in {"L", "M"}:
        return "word"
    if letter_class == "N":
        return "number"
    return "symbol"


def pre_tokenize(text: str) -> list[str]:
    """Split into spans within which baseline BPE may learn merges."""
    spans = []
    start = 0
    while start < len(text):
        kind = _character_kind(text[start])
        end = start + 1
        if kind == "newline":
            if text[start:end + 1] == "\r\n":
                end += 1
        else:
            if text[start] == " " and end < len(text):
                following = _character_kind(text[end])
                # A single existing space can prefix a word, number, or symbol.
                if following not in {"space", "newline"}:
                    kind = following
                    end += 1
            while end < len(text) and _character_kind(text[end]) == kind:
                end += 1
        spans.append(text[start:end])
        start = end
    return spans
