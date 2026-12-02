"""Incremental decoding for the pinned Qwen2.5 byte-level tokenizer."""

import codecs
import operator


def _byte_level_inverse():
    """Invert the GPT-2 byte-to-Unicode alphabet used by Qwen's BPE."""
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(ord("¡"), ord("¬") + 1))
    visible += list(range(ord("®"), ord("ÿ") + 1))
    byte_values = visible.copy()
    unicode_values = visible.copy()
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            unicode_values.append(256 + len(unicode_values) - len(visible))
    return {chr(char): value for value, char in zip(byte_values, unicode_values)}


_BYTE_LEVEL_INVERSE = _byte_level_inverse()


class IncrementalDecoder:
    """Emit UTF-8 text as it becomes stable, skipping special tokens.

    Concatenating push results and the final finish result matches the pinned
    fast tokenizer's decode with skip_special_tokens=True and cleanup disabled.
    Incomplete UTF-8 is held until another token resolves it or finish is called.
    One instance is for one response; push after finish is an error.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._special_ids = frozenset(tokenizer.all_special_ids)
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._finished = False

    def push(self, token_id):
        """Consume one token ID and return the newly available text."""
        if self._finished:
            raise RuntimeError("cannot push after finish")
        token_id = operator.index(token_id)
        if token_id < 0:
            raise ValueError("token ID must be nonnegative")
        if token_id in self._special_ids:
            return ""
        token = self.tokenizer.convert_ids_to_tokens(token_id)
        if token is None:
            return ""  # The fast tokenizer ignores unknown positive IDs.
        try:
            token_bytes = bytes(_BYTE_LEVEL_INVERSE[char] for char in token)
        except KeyError as exc:
            raise ValueError("token is not in the Qwen byte-level alphabet") from exc
        return self._decoder.decode(token_bytes, final=False)

    def finish(self):
        """Flush a terminal partial UTF-8 sequence; later calls return ''."""
        if self._finished:
            return ""
        self._finished = True
        return self._decoder.decode(b"", final=True)
