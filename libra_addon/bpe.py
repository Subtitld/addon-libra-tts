"""Qwen3's byte-level BPE, read from Libra's tokenizer.json without `tokenizers`.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Upstream (libra_tts/prompt.py) tokenizes with Hugging Face's `tokenizers`
library. The add-on reads the same tokenizer.json with the small BPE below
instead, so no native library (and no notice for its statically linked
crates) ships for it. tests/test_bpe.py checks it against `tokenizers`.

The tokenizer is Qwen3's: NFC, then a regex pre-tokenizer that also splits
words at a change of case, then GPT-2's byte-to-unicode mapping and BPE. Its
added tokens (<|im_start|>, <tts_pad>...) are matched in the raw text first.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _byte_to_unicode() -> dict[int, str]:
    """GPT-2's printable stand-in for each byte."""
    keep = (list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1))
            + list(range(ord('®'), ord('ÿ') + 1)))
    chars = keep[:]
    extra = 0
    for byte in range(256):
        if byte not in keep:
            keep.append(byte)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(keep, map(chr, chars)))


@lru_cache(maxsize=1)
def _unicode_to_byte() -> dict[str, int]:
    return {char: byte for byte, char in _byte_to_unicode().items()}


def _char_class(points: list[int]) -> str:
    out, start, prev = [], points[0], points[0]
    for cp in points[1:] + [-1]:
        if cp == prev + 1:
            prev = cp
            continue
        out.append(re.escape(chr(start)) if start == prev
                   else f'{re.escape(chr(start))}-{re.escape(chr(prev))}')
        start = prev = cp
    return ''.join(out)


@lru_cache(maxsize=1)
def _pattern() -> re.Pattern:
    r"""The tokenizer.json pre-tokenizer regex:

        [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        |\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+

    Python's re has no \p{..}, so the classes are built from the Unicode
    database (once, about half a second)."""
    groups: dict[str, list[int]] = {k: [] for k in ('L', 'N', 'UPPER', 'LOWER')}
    for cp in range(sys.maxunicode + 1):
        category = unicodedata.category(chr(cp))
        if category[0] == 'L':
            groups['L'].append(cp)
        elif category[0] == 'N':
            groups['N'].append(cp)
        if category in ('Lu', 'Lt', 'Lm', 'Lo') or category[0] == 'M':
            groups['UPPER'].append(cp)
        if category in ('Ll', 'Lm', 'Lo') or category[0] == 'M':
            groups['LOWER'].append(cp)
    L, N, U, W = (_char_class(groups[k]) for k in ('L', 'N', 'UPPER', 'LOWER'))
    return re.compile(
        rf'[^\r\n{L}{N}]?[{U}]*[{W}]+|[^\r\n{L}{N}]?[{U}]+[{W}]*'
        rf'|[{N}]| ?[^\s{L}{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+')


class Tokenizer:
    """A byte-level BPE tokenizer.json (model, merges and added tokens)."""

    def __init__(self, path):
        spec = json.loads(Path(path).read_text(encoding='utf-8'))
        model = spec['model']
        if model.get('type') != 'BPE':
            raise ValueError(f'{path}: not a BPE tokenizer')
        self.vocab: dict[str, int] = model['vocab']
        merges = [tuple(m.split(' ', 1)) if isinstance(m, str) else tuple(m) for m in model['merges']]
        self.ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.added = {t['content']: t['id'] for t in spec.get('added_tokens', [])}
        self.by_id = {i: t for t, i in self.vocab.items()}
        self.by_id.update({i: t for t, i in self.added.items()})
        # Longest first, so a longer added token wins over its prefix.
        names = sorted(self.added, key=len, reverse=True)
        self._split = re.compile('(' + '|'.join(re.escape(n) for n in names) + ')') if names else None
        self._cache: dict[str, list[int]] = {}

    def _merge(self, word: str) -> list[str]:
        parts = list(word)
        while len(parts) > 1:
            best = min(range(len(parts) - 1),
                       key=lambda i: self.ranks.get((parts[i], parts[i + 1]), sys.maxsize))
            pair = (parts[best], parts[best + 1])
            if pair not in self.ranks:
                break
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == pair:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return parts

    def _word_ids(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = []
        for token in self._merge(word):
            token_id = self.vocab.get(token)
            if token_id is None:
                raise ValueError(f'no token for {token!r}')
            ids.append(token_id)
        if len(self._cache) < 50000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        """Ids of `text`, as `tokenizers`' encode(text, add_special_tokens=False).ids."""
        pattern, to_unicode = _pattern(), _byte_to_unicode()
        pieces = self._split.split(text) if self._split is not None else [text]
        ids: list[int] = []
        for index, piece in enumerate(pieces):
            if not piece:
                continue
            if index % 2 == 1:
                ids.append(self.added[piece])
                continue
            for word in pattern.findall(unicodedata.normalize('NFC', piece)):
                ids.extend(self._word_ids(''.join(to_unicode[b] for b in word.encode('utf-8'))))
        return ids

    def decode(self, ids) -> str:
        """Text of `ids`, as `tokenizers`' decode(ids) (added tokens kept)."""
        to_byte = _unicode_to_byte()
        out, pending = [], bytearray()
        for token_id in ids:
            token = self.by_id[int(token_id)]
            if token in self.added:
                out.append(pending.decode('utf-8', 'replace'))
                pending.clear()
                out.append(token)
            else:
                pending.extend(to_byte[c] for c in token)
        out.append(pending.decode('utf-8', 'replace'))
        return ''.join(out)
