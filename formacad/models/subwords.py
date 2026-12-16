"""Fixed-capacity character n-grams, pooled within each original token.

The inventory is derived only from distinct words in the training vocabulary.
There is no merge fitting, hashing, cross-word segmentation or sequence truncation.
"""

from collections import Counter
import hashlib
import json

import torch


def _grams(word):
    marked = "^" + word + "$"
    for size in range(2, 6):
        for i in range(len(marked) + 1 - size):
            yield marked[i : i + size]


class Pieces:
    """Atomic syntax and units, then letters and frequent boundary-aware pieces."""

    def __init__(self, vocabulary, units):
        self.words = tuple(vocabulary)
        self.units = frozenset(units)
        self.lookup = {word: i for i, word in enumerate(self.words)}
        if self.words[:3] != ("<pad>", "<unk>", "<number>") or len(self.lookup) != len(self.words):
            raise ValueError("invalid word inventory")
        if any(not word or len(word) > 128 for word in self.words):
            raise ValueError("invalid training word")
        literals = [word for word in self.words if self.atomic(word)]
        alphabet = set()
        counts = Counter()
        for word in self.words:
            if not self.atomic(word):
                alphabet.update(word)
                counts.update(set(_grams(word)))
        # Count document frequency per type. Lexical ties are independent of
        # vocabulary insertion order and process hash randomization.
        available = len(self.words) - len(literals) - len(alphabet)
        if not 0 <= available <= len(counts):
            raise ValueError("insufficient word types for a capacity-matched inventory")
        chosen = sorted(counts, key=lambda g: (-counts[g], -len(g), g))[:available]
        self.inventory = tuple(
            ["=" + s for s in literals]
            + ["@" + s for s in sorted(alphabet)]
            + ["#" + s for s in chosen]
        )
        self.ids = {s: i for i, s in enumerate(self.inventory)}
        self.fingerprint = hashlib.sha256(json.dumps(self.inventory).encode()).hexdigest()

    def atomic(self, word):
        return word in self.units or not word.isalpha()

    def indices(self, word):
        """Keep unknown characters explicit, even inside recognizable words."""
        if self.atomic(word):
            return (self.ids.get("=" + word, 1),)
        letters = [self.ids.get("@" + char, 1) for char in word]
        grams = [self.ids["#" + g] for g in _grams(word) if "#" + g in self.ids]
        return tuple(letters + grams)

    def weights(self, words):
        """L2-normalize incidence rows to preserve the initialization scale."""
        mixing = torch.zeros(len(words), len(self.inventory), dtype=torch.float32)
        for i, word in enumerate(words):
            for j, count in Counter(self.indices(word)).items():
                if j:  # Padding stays identically zero.
                    mixing[i, j] = count
        return torch.nn.functional.normalize(mixing, dim=1)

    def coverage(self, requests):
        total = unknown = uncovered = words = unseen = 0
        for request in requests:
            for word in request.tokens:
                codes = self.indices(word)
                total += len(codes)
                unknown += codes.count(1)
                uncovered += int(1 in codes)
                words += 1
                unseen += int(word not in self.lookup)
        return dict(
            inventory=len(self.inventory),
            pieces=total,
            unknown=unknown,
            uncovered=uncovered,
            words=words,
            unseen=unseen,
        )
