import regex as re
import os
from tqdm.auto import tqdm
import pickle
from collections.abc import Iterable, Iterator


class Tokenizer:
    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        if self.special_tokens:
            for sp in self.special_tokens:
                sp_bytes = sp.encode("utf-8")
                if sp_bytes not in set(vocab.values()):
                    vocab[len(vocab)] = sp_bytes
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            special_tokens_pat = "|".join(re.escape(s) for s in sorted_special_tokens)
            self.special_pat = re.compile(f"({special_tokens_pat})")
        else:
            self.special_pat = ""
        self.bytes_to_id = {v: k for (k, v) in self.vocab.items()}
        self.ranks = {pair: i for i, pair in enumerate(merges)}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    @classmethod
    def create_empty(cls):
        return cls({i: bytes([i]) for i in range(256)}, [])

    def _get_pair_rank(self, pair: tuple[bytes, bytes]):
        return self.ranks.get(pair, float("inf"))

    def _encode_ordinary(self, text: str) -> list[int]:
        token_ids = []
        pre_tokens = self.PAT.findall(text)

        for token in pre_tokens:
            token_encoded = token.encode("utf-8")
            parts = [bytes([b]) for b in token_encoded]
            while len(parts) > 1:
                pairs = zip(parts[:-1], parts[1:])
                pair = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
                if pair not in self.ranks:
                    break
                new_parts = []
                i = 0
                while i < len(parts):
                    if i < len(parts) - 1 and (parts[i], parts[i + 1]) == pair:
                        new_parts.append(parts[i] + parts[i + 1])
                        i += 2
                    else:
                        new_parts.append(parts[i])
                        i += 1
                parts = new_parts
            token_ids.extend(self.bytes_to_id[p] for p in parts)

        return token_ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if not self.special_pat:
            return self._encode_ordinary(text)

        token_ids = []
        parts = self.special_pat.split(text)
        special_set = set(self.special_tokens)

        for part in parts:
            if part in special_set:
                token_ids.append(self.bytes_to_id[part.encode("utf-8")])
            elif part:
                token_ids.extend(self._encode_ordinary(part))
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for sen in iterable:
            ids = self.encode(sen)
            yield from ids

    def decode(self, ids: list[int]) -> str:
        part_bytes = [self.vocab.get(i, b"") for i in ids]
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def _get_token_bytes_id(self, token_bytes: bytes) -> int:
        return self.bytes_to_id.get(token_bytes, -1)

    def train(
        self,
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        **kwargs,
    ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        merges = []
        vocab = {i: bytes([i]) for i in range(256)}

        for i, sp in enumerate(special_tokens):
            vocab[i + 256] = sp.encode("utf-8")

        print("Loading data")
        with open(input_path, encoding="utf-8") as f:
            data = f.read()

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        chunks = re.split("|".join(re.escape(sp) for sp in special_tokens), data)
        words_count = {}
        for data in chunks:
            words = re.findall(PAT, data)
            for word in words:
                tuple_word = tuple(bytes([b]) for b in word.encode("utf-8"))
                if tuple_word in words_count:
                    words_count[tuple_word] += 1
                else:
                    words_count[tuple_word] = 1

        start_id = len(vocab)
        pair_count = {}
        for tuple_word, freq in words_count.items():
            for i in range(len(tuple_word) - 1):
                pair = (tuple_word[i], tuple_word[i + 1])
                pair_count[pair] = pair_count[pair] + freq if pair_count.get(pair) else freq

        for _ in tqdm(range(vocab_size - start_id), desc="Merges"):
            merge_pair = max(pair_count.keys(), key=lambda x: (pair_count[x], x))

            merges.append(merge_pair)
            new_token = merge_pair[0] + merge_pair[1]
            vocab[len(vocab)] = new_token

            new_words_count = {}
            word_to_update = {}
            for tuple_word, freq in words_count.items():
                i = 0
                new_word = []
                flg = False
                while i < len(tuple_word):
                    if i < len(tuple_word) - 1 and (tuple_word[i], tuple_word[i + 1]) == merge_pair:
                        new_word.append(new_token)
                        flg = True
                        i += 2
                    else:
                        new_word.append(tuple_word[i])
                        i += 1
                new_words_count[tuple(new_word)] = freq

                if flg:
                    word_to_update[tuple_word] = freq

            words_count = new_words_count

            pair_count.pop(merge_pair)
            for tuple_word, freq in word_to_update.items():
                i = 0
                while i < len(tuple_word):
                    if i < len(tuple_word) - 1 and (tuple_word[i], tuple_word[i + 1]) == merge_pair:
                        if i > 0:
                            if (tuple_word[i - 1], tuple_word[i]) in pair_count:
                                pair_count[(tuple_word[i - 1], tuple_word[i])] -= freq
                            pair_count[(tuple_word[i - 1], new_token)] = (
                                pair_count[(tuple_word[i - 1], new_token)] + freq
                                if pair_count.get((tuple_word[i - 1], new_token))
                                else freq
                            )
                        if i < len(tuple_word) - 2:
                            if (tuple_word[i + 1], tuple_word[i + 2]) in pair_count:
                                pair_count[(tuple_word[i + 1], tuple_word[i + 2])] -= freq
                            pair_count[(new_token, tuple_word[i + 2])] = (
                                pair_count[(new_token, tuple_word[i + 2])] + freq
                                if pair_count.get((new_token, tuple_word[i + 2]))
                                else freq
                            )
                        i += 2
                    else:
                        i += 1

        self.vocab = vocab
        self.merges = merges
        return vocab, merges

    def save(self, vocab_path: str, merges_path: str):
        """
        Args:
            vocab_path: vocab save path (end with json)
            merges_path: merges save path (end with txt)
        """
        with open(vocab_path, "wb") as f:
            pickle.dump(self.vocab, f)

        with open(merges_path, "wb") as m:
            pickle.dump(self.merges, m)
        print(f"Vocab saved to {vocab_path}")
        print(f"Merges saved to {merges_path}")


if __name__ == "__main__":
    tokenizer = Tokenizer.from_files("../model/vocab", "../model/merges")
    print(tokenizer.vocab)
