"""ID-only decoding for the controlled byte-level tokenizer configurations."""

import codecs


class PrefixCodec:
    def __init__(self, tokenizer, *, strip_wordpiece=False, continuation=None):
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        remaining = [byte for byte in range(256) if byte not in visible]
        inverse = {chr(byte): byte for byte in visible}
        inverse.update({chr(256 + i): byte for i, byte in enumerate(remaining)})
        special = {"[PAD]": b"", "[BOS]": b"", "[EOS]": b"", "[UNK]": b"\xef\xbf\xbd"}
        self.pieces = {}
        for piece, token_id in tokenizer.get_vocab().items():
            if piece in special:
                self.pieces[token_id] = special[piece]
            else:
                prefix = continuation or ("##" if strip_wordpiece else None)
                symbols = piece.removeprefix(prefix) if prefix and len(piece) > len(prefix) else piece
                self.pieces[token_id] = bytes(inverse[c] for c in symbols)
        self.unknown = tokenizer.token_to_id("[UNK]")

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")

    def positions(self, ids):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        count = 0
        offsets = []
        for token_id in ids:
            offsets.append(count)
            count += len(decoder.decode(self.pieces[token_id], final=False))
        return offsets

    def reconstructs(self, ids, text):
        return self.unknown not in ids and self.decode(ids) == text
