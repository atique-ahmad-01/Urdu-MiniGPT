"""Part 1: add a [MASK] token to our Assignment 3 tokenizer without changing any old ID."""
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as sp_pb2

OLD_MODEL = "tokenizer/urdu_unigram.model"
NEW_MODEL = "tokenizer/urdu_unigram_mask.model"

UNK_ID, BOS_ID, EOS_ID, PAD_ID = 0, 1, 2, 3
MASK_ID = 2000     # first free ID after the 2,000 old tokens
VOCAB_SIZE = 2001
PROTECTED = [UNK_ID, BOS_ID, EOS_ID, PAD_ID]  # these are never masked and never generated


def load_tokenizer():
    return spm.SentencePieceProcessor(model_file=NEW_MODEL)


def add_mask_token():
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(Path(OLD_MODEL).read_bytes())
    piece = proto.pieces.add()  # goes to the end of the list, so old IDs stay the same
    piece.piece = "[MASK]"
    piece.score = 0.0
    piece.type = sp_pb2.ModelProto.SentencePiece.USER_DEFINED
    proto.trainer_spec.vocab_size = len(proto.pieces)
    Path(NEW_MODEL).write_bytes(proto.SerializeToString())


def check():
    old = spm.SentencePieceProcessor(model_file=OLD_MODEL)
    new = load_tokenizer()  # reloaded from disk
    assert new.get_piece_size() == VOCAB_SIZE
    assert new.piece_to_id("[MASK]") == MASK_ID
    for i in range(old.get_piece_size()):
        assert old.id_to_piece(i) == new.id_to_piece(i)

    docs = Path("data/clean/val.txt").read_text(encoding="utf-8").strip().split("\n")
    for doc in docs:
        assert old.encode(doc) == new.encode(doc)
        assert old.decode(old.encode(doc)) == new.decode(new.encode(doc))
    print(f"saved {NEW_MODEL}: {VOCAB_SIZE} tokens, [MASK] = {MASK_ID}")
    print(f"old IDs unchanged, encode/decode identical on {len(docs)} validation documents")


if __name__ == "__main__":
    add_mask_token()
    check()
