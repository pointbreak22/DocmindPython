from docmind.sparse import BM25Encoder, tokenize


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Сколько дней отпуска?") == tokenize("дней отпуск")
    assert tokenize("the vacations") == tokenize("vacation")


def test_query_vector_is_binary_and_sorted():
    v = BM25Encoder().encode_query("vacation vacation policy")
    assert v.values == [1.0, 1.0] and v.indices == sorted(v.indices)


def test_document_tf_saturates_and_normalises_length():
    enc = BM25Encoder()
    once = enc.encode_document("refund").values[0]
    many = enc.encode_document("refund " * 50).values[0]
    assert once < many < enc.k1 + 1  # grows with frequency but stays bounded
    short = enc.encode_document("refund policy").values[0]
    long = enc.encode_document("refund " + "filler " * 300).values[0]
    assert short > long  # same tf weighs more in a shorter text


def test_empty_query_has_no_terms():
    assert BM25Encoder().encode_query("the and of").indices == []
