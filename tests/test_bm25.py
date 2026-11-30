from minihybriddb.bm25 import BM25Index, tokenize


def test_tokenization():
    assert tokenize("DB42 数据。库") == ["db42", "数", "据", "数据", "库"]


def test_ranking_and_updates():
    index = BM25Index()
    index.add("a", "graph graph graph")
    index.add("b", "graph tree disk")
    assert index.search("GRAPH")[0][0] == "a"
    index.add("a", "数据库")
    restored = BM25Index.from_dict(index.to_dict())
    assert [doc for doc, _ in restored.search("graph")] == ["b"]
    assert restored.search("数据")[0][0] == "a"
    assert restored.delete("a")
    assert not restored.search("数据")
    assert "数据" not in restored.postings
