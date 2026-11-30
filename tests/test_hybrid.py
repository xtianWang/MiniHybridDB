import pytest

from minihybriddb.hybrid import matches_filter, rrf_fuse


@pytest.mark.parametrize("op,yes,no", [
    ("$eq", 4, 5), ("$ne", 5, 4), ("$in", [3, 4], [1]),
    ("$gt", 3, 4), ("$gte", 4, 5), ("$lt", 5, 4), ("$lte", 4, 3)])
def test_filters(op, yes, no):
    assert matches_filter({"n": 4}, {"n": {op: yes}})
    assert not matches_filter({"n": 4}, {"n": {op: no}})
    assert not matches_filter({}, {"n": {op: yes}})


def test_rrf():
    vec = [("a", .9), ("b", .8)]
    lex = [("c", 8), ("b", 7)]
    assert rrf_fuse(vec, lex)[0] == ("b", 2 / 62, .8, 7)
    assert rrf_fuse(vec, lex, vector_weight=100)[0][0] == "a"
    assert rrf_fuse(vec, lex, vector_weight=0)[0][0] == "c"
