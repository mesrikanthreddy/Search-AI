import pytest
from pydantic import ValidationError

from query_dsl import QueryDSL, execute

ROWS = [
    (1, "acme_invoice_march.pdf", "Acme invoice. Payment terms: Net 30. A late fee of 2% applies after the due date."),
    (1, "acme_invoice_march.pdf", "Acme refund policy: refunds are issued within 14 days. Late fee waived on refund."),
    (2, "globex_contract.txt", "Globex master services agreement. Late fee penalty is 5% per month. Net 45 terms."),
    (3, "Acme_Notes.TXT", "Internal notes about the Acme account and penalty escalation."),
]


def ids(results):
    return [(r["document_id"], r["chunk_text"][:12]) for r in results]


def texts(results):
    return [r["chunk_text"] for r in results]


# ---------- validation ----------

def test_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        QueryDSL(must=["late"], sort="date")


def test_requires_a_positive_clause():
    with pytest.raises(ValidationError):
        QueryDSL(must_not=["refund"])
    with pytest.raises(ValidationError):
        QueryDSL(filename="*.pdf")


@pytest.mark.parametrize("bad", ["the", "", "a", "   "])
def test_rejects_unsearchable_terms(bad):
    with pytest.raises(ValidationError):
        QueryDSL(must=[bad])


def test_multi_word_term_must_be_a_phrase():
    with pytest.raises(ValidationError, match="phrases"):
        QueryDSL(must=["late fee"])


def test_rejects_include_exclude_conflict():
    with pytest.raises(ValidationError):
        QueryDSL(must=["refund"], must_not=["Refund"])
    with pytest.raises(ValidationError):
        QueryDSL(should=["refund"], must_not=["refund"])


@pytest.mark.parametrize("top_k", [0, 51, -1])
def test_top_k_bounds(top_k):
    with pytest.raises(ValidationError):
        QueryDSL(must=["late"], top_k=top_k)


def test_normalizes_to_canonical_form():
    dsl = QueryDSL(must=["Late", "late", "FEE"], should=["fee", "Penalty"], phrases=["  Net   30 "])
    assert dsl.must == ["late", "fee"]
    assert dsl.should == ["penalty"]  # duplicate of a must term dropped
    assert dsl.phrases == ["net 30"]


def test_limits_list_sizes():
    with pytest.raises(ValidationError):
        QueryDSL(must=[f"term{i}" for i in range(21)])


# ---------- execution ----------

def test_must_is_and():
    res = execute(QueryDSL(must=["late", "fee"]), ROWS)
    assert len(res) == 3
    assert all({"late", "fee"} <= set(r["matched_terms"]) for r in res)


def test_must_not_excludes():
    res = execute(QueryDSL(must=["late"], must_not=["refund"]), ROWS)
    assert all("refund" not in t.lower() for t in texts(res))
    assert len(res) == 2


def test_should_only_affects_ranking_not_membership():
    base = execute(QueryDSL(must=["late"]), ROWS)
    boosted = execute(QueryDSL(must=["late"], should=["penalty"]), ROWS)
    assert sorted(texts(base)) == sorted(texts(boosted))
    assert "Globex" in boosted[0]["chunk_text"]


def test_should_alone_returns_any_match():
    res = execute(QueryDSL(should=["penalty"]), ROWS)
    assert len(res) == 2


def test_phrase_is_exact_and_whitespace_insensitive():
    res = execute(QueryDSL(phrases=["net 30"]), ROWS)
    assert len(res) == 1 and "Net 30" in res[0]["chunk_text"]
    # "net 3" must not match inside "net 30"
    assert execute(QueryDSL(phrases=["net 3"]), ROWS) == []


def test_phrase_word_order_matters():
    assert execute(QueryDSL(phrases=["fee late"]), ROWS) == []


def test_filename_glob_is_case_insensitive():
    res = execute(QueryDSL(should=["acme", "penalty"], filename="acme*"), ROWS)
    assert {r["filename"] for r in res} == {"acme_invoice_march.pdf", "Acme_Notes.TXT"}
    res = execute(QueryDSL(should=["late"], filename="*.txt"), ROWS)
    assert {r["filename"] for r in res} == {"globex_contract.txt"}


def test_top_k_truncates_in_score_order():
    res = execute(QueryDSL(should=["late", "fee", "acme"], top_k=2), ROWS)
    assert len(res) == 2
    assert res[0]["score"] >= res[1]["score"]


def test_combined_query():
    dsl = QueryDSL(must=["fee"], must_not=["refund"], phrases=["net 30"], filename="acme*")
    res = execute(dsl, ROWS)
    assert len(res) == 1
    assert res[0]["filename"] == "acme_invoice_march.pdf"


def test_no_rows_and_no_hits():
    assert execute(QueryDSL(must=["late"]), []) == []
    assert execute(QueryDSL(must=["nonexistentterm"]), ROWS) == []


def test_deterministic():
    dsl = QueryDSL(should=["late", "fee", "penalty"], top_k=10)
    assert execute(dsl, ROWS) == execute(dsl, ROWS)
