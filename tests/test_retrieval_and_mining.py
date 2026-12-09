from adagent.harness.metrics import ndcg_at_k, precision_at_k, recall_at_k
from adagent.index.bm25 import BM25Index
from adagent.index.store import SearchFilters
from adagent.mining.dedup import near_duplicate_groups
from adagent.mining.safety import deep_check, fast_check
from adagent.text import hamming, simhash, tokenize


def test_bm25_prefers_exact_terms():
    docs = [tokenize(t) for t in ["serum honest review glowing skin", "tent setup tutorial", "serum unboxing"]]
    idx = BM25Index().build(docs)
    s = idx.scores(tokenize("serum review"))
    assert s.argmax() == 0 and s[1] == 0


def test_hybrid_search_respects_filters(store):
    hits, n = store.search("serum honest review", SearchFilters(product="serum", regions=["US"]), top_k=10)
    assert hits and n >= len(hits)
    for h in hits:
        it = store.by_id[h.id]
        assert it["tags"]["product"] == "serum" and it["creator"]["region"] == "US"
        assert it["safety"]["tier"] in ("none", "low")      # default max_risk="low"


def test_retrieval_modes_differ(store):
    f = SearchFilters(category="tech")
    bm = [h.id for h in store.search("mechanical keyboard asmr", f, 10, mode="bm25")[0]]
    vec = [h.id for h in store.search("mechanical keyboard asmr", f, 10, mode="vector")[0]]
    assert bm and vec and bm != vec


def test_simhash_detects_reposts(store):
    # 真实链路里比较的是 ASR 转写 + 关键帧描述（几十到上百个 token），短文本上 SimHash 本来就更敏感
    it, other = store.items[0], store.items[1]
    doc = it["transcript"] + " " + " ".join(it["frames"])
    edited = doc.replace(".", " .", 1) + " #repost"
    unrelated = other["transcript"] + " " + " ".join(other["frames"])
    assert hamming(simhash(doc), simhash(edited)) < hamming(simhash(doc), simhash(unrelated))
    groups = near_duplicate_groups({"x": doc, "y": doc, "z": unrelated})
    assert [sorted(g) for g in groups] == [["x", "y"]]


def test_safety_cascade_deep_sees_overlays():
    frames = ["text overlay: 'CURES ACNE IN 3 DAYS'"]
    assert fast_check("my routine", "love this serum")["tier"] == "none"
    assert deep_check("my routine", "love this serum", frames)["issues"] == ["medical_claim"]


def test_metrics_on_toy_ranking():
    grades = {"a": 2, "b": 1, "c": 0, "d": 2}
    assert precision_at_k(["a", "b", "c"], grades, 3) == 2 / 3
    assert recall_at_k(["a", "c"], grades, 2) == 0.5
    assert abs(ndcg_at_k(["a", "d", "b"], grades, 3) - 1.0) < 1e-9
    assert ndcg_at_k(["c", "b", "a"], grades, 3) < 0.8
