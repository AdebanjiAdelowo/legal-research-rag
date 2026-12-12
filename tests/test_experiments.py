"""The experiment harness on the synthetic corpus: no data, model or network."""

import numpy as np

from legalrag import demo
from legalrag.experiments.common import Bench, adjust, aggregate, compare
from legalrag.index.bm25 import BM25Index
from legalrag.paths import Paths


def make_bench(tmp_path) -> Bench:
    store = demo.store()
    return Bench(Paths(tmp_path), store, BM25Index.build(store.texts))


def test_cached_run_equals_fresh_run_and_shares_two_buffers(tmp_path):
    bench = make_bench(tmp_path)
    queries = demo.queries()
    texts, masks = [q.text for q in queries], bench.masks(queries)
    fresh = bench.first_stage("bm25", texts, masks, depth=10)
    cached = bench.first_stage("bm25", texts, masks, depth=10)
    for a, b in zip(fresh.rankings, cached.rankings, strict=True):
        assert a.idx.tolist() == b.idx.tolist() and np.allclose(a.scores, b.scores)
    # Regression: every cached ranking must be a view of one loaded array, not of
    # its own copy of the whole file.
    assert len({id(r.idx.base) for r in cached.rankings}) == 1
    assert len({id(r.scores.base) for r in cached.rankings}) == 1


def test_cache_key_separates_filters(tmp_path):
    bench = make_bench(tmp_path)
    q = demo.queries()[4:5]  # answered by a 2009 case
    text = [q[0].text]
    late = bench.first_stage("bm25", text, bench.masks(q), "as_of", depth=5)
    early = bench.first_stage(
        "bm25", text, [bench.store.mask(before="2005-01-01")], "early", depth=5
    )
    assert late.rankings[0].idx.tolist() != early.rankings[0].idx.tolist()


def test_evaluate_and_compare(tmp_path):
    bench = make_bench(tmp_path)
    queries = demo.queries()
    run = bench.first_stage("bm25", [q.text for q in queries], bench.masks(queries), depth=10)
    per_query = bench.evaluate(run, queries)
    summary = aggregate(per_query)
    assert summary["recall@1"]["mean"] == 1.0 and summary["recall@1"]["n"] == len(queries)
    assert summary["passage_hit@5"]["mean"] == 1.0
    worse = {k: [0.0] * len(v) for k, v in per_query.items()}
    cmp = adjust({"a vs b": compare(per_query, worse, "recall@1")})
    assert cmp["a vs b"]["diff"] == 1.0 and "p_holm" in cmp["a vs b"]


def test_negation_and_planted_corruptions(tmp_path):
    import random

    from legalrag.experiments import citations as C
    from legalrag.rag.evidence import select_evidence
    from legalrag.rag.generate import ExtractiveGenerator
    from legalrag.retrieval.core import top_k
    from legalrag.verify.verifier import CitationIndex, CitationVerifier

    assert C.negate("The sequence is mandatory.") == "The sequence is not mandatory."
    assert C.negate("Courts decide.") is None

    bench = make_bench(tmp_path)
    q = demo.queries()[4]
    ranking = top_k(bench.bm25.score(q.text), 20, bench.store.mask(before=q.date))
    evidence = select_evidence(ranking, bench.store, k=5, per_case=2)
    _, statements, _ = ExtractiveGenerator().generate(q.text, evidence)
    clean = next(s for s in statements if s.citations)
    verifier = CitationVerifier(CitationIndex(bench.store.cases))
    assert verifier.check_statements([clean], evidence)[0].status == "verified"
    rng = random.Random(0)
    for kind in C.LOOKUP:
        bad = C.corrupt(kind, clean, evidence, bench, rng)
        if bad is None:
            continue
        check = verifier.check_statements([bad], evidence)[0]
        assert C._detected(kind, check), kind
        assert check.status != "verified", kind


def test_judge_pairs_and_calibration():
    from legalrag.experiments import judge as J
    from legalrag.verify.judges import Judgment

    verdicts = {
        "supported": [Judgment("", 0.9), Judgment("", 0.8), Judgment("", 0.4)],
        "other_case": [Judgment("", 0.1), Judgment("", 0.2), Judgment("", 0.3)],
        "same_case": [Judgment("", 0.1), Judgment("", 0.35), Judgment("", 0.2)],
        "negated": [Judgment("", 0.6), Judgment("", 0.2), Judgment("", 0.1)],
    }
    at_half = J._rates(verdicts, 0.5)
    assert at_half["recall_on_supported"] == round(2 / 3, 4)
    assert at_half["accept_rate"]["negated"]["accepted"] == round(1 / 3, 4)
    assert at_half["accuracy"] == round(10 / 12, 4)
    t = J._calibrate(verdicts)
    assert J._rates(verdicts, t)["accuracy"] >= at_half["accuracy"]


def test_error_analysis_buckets():
    from legalrag.experiments.analysis import _bucket, _table

    labels = ["<3k", "3k-7k", "7k-15k", ">=15k"]
    assert [_bucket(v, [3000, 7000, 15000], labels) for v in (10, 3000, 14999, 20000)] == labels
    out = _table({"a": [1.0, 0.0, 1.0, 1.0], "b": []})
    assert out["a"]["n"] == 4 and out["a"]["recall@10"] == 0.75 and "b" not in out


class _HashEncoder:
    """Deterministic stand-in for a sentence encoder: hashed bag of words."""

    def __init__(self, spec, dim=64, drop=()):
        self.spec, self.dim, self.drop = spec, dim, set(drop)

    def _vec(self, text):
        import hashlib

        from legalrag.index.bm25 import tokenize

        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            if tok not in self.drop:
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v / (np.linalg.norm(v) or 1.0)

    def encode_queries(self, texts, batch_size=64):
        return np.stack([self._vec(self.spec.query_prefix + t) for t in texts])

    def encode_docs(self, texts, batch_size=64, progress=False):
        return np.stack([self._vec(self.spec.doc_prefix + t) for t in texts])


def _encoder_bench(tmp_path, build_overrides=None):
    import json

    from legalrag.index import store as S
    from legalrag.index.dense import DenseIndex, EncoderSpec

    bench = make_bench(tmp_path)
    build = {
        "max_tokens": 512,
        "precision": "float32",
        "batch_size": 8,
        "stored_dtype": "float16",
        "normalised": True,
        "device": "cpu",
        "encode_seconds": 1.0,
        "docs_per_second": 19.0,
        "tokens": {"passages_truncated": 0},
        "peak_gpu_memory": None,
    }
    for key, drop in (("fake-general", ("immunity", "injunction")), ("fake-legal", ())):
        spec = EncoderSpec(key, f"test/{key}", "0" * 40, key.split("-")[1], "q: ", "d: ")
        enc = _HashEncoder(spec, drop=drop)
        index = DenseIndex(enc.encode_docs(bench.store.texts).astype(np.float16), spec, enc)
        meta = {
            "corpus_version": bench.store.corpus_version,
            "scheme": bench.store.scheme,
            "chunks": len(bench.store),
            "build": {**build, **(build_overrides or {}).get(key, {})},
        }
        index.save(S.index_dir(bench.paths, bench.store, f"dense-{key}"), meta)
        bench._dense[key] = index
    return bench, json


def test_encoder_comparison_reports_everything_under_identical_conditions(tmp_path):
    from legalrag.experiments.encoders import COMPARED, compare_encoders

    bench, _ = _encoder_bench(tmp_path)
    queries = demo.queries()
    out = compare_encoders(bench, queries, queries, "fake-general", "fake-legal", latency_queries=3)
    cond = out["identical_conditions"]
    assert (
        cond["chunks"] == len(bench.store) and cond["max_tokens"] == 512 and cond["prefixes_equal"]
    )
    assert (
        cond["dev_queries"]["sha256"] == cond["test_queries"]["sha256"]
    )  # same list passed twice here
    assert set(out["systems"]) == {
        "bm25",
        "dense-fake-general",
        "dense-fake-legal",
        "hybrid-fake-general",
        "hybrid-fake-legal",
    }
    for name in out["systems"]:
        assert {"recall@10", "recall@100", "mrr@10", "ndcg@10"} <= set(out["systems"][name])
    for kind in ("dense", "hybrid"):
        assert set(out["comparisons"][kind]) == {f"legal minus general [{m}]" for m in COMPARED}
        assert all("p_holm" in c and "ci_low" in c for c in out["comparisons"][kind].values())
    for key in ("fake-general", "fake-legal"):
        e = out["encoders"][key]
        assert e["spec"]["revision"] == "0" * 40 and e["index_build"]["encode_seconds"] == 1.0
        assert e["storage"]["dimension"] == 64 and e["storage"]["disk_mb"] >= 0
        assert e["latency"]["query_encoding"]["mean_ms"] >= 0 and e["latency"]["queries"] == 3
        assert 0.1 <= out["tuned_on_dev"][key]["alpha_bm25"] <= 0.9
    pq = out["per_query"]
    assert pq["query_ids"] == [q.query_id for q in queries]
    assert all(len(v["ndcg@10"]) == len(queries) for v in pq["systems"].values())
    assert "text" not in str(pq)[:200] and all(isinstance(i, str) for i in pq["query_ids"])
    summary = out["per_query_differences"]["dense"]["ndcg@10"]
    assert summary["legal_better"] + summary["tied"] + summary["general_better"] == summary["n"]
    # The stand-in "general" encoder cannot see two legal terms, so it must not win.
    d = out["comparisons"]["dense"]["legal minus general [recall@10]"]["diff"]
    assert d >= 0


def test_encoder_comparison_refuses_unequal_conditions(tmp_path):
    import pytest

    from legalrag.experiments.encoders import check_identical_conditions, compare_encoders

    bench, _ = _encoder_bench(tmp_path, {"fake-legal": {"max_tokens": 256}})
    with pytest.raises(ValueError, match="max_tokens"):
        compare_encoders(bench, demo.queries(), demo.queries(), "fake-general", "fake-legal", 2)
    base = {"corpus_version": "a", "scheme": "s", "chunks": 5, "build": {}}
    with pytest.raises(ValueError, match="not the same passages"):
        check_identical_conditions({"x": base, "y": {**base, "chunks": 4}})


def test_fingerprint_detects_any_change():
    from legalrag.data.build import chunk_fingerprint, fingerprint_differences, query_fingerprint

    queries = demo.queries()
    base = query_fingerprint(queries)
    assert base == query_fingerprint(demo.queries())
    import copy

    changed = copy.deepcopy(queries)
    changed[0].gold_cases = ["cap:9002"]
    assert query_fingerprint(changed) != base
    assert query_fingerprint(queries[:-1]) != base
    chunks = demo.chunks()
    assert chunk_fingerprint(chunks) != chunk_fingerprint(chunks[:-1])
    expected = {"corpus_version": "x", "chunks": {"s": {"count": 3, "sha256": "aa"}}}
    assert fingerprint_differences(expected, expected) == []
    diffs = fingerprint_differences(
        {"corpus_version": "x", "chunks": {"s": {"count": 2, "sha256": "aa"}}}, expected
    )
    assert diffs == ["chunks.s.count: got 2, expected 3"]
    assert fingerprint_differences({"corpus_version": "x"}, expected)[0].startswith(
        "chunks: missing"
    )


def test_difference_summary_counts_and_spread():
    from legalrag.experiments.encoders import difference_summary

    d = difference_summary([1.0, 0.5, 0.0, 0.2, float("nan")], [0.0, 0.5, 1.0, 0.1, 0.3])
    assert (d["n"], d["legal_better"], d["tied"], d["general_better"]) == (4, 2, 1, 1)
    assert d["mean"] == 0.025 and d["quantiles"]["p50"] == 0.05
    assert difference_summary([], []) == {"n": 0}


def test_gold_evidence_uses_same_eligible_queries_for_both_conditions(tmp_path, monkeypatch):
    from dataclasses import replace

    from legalrag.experiments import rag

    bench = make_bench(tmp_path)
    query = demo.queries()[4]
    eligible = replace(query, text=demo.queries()[0].text)
    ineligible = replace(query, query_id="too-early", date="1700-01-01")
    monkeypatch.setattr(Bench, "load", lambda: bench)
    monkeypatch.setattr(Bench, "queries", lambda *_: [eligible, ineligible])
    result = rag.run(gold_evidence=1, evidence_k=1, filter_judge="lexical")
    assert result["config"]["n_selected"] == 2
    assert result["config"]["n_queries"] == 1
    assert set(result["conditions"]) == {"normal", "gold_supplied"}
    normal = result["conditions"]["normal"]["verification_off"]
    supplied = result["conditions"]["gold_supplied"]["verification_off"]
    assert normal["answers"] == supplied["answers"] == 1
    assert normal["gold_passage_in_evidence"]["value"] == 0.0
    assert supplied["gold_passage_in_evidence"]["value"] == 1.0


def test_hybrid_retrieve_matches_direct_fusion_and_needs_alpha(tmp_path):
    import pytest

    from legalrag.experiments.common import FUSION_DEPTH, fusion_weight, parse_retriever
    from legalrag.retrieval.core import score_fusion

    bench, _ = _encoder_bench(tmp_path)
    queries = demo.queries()
    texts, masks = [q.text for q in queries], bench.masks(queries)
    lexical = bench.retrieve("bm25", texts, masks)
    dense = bench.retrieve("dense-fake-legal", texts, masks)
    hybrid = bench.retrieve("hybrid-fake-legal", texts, masks, alpha=0.7)
    for a, b, h in zip(lexical.rankings, dense.rankings, hybrid.rankings, strict=True):
        direct = score_fusion(a.head(FUSION_DEPTH), b.head(FUSION_DEPTH), 0.7)
        assert h.idx.tolist() == direct.idx.tolist()
    # The as-of filter holds for every retriever.
    for run in (lexical, dense, hybrid):
        for q, r in zip(queries, run.rankings, strict=True):
            assert all(bench.store.case_of(int(i)).decision_date < q.date for i in r.idx)
    with pytest.raises(ValueError, match="alpha"):
        bench.retrieve("hybrid-fake-legal", texts, masks)
    with pytest.raises(ValueError, match="alpha"):
        fusion_weight("hybrid-x", None)
    assert fusion_weight("hybrid-x", "0.7") == 0.7 and fusion_weight("bm25", None) is None
    assert parse_retriever("dense-bge-small") == ("dense", "bge-small")
    for bad in ("dense", "colbert-x", "hybrid-"):
        with pytest.raises(ValueError, match="unknown retriever"):
            parse_retriever(bad)


def test_retriever_option_reaches_all_four_experiments(tmp_path, monkeypatch):
    import json

    from legalrag.experiments import chunking, decomposition, jurisdiction, temporal

    bench, _ = _encoder_bench(tmp_path)
    monkeypatch.setattr(Bench, "load", lambda *_: bench)
    monkeypatch.setattr(Bench, "queries", lambda *_: demo.queries())
    folders = {
        chunking: "chunking",
        decomposition: "decomposition",
        temporal: "robustness",
        jurisdiction: "robustness",
    }
    for retriever in ("bm25", "dense-fake-legal", "hybrid-fake-legal"):
        for module, folder in folders.items():
            name = module.__name__.rsplit(".", 1)[1]
            extra = {} if module is chunking else {"alpha": "0.7"}
            module.run(retriever=retriever, **extra)
            saved = json.loads(
                (bench.paths.results / folder / f"{name}_{retriever}.json").read_text()
            )
            config = saved["config"]
            assert config["retriever"] == retriever
            if module is chunking:
                info = saved["schemes"]["section220"]
                assert ("bm25" in info) == (retriever != "dense-fake-legal")
                assert ("fusion" in info) == retriever.startswith("hybrid")
                continue
            assert ("bm25" in config) == (retriever != "dense-fake-legal")
            assert ("encoder" in config) == (retriever != "bm25")
            assert ("hybrid_fusion" in config) == retriever.startswith("hybrid")
            if module is jurisdiction:
                signal = "auroc_top1_score_matched_vs_mismatched" in saved["wrong_circuit"]
                assert signal == (not retriever.startswith("hybrid"))


def test_exposure_matching_finds_copied_passages_only():
    import pytest

    from legalrag.data.dedup import normalised_text
    from legalrag.experiments.exposure import (
        PassageMatcher,
        opinion_text,
        shingles,
        split_by_exposure,
    )

    cases = list(demo.store().cases.values())
    source = normalised_text(cases[0]).split()
    passage = " ".join(source[:60])
    noisy = passage.split()
    noisy[30] = "ocrerror"  # one damaged word breaks at most eight shingles
    matcher = PassageMatcher([" ".join(noisy).upper() + "."])
    scores = [matcher.best(normalised_text(c)) for c in cases]
    assert scores[0] > 0.8 and max(scores[1:]) < 0.1
    assert matcher.best_coverage(" ".join(source[:25])) == 1.0
    assert shingles("too short to count") == set() and matcher.best("") == 0.0

    assert opinion_text("search_document: The court held.") == "The court held."
    with pytest.raises(ValueError, match="search_document"):
        opinion_text("search_query: What did the court hold?")

    queries = demo.queries()
    none = {c.case_id: 0.0 for c in cases}
    clean = {q.query_id: 0.0 for q in queries}
    by_case = split_by_exposure({**none, queries[0].gold_cases[0]: 0.9}, clean, queries, 0.5)
    assert by_case[0] and sum(by_case) < len(queries)
    by_text = split_by_exposure(none, {**clean, queries[1].query_id: 0.6}, queries, 0.5)
    assert by_text == [i == 1 for i in range(len(queries))]


def test_exposure_comparison_drops_exposed_queries():
    from legalrag.experiments.exposure import METRICS, compare_subset

    values = {"dense-g": [0.0, 0.0, 1.0], "dense-l": [1.0, 0.0, 1.0]}
    systems = {k: {m: v for m in METRICS} for k, v in values.items()}
    systems |= {k.replace("dense", "hybrid"): v for k, v in systems.items()}
    key = "legal minus general [ndcg@10]"
    assert compare_subset(systems, [True] * 3, "g", "l")["comparisons"]["dense"][key]["diff"] > 0
    kept = compare_subset(systems, [False, True, True], "g", "l")
    assert kept["n"] == 2 and kept["comparisons"]["dense"][key]["diff"] == 0.0
    assert compare_subset(systems, [False] * 3, "g", "l") == {
        "n": 0,
        "systems": {},
        "comparisons": {},
    }
