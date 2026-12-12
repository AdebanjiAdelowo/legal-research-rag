"""RQ2 control: is the legal encoder's gain explained by opinions it was trained on?

The legal encoder was fine-tuned on a small public set of passages from U.S. court
opinions. If the corpus contains those opinions, part of the encoder's advantage over
its general parent could be exposure and not domain adaptation. Both encoders share
everything that came before the fine-tune, so the fine-tuning set is the only exposure
that differs between them.

A training passage is matched to an opinion by the share of its distinct eight-word
sequences that occur in the opinion. At ``THRESHOLD`` and above the passage is taken to
come from that opinion. ``SENSITIVE`` is a far looser setting, which also catches an
opinion that merely shares a long quotation with a training passage. The query side is
checked the same way, since the quoting opinion may have been in the set as well.

The comparison is then recomputed, from the saved per-query values, on the queries
with no exposure on either side. Nothing is encoded or retrieved again.

Training text is read from ``data/raw/encoder_training/`` and is never written out: the
dataset card declares no licence. Only counts and case identifiers are recorded.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from legalrag.data.dedup import _WORD, normalised_text
from legalrag.experiments.common import adjust, aggregate, compare
from legalrag.provenance import run_record, write_result

DATASET = "freelawproject/opinions-synthetic-query-512"
REVISION = "80c86c7bc48be0958497bcd8830145cf1f6bde1a"
FILES = {
    "train": "c057ee1b1851288e1cf55df215f2daedbc54ba29d7bbaa2a2ce751097404f049",
    "dev": "afc05b07e56e944ab0b1b4f0ffc958d806392883309ad5b7d5ab173046dbeaad",
}
DOC_PREFIX = "search_document: "
SHINGLE = 8
THRESHOLD = 0.5
SENSITIVE = 0.1
METRICS = ("ndcg@10", "recall@10", "recall@100", "passage_hit@10")
PER_QUERY = "encoders/encoders_modernbert-general_vs_modernbert-legal_per_query.json"


def shingles(text: str, size: int = SHINGLE) -> set[str]:
    """Distinct runs of ``size`` normalised words. A shorter text gives none."""
    words = _WORD.findall(text.lower())
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


class PassageMatcher:
    """Finds which of a fixed set of passages are contained in a text."""

    def __init__(self, passages: list[str]):
        self.sizes = []
        self._owners: dict[str, list[int]] = defaultdict(list)
        for i, passage in enumerate(passages):
            grams = shingles(passage)
            self.sizes.append(len(grams))
            for g in grams:
                self._owners[g].append(i)

    def _shared(self, text: str) -> tuple[Counter, int]:
        grams = shingles(text)
        return Counter(i for g in grams for i in self._owners.get(g, ())), len(grams)

    def best(self, text: str) -> float:
        """Largest share of any one passage's shingles that occurs in ``text``."""
        shared, _ = self._shared(text)
        return max((n / self.sizes[i] for i, n in shared.items()), default=0.0)

    def best_coverage(self, text: str) -> float:
        """Largest share of ``text``'s own shingles that occurs in one passage."""
        shared, size = self._shared(text)
        return max((n / size for n in shared.values()), default=0.0)


def opinion_text(anchor: str) -> str:
    """Opinion text of a training row. ``anchor`` holds it, with the model's document
    prefix; ``positive`` and ``negative`` hold generated questions."""
    if not anchor.startswith(DOC_PREFIX):
        raise ValueError(f"expected a passage starting with {DOC_PREFIX!r}, got {anchor[:40]!r}")
    return anchor.removeprefix(DOC_PREFIX)


def load_training_passages(raw: Path) -> dict[str, dict]:
    """Passages and source opinion ids per split, checked against pinned hashes."""
    import pyarrow.parquet as pq

    from legalrag.data.fetch import sha256_file

    out = {}
    for split, expected in FILES.items():
        path = raw / "encoder_training" / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; download data/{split}-00000-of-00001.parquet of "
                f"{DATASET} at revision {REVISION}"
            )
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(f"{path} has SHA-256 {digest}, expected {expected}")
        table = pq.read_table(path, columns=["chunk_id", "anchor"]).to_pydict()
        out[split] = {
            "passages": [opinion_text(t) for t in table["anchor"]],
            "opinions": len({c.rsplit("_", 1)[0] for c in table["chunk_id"]}),
        }
    return out


def split_by_exposure(case_score: dict[str, float], query_score: dict[str, float], queries, t):
    """For each query, whether its quoted case or its own text reaches ``t``."""
    return [
        query_score[q.query_id] >= t or any(case_score[c] >= t for c in q.gold_cases)
        for q in queries
    ]


def compare_subset(systems: dict, keep: list[bool], general: str, legal: str) -> dict:
    def subset(name: str) -> dict[str, list[float]]:
        return {
            m: [
                float("nan") if v is None else v
                for v, k in zip(systems[name][m], keep, strict=True)
                if k
            ]
            for m in METRICS
        }

    out: dict = {"n": sum(keep), "systems": {}, "comparisons": {}}
    if not out["n"]:
        return out
    for kind in ("dense", "hybrid"):
        g, lg = subset(f"{kind}-{general}"), subset(f"{kind}-{legal}")
        out["systems"][f"{kind}-{general}"] = aggregate(g)
        out["systems"][f"{kind}-{legal}"] = aggregate(lg)
        out["comparisons"][kind] = adjust(
            {f"legal minus general [{m}]": compare(lg, g, m) for m in METRICS}
        )
    return out


def run(general: str = "modernbert-general", legal: str = "modernbert-legal"):
    from legalrag.data.build import load_corpus, load_manifest, load_queries
    from legalrag.paths import Paths

    paths = Paths.default()
    version = load_manifest(paths)["corpus_version"]
    saved = json.loads((paths.results / PER_QUERY).read_text())
    if saved["corpus_version"] != version:
        raise ValueError(f"per-query values are for {saved['corpus_version']}, not {version}")
    queries = load_queries(paths, "test")
    if [q.query_id for q in queries] != saved["query_ids"]:
        raise ValueError("the test queries are not those of the saved encoder comparison")

    training = load_training_passages(paths.raw)
    matcher = PassageMatcher([p for s in training.values() for p in s["passages"]])
    cases = load_corpus(paths)
    case_score = {cid: matcher.best(normalised_text(c)) for cid, c in cases.items()}
    query_score = {q.query_id: matcher.best_coverage(q.text) for q in queries}

    gold = {c for q in queries for c in q.gold_cases}
    levels = {}
    for name, t in (("threshold", THRESHOLD), ("sensitive", SENSITIVE)):
        exposed = split_by_exposure(case_score, query_score, queries, t)
        levels[name] = {
            "minimum_shared": t,
            "corpus_opinions_exposed": sum(s >= t for s in case_score.values()),
            "quoted_cases_exposed": sum(case_score[c] >= t for c in gold),
            "query_texts_exposed": sum(s >= t for s in query_score.values()),
            "unexposed_queries": compare_subset(
                saved["systems"], [not e for e in exposed], general, legal
            ),
            "exposed_queries_n": sum(exposed),
        }
    ranked = sorted(case_score.items(), key=lambda kv: -kv[1])
    result = run_record(
        {
            "experiment": "exposure",
            "dataset": DATASET,
            "dataset_revision": REVISION,
            "shingle_words": SHINGLE,
            "per_query_source": PER_QUERY,
            "per_query_commit": saved["git"]["commit"],
        },
        version,
        training_set={
            s: {"passages": len(v["passages"]), "opinions": v["opinions"]}
            for s, v in training.items()
        },
        corpus_opinions=len(cases),
        quoted_cases=len(gold),
        all_queries=compare_subset(saved["systems"], [True] * len(queries), general, legal),
        exposure=levels,
        exposed_opinions=[
            {"case_id": c, "shared": round(s, 3)} for c, s in ranked if s >= THRESHOLD
        ],
    )
    write_result(paths.results / "encoders" / "training_exposure.json", result)
    return result
