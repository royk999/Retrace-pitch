"""Generate the Retrace toy attribution dataset (v3: real facts + paraphrases) from areas.json.

Design (see corpora/toy_facts/README.md):
- 30 topic areas x 3 fictional expert authors. Each expert owns 5 real entities with 3 facts each.
- Every fact is stated in exactly one statement document (1-3 sentences, written by the entity's
  expert). Facts were written and web-checked by LLM agents; each records its source.
- Entities are split in half per area. "train" entities also get a question-answer document per
  fact (so the model learns the question format); queries are asked only about "test" entities,
  following the mixed-training setup of Physics of LM Part 3.1.
- Each queried fact gets two queries: a cloze prompt (the statement up to the answer) and a question.
  Answers may be several tokens long.
- Knowledge augmentation (v3, Physics of LM Part 3.1): each entity draws k ~ Uniform{1..max_copies}.
  Its facts are told k times, once in the original wording and k-1 times in paraphrases from
  paraphrases/, every copy regrouped into new documents with the sentences reshuffled.
  Train entities get k question wordings per fact as well. --max-copies 1 reproduces v2.
- v4 adds two things, each from its own random stream so the real part stays exactly v3:
  - --fictional-areas: a fictional twin of every real entity (generate/fictional/, built by
    make_fictional.py), with 90 fictional authors of its own, the same structure, and 100 more query facts.
    Each twin takes its real entity's QA split and copies k; which paraphrases are drawn, how sentences are
    grouped into documents, and which facts are queried come from the fictional stream.
  - --val: a validation query set shaped like the test set (same count per area and subset, one fact per
    unused test entity, copies k matched as closely as possible), written to <ver>/queries/val.jsonl.

Usage:
    python corpora/toy_facts/generate/make_dataset.py --out corpora/toy_facts/data/v4 --seed 0 \\
        --fictional-areas corpora/toy_facts/generate/fictional/areas.json --val
    python corpora/toy_facts/generate/make_dataset.py --out corpora/toy_facts/data/v3 --seed 0
    python corpora/toy_facts/generate/make_dataset.py --out corpora/toy_facts/data/v2 --seed 0 --max-copies 1
Queries go to corpora/toy_facts/<ver>/queries/queries.jsonl (override with --queries-out).
"""
import argparse
import hashlib
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root, so `common` and `corpora` import

from common.text import tokenize  # noqa: E402
from corpora.toy_facts.generate.spec import (cloze_prompt, load_areas, load_paraphrases, queries_path,  # noqa: E402
                                             validate_areas, validate_paraphrases)


def partition(items, rng, max_tokens):
    """Split an entity's (fact, sentence) pairs into 1-3 documents, keeping each within max_tokens."""
    items = items[:]
    rng.shuffle(items)
    n_docs = rng.choice([1, 2, 3])
    if n_docs == 1:
        groups = [items]
    elif n_docs == 2:
        cut = rng.choice([1, 2])
        groups = [items[:cut], items[cut:]]
    else:
        groups = [[f] for f in items]
    out = []
    for g in groups:
        if sum(len(tokenize(s)) for _, s in g) > max_tokens:
            out.extend([item] for item in g)
        else:
            out.append(g)
    return out


def make_part(areas, pool, args, rng, copy_rng, offsets, twins=None):
    """Authors, entities, facts and test-query facts of one subset (real or fictional).
    `offsets` = how many authors, entities and facts earlier subsets used, so IDs continue.
    `twins` (fictional subset): {area_id: the real part's entities of that area, in order}; each fictional
    entity then takes its real twin's QA split and copies k instead of drawing them."""
    n_authors0, n_entities0, n_facts0 = offsets
    authors, entities, facts = [], [], []
    for a in areas:
        area_entities = []
        for ex in a["experts"]:
            author = {"author_id": f"a{n_authors0 + len(authors):03d}", "name": ex["name"],
                      "specialty": ex["specialty"], "area_id": a["area_id"]}
            authors.append(author)
            for e in ex["entities"]:
                area_entities.append({"entity_id": None, "name": e["name"], "area_id": a["area_id"],
                                      "author_id": author["author_id"], "facts": e["facts"]})
        # A fraction of each area's entities get QA training documents; the rest can be queried.
        if twins is None:
            order = list(range(len(area_entities)))
            rng.shuffle(order)
            train = set(order[: int(len(order) * args.qa_fraction)])
        for i, e in enumerate(area_entities):
            e["entity_id"] = f"e{n_entities0 + len(entities):03d}"
            if twins is None:
                e["qa_split"] = "train" if i in train else "test"
                e["n_copies"] = copy_rng.randint(1, args.max_copies)
            else:
                twin = twins[a["area_id"]][i]
                src = e["facts"][0]["source"]  # "fictional twin of <area_id>/<real name>/<relation_id>"
                if src.rsplit("/", 1)[0] != f"fictional twin of {a['area_id']}/{twin['name']}":
                    raise SystemExit(f"{e['name']}: expected the twin of {twin['name']}, source says {src!r}")
                e["qa_split"], e["n_copies"] = twin["qa_split"], twin["n_copies"]
            for f in e.pop("facts"):
                p = pool.get(a["area_id"], {}).get(e["name"], {}).get(f["relation_id"], {})
                facts.append({
                    "fact_id": f"f{n_facts0 + len(facts):04d}", "entity_id": e["entity_id"], "entity": e["name"],
                    "area_id": a["area_id"], "relation_id": f["relation_id"], "answer": f["answer"].strip(),
                    "statement": f["statement"], "question": f["question"], "source": f["source"],
                    "author_id": e["author_id"], "qa_split": e["qa_split"], "is_query": False,
                    "n_copies": e["n_copies"],
                    # Wordings used, original first; copy j of the entity uses wording j.
                    "statements": [f["statement"]] + copy_rng.sample(p.get("statements", []), e["n_copies"] - 1),
                    "questions": [f["question"]] + copy_rng.sample(p.get("questions", []), e["n_copies"] - 1),
                    "statement_doc_ids": [], "qa_doc_ids": [],
                })
            entities.append(e)
    by_entity = {}
    for f in facts:
        by_entity.setdefault(f["entity_id"], []).append(f)

    # Query facts: spread evenly over areas, one per test entity, relations balanced.
    n_areas = len(areas)
    per_area = [args.n_query_facts // n_areas] * n_areas
    for i in rng.sample(range(n_areas), args.n_query_facts % n_areas):
        per_area[i] += 1
    query_facts = []
    for a, k in zip(areas, per_area):
        test_ents = [e for e in entities if e["area_id"] == a["area_id"] and e["qa_split"] == "test"]
        if k > len(test_ents):
            raise SystemExit(f"{a['area_id']}: {k} query facts but only {len(test_ents)} test entities")
        rel_order = rng.sample(range(3), 3)
        for j, e in enumerate(rng.sample(test_ents, k)):
            rid = a["relations"][rel_order[j % 3]]["relation_id"]
            f = next(f for f in by_entity[e["entity_id"]] if f["relation_id"] == rid)
            f["is_query"] = True
            query_facts.append(f)
    return authors, entities, facts, query_facts


def emit_docs(entities, facts, rng, copy_rng, docs, max_doc_tokens, subset=None):
    """Append one subset's documents to `docs`. Documents are emitted entity by entity, so doc_id order
    follows area -> entity (queries sorted the same way give a diagonal in the query x document heatmap)."""
    by_entity = {}
    for f in facts:
        by_entity.setdefault(f["entity_id"], []).append(f)

    def add_doc(text, e, doc_type, group, copy):
        if len(tokenize(text)) > max_doc_tokens:
            raise SystemExit(f"document longer than {max_doc_tokens} tokens: {text!r}")
        docs.append({"doc_id": len(docs), "text": text, "author_id": e["author_id"], "area_id": e["area_id"],
                     "entity_id": e["entity_id"], "doc_type": doc_type, "fact_ids": [f["fact_id"] for f in group],
                     "copy": copy} | ({"subset": subset} if subset else {}))
        return docs[-1]["doc_id"]

    for e in entities:
        efacts = by_entity[e["entity_id"]]
        for j in range(e["n_copies"]):
            # Copy 0 is v2's partition (main stream); later copies regroup and reshuffle the facts.
            groups = partition([(f, f["statements"][j]) for f in efacts], rng if j == 0 else copy_rng, max_doc_tokens)
            for group in groups:
                doc_id = add_doc(" ".join(s for _, s in group), e, "statement", [f for f, _ in group], j)
                for f, _ in group:
                    f["statement_doc_ids"].append(doc_id)
        if e["qa_split"] == "train":
            for f in efacts:
                for j, q in enumerate(f["questions"]):
                    f["qa_doc_ids"].append(add_doc(f"Question: {q} Answer: {f['answer']}.", e, "qa", [f], j))


def select_val(areas, entities, facts, query_facts, rng):
    """Validation facts shaped like the test facts: the same number per area, one per test entity,
    relations rotated the same way, from test entities the test set does not use (so neither set has
    QA documents and they share no entity). Areas with no spare entity choose first; within an area the
    entities are picked to match the test set's distribution of copies k as closely as possible."""
    target = Counter(f["n_copies"] for f in query_facts)
    per_area = Counter(f["area_id"] for f in query_facts)
    used = {f["entity_id"] for f in query_facts}
    spare = {a["area_id"]: [e for e in entities if e["area_id"] == a["area_id"] and e["qa_split"] == "test"
                            and e["entity_id"] not in used] for a in areas}
    order = sorted(rng.sample(areas, len(areas)), key=lambda a: len(spare[a["area_id"]]) - per_area[a["area_id"]])
    have, val = Counter(), []
    for a in order:
        n, cands = per_area[a["area_id"]], spare[a["area_id"]]
        if n > len(cands):
            raise SystemExit(f"{a['area_id']}: {n} validation facts but only {len(cands)} spare test entities")
        combos = list(itertools.combinations(cands, n))
        rng.shuffle(combos)
        over = lambda c: sum(max(0, have[k] + v - target[k]) for k, v in Counter(e["n_copies"] for e in c).items())
        chosen = list(min(combos, key=over))
        rng.shuffle(chosen)
        have.update(e["n_copies"] for e in chosen)
        rel_order = rng.sample(range(3), 3)
        for j, e in enumerate(chosen):
            rid = a["relations"][rel_order[j % 3]]["relation_id"]
            val.append(next(f for f in facts if f["entity_id"] == e["entity_id"] and f["relation_id"] == rid))
    return val


def make_queries(query_facts):
    queries = []
    for f in sorted(query_facts, key=lambda f: f["fact_id"]):
        for form, prompt in (("cloze", cloze_prompt(f)), ("question", f"Question: {f['question']} Answer:")):
            queries.append({
                "query_id": len(queries), "form": form, "prompt": prompt, "answer": f["answer"],
                "answer_n_tokens": len(tokenize(f["answer"])), "fact_id": f["fact_id"],
                "entity_id": f["entity_id"], "entity": f["entity"], "area_id": f["area_id"],
                "relation_id": f["relation_id"], "n_copies": f["n_copies"], "source_doc_ids": f["statement_doc_ids"],
                "source_author_ids": [f["author_id"]] * len(f["statement_doc_ids"]), "fact_source": f["source"],
            } | ({"subset": f["subset"]} if "subset" in f else {}))
    return queries


def build(areas, pool, args, fic_areas=None, fic_pool=None):
    """Real part first, exactly as v3 builds it; then the fictional twins and the validation facts, each
    from its own random stream, so adding them changes nothing in the real part or the test queries."""
    max_doc_tokens = args.context_length - 2  # room for BOS and EOS
    # Paraphrase copies draw from their own stream, so v2's splits, queries and original documents
    # come out the same whatever max_copies is.
    parts = [("real", areas, pool, random.Random(args.seed), random.Random(f"{args.seed}:copies"))]
    if fic_areas:
        parts.append(("fictional", fic_areas, fic_pool, random.Random(f"{args.seed}:fictional"),
                      random.Random(f"{args.seed}:fictional:copies")))
    authors, entities, facts, docs, query_facts, val_facts = [], [], [], [], [], []
    for subset, p_areas, p_pool, rng, copy_rng in parts:
        tag = subset if fic_areas else None  # v2/v3 files carry no subset field
        # Fictional twins share their real entity's QA split and copies k (the real part is built first).
        twins = None
        if subset == "fictional":
            twins = defaultdict(list)
            for e in entities:
                twins[e["area_id"]].append(e)
        p_authors, p_entities, p_facts, p_query = make_part(p_areas, p_pool, args, rng, copy_rng,
                                                            (len(authors), len(entities), len(facts)), twins)
        if tag:
            for row in p_authors + p_entities + p_facts:
                row["subset"] = tag
        emit_docs(p_entities, p_facts, rng, copy_rng, docs, max_doc_tokens, tag)
        if args.val:
            p_val = select_val(p_areas, p_entities, p_facts, p_query, random.Random(f"{args.seed}:val:{subset}"))
            val_ids = {f["fact_id"] for f in p_val}
            for f in p_facts:
                f["is_val"] = f["fact_id"] in val_ids
            val_facts += p_val
        authors += p_authors
        entities += p_entities
        facts += p_facts
        query_facts += p_query
    return authors, entities, facts, docs, make_queries(query_facts), make_queries(val_facts)


def write_jsonl(path, rows):
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--areas", default=str(Path(__file__).with_name("areas.json")))
    p.add_argument("--out", default="corpora/toy_facts/data/v3", help="data directory, corpora/<name>/data/<ver>")
    p.add_argument("--queries-out", help="queries file (default: corpora/<name>/<ver>/queries/queries.jsonl)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-query-facts", type=int, default=100)
    p.add_argument("--qa-fraction", type=float, default=0.5, help="share of entities per area with QA documents")
    p.add_argument("--context-length", type=int, default=64, help="must match training/train.py --context-length")
    p.add_argument("--paraphrases", default=str(Path(__file__).with_name("paraphrases")),
                   help="directory with one paraphrase file per area")
    p.add_argument("--max-copies", type=int, default=5,
                   help="each entity's facts are told k ~ Uniform{1..max} times (k includes the original); 1 = v2")
    p.add_argument("--fictional-areas", help="fictional twins (generate/fictional/areas.json, from make_fictional.py); "
                   "adds a fictional subset with its own authors, documents and test queries")
    p.add_argument("--fictional-paraphrases", help="default: paraphrases/ next to --fictional-areas")
    p.add_argument("--val", action="store_true",
                   help="also write a validation query set shaped like the test set (<ver>/queries/val.jsonl)")
    p.add_argument("--val-out", help="validation queries file (default: val.jsonl next to the queries file)")
    args = p.parse_args()
    args.queries_out = args.queries_out or str(queries_path(args.out))
    if args.val:
        args.val_out = args.val_out or str(Path(args.queries_out).with_name("val.jsonl"))
    if args.fictional_areas:
        args.fictional_paraphrases = args.fictional_paraphrases or str(Path(args.fictional_areas).with_name("paraphrases"))

    def load_checked(areas_path, para_path, what):
        areas = load_areas(areas_path)
        errors, warnings = validate_areas(areas)
        for w in warnings:
            print("warning:", w)
        if errors:
            raise SystemExit(f"{what} areas failed validation:\n  " + "\n  ".join(errors))
        pool = {}
        if args.max_copies > 1:
            pool = load_paraphrases(para_path)
            errors, warnings = validate_paraphrases(areas, pool, n_paraphrases=args.max_copies - 1)
            for w in warnings:
                print("warning:", w)
            if errors:
                raise SystemExit(f"{what} paraphrases failed validation ({len(errors)}):\n  " + "\n  ".join(errors))
        return areas, pool

    areas, pool = load_checked(args.areas, args.paraphrases, "real")
    fic_areas, fic_pool = (load_checked(args.fictional_areas, args.fictional_paraphrases, "fictional")
                           if args.fictional_areas else (None, None))

    authors, entities, facts, docs, queries, val_queries = build(areas, pool, args, fic_areas, fic_pool)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "docs.jsonl", docs)
    Path(args.queries_out).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(Path(args.queries_out), queries)
    if args.val:
        write_jsonl(Path(args.val_out), val_queries)
    write_jsonl(out / "facts.jsonl", facts)
    write_jsonl(out / "entities.jsonl", entities)
    (out / "authors.json").write_text(json.dumps(authors, indent=1, ensure_ascii=False))

    counts = Counter(t for text in [d["text"] for d in docs] + [q["prompt"] for q in queries + val_queries]
                     + [q["answer"] for q in queries + val_queries] for t in tokenize(text))
    (out / "vocab.json").write_text(json.dumps(
        {"tokens": sorted(counts), "counts": dict(sorted(counts.items()))}, indent=0, ensure_ascii=False))

    stats = {
        "areas": len(areas), "authors": len(authors), "entities": len(entities), "facts": len(facts),
        "documents": len(docs), "documents_by_type": dict(Counter(d["doc_type"] for d in docs)),
        "sentences": sum(len(d["fact_ids"]) for d in docs),
        "train_tokens": sum(len(tokenize(d["text"])) for d in docs),
        "max_doc_tokens": max(len(tokenize(d["text"])) for d in docs),
        "vocab_size": len(counts), "queries": len(queries),
        "multi_token_answers": sum(q["answer_n_tokens"] > 1 for q in queries),
        "facts_with_url_source": sum(f["source"].startswith("http") for f in facts),
        "entities_by_n_copies": dict(sorted(Counter(e["n_copies"] for e in entities).items())),
        "query_facts_by_n_copies": dict(sorted(Counter(q["n_copies"] for q in queries if q["form"] == "cloze").items())),
    }
    if args.val:
        stats["val_queries"] = len(val_queries)
        stats["val_query_facts_by_n_copies"] = dict(sorted(Counter(
            q["n_copies"] for q in val_queries if q["form"] == "cloze").items()))
    if fic_areas:
        stats["by_subset"] = {s: {"authors": sum(a["subset"] == s for a in authors),
                                  "entities": sum(e["subset"] == s for e in entities),
                                  "facts": sum(f["subset"] == s for f in facts),
                                  "documents": sum(d["subset"] == s for d in docs),
                                  "train_tokens": sum(len(tokenize(d["text"])) for d in docs if d["subset"] == s),
                                  "queries": sum(q["subset"] == s for q in queries),
                                  "val_queries": sum(q["subset"] == s for q in val_queries)}
                              for s in ("real", "fictional")}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))

    def dir_sha(path):
        return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(path).glob("*.json")))).hexdigest()

    config = vars(args) | {"areas_sha256": hashlib.sha256(Path(args.areas).read_bytes()).hexdigest()}
    if pool:
        config["paraphrases_sha256"] = dir_sha(args.paraphrases)
    if fic_areas:
        config["fictional_areas_sha256"] = hashlib.sha256(Path(args.fictional_areas).read_bytes()).hexdigest()
        if fic_pool:
            config["fictional_paraphrases_sha256"] = dir_sha(args.fictional_paraphrases)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
