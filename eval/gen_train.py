"""Deterministic synthetic NL -> DSL training data for REQ-001.

    python eval/gen_train.py                # writes eval/data/{train,valid}.jsonl
    python eval/gen_train.py --show 20      # print samples

Each example is sampled as a DSL first, then rendered into one of many NL
phrasings, so the label is correct by construction. Then:
- the gold DSL is validated with the real QueryDSL model,
- any example whose NL matches a held-out query is dropped,
- no held-out gold phrase is in the phrase pool (checked at startup).

Output is mlx-lm chat format: {"messages": [system, user, assistant]}.
"""

import argparse
import json
import random

from common import EVAL_DIR, SYSTEM_PROMPT, load_heldout, to_compact  # sets sys.path
import tfidf  # noqa: E402
from query_dsl import QueryDSL  # noqa: E402

TERMS = """
invoice invoices payment payments tax taxes vendor vendors supplier suppliers contract contracts
renewal termination notice liability indemnity warranty warranties refund refunds credit debit
discount discounts penalty penalties fee fees interest balance overdue deposit escrow royalty
audit audits compliance regulation regulations policy policies procedure procedures training
onboarding offboarding payroll salary salaries bonus bonuses pension benefits insurance claim
claims premium coverage deductible incident incidents outage outages breach breaches encryption
firewall password passwords authentication authorization access backup backups retention
archive privacy consent cookies analytics revenue revenues margin margins forecast budget budgets
expense expenses cost costs capex opex headcount hiring attrition churn retention pipeline quota
lead leads prospect prospects customer customers client clients account accounts subscription
license licenses pricing tier tiers usage seats shipment shipments freight carrier carriers pallet
pallets warehouse inventory stock sku forklift dock delivery deliveries pickup route routes
mileage fuel surcharge tariff tariffs customs import export duty manifest container containers
laptop laptops server servers database databases migration deployment release releases roadmap
milestone milestones sprint backlog defect defects bug bugs latency uptime sla escalation ticket
tickets support complaint complaints feedback survey rating ratings review reviews approval
approvals signature signatures amendment amendments addendum exhibit schedule appendix clause
clauses arbitration jurisdiction governing dispute disputes settlement damages negligence
confidential confidentiality trademark patent patents copyright merger acquisition shareholder
dividend equity loan loans mortgage collateral lease leases rent tenant landlord maintenance
repair repairs inspection permit permits safety hazard hazards emissions recycling waste energy
solar battery batteries sensor sensors drone drones robot robots model models dataset datasets
""".split()

ENTITIES = """
acme brightline kestrel orion halden zenith northgate pinecrest vantor solano meridian ridgeway
alder quarry bluefin copperleaf eastwood falcon granite harbor ironwood juniper lumen marlow
nimbus oakridge pioneer redwood sterling tidewater summit vertex willow yarrow
""".split()

DOC_WORDS = "invoice contract policy report notes memo statement handbook agreement nda msa audit quote".split()

PHRASES = """
net 60|net 90|purchase order|service level|statement of work|change order|due date|past due
|wire transfer|credit card|bank account|sales tax|unit price|line item|shipping address|bill of lading
|proof of delivery|chain of custody|root cause|corrective action|business continuity|disaster recovery
|incident response|access control|single sign-on|least privilege|data breach|personal data|right to erasure
|terms of service|limitation of liability|force majeure|governing law|notice period|non-compete
|intellectual property|trade secret|change of control|annual leave|sick leave|parental leave
|performance review|exit interview|cost of goods|operating margin|cash flow|accounts receivable
|days sales outstanding|customer acquisition cost|net revenue retention|lifetime value|price increase
|volume discount|early termination|auto renew|minimum commitment|uptime guarantee|response time
|on-call rotation|post mortem|release notes|feature flag|load balancer|cold storage|hot standby
|safety data sheet|hazardous waste|carbon offset|fleet maintenance|tire pressure|loading dock
|temperature log|cold chain|customs clearance|harmonized code|country of origin|letter of credit
""".replace("\n", "").split("|")

# Unquoted multi-word noun phrases. Rule 5 puts only *quoted* text in "phrases";
# an unquoted compound is split into single-word terms in whatever list it
# belongs to ("early payment discount" -> should: early, payment, discount).
# The quoted PHRASES are reused unquoted too, so the model sees the same words
# both ways and learns that the quotes decide.
COMPOUNDS = """
purchase price|sales forecast|shipping cost|delivery date|vendor onboarding|tax return|expense report
|travel policy|security audit|password reset|data retention|backup schedule|server migration
|customer churn|renewal notice|contract amendment|lease renewal|rent increase|maintenance request
|safety inspection|fuel surcharge|freight invoice|warehouse inventory|stock count|insurance claim
|coverage limit|premium increase|bonus payout|salary review|hiring plan|training budget|onboarding checklist
|incident report|outage summary|uptime target|release schedule|sprint review|bug report|feature request
|customer complaint|survey results|price list|discount code|loyalty program|refund request|wire fee
|bank statement|loan agreement|interest rate|mortgage payment|dividend policy|equity grant|board minutes
|patent filing|trademark renewal|privacy notice|cookie banner|consent form|access review|vendor risk
|supplier contract|carrier rates|pallet count|dock schedule|route plan|drone permit|battery recall
|sensor data|model accuracy|dataset license|energy usage|solar panel|waste disposal|emissions target
""".replace("\n", "").split("|")
COMPOUND_RATE = 0.35  # share of examples where one term slot becomes a compound

EXTS = ["pdf", "txt"]
OTHER_EXTS = ["docx", "csv", "md", "xlsx"]
NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 12: "a dozen"}

RESERVED = {
    "find", "show", "me", "search", "look", "give", "get", "anything", "stuff", "info", "documents",
    "document", "files", "file", "results", "result", "hits", "text", "passages", "chunks", "content",
    "entries", "sections", "records", "items", "word", "phrase", "exact", "exactly", "only", "both",
    "but", "and", "or", "mention", "mentioning", "contain", "containing", "with", "include",
    "including", "referencing", "not", "no", "without", "excluding", "except", "skip", "other", "than",
    "about", "on", "regarding", "for", "related", "top", "first", "best", "match", "name", "named",
    "pdfs", "pdf", "txt", "up", "single", "just",
}


def _clean(words):
    out = []
    for w in words:
        if w in RESERVED or tfidf.tokenize(w) != [w]:
            continue
        if w not in out:
            out.append(w)
    return out


TERMS = _clean(TERMS)
ENTITIES = _clean(ENTITIES)


def _singular(w):
    return w[:-1] if w.endswith("s") and len(w) > 3 else w


def _word_seq(text):
    return tuple(_singular(t) for t in tfidf.tokenize(text))


def clean_compounds(candidates, heldout_nl):
    """Keep compounds that split into >= 2 usable terms and never occur in a held-out query.

    The held-out check compares token sequences with plurals folded, so
    "late fees" is excluded if the held-out set says "late fee".
    """
    held = [_word_seq(nl) for nl in heldout_nl]

    def in_heldout(seq):
        n = len(seq)
        return any(h[i:i + n] == seq for h in held for i in range(len(h) - n + 1))

    out, leaked = [], []
    for c in candidates:
        c = c.strip().lower()
        tokens = tfidf.tokenize(c)
        if len(tokens) < 2 or any(t in RESERVED for t in tokens) or c in out:
            continue
        if in_heldout(_word_seq(c)):
            leaked.append(c)
            continue
        out.append(c)
    return out, leaked


def join(rng, words, seps):
    if len(words) == 1:
        return words[0]
    sep = rng.choice(seps)
    if sep == ", ":
        tail = rng.choice([", and ", ", or ", ", ", " and "]) if len(words) > 2 else rng.choice([" and ", ", "])
        return ", ".join(words[:-1]) + tail + words[-1]
    return sep.join(words)


def case(rng, w):
    return w.capitalize() if rng.random() < 0.3 else w


def filename_part(rng):
    """Returns (glob, prefix_text, suffix_text); exactly one of prefix/suffix is non-empty."""
    kind = rng.choices(["ext", "ending", "entity", "entity_ext", "contains", "starts"], [3, 1, 3, 2, 1.5, 1.5])[0]
    ent = rng.choice(ENTITIES)
    if kind == "ext":
        ext = rng.choice(EXTS)
        nouns = ["pdfs", "pdf files", "PDFs"] if ext == "pdf" else ["txt files", "text files"]
        n = rng.choice(nouns)
        pre = [f"{n} ", f"in {n}, "]
        suf = [f" in {n}", f", {n} only", f" ({n} only)"]
        glob = f"*.{ext}"
    elif kind == "ending":
        ext = rng.choice(EXTS + OTHER_EXTS)
        pre, suf = [f"files ending in .{ext} ", f"in files ending in .{ext}, "], [f" in files ending in .{ext}"]
        glob = f"*.{ext}"
    elif kind == "entity":
        e = case(rng, ent)
        pre = [f"{e} files ", f"in the {e} files, ", f"in {e} files, "]
        suf = [f" in {e} files", f" in the {e} files", f", {e} files only"]
        glob = f"{ent}*"
    elif kind == "entity_ext":
        e = case(rng, ent)
        ext = rng.choice(EXTS)
        n = f"{e} pdfs" if ext == "pdf" else rng.choice([f"{e} txt files", f"{e} text files"])
        pre, suf = [f"{n} ", f"in {n}, "], [f" in {n}", f", {n} only"]
        glob = f"{ent}*.{ext}"
    elif kind == "contains":
        w = rng.choice(DOC_WORDS)
        pre = [f"files with {w} in the name ", f"files whose name contains {w}, "]
        suf = [f" in files with {w} in the name", f" in files whose name contains {w}"]
        glob = f"*{w}*"
    else:
        w = rng.choice([ent, f"{ent}_{rng.choice(DOC_WORDS)}"])
        pre = [f"files starting with {w} ", f"documents named {w} ", f"files named {w} "]
        suf = [f" in files starting with {w}", f" in documents named {w}"]
        glob = f"{w}*"
    if rng.random() < 0.5:
        return glob, rng.choice(pre), ""
    return glob, "", rng.choice(suf)


def topk_part(rng):
    n = rng.choice([1, 1, 2, 3, 3, 4, 5, 6, 8, 10, 10, 12, 15, 20])
    if n == 1:
        return n, rng.choice(["best match for ", "top result for ", "one result: ", "best match: ", ""]), \
            rng.choice([", best match", ", top 1", ", just one result", ""])
    ns = NUM_WORDS[n] if n in NUM_WORDS and rng.random() < 0.25 else str(n)
    pre = rng.choice([f"top {ns} ", f"top {ns} results: ", f"first {ns} hits: ", f"up to {ns} results: ",
                      f"give me {ns} results: ", f"{ns} results: "])
    suf = rng.choice([f", top {ns}", f", best {ns}", f", {ns} results", f" (top {ns})", f", up to {ns} results"])
    return (n, pre, "") if rng.random() < 0.5 else (n, "", suf)


def terms_of(items):
    """DSL terms for a list of rendered items (single words or unquoted compounds)."""
    return [t for item in items for t in tfidf.tokenize(item)]


def gen_one(rng, compounds):
    pool = rng.sample(TERMS + ENTITIES, 9)
    n_should = rng.choices([0, 1, 2, 3], [3, 4, 3, 1])[0]
    n_must = rng.choices([0, 1, 2, 3], [5, 3, 2, 0.5])[0]
    n_not = rng.choices([0, 1, 2], [5, 3, 1])[0]
    n_phr = rng.choices([0, 1, 2], [7, 3, 0.5])[0]
    if n_should + n_must + n_phr == 0:
        n_should = 1
    should, must, must_not = pool[:n_should], pool[3:3 + n_must], pool[6:6 + n_not]
    phrases = rng.sample(PHRASES, n_phr)

    if rng.random() < COMPOUND_RATE:
        lists = [lst for lst in (should, must, must_not) if lst] or [should]
        target = rng.choice(lists)
        compound = rng.choice(compounds)
        if target:
            target[rng.randrange(len(target))] = compound
        else:
            target.append(compound)

    dsl = {"should": terms_of(should), "must": terms_of(must), "must_not": terms_of(must_not), "phrases": phrases}
    parts = []

    topk_pre = topk_suf = ""
    if rng.random() < 0.3:
        dsl["top_k"], topk_pre, topk_suf = topk_part(rng)
    file_pre = file_suf = ""
    if rng.random() < 0.4:
        dsl["filename"], file_pre, file_suf = filename_part(rng)

    verb = "" if (topk_pre or rng.random() < 0.5) else rng.choice(
        ["find ", "show me ", "search for ", "look for ", "get ", "give me ", "documents ", "anything "])
    parts.append(topk_pre + verb + file_pre)
    ends_with_for = (topk_pre + verb + file_pre).rstrip().endswith("for")

    if should:
        if ends_with_for:
            lead = ""
        elif verb or topk_pre:
            lead = rng.choice(["", "about "])
        else:
            lead = rng.choice(["", "", "about ", "on ", "regarding ", "related to "])
        if file_pre and not lead and rng.random() < 0.6:
            lead = "about "
        parts.append(lead + join(rng, [case(rng, w) for w in should], [" ", " and ", " or ", ", "]))

    quoted = [rng.choice(['"{}"', "“{}”"]).format(p if rng.random() < 0.7 else p.title()) for p in phrases]
    if quoted:
        lead = rng.choice(["", "the phrase ", "exact phrase ", "with the phrase ", "containing "]) if len(quoted) == 1 \
            else rng.choice(["", "containing "])
        parts.append((" " if should else "") + lead + " and ".join(quoted))

    if must:
        lead = rng.choice(["mentioning ", "that mention ", "containing ", "that contain ", "with ", "that include ",
                           "including ", "referencing ", "must mention "])
        if len(must) == 2 and rng.random() < 0.3:
            lead += "both "
        parts.append((" " if (should or quoted) else "") + lead + join(rng, [case(rng, w) for w in must], [" and ", ", "]))

    if must_not:
        lead = rng.choice(["but not ", "not ", "excluding ", "without ", "except ", "leaving out ", "other than ",
                           "skip ", "no ", "but skip "])
        sep = rng.choice([" ", ", "])
        parts.append(sep + lead + join(rng, [case(rng, w) for w in must_not], [" or ", " and ", ", "]))

    parts.append(file_suf + topk_suf)
    nl = " ".join("".join(parts).split()).replace(" ,", ",").strip(" ,")
    return nl, dsl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-valid", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()

    heldout = load_heldout()
    held_nl = {h["nl"].lower().strip() for h in heldout}
    held_phrases = {p for h in heldout for p in h["gold"].get("phrases", [])}
    leaked = held_phrases & set(PHRASES)
    assert not leaked, f"held-out phrases in training pool: {leaked}"
    compounds, compounds_leaked = clean_compounds(COMPOUNDS + PHRASES, held_nl)
    print(f"{len(compounds)} compounds; {len(compounds_leaked)} dropped as held-out overlap: {compounds_leaked}")

    rng = random.Random(args.seed)
    seen, examples, dropped = set(), [], {"invalid": 0, "heldout_collision": 0, "duplicate": 0}
    while len(examples) < args.n_train + args.n_valid:
        nl, dsl = gen_one(rng, compounds)
        try:
            target = to_compact(QueryDSL(**dsl).model_dump())
        except Exception:
            dropped["invalid"] += 1
            continue
        key = nl.lower()
        if key in held_nl:
            dropped["heldout_collision"] += 1
            continue
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        examples.append((nl, target))

    if args.show:
        for nl, t in examples[: args.show]:
            print(f"{nl!r}\n    -> {t}")
        return

    out_dir = EVAL_DIR / "data"
    out_dir.mkdir(exist_ok=True)
    splits = {"train": examples[: args.n_train], "valid": examples[args.n_train:]}
    for split, rows in splits.items():
        with open(out_dir / f"{split}.jsonl", "w") as f:
            for nl, target in rows:
                msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": nl},
                        {"role": "assistant", "content": target}]
                f.write(json.dumps({"messages": msgs}) + "\n")
    print(f"wrote {len(splits['train'])} train / {len(splits['valid'])} valid to {out_dir}; dropped {dropped}")


if __name__ == "__main__":
    main()
