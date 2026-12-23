"""Two-stage gene-disjoint splitting of synonymous variants (Python 3.8+)."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

# PyCharm: change these defaults or use command-line arguments.
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "candidates.tsv"
OUTPUT = ROOT / "results"
STAGE2_ONLY = False
MATCH = "gene"
SEED = 42
POS, NEG = "positive", "negative"
LABELS = [str(i) for i in range(1, 24)]
FEATURES = [POS, NEG] + LABELS + ["|".join(p) for p in combinations(LABELS, 2)]


def genes(row):
    return [x.strip() for x in row["Gene"].split(",")]


def connect(rows):
    """Treat overlapping gene lists as indivisible connected components."""
    parent = {}

    def root(g):
        parent.setdefault(g, g)
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for r in rows:
        names = genes(r)
        for g in names[1:]:
            parent[root(g)] = root(names[0])
    for r in rows:
        r[None] = root(genes(r)[0])


def read_data(path):
    """Read a custom compact tab-delimited file, not standard VCF INFO."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader((line for line in stream if line.strip()
                                 and not line.startswith("##")), delimiter="\t")
        fields = reader.fieldnames
        required = {"#CHROM", "POS", "REF", "ALT", "Gene", "Label"}
        if not fields or not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("Expected unique TSV headers including " + str(sorted(required)))
        rows, seen, chroms = [], set(), {}
        for i, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f"Malformed record {i}")
            for col in required:
                row[col] = row[col].strip()
                if row[col] in ("", "."):
                    raise ValueError(f"Missing {col} in record {i}")
            g, c = row["Gene"], row["#CHROM"]
            if any(x in g for x in ";|") or any(
                    name in ("", ".") or chroms.setdefault(name, c) != c
                    for name in genes(row)):
                raise ValueError(f"Use one unambiguous gene per variant: {g}")
            key = (c, int(row["POS"]), row["REF"].upper(), row["ALT"].upper())
            if key[1] < 1 or "," in key[3] or key in seen:
                raise ValueError(f"Duplicate or invalid variant: {key}")
            seen.add(key)
            labels = row["Label"].split("|")
            if labels != ["0"] and (len(set(labels)) != len(labels)
                                     or not set(labels).issubset(LABELS)):
                raise ValueError(f"Invalid labels at {key}")
            rows.append(row)
    connect(rows)
    return fields, rows


def positive(row):
    return row["Label"] != "0"


def group(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row[None]].append(row)
    return groups


def describe(rows):
    counts = Counter()
    for row in rows:
        if positive(row):
            counts[POS] += 1
            labels = sorted(row["Label"].split("|"), key=int)
            counts.update(labels)
            counts.update("|".join(p) for p in combinations(labels, 2))
        else:
            counts[NEG] += 1
    return counts


def stage_one(rows, rng):
    counts = Counter(r[None] for r in rows if positive(r))
    genes = sorted(counts)
    rng.shuffle(genes)
    chosen, n = set(), 0
    total = sum(counts.values())
    for gene in genes:
        chosen.add(gene)
        n += counts[gene]
        if 5 * n >= 4 * total:
            break
    return ([r for r in rows if r[None] in chosen],
            [r for r in rows if r[None] not in chosen])


def position(row):
    return int(row["POS"]), row["REF"], row["ALT"]


def match(rows, scope):
    """Filter genes first. Greedily match in coordinate order without replacement."""
    pools = defaultdict(list)
    positives, excluded, pairs = [], [], []
    pos_genes = {g for r in rows if positive(r) for g in genes(r)}
    neg_genes = {g for r in rows if not positive(r) for g in genes(r)}
    eligible = pos_genes & neg_genes
    for r in rows:
        if not eligible.intersection(genes(r)):
            excluded.append((r, "single_class_gene"))
        elif positive(r):
            positives.append(r)
        else:
            pools[r["#CHROM"]].append(r)
    for r in sorted(positives, key=lambda x: (x["#CHROM"], position(x))):
        pool = pools[r["#CHROM"]]
        names = set(genes(r))
        p = int(r["POS"])
        candidates = (j for j, n in enumerate(pool)
                      if scope == "#CHROM" or names.intersection(genes(n)))
        j = min(candidates, key=lambda k: (abs(int(pool[k]["POS"]) - p),
                                           position(pool[k])), default=None)
        if j is None:
            excluded.append((r, "no_unused_negative"))
            continue
        pairs.append((r, pool.pop(j)))
    excluded.extend((r, "unused_negative") for pool in pools.values() for r in pool)
    return pairs, excluded


def stratify(rows, rng):
    """Custom grouped second-order iterative heuristic, with size repair."""
    groups = group(rows)
    stats = {g: describe(v) for g, v in groups.items()}
    totals = describe(rows)
    target = {k: round(totals[k] / 5) for k in (POS, NEG)}
    if min(target.values()) < 1 or len(groups) < 2:
        raise ValueError("Too few samples or genes for grouped validation")
    order = sorted(groups)
    rng.shuffle(order)
    # Process genes carrying rare positive combinations first.
    def priority(g):
        s = stats[g]
        rare = min((totals[k] for k in s if k not in (POS, NEG)), default=float("inf"))
        return rare, -len(groups[g])
    order.sort(key=priority)
    val, allocated, processed = set(), Counter(), Counter()
    for g in order:
        s = stats[g]
        processed.update(s)
        # Compare weighted squared discrepancies for the processed prefix.
        delta = 0.0
        for k, n in s.items():
            weight = 100 if k in (POS, NEG) else 1 / totals[k]
            error = allocated[k] - processed[k] / 5
            delta += weight * n * (2 * error + n)
        if delta < 0:
            val.add(g)
            allocated.update(s)

    # Move whole genes only. Prefer moves that preserve phenotype distributions.
    def distance(counts):
        return sum(abs(counts[k] - target[k]) for k in target)
    while distance(allocated):
        best, move = None, None
        for g in order:
            sign = -1 if g in val else 1
            s = stats[g]
            gap = sum(abs(allocated[k] + sign * s[k] - target[k]) for k in target)
            if gap >= distance(allocated):
                continue
            cost = sum(n * (2 * sign * (allocated[k] - totals[k] / 5) + n) / totals[k]
                       for k, n in s.items() if k not in target)
            if best is None or (gap, cost) < best:
                best, move = (gap, cost), g
        if move is None:
            break
        if move in val:
            val.remove(move)
            allocated.subtract(stats[move])
        else:
            val.add(move)
            allocated.update(stats[move])
    return ([r for r in rows if r["Gene"] not in val],
            [r for r in rows if r["Gene"] in val])


def write(path, header, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(records)


def run(source, output, seed=42, stage2_only=False, scope="gene"):
    """Write gene-disjoint TSV splits to a new or empty directory.

    Input: tab-separated #CHROM, POS, REF, ALT, Gene, Label. Extra columns
    are retained. Use comma-separated genes and pipe-separated phenotype
    indices (1..23), or 0 for benign. Supply normalized, unique variants.
    Full run: run("candidates.tsv", "results", seed=42, scope="gene").
    Pre-matched pool: run("balanced_train_hpo_compact.vcf", "dev", stage2_only=True).
    Matching is greedy without replacement. With scope="chromosome", pairs
    may span genes and later separate between training and validation.
    Stage 2 uses a custom grouped heuristic and may not reach exact ratios.
    Returns a summary dict. See distribution.tsv for phenotype and pair counts.
    """
    fields, rows = read_data(source)
    sets, pairs, excluded = {}, [], []
    if stage2_only:
        pool = rows
    else:
        if scope not in ("gene", "chromosome"):
            raise ValueError("Invalid match scope")
        key = "Gene" if scope == "gene" else "#CHROM"
        parts = []
        for part in stage_one(rows, random.Random(seed)):
            matched, dropped = match(part, key)
            parts.append([r for pair in matched for r in pair])
            pairs.extend(matched)
            excluded.extend(dropped)
            if not matched:
                raise ValueError("Empty matched partition. Check eligible genes and seed.")
        pool, sets["test_I"] = parts
    sets["train"], sets["validation"] = stratify(pool, random.Random(seed))
    owners, stats = {}, {}
    for name, subset in sets.items():
        counts = describe(subset)
        if not counts[POS] or counts[POS] != counts[NEG]:
            raise ValueError(f"{name}: empty or unbalanced. Check data or change seed.")
        for g in {x for r in subset for x in genes(r)}:
            if g in owners:
                raise ValueError(f"Gene overlap: {g}")
            owners[g] = name
        stats[name] = counts
    combined = [id(r) for part in sets.values() for r in part] + [id(r) for r, _ in excluded]
    if len(set(combined)) != len(rows) or len(combined) != len(rows):
        raise RuntimeError("Record accounting failed")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a new or empty output directory.")
    for name, subset in sets.items():
        write(out / (name + ".tsv"), fields, ([r[k] for k in fields] for r in subset))
    write(out / "genes.tsv", ["Gene", "Split"], sorted(owners.items()))
    write(out / "distribution.tsv", ["Label_or_pair", *sets],
          ([k] + [stats[name][k] for name in sets] for k in FEATURES))
    if not stage2_only:
        write(out / "excluded.tsv", [*fields, "ExclusionReason"],
              ([r[k] for k in fields] + [why] for r, why in excluded))
        def vid(r):
            return ":".join(r[k] for k in ("#CHROM", "POS", "REF", "ALT"))
        write(out / "pairs.tsv", ["Positive", "Negative", "Distance_bp", "PositiveSplit",
                                  "NegativeSplit"],
              ([vid(p), vid(n), abs(int(p["POS"]) - int(n["POS"])),
                owners[genes(p)[0]], owners[genes(n)[0]]] for p, n in pairs))
    report = dict(seed=seed, match_scope=None if stage2_only else scope,
                  input_rows=len(rows), excluded=Counter(reason for _, reason in excluded),
                  gene_overlap=0, validation_target_per_class=round(len(pool)/10),
                  splits={k:dict(positive=v[POS], negative=v[NEG], genes=list(owners.values()).count(k))
                          for k,v in stats.items()})
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--stage2-only", action="store_true", default=STAGE2_ONLY)
    parser.add_argument("--match", choices=["gene", "chromosome"], default=MATCH)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.seed, args.stage2_only, args.match),
                     indent=2))
