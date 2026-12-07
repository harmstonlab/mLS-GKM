
import argparse
import itertools
import os
import random

BP_LEN = 500

CLASSES = ["A", "B", "C"]

TRAIN_FRAC = 0.7

MIN_MOTIFS = 1
MAX_MOTIFS = 3

OVERLAPPING_MOTIFS = False

SEED = 42

BG_FREQs = {"A":0.3, "C":0.2, "G":0.2, "T":0.3}

MOTIF_A = "GTAAACA"  # Simplified FOXK2, MA1103.2 - https://jaspar.elixir.no/matrix/MA1103.2/
MOTIF_B = "GGGGAGGGG"  # Simplified SP1, MA0079.5 - https://jaspar.elixir.no/matrix/MA0079.5/
MOTIF_C = "CTTATCT" # Simplified GATA2, MA0036.2 - https://jaspar.elixir.no/matrix/MA0036.2/

# Class-size ratios to simulate. Sets with permute=True are expanded into every ordering
# over CLASSES, so each class (and its motif) takes every role; the others are used in the
# order given. Sets with scale=True are scaled so the smallest class gets --min-train
# training sequences; sets with scale=False use the numbers as exact class sizes.
# (family, scenario name template, per-role labels, training ratio, test ratio or None = training ratio, permute, scale)
RATIO_SETS = [
    ("1:1:1", "ratio_{}_{}_{}", ("1", "1", "1"), (1, 1, 1), None, False, True),
    # regulatory_features enhancer : promoter : CTCF counts (training, chr1+chr2 test),
    # kept in the real label order: A = enhancer, B = promoter, C = CTCF
    ("regulatory", "regulatory_{}{}{}", ("E", "P", "C"), (201787, 29770, 75103), (44616, 6213, 15788), False, True),
    # the same split at the real data's exact size
    ("regulatory (exact)", "regulatory_{}{}{}_exact", ("E", "P", "C"), (201787, 29770, 75103), (44616, 6213, 15788), False, False),
    ("1:10:100", "ratio_{}_{}_{}", ("1", "10", "100"), (1, 10, 100), None, True, True),
    ("1:10:1000", "ratio_{}_{}_{}", ("1", "10", "1000"), (1, 10, 1000), None, True, True),
]




def _random_background(length, freqs):
    nucleotides = list(freqs.keys())
    weights = list(freqs.values())
    return "".join(random.choices(nucleotides, weights=weights, k=length))


def _intervals_overlap(start, end, intervals):
    for used_start, used_end in intervals:
        if start < used_end and end > used_start:
            return True
    return False


def _place_motifs(sequence, motifs, allow_overlap):
    seq_list = list(sequence)
    used_intervals = []
    for motif in motifs:
        motif_len = len(motif)
        if motif_len > len(sequence):
            raise ValueError("Motif length exceeds sequence length.")
        for _ in range(2000):
            start = random.randint(0, len(sequence) - motif_len)
            end = start + motif_len
            if allow_overlap or not _intervals_overlap(start, end, used_intervals):
                seq_list[start:end] = list(motif)
                used_intervals.append((start, end))
                break
        else:
            raise RuntimeError("Failed to place motif without overlap.")
    return "".join(seq_list)


def _motifs_for_class(class_name):
    if class_name == "A":
        count = random.randint(MIN_MOTIFS, MAX_MOTIFS)
        motifs = [MOTIF_A] * count
    elif class_name == "B":
        count = random.randint(MIN_MOTIFS, MAX_MOTIFS)
        motifs = [MOTIF_B] * count
    elif class_name == "C":
        count = random.randint(MIN_MOTIFS, MAX_MOTIFS)
        motifs = [MOTIF_C] * count
    else:
        raise ValueError(f"Unknown class: {class_name}")
    random.shuffle(motifs)
    return motifs


def _generate_records(class_name, start_index, count):
    records = []
    for idx in range(start_index, start_index + count):
        background = _random_background(BP_LEN, BG_FREQs)
        motifs = _motifs_for_class(class_name)
        if not OVERLAPPING_MOTIFS:
            total_motif_len = sum(len(m) for m in motifs)
            if total_motif_len > BP_LEN:
                raise ValueError("Motifs do not fit without overlap.")
        seq = _place_motifs(background, motifs, OVERLAPPING_MOTIFS)
        header = f"seq{idx}|source={class_name}"
        records.append((header, seq))
    return records


def _write_fasta(records, output_path, append=False):
    with open(output_path, "a" if append else "w", encoding="utf-8") as handle:
        for header, seq in records:
            handle.write(f">{header}\n{seq}\n")


def _scale(ratio, n_min):
    # the smallest class gets n_min sequences, the others scale with the ratio (rounded half up)
    r_min = min(ratio)
    return [int(n_min * r / r_min + 0.5) for r in ratio]


def _expand_scenarios(min_train, min_test):
    scenarios = []
    seen = set()
    for family, template, labels, train_ratio, test_ratio, permute, scale in RATIO_SETS:
        test_ratio = test_ratio or train_ratio
        identity = tuple(range(len(CLASSES)))
        orders = itertools.permutations(identity) if permute else [identity]
        for order in orders:
            name = template.format(*(labels[i] for i in order))
            if name in seen:  # orderings of tied ratios give the same scenario
                continue
            seen.add(name)
            train = [train_ratio[i] for i in order]
            test = [test_ratio[i] for i in order]
            scenarios.append({
                "name": name,
                "family": family,
                "train": _scale(train, min_train) if scale else train,
                "test": _scale(test, min_test) if scale else test,
            })
    return scenarios


def _write_scenario_table(scenarios, output_path):
    cols = ["scenario", "family"] + [f"n_train_{c}" for c in CLASSES] + [f"n_test_{c}" for c in CLASSES]
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(cols) + "\n")
        for s in scenarios:
            fields = [s["name"], s["family"]] + [str(n) for n in s["train"] + s["test"]]
            handle.write("\t".join(fields) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic A/B/C datasets at several class-imbalance levels.")
    parser.add_argument("--min-train", type=int, default=500,
                        help="training sequences of the smallest class in every scaled scenario "
                             "(default: 500, as used for the current runs)")
    args = parser.parse_args()

    min_train = args.min_train
    min_test = int(min_train * (1 - TRAIN_FRAC) / TRAIN_FRAC + 0.5)
    scenarios = _expand_scenarios(min_train, min_test)

    random.seed(SEED)
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FASTAs")
    os.makedirs(output_dir, exist_ok=True)
    for s in scenarios:
        os.makedirs(os.path.join(output_dir, s["name"]), exist_ok=True)

    # One training and one test pool per class, sized for the scenario that needs most.
    # Every scenario uses the first n sequences of each pool, so scenarios are nested
    # and differ only in class sizes; test sequences never appear in any training set.
    next_index = 1
    for k, class_name in enumerate(CLASSES):
        n_train = max(s["train"][k] for s in scenarios)
        n_test = max(s["test"][k] for s in scenarios)
        print(f"class {class_name}: generating {n_train} training + {n_test} test sequences")
        train_pool = _generate_records(class_name, next_index, n_train)
        next_index += n_train
        test_pool = _generate_records(class_name, next_index, n_test)
        next_index += n_test
        for s in scenarios:
            scenario_dir = os.path.join(output_dir, s["name"])
            _write_fasta(train_pool[:s["train"][k]], os.path.join(scenario_dir, f"{class_name}_train.fa"))
            _write_fasta(test_pool[:s["test"][k]], os.path.join(scenario_dir, "combined_test.fa"), append=(k > 0))

    _write_scenario_table(scenarios, os.path.join(output_dir, "scenarios.tsv"))
    print(f"{len(scenarios)} scenarios written to {output_dir}")
    for s in scenarios:
        train = "/".join(str(n) for n in s["train"])
        test = "/".join(str(n) for n in s["test"])
        print(f"  {s['name']:<20} train {train:<22} test {test}")


if __name__ == "__main__":
    main()
