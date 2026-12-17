import os
import random

EXCLUDED = ("surface_scratch", "missing_transistor")
DEFECTS = ("particle_contamination", "discoloration_spot", "micro_crack")
TEST_FRACTION = 0.2
SPLIT_SEED = 42


def in_scope(fname):
    stem = os.path.splitext(fname)[0]
    return not any(stem.endswith(e) for e in EXCLUDED)


def defect_of(fname):
    stem = os.path.splitext(fname)[0]
    for d in DEFECTS + EXCLUDED:
        if stem.endswith(d):
            return d
    return "unknown"


def scope_names(image_dir="dataset/images"):
    return [n for n in sorted(os.listdir(image_dir)) if in_scope(n)]


def split_names(image_dir="dataset/images"):
    groups = {}
    for n in scope_names(image_dir):
        key = os.path.splitext(n)[0].split("_", 2)[-1]     # background + defect type
        groups.setdefault(key, []).append(n)
    rng = random.Random(SPLIT_SEED)
    train, test = [], []
    for key in sorted(groups):
        items = sorted(groups[key])
        rng.shuffle(items)
        k = max(1, round(len(items) * TEST_FRACTION))
        test += items[:k]
        train += items[k:]
    return sorted(train), sorted(test)


def train_names(image_dir="dataset/images"):
    return split_names(image_dir)[0]


def test_names(image_dir="dataset/images"):
    return split_names(image_dir)[1]


if __name__ == "__main__":
    tr, te = train_names(), test_names()
    print(f"in scope: {len(scope_names())}  train: {len(tr)}  test: {len(te)}  overlap: {len(set(tr) & set(te))}")
    for d in DEFECTS:
        print(f"  {d:24} train {sum(defect_of(n) == d for n in tr):4}  test {sum(defect_of(n) == d for n in te):4}")