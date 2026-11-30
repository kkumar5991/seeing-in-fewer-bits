"""Main-set sampling: fill per-capability quotas, then split into image-grouped folds.

Both steps are deterministic given the seed and the candidate list, so the main set can be
rebuilt exactly (the candidate order comes from the dataset's parquet files).
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict


def _norm_question(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def pick_stratified(candidates: list[dict], quotas: dict[str, int], seed: int,
                    max_per_image: int | None = None,
                    exclude_uids: frozenset | set = frozenset()) -> tuple[list[int], dict[str, int]]:
    """Choose candidates (dicts with uid, image_id, capability, question) to fill `quotas`.

    Candidates are visited in a seeded random order and taken while their capability's quota is
    open. Skipped: excluded uids, images that already have `max_per_image` picks, and repeats of
    the same question on the same image. Returns the picked indices and the unmet quota per
    capability (empty if every quota was filled).
    """
    order = list(range(len(candidates)))
    random.Random(seed).shuffle(order)
    taken, per_image, seen, picked = Counter(), Counter(), set(), []
    for i in order:
        c = candidates[i]
        cap = c["capability"]
        if taken[cap] >= quotas.get(cap, 0) or c["uid"] in exclude_uids:
            continue
        if max_per_image is not None and per_image[c["image_id"]] >= max_per_image:
            continue
        key = (c["image_id"], _norm_question(c["question"]))
        if key in seen:
            continue
        seen.add(key)
        taken[cap] += 1
        per_image[c["image_id"]] += 1
        picked.append(i)
        if all(taken[k] >= q for k, q in quotas.items()):
            break
    shortfall = {k: q - taken[k] for k, q in quotas.items() if taken[k] < q}
    return picked, shortfall


def assign_folds(records: list[dict], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Map uid -> fold, grouped by image so no image appears in two folds.

    Per dataset, images are shuffled and laid end to end by question count; an image goes to the
    fold whose share of that dataset's questions contains the image's midpoint. Each dataset is
    therefore split close to `fractions` (e.g. 60/20/20) on its own.
    """
    total_frac = sum(fractions.values())
    names, bounds, acc = list(fractions), [], 0.0
    for name in names:
        acc += fractions[name] / total_frac
        bounds.append(acc)

    by_dataset: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_dataset[r["dataset"]][r["image_id"]].append(r["uid"])

    folds = {}
    for ds in sorted(by_dataset):
        groups = by_dataset[ds]
        images = sorted(groups)
        random.Random(f"{seed}:{ds}").shuffle(images)
        total = sum(len(u) for u in groups.values())
        done = 0
        for img in images:
            uids = groups[img]
            mid = (done + len(uids) / 2) / total
            fold = next((n for n, b in zip(names, bounds) if mid <= b), names[-1])
            for u in uids:
                folds[u] = fold
            done += len(uids)
    return folds
