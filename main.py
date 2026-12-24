"""Exact minimum set cover, least CPU.

Method: rarest-first element renumbering, dominated-subset removal,
rare-greedy + beam-search incumbent, then a decision DFS that only has
to prove one fewer subset impossible.  The DFS branches on the rarest
uncovered element and prunes with a size-prefix bound, a greedy
element-packing bound, a failed-mask memo, and a packed-gain (SWAR)
threshold bound: all subset gains against the uncovered mask are kept
in lanes of one big integer, so counting subsets whose gain reaches a
threshold is a single parallel compare.
"""

import os

BEAM_WIDTH = 40
_CONSTANTS = {}


def _lane_constants(count, width):
    """Guard-bit masks for parallel gain-lane threshold counts."""
    key = (count, width)
    got = _CONSTANTS.get(key)
    if got is None:
        guard = 1 << (width - 1)
        high = 0
        unit_lanes = 0
        for lane in range(count):
            high |= guard << (width * lane)
            unit_lanes |= 1 << (width * lane)
        # offsets[t] adds (guard - t) to every lane, so a lane's guard
        # bit ends up set exactly when its gain reaches t.
        offsets = [0, high - unit_lanes]
        for _ in range(2, guard):
            offsets.append(offsets[-1] - unit_lanes)
        offsets.append(0)
        got = (high, tuple(offsets))
        _CONSTANTS[key] = got
    return got


def solve_instance(universe_size, subsets):
    bit_count = int.bit_count
    full = (1 << universe_size) - 1

    # Deduplicate subsets (as masks), drop empties.
    seen = set()
    unique = []
    for subset in subsets:
        if not subset:
            continue
        mask = 0
        for element in subset:
            mask |= 1 << element
        if mask in seen:
            continue
        seen.add(mask)
        unique.append((mask, subset))

    union = 0
    for mask, _ in unique:
        union |= mask
    if union != full:
        return -1

    # Drop subsets contained in a larger subset sharing their first
    # element (a containing subset is at least as good in any cover).
    by_first = [[] for _ in range(universe_size)]
    for mask, subset in unique:
        by_first[subset[0]].append((mask, len(subset)))
    kept = []
    for mask, subset in unique:
        size = len(subset)
        dominated = False
        for other, other_size in by_first[subset[0]]:
            if other_size > size and mask | other == other:
                dominated = True
                break
        if not dominated:
            kept.append((mask, subset))
    unique = kept

    # Renumber elements rarest-first: the rarest uncovered element of
    # any mask is then its lowest set bit.
    degree = [0] * universe_size
    for _, subset in unique:
        for element in subset:
            degree[element] += 1
    order = sorted(range(universe_size), key=degree.__getitem__)
    position = [0] * universe_size
    for index, element in enumerate(order):
        position[element] = index
    inverse_degree = [
        1.0 / degree[element] if degree[element] else 0.0 for element in order
    ]

    # Renamed masks, candidate lists, rarity scores, and the packed
    # gain lanes: lane i holds subset i's gain against the uncovered
    # mask; element_vectors[e] marks the lanes of subsets holding e,
    # so covering e decrements exactly those lanes by one.
    max_size = max(len(subset) for _, subset in unique)
    width = max_size.bit_length() + 1
    masks = []
    candidates = [[] for _ in range(universe_size)]
    rarity = []
    element_vectors = [0] * universe_size
    packed_gains = 0
    for index, (_, subset) in enumerate(unique):
        renamed = 0
        score = 0.0
        lane = 1 << (width * index)
        for element in subset:
            renamed_element = position[element]
            renamed |= 1 << renamed_element
            score += inverse_degree[renamed_element]
            candidates[renamed_element].append(index)
            element_vectors[renamed_element] |= lane
        masks.append(renamed)
        rarity.append(score)
        packed_gains += len(subset) << (width * index)
    high_bits, offsets = _lane_constants(len(unique), width)
    vector_by_bit = {
        1 << element: element_vectors[element] for element in range(universe_size)
    }

    # Prefix sums of the largest subset sizes (size lower bound).
    size_prefix = [0]
    for size in sorted((len(subset) for _, subset in unique), reverse=True):
        size_prefix.append(size_prefix[-1] + size)
    lower = 0
    while size_prefix[lower] < universe_size:
        lower += 1

    candidate_pairs = [None] * universe_size
    candidate_complements = [None] * universe_size
    conflict_complement = [None] * universe_size
    for element in range(universe_size):
        indices = candidates[element]
        indices.sort(key=rarity.__getitem__, reverse=True)
        candidate_pairs[element] = tuple((~masks[i], masks[i]) for i in indices)
        candidate_complements[element] = tuple(~masks[i] for i in indices)
        conflict = 0
        for i in indices:
            conflict |= masks[i]
        conflict_complement[element] = ~conflict

    # Greedy element-packing lower bound: elements no two of which
    # share a subset each need a distinct subset.
    rest = full
    packing = 0
    while rest:
        packing += 1
        rest &= conflict_complement[(rest & -rest).bit_length() - 1]
    if packing > lower:
        lower = packing

    # Rare-greedy incumbent: repeatedly cover the rarest uncovered
    # element with the candidate leaving fewest elements uncovered.
    uncovered = full
    upper = 0
    while uncovered:
        uncovered = min(
            (
                uncovered & complement
                for complement in candidate_complements[
                    (uncovered & -uncovered).bit_length() - 1
                ]
            ),
            key=bit_count,
        )
        upper += 1
    if lower >= upper:
        return upper

    # Beam search for a tighter incumbent.  With the optimum (or near
    # it) in hand, the exact search below only proves one fewer subset
    # cannot cover, instead of also hunting for a cover at the optimum.
    level = {full}
    depth = 0
    target = upper - 1
    while depth < target:
        limit = size_prefix[target - depth - 1]
        nxt = {
            state & complement
            for state in level
            for complement in candidate_complements[
                (state & -state).bit_length() - 1
            ]
        }
        if limit < universe_size:
            nxt = {child for child in nxt if bit_count(child) <= limit}
        depth += 1
        if 0 in nxt:
            upper = depth
            break
        if not nxt:
            break
        if len(nxt) > BEAM_WIDTH:
            buckets = [[] for _ in range(universe_size + 1)]
            for child in nxt:
                buckets[bit_count(child)].append(child)
            kept_states = []
            for bucket in buckets:
                kept_states.extend(bucket)
                if len(kept_states) >= BEAM_WIDTH:
                    break
            nxt = set(kept_states[:BEAM_WIDTH])
        level = nxt
    if lower >= upper:
        return upper

    failed = {}

    def search(uncovered, remaining, uncovered_count, gains,
               candidate_pairs=candidate_pairs,
               conflict_complement=conflict_complement,
               size_prefix=size_prefix, failed=failed,
               failed_get=failed.get, bit_count=bit_count,
               high_bits=high_bits, offsets=offsets,
               vector_by_bit=vector_by_bit, max_size=max_size):
        if not uncovered:
            return True
        # Packed-gain threshold bound: covering needs average gain
        # ceil(count/remaining) per subset.  Count subsets reaching
        # that gain in one parallel compare; if too few reach it, even
        # the best remaining gains cannot add up to the uncovered
        # count.
        needed = (uncovered_count + remaining - 1) // remaining
        if needed >= 2:
            reaching = ((gains + offsets[needed]) & high_bits).bit_count()
            if reaching == 0:
                failed[uncovered] = remaining
                return False
            if reaching < remaining:
                lo = needed
                hi = max_size
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if ((gains + offsets[mid]) & high_bits).bit_count():
                        lo = mid
                    else:
                        hi = mid - 1
                if reaching * lo + (remaining - reaching) * (needed - 1) \
                        < uncovered_count:
                    failed[uncovered] = remaining
                    return False
        limit = size_prefix[remaining - 1]
        child_remaining = remaining - 1
        for complement, mask in candidate_pairs[
            (uncovered & -uncovered).bit_length() - 1
        ]:
            child = uncovered & complement
            if child_remaining >= 1 and failed_get(child, -1) >= child_remaining:
                continue
            child_count = bit_count(child)
            if child_count > limit:
                continue
            if child_remaining >= 1:
                # Element-packing bound on the child.
                rest = child
                packing = 0
                while rest:
                    packing += 1
                    if packing > child_remaining:
                        break
                    rest &= conflict_complement[(rest & -rest).bit_length() - 1]
                if packing > child_remaining:
                    failed[child] = child_remaining
                    continue
                # Decrement gain lanes for newly covered elements.
                covered = uncovered & mask
                child_gains = gains
                while covered:
                    bit = covered & -covered
                    child_gains -= vector_by_bit[bit]
                    covered &= covered - 1
                if search(child, child_remaining, child_count, child_gains):
                    return True
            elif search(child, child_remaining, child_count, gains):
                return True
        if failed_get(uncovered, -1) < remaining:
            failed[uncovered] = remaining
        return False

    trial = upper - 1
    while trial >= lower:
        if search(full, trial, universe_size, packed_gains):
            upper = trial
            trial -= 1
        else:
            break
    return upper


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in os.listdir(input_dir):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(input_dir, name), "rb") as handle:
            numbers = list(map(int, handle.read().split()))
        answers = []
        cursor = 1
        for _ in range(numbers[0]):
            universe_size = numbers[cursor]
            subset_count = numbers[cursor + 1]
            cursor += 2
            subsets = []
            for _ in range(subset_count):
                count = numbers[cursor]
                cursor += 1
                subsets.append(numbers[cursor:cursor + count])
                cursor += count
            answers.append(str(solve_instance(universe_size, subsets)))
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, name[:-3] + ".out"), "w") as handle:
            handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
