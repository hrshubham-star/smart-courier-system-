"""
sorting.py - Parcel prioritisation (Phase 2, step 1).

Chosen algorithm: MERGE SORT
    * O(n log n) in the best, average AND worst case (quick sort degrades to O(n^2)).
    * Stable: parcels with equal keys keep their original order.
    * Predictable behaviour for the large inputs used in the benchmark.

Quick sort and insertion sort are included only so Phase 4 can compare them.
"""
import random


def priority_key(p):
    """Earliest deadline first; ties -> higher priority first; final tie -> parcel id."""
    return (p.deadline, -p.priority, p.pid)


def merge_sort(items, key=lambda x: x):
    """Return a NEW sorted list (stable).  Time O(n log n), extra space O(n)."""
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)
    return _merge(left, right, key)


def _merge(left, right, key):
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):      # '<=' keeps the sort stable
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def quick_sort(items, key=lambda x: x, rng=None):
    """Randomised quick sort (average O(n log n), worst O(n^2)).  Benchmark only."""
    if len(items) <= 1:
        return list(items)
    rng = rng or random.Random(1)
    pivot = key(items[rng.randrange(len(items))])
    less = [x for x in items if key(x) < pivot]
    equal = [x for x in items if key(x) == pivot]
    more = [x for x in items if key(x) > pivot]
    return quick_sort(less, key, rng) + equal + quick_sort(more, key, rng)


def insertion_sort(items, key=lambda x: x):
    """O(n^2) baseline.  Benchmark only."""
    a = list(items)
    for i in range(1, len(a)):
        cur, k = a[i], key(a[i])
        j = i - 1
        while j >= 0 and key(a[j]) > k:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = cur
    return a
