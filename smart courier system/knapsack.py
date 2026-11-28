"""
knapsack.py - Box filling with 0/1 Dynamic Programming (Phase 2, step 2).

Problem : choose parcels for ONE trip so that total weight <= van capacity
          and total value (priority + urgency) is as large as possible.
Recurrence (i = first i parcels, c = capacity left):
          dp[i][c] = dp[i-1][c]                                   if w_i > c
          dp[i][c] = max(dp[i-1][c], dp[i-1][c - w_i] + v_i)      otherwise
Time O(n*W)   Space O(n*W)  (the full table is kept so we can back-track the answer).
"""


def knapsack_dp(parcels, capacity):
    """Return (best_value, chosen_parcels, dp_table)."""
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = parcels[i - 1].weight, parcels[i - 1].value
        prev, row = dp[i - 1], dp[i]
        for c in range(capacity + 1):
            row[c] = prev[c]                           # skip parcel i
            if w <= c and prev[c - w] + v > row[c]:    # take parcel i
                row[c] = prev[c - w] + v

    # Back-track: if the value changed between row i-1 and i, parcel i was taken.
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(parcels[i - 1])
            c -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


def knapsack_greedy(parcels, capacity):
    """Value-per-kg greedy heuristic - used only to show DP is better."""
    best, load, total = [], 0, 0
    for p in sorted(parcels, key=lambda p: p.value / p.weight, reverse=True):
        if load + p.weight <= capacity:
            best.append(p); load += p.weight; total += p.value
    return total, best


def format_dp_table(parcels, dp, capacity, max_cols=11):
    """Pretty-print the DP table (sampled columns so it fits on screen)."""
    step = max(1, capacity // (max_cols - 1))
    cols = list(range(0, capacity + 1, step))
    if cols[-1] != capacity:
        cols.append(capacity)
    lines = ["capacity c -> " + " ".join(f"{c:>5}" for c in cols)]
    for i, row in enumerate(dp):
        label = "no parcels  " if i == 0 else f"+ P{parcels[i-1].pid:<3}(w={parcels[i-1].weight:>2})"
        lines.append(f"{label:<13} " + " ".join(f"{row[c]:>5}" for c in cols))
    return "\n".join(lines)
