"""
benchmark.py - Phase 4: performance testing.

    python benchmark.py

Produces (in results/):
    benchmark_results.csv      runtime of each major step per input size
    runtime_by_step.png        log-log chart of the pipeline steps
    sort_comparison.png        merge vs quick vs insertion vs built-in sort
    route_quality.png          nearest neighbour vs nearest neighbour + 2-opt
It also verifies correctness on every run and measures the approximation ratio
of the TSP heuristic against the exact optimum on small instances.
"""
import csv
import os
import random
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import generate_parcels, generate_road_network
from planner import plan_trip
from route_planner import (build_distance_table, nearest_neighbour_tour, two_opt,
                           tour_length, brute_force_tsp)
from sorting import merge_sort, quick_sort, insertion_sort, priority_key

SIZES = [25, 50, 100, 200, 400, 800, 1600]       # number of parcels
REPEATS = 3
OUT = "results"
STEPS = ["sort", "knapsack", "dijkstra", "nearest_neighbour", "two_opt"]


def verify(r, parcels, capacity, graph):
    """Correctness evidence for one run (raises AssertionError on failure)."""
    ids = [p.pid for p in r.sorted_parcels]
    keys = [priority_key(p) for p in r.sorted_parcels]
    assert keys == sorted(keys) and sorted(ids) == sorted(p.pid for p in parcels), "sort"
    assert sum(p.weight for p in r.chosen) <= capacity, "capacity"
    assert r.best_value == sum(p.value for p in r.chosen) >= r.greedy_value, "knapsack"
    assert sorted(r.tour[1:-1]) == r.stops and r.tour[0] == r.tour[-1] == 0, "tour"
    road = sum(dict(graph.adj[a])[b] for a, b in zip(r.full_route, r.full_route[1:]))
    assert abs(road - r.length) < 1e-3, "route length"
    assert r.length <= r.length_nn + 1e-9, "2-opt"


def run_pipeline_benchmark():
    rows = []
    for n in SIZES:
        n_nodes = max(10, n // 2)
        t0 = time.perf_counter()
        graph = generate_road_network(n_nodes, seed=n)
        graph_time = time.perf_counter() - t0
        parcels = generate_parcels(n, n_nodes, seed=n)
        capacity = max(10, int(0.3 * sum(p.weight for p in parcels)))
        runs = []
        for _ in range(REPEATS):
            r = plan_trip(parcels, graph, 0, capacity, use_two_opt=True)
            runs.append(r.timings)
        verify(r, parcels, capacity, graph)
        med = {s: statistics.median(t[s] for t in runs) for s in STEPS}
        row = {"parcels": n, "graph_nodes": n_nodes, "capacity_kg": capacity,
               "parcels_loaded": len(r.chosen), "stops": len(r.stops),
               **{f"{s}_s": med[s] for s in STEPS},
               "graph_build_s": graph_time,
               "dp_value": r.best_value, "greedy_value": r.greedy_value,
               "nn_km": round(r.length_nn, 2), "two_opt_km": round(r.length, 2)}
        rows.append(row)
        print(f"n={n:>5} nodes={n_nodes:>4} cap={capacity:>5} loaded={len(r.chosen):>4} "
              f"stops={len(r.stops):>4} | " + " ".join(f"{s}={med[s]*1000:9.2f}ms" for s in STEPS)
              + "  [verified OK]")
    return rows


def run_sort_benchmark():
    algos = {"merge sort": lambda a: merge_sort(a, priority_key),
             "quick sort": lambda a: quick_sort(a, priority_key),
             "insertion sort": lambda a: insertion_sort(a, priority_key),
             "built-in sorted()": lambda a: sorted(a, key=priority_key)}
    res = {k: [] for k in algos}
    for n in SIZES:
        data = generate_parcels(n, 20, seed=n)
        for name, fn in algos.items():
            best = float("inf")
            for _ in range(REPEATS):
                t0 = time.perf_counter(); fn(data); best = min(best, time.perf_counter() - t0)
            res[name].append(best)
    return res


def approximation_experiment(trials=40, k=8):
    """NN and NN+2-opt versus the exact optimum on instances small enough to brute force."""
    nn_r, opt2_r = [], []
    for seed in range(trials):
        g = generate_road_network(20, seed)
        stops = random.Random(seed).sample(range(1, 20), k)
        dist, _ = build_distance_table(g, 0, stops)
        nn = nearest_neighbour_tour(0, stops, dist)
        best = brute_force_tsp(0, stops, dist)
        nn_r.append(tour_length(nn, dist) / best)
        opt2_r.append(tour_length(two_opt(nn, dist), dist) / best)
    return nn_r, opt2_r


def charts(rows, sort_res):
    ns = [r["parcels"] for r in rows]
    plt.figure(figsize=(8, 5))
    for s in STEPS:
        plt.plot(ns, [max(r[f"{s}_s"], 1e-6) * 1000 for r in rows], marker="o", label=s.replace("_", " "))
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("number of parcels"); plt.ylabel("runtime (ms, log scale)")
    plt.title("Runtime of each pipeline step vs input size"); plt.grid(True, which="both", alpha=.3)
    plt.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/runtime_by_step.png", dpi=140); plt.close()

    plt.figure(figsize=(8, 5))
    for name, ys in sort_res.items():
        plt.plot(ns, [y * 1000 for y in ys], marker="o", label=name)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("number of parcels"); plt.ylabel("runtime (ms, log scale)")
    plt.title("Sorting algorithm comparison"); plt.grid(True, which="both", alpha=.3)
    plt.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/sort_comparison.png", dpi=140); plt.close()

    plt.figure(figsize=(8, 5))
    x = range(len(ns)); w = 0.38
    plt.bar([i - w / 2 for i in x], [r["nn_km"] for r in rows], w, label="nearest neighbour")
    plt.bar([i + w / 2 for i in x], [r["two_opt_km"] for r in rows], w, label="+ 2-opt")
    plt.xticks(list(x), [f"{r['parcels']}\n({r['stops']} stops)" for r in rows])
    plt.xlabel("parcels (stops on the trip)"); plt.ylabel("route length (km)")
    plt.title("Route length: nearest neighbour vs 2-opt"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/route_quality.png", dpi=140); plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== Pipeline benchmark (median of %d runs) ==" % REPEATS)
    rows = run_pipeline_benchmark()
    with open(f"{OUT}/benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    print("\n== Sorting comparison (best of %d, ms) ==" % REPEATS)
    sort_res = run_sort_benchmark()
    print(f"{'n':>6} " + " ".join(f"{k:>18}" for k in sort_res))
    for i, n in enumerate(SIZES):
        print(f"{n:>6} " + " ".join(f"{sort_res[k][i]*1000:>18.3f}" for k in sort_res))

    print("\n== TSP approximation quality vs exact optimum (8 stops, 40 instances) ==")
    nn_r, o2_r = approximation_experiment()
    print(f"nearest neighbour : mean ratio {statistics.mean(nn_r):.3f}, worst {max(nn_r):.3f}")
    print(f"NN + 2-opt        : mean ratio {statistics.mean(o2_r):.3f}, worst {max(o2_r):.3f}")

    charts(rows, sort_res)
    print("\nSaved results/benchmark_results.csv and 3 charts.")


if __name__ == "__main__":
    main()
