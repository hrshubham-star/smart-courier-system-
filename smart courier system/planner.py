"""
planner.py - Glue module: runs the whole pipeline and times each major step.

    parcels --merge sort--> priority order --0/1 DP--> trip load
            --Dijkstra x k--> stop-to-stop distances --nearest neighbour (+2-opt)--> route
"""
import time
from dataclasses import dataclass, field

from sorting import merge_sort, priority_key
from knapsack import knapsack_dp, knapsack_greedy
from route_planner import (build_distance_table, nearest_neighbour_tour, two_opt,
                           tour_length, expand_route)


@dataclass
class PlanResult:
    sorted_parcels: list
    chosen: list
    best_value: int
    dp_table: list
    greedy_value: int
    stops: list
    dist: dict
    prevs: dict
    tour_nn: list
    length_nn: float
    tour: list              # final tour (2-opt if enabled, else NN)
    length: float
    full_route: list
    remaining: list
    timings: dict = field(default_factory=dict)


def plan_trip(parcels, graph, depot, capacity, use_two_opt=False):
    timings = {}

    def timed(name, fn, *a):
        t0 = time.perf_counter()
        out = fn(*a)
        timings[name] = time.perf_counter() - t0
        return out

    ordered = timed("sort", merge_sort, parcels, priority_key)
    best_value, chosen, dp = timed("knapsack", knapsack_dp, ordered, capacity)
    greedy_value, _ = knapsack_greedy(ordered, capacity)

    stops = sorted({p.destination for p in chosen})
    dist, prevs = timed("dijkstra", build_distance_table, graph, depot, stops)
    tour_nn = timed("nearest_neighbour", nearest_neighbour_tour, depot, stops, dist)
    length_nn = tour_length(tour_nn, dist)

    tour, length = tour_nn, length_nn
    if use_two_opt:
        tour = timed("two_opt", two_opt, tour_nn, dist)
        length = tour_length(tour, dist)

    full = expand_route(tour, prevs, graph)
    chosen_ids = {p.pid for p in chosen}
    remaining = [p for p in ordered if p.pid not in chosen_ids]
    return PlanResult(ordered, chosen, best_value, dp, greedy_value, stops, dist, prevs,
                      tour_nn, length_nn, tour, length, full, remaining, timings)


def plan_all_trips(parcels, graph, depot, capacity, use_two_opt=True):
    """Keep dispatching trips until every deliverable parcel has gone out."""
    trips, left = [], [p for p in parcels if p.weight <= capacity]
    while left:
        r = plan_trip(left, graph, depot, capacity, use_two_opt)
        if not r.chosen:
            break
        trips.append(r)
        left = r.remaining
    return trips
