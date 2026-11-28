"""Correctness tests.  Run:  python -m unittest discover -s tests -v"""
import itertools
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generator import generate_parcels, generate_road_network
from knapsack import knapsack_dp, knapsack_greedy
from planner import plan_trip, plan_all_trips
from route_planner import (build_distance_table, nearest_neighbour_tour, two_opt,
                           tour_length, brute_force_tsp)
from sorting import merge_sort, quick_sort, insertion_sort, priority_key


class TestSorting(unittest.TestCase):
    def test_matches_builtin(self):
        for seed in range(10):
            ps = generate_parcels(200, 30, seed)
            expected = sorted(ps, key=priority_key)
            self.assertEqual(merge_sort(ps, priority_key), expected)
            self.assertEqual(quick_sort(ps, priority_key), expected)
            self.assertEqual(insertion_sort(ps, priority_key), expected)

    def test_stable(self):
        data = [(1, "a"), (0, "b"), (1, "c"), (0, "d")]
        self.assertEqual(merge_sort(data, key=lambda x: x[0]),
                         [(0, "b"), (0, "d"), (1, "a"), (1, "c")])

    def test_edge_cases(self):
        self.assertEqual(merge_sort([]), [])
        self.assertEqual(merge_sort([5]), [5])


class TestKnapsack(unittest.TestCase):
    def brute(self, ps, cap):
        best = 0
        for r in range(len(ps) + 1):
            for combo in itertools.combinations(ps, r):
                if sum(p.weight for p in combo) <= cap:
                    best = max(best, sum(p.value for p in combo))
        return best

    def test_optimal_vs_brute_force(self):
        for seed in range(25):
            ps = generate_parcels(11, 10, seed)
            cap = random.Random(seed).randint(5, 50)
            value, chosen, _ = knapsack_dp(ps, cap)
            self.assertEqual(value, self.brute(ps, cap))
            self.assertEqual(value, sum(p.value for p in chosen))
            self.assertLessEqual(sum(p.weight for p in chosen), cap)

    def test_dp_never_worse_than_greedy(self):
        for seed in range(25):
            ps = generate_parcels(40, 10, seed)
            self.assertGreaterEqual(knapsack_dp(ps, 60)[0], knapsack_greedy(ps, 60)[0])

    def test_zero_capacity(self):
        self.assertEqual(knapsack_dp(generate_parcels(5, 5), 0)[:2], (0, []))


class TestGraph(unittest.TestCase):
    def bellman_ford(self, g, src):
        d = {n: math.inf for n in g.adj}
        d[src] = 0
        for _ in range(g.n_nodes - 1):
            for u, nb in g.adj.items():
                for v, w in nb:
                    d[v] = min(d[v], d[u] + w)
        return d

    def test_dijkstra_vs_bellman_ford(self):
        for seed in range(5):
            g = generate_road_network(40, seed)
            dist, _ = g.dijkstra(0)
            ref = self.bellman_ford(g, 0)
            for n in g.adj:
                self.assertAlmostEqual(dist[n], ref[n], places=6)

    def test_graph_connected_and_path_valid(self):
        g = generate_road_network(60, 3)
        dist, prev = g.dijkstra(0)
        self.assertEqual(len(dist), 60)
        path = g.path_to(prev, 0, 59)
        total = sum(dict(g.adj[a])[b] for a, b in zip(path, path[1:]))
        self.assertAlmostEqual(total, dist[59], places=6)


class TestRoute(unittest.TestCase):
    def test_tours_valid_and_bounded(self):
        for seed in range(15):
            g = generate_road_network(14, seed)
            stops = random.Random(seed).sample(range(1, 14), 7)
            dist, _ = build_distance_table(g, 0, stops)
            nn = nearest_neighbour_tour(0, stops, dist)
            opt2 = two_opt(nn, dist)
            best = brute_force_tsp(0, stops, dist)
            for t in (nn, opt2):
                self.assertEqual(t[0], 0); self.assertEqual(t[-1], 0)
                self.assertEqual(sorted(t[1:-1]), sorted(stops))
            self.assertGreaterEqual(tour_length(nn, dist), best - 1e-9)
            self.assertLessEqual(tour_length(opt2, dist), tour_length(nn, dist) + 1e-9)


class TestPipeline(unittest.TestCase):
    def test_trip_constraints(self):
        g = generate_road_network(30, 1)
        ps = generate_parcels(80, 30, 1)
        r = plan_trip(ps, g, 0, 50, use_two_opt=True)
        self.assertLessEqual(sum(p.weight for p in r.chosen), 50)
        self.assertEqual(len(r.chosen) + len(r.remaining), 80)
        self.assertEqual(r.full_route[0], 0); self.assertEqual(r.full_route[-1], 0)
        # length of the expanded road route must equal the tour length
        total = sum(dict(g.adj[a])[b] for a, b in zip(r.full_route, r.full_route[1:]))
        self.assertAlmostEqual(total, r.length, places=4)

    def test_all_parcels_delivered_once(self):
        g = generate_road_network(20, 2)
        ps = generate_parcels(60, 20, 2)
        trips = plan_all_trips(ps, g, 0, 40)
        ids = [p.pid for t in trips for p in t.chosen]
        self.assertEqual(sorted(ids), sorted(p.pid for p in ps))


if __name__ == "__main__":
    unittest.main()
