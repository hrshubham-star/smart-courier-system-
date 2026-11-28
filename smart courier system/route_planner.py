"""
route_planner.py - Delivery route (Phase 3).

Idea:  Dijkstra gives the TRUE road distance between any two stops.  We run it
       from every stop to build a complete "distance between stops" table, then
       solve the Travelling Salesman Problem on that table with the
       NEAREST-NEIGHBOUR approximation (always drive to the closest unvisited
       stop).  TSP is NP-hard, so an exact answer is impossible for big trips;
       nearest neighbour runs in O(k^2) for k stops and is typically 10-25 %
       longer than optimal.  An optional 2-opt pass (Phase 4 optimisation)
       removes crossing legs to shorten the tour further.
"""
import itertools


def build_distance_table(graph, depot, stops):
    """Run Dijkstra from the depot and every stop.
    Returns (dist[a][b], prev[a]) restricted to the stops of interest."""
    nodes = [depot] + list(stops)
    dist, prevs = {}, {}
    for a in nodes:
        d, p = graph.dijkstra(a, targets=nodes)
        dist[a] = {b: d[b] for b in nodes}
        prevs[a] = p
    return dist, prevs


def nearest_neighbour_tour(depot, stops, dist):
    """Greedy TSP approximation.  Returns closed tour [depot, ..., depot]."""
    unvisited, tour, cur = set(stops), [depot], depot
    while unvisited:
        nxt = min(unvisited, key=lambda s: (dist[cur][s], s))
        tour.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    tour.append(depot)
    return tour


def two_opt(tour, dist):
    """Local search: reverse a segment whenever that shortens the tour."""
    t = list(tour)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                a, b, c, d = t[i - 1], t[i], t[j], t[j + 1]
                if dist[a][c] + dist[b][d] < dist[a][b] + dist[c][d] - 1e-9:
                    t[i:j + 1] = reversed(t[i:j + 1])
                    improved = True
    return t


def tour_length(tour, dist):
    return sum(dist[a][b] for a, b in zip(tour, tour[1:]))


def expand_route(tour, prevs, graph):
    """Turn the stop-to-stop tour into the full list of road junctions driven."""
    full = [tour[0]]
    for a, b in zip(tour, tour[1:]):
        full.extend(graph.path_to(prevs[a], a, b)[1:])
    return full


def brute_force_tsp(depot, stops, dist):
    """Exact optimum by trying every order (only for <= 9 stops; used to
    measure how good the approximation is)."""
    best = float("inf")
    for perm in itertools.permutations(stops):
        best = min(best, tour_length([depot, *perm, depot], dist))
    return best


def simulate_deliveries(tour, dist, parcels, speed_kmh=40.0, service_h=0.1):
    """Drive the tour, record arrival time per stop and flag late parcels."""
    t, arrival = 0.0, {}
    for a, b in zip(tour, tour[1:]):
        t += dist[a][b] / speed_kmh
        if b not in arrival:
            arrival[b] = t
            t += service_h
    rows = [(p, arrival[p.destination], arrival[p.destination] > p.deadline) for p in parcels]
    return rows, t
