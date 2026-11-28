"""
graph.py - Road network + Dijkstra's shortest-path algorithm (Phase 3).

Representation : ADJACENCY LIST  {node: [(neighbour, distance_km), ...]}
    Road networks are sparse (E ~ 3-4 * V), so a list uses O(V+E) memory,
    whereas an adjacency matrix would waste O(V^2).
Dijkstra       : binary-heap version, O((V + E) log V).  Valid because all
                 road lengths are non-negative.
"""
import heapq
import math
import random


class Graph:
    def __init__(self):
        self.adj = {}
        self.coords = {}

    def add_node(self, node, xy=None):
        self.adj.setdefault(node, [])
        if xy is not None:
            self.coords[node] = xy

    def add_edge(self, u, v, w):
        """Undirected road of length w."""
        self.add_node(u); self.add_node(v)
        self.adj[u].append((v, w))
        self.adj[v].append((u, w))

    @property
    def n_nodes(self):
        return len(self.adj)

    @property
    def n_edges(self):
        return sum(len(v) for v in self.adj.values()) // 2

    def dijkstra(self, source, targets=None):
        """Shortest distances from `source`.  Returns (dist, prev).
        If `targets` is given the search stops once all of them are settled."""
        dist = {source: 0.0}
        prev = {}
        heap = [(0.0, source)]
        done = set()
        remaining = set(targets) if targets else None
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if remaining is not None:
                remaining.discard(u)
                if not remaining:
                    break
            for v, w in self.adj[u]:
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        return dist, prev

    @staticmethod
    def path_to(prev, source, target):
        """Rebuild the node list source -> target from the `prev` map."""
        path = [target]
        while path[-1] != source:
            path.append(prev[path[-1]])
        return path[::-1]


def generate_road_network(n_nodes, seed=0, k=3, size=100.0):
    """Random connected road map on a size x size km square.

    1. Place nodes at random.
    2. Build a minimum spanning tree (Prim) -> guarantees the graph is connected.
    3. Add each node's k nearest neighbours -> creates alternative routes.
    4. Road length = straight-line distance * random factor in [1.0, 1.3].
    Node 0 is the depot.
    """
    rng = random.Random(seed)
    pts = [(rng.uniform(0, size), rng.uniform(0, size)) for _ in range(n_nodes)]
    d = lambda a, b: math.dist(pts[a], pts[b])
    edges = set()

    in_tree = [False] * n_nodes
    best = [math.inf] * n_nodes
    parent = [-1] * n_nodes
    best[0] = 0.0
    for _ in range(n_nodes):
        u = min((i for i in range(n_nodes) if not in_tree[i]), key=lambda i: best[i])
        in_tree[u] = True
        if parent[u] >= 0:
            edges.add((min(u, parent[u]), max(u, parent[u])))
        for v in range(n_nodes):
            if not in_tree[v] and d(u, v) < best[v]:
                best[v], parent[v] = d(u, v), u

    for u in range(n_nodes):
        near = sorted((v for v in range(n_nodes) if v != u), key=lambda v: d(u, v))[:k]
        for v in near:
            edges.add((min(u, v), max(u, v)))

    g = Graph()
    for i, p in enumerate(pts):
        g.add_node(i, p)
    for u, v in sorted(edges):
        g.add_edge(u, v, round(d(u, v) * rng.uniform(1.0, 1.3), 2))
    return g
