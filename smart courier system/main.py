"""
main.py - Demonstration of the complete courier-planning pipeline.

    python main.py                       # default demo (15 parcels, 12 nodes, 40 kg van)
    python main.py --parcels 30 --capacity 60 --all-trips
    python main.py --plot results/route_map.png
"""
import argparse

from data_generator import generate_parcels, generate_road_network
from knapsack import format_dp_table
from planner import plan_trip, plan_all_trips
from route_planner import simulate_deliveries
from graph import Graph


def banner(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def show_parcels(parcels):
    print(f"{'PID':>4} {'kg':>3} {'prio':>4} {'due(h)':>6} {'dest':>4} {'value':>5}")
    for p in parcels:
        print(f"{p.pid:>4} {p.weight:>3} {p.priority:>4} {p.deadline:>6} {p.destination:>4} {p.value:>5}")


def main():
    ap = argparse.ArgumentParser(description="Intelligent courier planner")
    ap.add_argument("--parcels", type=int, default=15)
    ap.add_argument("--nodes", type=int, default=12, help="graph nodes incl. depot (node 0)")
    ap.add_argument("--capacity", type=int, default=40, help="van capacity in kg")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-2opt", action="store_true", help="disable the 2-opt optimisation")
    ap.add_argument("--all-trips", action="store_true", help="also dispatch follow-up trips")
    ap.add_argument("--plot", metavar="PNG", help="save a map of the route")
    a = ap.parse_args()

    depot = 0
    graph = generate_road_network(a.nodes, a.seed)
    parcels = generate_parcels(a.parcels, a.nodes, a.seed)

    banner("INPUT - parcels waiting at the depot")
    show_parcels(parcels)
    print(f"\nRoad network: {graph.n_nodes} junctions, {graph.n_edges} roads | "
          f"van capacity = {a.capacity} kg")

    r = plan_trip(parcels, graph, depot, a.capacity, use_two_opt=not a.no_2opt)

    banner("STEP 1 - MERGE SORT (earliest deadline, then highest priority)")
    show_parcels(r.sorted_parcels)

    banner("STEP 2 - 0/1 KNAPSACK DP (best parcels for ONE trip)")
    print(format_dp_table(r.sorted_parcels, r.dp_table, a.capacity))
    print(f"\nOptimal total value : {r.best_value}   (greedy value-per-kg heuristic: {r.greedy_value})")
    print(f"Loaded parcels      : {[p.pid for p in r.chosen]}")
    print(f"Load                : {sum(p.weight for p in r.chosen)} / {a.capacity} kg")
    show_parcels(r.chosen)
    print(f"Left for next trip  : {[p.pid for p in r.remaining]}")

    banner("STEP 3 - DIJKSTRA shortest paths from the depot to every stop")
    print(f"Delivery stops: {r.stops}")
    for s in r.stops:
        path = Graph.path_to(r.prevs[depot], depot, s)
        print(f"  depot -> {s:>2}: {r.dist[depot][s]:7.2f} km   via {path}")
    nodes = [depot] + r.stops
    print("\nStop-to-stop shortest distance table (km):")
    print("      " + "".join(f"{b:>8}" for b in nodes))
    for x in nodes:
        print(f"{x:>5} " + "".join(f"{r.dist[x][y]:>8.1f}" for y in nodes))

    banner("STEP 4 - NEAREST-NEIGHBOUR TSP route" + ("" if a.no_2opt else " + 2-opt"))
    print(f"Nearest neighbour : {r.tour_nn}  -> {r.length_nn:.2f} km")
    if not a.no_2opt:
        gain = 100 * (r.length_nn - r.length) / r.length_nn
        print(f"After 2-opt       : {r.tour}  -> {r.length:.2f} km  ({gain:.1f}% shorter)")
    print(f"Full road route   : {r.full_route}")

    banner("DELIVERY SIMULATION (40 km/h, 6 min per stop)")
    rows, back = simulate_deliveries(r.tour, r.dist, r.chosen)
    print(f"{'PID':>4} {'stop':>4} {'ETA(h)':>7} {'due(h)':>7}  status")
    for p, eta, late in rows:
        print(f"{p.pid:>4} {p.destination:>4} {eta:>7.2f} {p.deadline:>7}  {'LATE' if late else 'on time'}")
    n_late = sum(1 for _, _, l in rows if l)
    print(f"\nBack at depot after {back:.2f} h; {n_late} of {len(rows)} parcels would be late "
          "(route ignores deadlines - see README 'Limitations').")

    banner("RUNTIME OF EACH STEP")
    for k, v in r.timings.items():
        print(f"  {k:<18}{v * 1000:9.3f} ms")

    if a.all_trips:
        banner("ALL TRIPS (repeat steps 2-4 until every parcel is delivered)")
        trips = plan_all_trips(parcels, graph, depot, a.capacity, not a.no_2opt)
        print(f"{'trip':>4} {'parcels':>8} {'kg':>4} {'value':>6} {'stops':>6} {'km':>8}")
        for i, t in enumerate(trips, 1):
            print(f"{i:>4} {len(t.chosen):>8} {sum(p.weight for p in t.chosen):>4} "
                  f"{t.best_value:>6} {len(t.stops):>6} {t.length:>8.2f}")
        print(f"Total distance for all trips: {sum(t.length for t in trips):.2f} km")

    if a.plot:
        from visualize import plot_route
        plot_route(graph, r, depot, a.plot)
        print(f"\nRoute map saved to {a.plot}")


if __name__ == "__main__":
    main()
