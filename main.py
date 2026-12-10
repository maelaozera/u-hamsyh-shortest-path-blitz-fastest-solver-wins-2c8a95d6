"""Shortest Path Blitz: fastest exact solver.

Reads one case from /input/<id>.in and writes one answer per query to
/output/<id>.out.  For every query (s, t) the answer is the least total
weight of a directed path from s to t, or -1 when t is unreachable.

Method: one Dijkstra run per distinct query source, with a binary heap
(heapq) and exact Python integers (weights reach 10**12 and path totals
pass 2**53, so floats are never used).  A run stops as soon as every
target asked from that source has been settled, so work is never spent
past the last answer a source needs.

Speed notes:
  * The whole input is parsed at once with map(int, data.split()).
  * Distances live in one array reused across sources; a second array
    stamps each node with the run id that last wrote its distance, so a
    new source never pays an O(N) re-initialisation.
  * Targets of the current source are stamped the same way, so testing
    whether a settled node answers a query is one array lookup.
  * Queries sharing one (s, t) pair are answered together, so a repeated
    pair costs nothing extra.
  * Only the heap, the adjacency lists and three flat arrays are kept;
    imports are minimal to keep interpreter start-up inside the caps.
"""

import os
from heapq import heappop, heappush


def parse_case(data):
    """Parse the whole input into (n, adjacency, queries-by-source, q).

    adj[u] holds (v, w) pairs.  by_src[s][t] is the list of query indices
    asking for the distance from s to t, so each distinct pair is solved
    once however often it is asked.
    """
    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    # Parallel edges and self-loops are kept as given; Dijkstra picks
    # the lightest use.
    adj = [[] for _ in range(n)]
    pos = 3
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        adj[u].append((v, w))

    by_src = {}
    for qi in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        targets = by_src.get(s)
        if targets is None:
            by_src[s] = {t: [qi]}
        else:
            hits = targets.get(t)
            if hits is None:
                targets[t] = [qi]
            else:
                hits.append(qi)

    return n, adj, by_src, q


def dijkstra_from_source(s, targets, adj, dist, dist_run, target_run, run):
    """Dijkstra from s until every target in targets is settled.

    Returns {target: distance} for the targets reached.  dist[u] is
    meaningful only where dist_run[u] == run, and target_run[u] == run
    marks u as a target of the current source, so testing whether a
    settled node answers a query is one array lookup.  Exact Python
    integers are used throughout (path totals pass 2**53).
    """
    found = {}
    remaining = len(targets)
    dist[s] = 0
    dist_run[s] = run
    heap = [(0, s)]
    while heap and remaining:
        d, u = heappop(heap)
        if d != dist[u]:
            continue  # stale heap entry: u was settled cheaper
        if target_run[u] == run:
            found[u] = d
            remaining -= 1
            if not remaining:
                break
        du = d
        for v, w in adj[u]:
            nd = du + w
            if dist_run[v] != run or nd < dist[v]:
                dist[v] = nd
                dist_run[v] = run
                heappush(heap, (nd, v))
    return found


def solve_all(n, adj, by_src, q):
    """Answer every query with one Dijkstra run per distinct source.

    Reuses one distance array across sources, stamped per run, so a new
    source never pays an O(N) re-initialisation.  Unreached targets keep
    their -1 default.
    """
    ans = [-1] * q
    dist = [0] * n
    dist_run = [0] * n
    target_run = [0] * n
    run = 0

    for s, targets in by_src.items():
        run += 1
        for t in targets:
            target_run[t] = run
        found = dijkstra_from_source(
            s, targets, adj, dist, dist_run, target_run, run
        )
        for t, d in found.items():
            for qi in targets[t]:
                ans[qi] = d
    return ans


def main():
    in_dir = "/input"
    in_name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, in_name), "rb") as f:
        data = f.read()

    n, adj, by_src, q = parse_case(data)
    ans = solve_all(n, adj, by_src, q)

    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as f:
        f.write("\n".join(map(str, ans)).encode("ascii"))
        f.write(b"\n")


if __name__ == "__main__":
    main()
