from os import listdir
from sys import stdin, stdout

BITS = [1 << i for i in range(64)]


def clique_size(adj, verts):
    # Maximum independent set size in the graph with adjacency bitmasks
    # adj[], over the vertex list verts, as a maximum clique in the
    # complement graph. Vertices are remapped in ascending degree order
    # (descending complement degree) and a greedy colouring of the
    # complement bounds every branch (Tomita-style branch and bound).
    verts = sorted(verts, key=lambda v: adj[v].bit_count())
    n = len(verts)
    pos = [-1] * 64
    for i, v in enumerate(verts):
        pos[v] = i
    full = (1 << n) - 1
    comp = [0] * n
    for i, v in enumerate(verts):
        mask = 0
        nb = adj[v]
        while nb:
            bit = nb & -nb
            j = pos[bit.bit_length() - 1]
            if j >= 0:
                mask |= BITS[j]
            nb ^= bit
        comp[i] = full & ~mask & ~BITS[i]

    # Lower bounds from two greedy independent sets: one in the remapped
    # order, one always taking a minimum-degree vertex of what remains.
    best = 0
    cand = full
    for v in range(n):
        if cand & BITS[v]:
            best += 1
            cand &= comp[v]
    cand = full
    greedy = 0
    while cand:
        pick = -1
        pick_deg = -1
        rest = cand
        while rest:
            bit = rest & -rest
            v = bit.bit_length() - 1
            deg = (comp[v] & cand).bit_count()
            if deg > pick_deg:
                pick_deg = deg
                pick = v
            rest ^= bit
        greedy += 1
        cand &= comp[pick]
    if greedy > best:
        best = greedy

    def expand(cand, depth):
        nonlocal best
        # Greedy colouring: same-colour vertices are pairwise
        # non-adjacent in the complement, so no clique through a vertex
        # coloured c can exceed depth + c.
        order = []
        bounds = []
        colour = 0
        pool = cand
        while pool:
            colour += 1
            avail = pool
            while avail:
                bit = avail & -avail
                v = bit.bit_length() - 1
                order.append(v)
                bounds.append(colour)
                pool ^= bit
                avail &= ~bit
                avail &= ~comp[v]
        if depth + colour <= best:
            return
        for i in range(len(order) - 1, -1, -1):
            if depth + bounds[i] <= best:
                return
            v = order[i]
            nxt = cand & comp[v]
            if nxt:
                expand(nxt, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            cand &= ~BITS[v]

    expand(full, 0)
    return best


def alpha(adj, verts):
    # Exact maximum independent set size over vertex bitmask verts.
    # Isolated vertices are always taken; some optimum contains any
    # leaf, so a leaf and its neighbour leave together for +1; the
    # rest splits into connected components solved separately.
    total = 0
    stack = [verts]
    while stack:
        mask = stack.pop()
        while True:
            rest = mask
            leaf = -1
            leaf_nb = -1
            isolated = 0
            while rest:
                bit = rest & -rest
                v = bit.bit_length() - 1
                nb = adj[v] & mask
                deg = nb.bit_count()
                if deg == 0:
                    isolated += 1
                    mask ^= bit
                elif deg == 1:
                    leaf = v
                    leaf_nb = nb.bit_length() - 1
                rest ^= bit
            total += isolated
            if leaf >= 0:
                total += 1
                mask &= ~BITS[leaf] & ~BITS[leaf_nb]
                continue
            break
        if not mask:
            continue
        first = (mask & -mask).bit_length() - 1
        component = BITS[first]
        frontier = component
        while frontier:
            nxt = 0
            rest = frontier
            while rest:
                bit = rest & -rest
                nxt |= adj[bit.bit_length() - 1]
                rest ^= bit
            frontier = nxt & mask & ~component
            component |= frontier
        if component != mask:
            stack.append(mask & ~component)
            stack.append(component)
            continue
        verts_list = []
        rest = mask
        while rest:
            bit = rest & -rest
            verts_list.append(bit.bit_length() - 1)
            rest ^= bit
        total += clique_size(adj, verts_list)
    return total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        end = pos + 2 * m
        for u, v in zip(nums[pos:end:2], nums[pos + 1:end:2]):
            adj[u] |= BITS[v]
            adj[v] |= BITS[u]
        pos = end
        # alpha() counts isolated vertices itself, so the cover is
        # n - alpha over all vertices (complement of a maximum
        # independent set is a minimum vertex cover).
        cover = n - alpha(adj, (1 << n) - 1)
        out.append(str(cover))
    return "\n".join(out) + "\n"


def main():
    # Grading: the batch is the only file in /input and answers go to
    # the matching /output/<id>.out; stdin/stdout are not read there.
    # The stdin path only serves local checks of the public sample.
    try:
        names = listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        with open("/output/" + out_name, "w") as fh:
            fh.write(solve(data))
    else:
        stdout.write(solve(stdin.buffer.read()))


if __name__ == "__main__":
    main()
