"""Standard-library metrics, with reconstruction's exact pair/tie conventions."""
from bisect import bisect_left
import math
from statistics import mean


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + end - 1) / 2 + 1
        start = end
    return result


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = mean(a), mean(b)
    xx = sum((v - ma) ** 2 for v in a)
    yy = sum((v - mb) ** 2 for v in b)
    if not xx or not yy:
        return float('nan')
    return sum((v-ma)*(w-mb) for v, w in zip(a, b)) / math.sqrt(xx*yy)


def cindex(y, scores, dmin):
    """O(n log n); unordered row pairs, abs(dy)>=dmin, score ties=1/2."""
    order = sorted(range(len(y)), key=y.__getitem__)
    ys = [y[i] for i in order]
    unique = sorted(set(scores))
    rank = [bisect_left(unique, scores[i]) + 1 for i in order]
    tree = [0] * (len(unique) + 1)
    def prefix(i):
        result = 0
        while i:
            result += tree[i]
            i -= i & -i
        return result
    left = total = twice = 0
    for j in range(len(ys)):
        while left < j and ys[j] - ys[left] >= dmin:
            k = rank[left]
            while k < len(tree):
                tree[k] += 1
                k += k & -k
            left += 1
        less = prefix(rank[j] - 1)
        equal = prefix(rank[j]) - less
        total += left
        twice += 2 * less + equal
    return (twice / (2*total) if total else float('nan')), total

