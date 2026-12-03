"""Split collective time into transfer and wait, and measure pipeline bubbles, across ranks.

An NCCL (or DeepEP) kernel starts on a rank when that rank reaches the collective, then spins until
every peer has arrived; only then does data move, and the ranks finish together. So for one
collective across the ranks of its group:
- last arrival = the latest kernel start;
- transfer = end - last arrival (the data movement);
- wait of a rank = last arrival - its own start (spinning for slower peers).
wait + transfer is about each rank's kernel time, so the split adds up to what the trace shows.

Groups come from the rank names (dpD_ppP_tpT_..._rankR): a collective runs over the TP group (same
dp and pp) when TP is larger than 1, else over the DP / EP group (same pp and tp); a broadcast
(SPANNING) runs over every rank: with PP, the last stage sends its sampled tokens to all. The same
collective is found on every rank of its group by its end time, walking the ranks' sequences in
order, so windows that start a step apart still match; an instance missing on a rank (cut off by
the window) is dropped.

PP stages send activations to the next with SendRecv kernels. The sender's and the receiver's
kernel of one transfer end together; the receiver's wait (the sender started later) is the stage
waiting for the one before it, the pipeline bubble; the sender's wait is back-pressure from the next
stage. A middle stage sends and receives with the same kernel, so pairs are found between stage i
and i+1 by end time, and the direction comes from the stage order.

Ranks on one node share a clock. Across nodes, one offset per node is estimated as the most common
difference between the end times of a collective that spans nodes and ends together on its ranks
(a broadcast, or a DP/EP collective across nodes), MAX_OFFSET_US at most. A window without one uses
the offsets of another window of the run. Send/receive pairs do not end together (the receiver
finishes once the data has crossed the network), so they set the clock only when nothing else can,
and the output says so. The offsets and their source are reported, so a bad alignment shows.
"""

from __future__ import annotations

import bisect
import re
import statistics
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

# The ends of one collective on its ranks fall within this (us), or SPACING_SHARE of the usual gap
# between that operation's kernels: a broadcast is a ring, so its ranks finish up to a fraction of
# a ms apart, and broadcasts come ~100 ms apart (Megachonk), while all-gathers come ~0.7 ms apart.
TOLERANCE_US = 50.0
SPACING_SHARE = 0.25
# Operations whose group spans every rank of the window: the last PP stage broadcasts its sampled
# tokens to all ranks (Megachonk TP4 x PP4: 40 broadcasts per 20-step window on every stage).
SPANNING = ("Broadcast",)
# Clocks of two nodes differ by at most this (us); the offset is the most common end difference.
MAX_OFFSET_US = 20_000.0
OFFSET_BIN_US = 2.0
OFFSET_EVENTS = 400  # reference kernels used to estimate an offset
LAYOUT = re.compile(r"dp(\d+)_pp(\d+)_tp(\d+)")
OPERATION = re.compile(r"nccl(?:Dev)?Kernel_([A-Za-z]+?)(?:_|\(|$)")
DEEPEP = re.compile(r"(?<![A-Za-z_])(dispatch|combine)(?![A-Za-z_])")
SEND_RECV = "SendRecv"


def operation(name: str) -> str:
    if match := OPERATION.search(name):
        return match[1]
    if match := DEEPEP.search(name):
        return f"deepep_{match[1]}"
    return name.split("(")[0][:40]


def layout(rank: str) -> tuple[int, int, int] | None:
    match = LAYOUT.search(rank)
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def node(trace: dict[str, Any]) -> str:
    return Path(trace["file"]).parent.parent.name


# A rank's communication kernels (operation, start, end); none for a trace summarized without them.
def comm(trace: dict[str, Any]) -> list[tuple[str, float, float]]:
    return trace.get("_comm") or []


# The most common difference b - a between end times (us), within MAX_OFFSET_US; None if no pair.
def offset(a: list[float], b: list[float]) -> float | None:
    diffs = []
    for end in a[:OFFSET_EVENTS]:
        low, high = bisect.bisect_left(b, end - MAX_OFFSET_US), bisect.bisect_right(b, end + MAX_OFFSET_US)
        diffs.extend(other - end for other in b[low:high])
    if not diffs:
        return None
    mode = Counter(round(d / OFFSET_BIN_US) for d in diffs).most_common(1)[0][0] * OFFSET_BIN_US
    return statistics.median(d for d in diffs if abs(d - mode) <= 2 * OFFSET_BIN_US)


def tolerance(kernels: dict[str, list[tuple[float, float]]]) -> float:
    ends = [end for _, end in next(iter(kernels.values()))]
    gaps = [b - a for a, b in pairwise(ends)]
    return max(TOLERANCE_US, SPACING_SHARE * statistics.median(gaps)) if gaps else TOLERANCE_US


# Instances of one collective: walk the ranks' kernels (start, end; clock-corrected, in end order)
# together; when all current ends agree within `tolerance` it is one instance, else the earliest
# end has no partner and is skipped.
def match(kernels: dict[str, list[tuple[float, float]]]) -> tuple[list[dict[str, tuple[float, float]]], int]:
    limit = tolerance(kernels)
    position = dict.fromkeys(kernels, 0)
    instances, skipped = [], 0
    while all(position[r] < len(kernels[r]) for r in kernels):
        current = {r: kernels[r][position[r]] for r in kernels}
        ends = [end for _, end in current.values()]
        if max(ends) - min(ends) <= limit:
            instances.append(current)
            for r in position:
                position[r] += 1
        else:
            earliest = min(current, key=lambda r: current[r][1])
            position[earliest] += 1
            skipped += 1
    return instances, skipped + sum(len(kernels[r]) - position[r] for r in kernels)


def node_offsets(traces: list[dict[str, Any]], op: str) -> dict[str, float]:
    by_node: dict[str, dict[str, Any]] = {}
    for trace in traces:
        by_node.setdefault(node(trace), trace)
    nodes = sorted(by_node)
    reference = [end for o, _, end in comm(by_node[nodes[0]]) if o == op]
    found = {nodes[0]: 0.0}
    for other in nodes[1:]:
        delta = offset(reference, [end for o, _, end in comm(by_node[other]) if o == op])
        found[other] = -(delta or 0.0)  # added to that node's times to bring them onto the reference clock
    return found


# Time inside [start, stop] covered by sorted, disjoint intervals (starts, ends).
def covered(intervals: tuple[list[float], list[float]], start: float, stop: float) -> float:
    starts, ends = intervals
    total, i = 0.0, max(bisect.bisect_right(starts, start) - 1, 0)
    while i < len(starts) and starts[i] < stop:
        total += max(min(ends[i], stop) - max(starts[i], start), 0.0)
        i += 1
    return total


# Per rank: wait, transfer, and the part of the wait other kernels kept the GPU busy (a collective
# on a side stream overlaps compute; one on the compute stream blocks it). `compute` maps a rank to
# its non-communication kernel intervals, on the same clock as the instances.
def split(instances: list[dict[str, tuple[float, float]]], compute: dict[str, tuple[list[float], list[float]]]
          ) -> tuple[dict[str, float], dict[str, float], dict[str, float], Counter, list[float]]:
    wait: dict[str, float] = {}
    transfer: dict[str, float] = {}
    overlapped: dict[str, float] = {}
    last_counts: Counter = Counter()
    waits: list[float] = []
    for instance in instances:
        last_rank = max(instance, key=lambda r: instance[r][0])
        last = instance[last_rank][0]
        end = statistics.median(e for _, e in instance.values())
        last_counts[last_rank] += 1
        for rank, (start, _) in instance.items():
            wait[rank] = wait.get(rank, 0.0) + (last - start)
            transfer[rank] = transfer.get(rank, 0.0) + max(end - last, 0.0)
            if rank in compute and last > start:
                overlapped[rank] = overlapped.get(rank, 0.0) + covered(compute[rank], start, last)
            waits.append(last - start)
    return wait, transfer, overlapped, last_counts, waits


def p90(values: list[float]) -> float:
    return statistics.quantiles(values, n=10)[-1] if len(values) > 1 else (values[0] if values else 0.0)


# The collectives of one window, split into wait and transfer per group and operation, and the clock
# offsets per node from the matched operation that spans the most nodes (with its name), if any.
def group_collectives(ranks: list[dict[str, Any]], raw: list[dict[str, Any]],
                      label: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float] | None, str | None]:
    layouts = {t["rank"]: found for t in ranks if (found := layout(t["rank"])) is not None}
    if len(layouts) < len(ranks):
        return {}, None, None
    tp_size = len({v[2] for v in layouts.values()})
    kind = "tp" if tp_size > 1 else "dp"
    groups: dict[str, list[dict[str, Any]]] = {}
    for trace in ranks:
        dp, pp, tp = layouts[trace["rank"]]
        groups.setdefault(f"{kind}-dp{dp}-pp{pp}" if tp_size > 1 else f"{kind}-tp{tp}-pp{pp}", []).append(trace)
    # (group name, its ranks, the operations it runs)
    plan = [(name, members, sorted({o for t in members for o, _, _ in comm(t)} - {SEND_RECV, *SPANNING}))
            for name, members in sorted(groups.items())]
    plan.append(("all", ranks, sorted({o for t in ranks for o, _, _ in comm(t)} & set(SPANNING))))
    result: dict[str, Any] = {}
    clock: dict[str, float] | None = None
    clock_from: str | None = None
    for name, members, operations in plan:
        if len(members) < 2:
            continue
        for op in operations:
            offsets = node_offsets(members, op)
            kernels = {t["rank"]: sorted(((s + offsets[node(t)], e + offsets[node(t)]) for o, s, e in comm(t) if o == op),
                                         key=lambda k: k[1]) for t in members}
            instances, unmatched = match(kernels)
            if not instances:
                continue
            if len(offsets) > 1 and (clock is None or len(offsets) > len(clock)):
                clock, clock_from = offsets, f"{op} ({name})"
            compute = {t["rank"]: ([a + offsets[node(t)] for a in t["_compute"][0]], [b + offsets[node(t)] for b in t["_compute"][1]])
                       for t in members if "_compute" in t}
            wait, transfer, overlapped, last_counts, waits = split(instances, compute)
            total_wait = sum(wait.values())
            result.setdefault(name, {})[op] = {
                "ranks": len(members), "instances": len(instances), "unmatched": unmatched,
                "wait_ms": {r: round(v / 1000, 3) for r, v in sorted(wait.items())},
                "overlapped_share": round(sum(overlapped.values()) / total_wait, 3) if total_wait else None,
                "transfer_ms": round(statistics.fmean(transfer.values()) / 1000, 3),
                "wait_p90_us": round(p90(waits), 1),
                "last": {r: n for r, n in last_counts.most_common()},
                **({"clock_offsets_us": {n: round(v, 1) for n, v in offsets.items()}} if len(offsets) > 1 else {})}
            raw.extend({**label, "op": op, "group": name,
                        "ranks": {r: [round(s, 3), round(e, 3)] for r, (s, e) in instance.items()}} for instance in instances)
    return result, clock, clock_from


# Stage i's SendRecv kernels paired with stage i+1's (same dp, tp 0: TP ranks move together), on the
# window's clock (`clock`: offset per node, from group_collectives or another window). The receiver
# ends later than the sender by the network time: its most common value is `latency_us`, and pairs
# are matched around it.
def pipeline(ranks: list[dict[str, Any]], raw: list[dict[str, Any]], label: dict[str, Any],
             clock: dict[str, float] | None, clock_from: str | None) -> dict[str, Any]:
    by_layout = {found: t for t in ranks if (found := layout(t["rank"])) is not None}
    if len({pp for _, pp, _ in by_layout}) < 2:
        return {}
    nodes = {node(t) for t in ranks}
    if len(nodes) > 1 and not (clock and nodes <= set(clock)):
        clock, clock_from = node_offsets(ranks, SEND_RECV), "SendRecv (approximate: includes the network time)"
    clock = clock or dict.fromkeys(nodes, 0.0)
    result: dict[str, Any] = {}
    for (dp, pp, tp), sender in sorted(by_layout.items()):
        receiver = by_layout.get((dp, pp + 1, tp))
        if receiver is None or tp != 0:
            continue
        shift_s, shift_r = clock.get(node(sender), 0.0), clock.get(node(receiver), 0.0)
        sent = sorted(((s + shift_s, e + shift_s) for o, s, e in comm(sender) if o == SEND_RECV), key=lambda k: k[1])
        received = sorted(((s + shift_r, e + shift_r) for o, s, e in comm(receiver) if o == SEND_RECV), key=lambda k: k[1])
        latency = offset([e for _, e in sent], [e for _, e in received]) or 0.0
        ends = [e for _, e in received]
        pairs, used = [], set()
        for start, end in sent:
            i = bisect.bisect_left(ends, end + latency - TOLERANCE_US)
            while i < len(ends) and ends[i] <= end + latency + TOLERANCE_US:
                if i not in used:
                    used.add(i)
                    pairs.append(((start, end), received[i]))
                    break
                i += 1
        if not pairs:
            continue
        recv_wait = sum(max(s[0] - r[0], 0.0) for s, r in pairs)
        send_wait = sum(max(r[0] - s[0], 0.0) for s, r in pairs)
        transfer = sum(max(r[1] - max(s[0], r[0]), 0.0) for s, r in pairs)
        result[f"pp{pp}->pp{pp + 1}"] = {
            "pairs": len(pairs), "receiver": receiver["rank"],
            "receiver_wait_ms": round(recv_wait / 1000, 3), "sender_wait_ms": round(send_wait / 1000, 3),
            "transfer_ms": round(transfer / 1000, 3), "latency_us": round(latency, 1),
            "receiver_wait_share": round(recv_wait / 1000 / receiver["span_ms"], 4) if receiver["span_ms"] else None}
        raw.extend({**label, "op": SEND_RECV, "group": f"pp{pp}->pp{pp + 1}",
                    "ranks": {sender["rank"]: [round(s[0], 3), round(s[1], 3)], receiver["rank"]: [round(r[0], 3), round(r[1], 3)]}}
                   for s, r in pairs)
    if result and len(nodes) > 1:
        result["clock"] = {"offsets_us": {n: round(v, 1) for n, v in sorted(clock.items())}, "from": clock_from}
    return result
