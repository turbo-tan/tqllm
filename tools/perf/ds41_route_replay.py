#!/usr/bin/env python3
"""Replay DS41 decode banks offline and print Markdown tables.

v1 is little-endian. The header has magic, version, layers, experts, top-k,
split [lo, hi), hidden and FFN widths, Unix time (seconds), and a 40-byte
build stamp. Type 1 seeds a decode segment: layer, position, cap, bytes per
expert, PCIe-heat flag and rank clock, then (expert, age) for each physical
slot and (float32 heat, elapsed layer uses, frequency) for each expert.
65535 marks an empty slot. Types 2/3 are decode/prefill: layer, position,
token count, cap (0 for unbanked), requests, misses, miss bytes, and uint16
router IDs in token-major order. Decode ends in an LSB-first miss bitset
over assignments. Prefill counts cache requests across waves/lots, and
has no per-ID miss flags. It is reported separately from decode replay.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
import math
import struct
import sys

HEADER = struct.Struct("<8s6HIIQ40s")
SEED = struct.Struct("<HIHQBQ")
SLOT = struct.Struct("<HQ")
HISTORY = struct.Struct("<fBQ")
ROUTE = struct.Struct("<HIIHIIQ")
POLICIES = ("current", "lru", "decayed", "protected")
DISTANCE_LIMITS = (5, 15, 31, 63, 127, 255)
DISTANCE_BUCKETS = ("cold", "0-5", "6-15", "16-31", "32-63", "64-127", "128-255", "256+")


@dataclass(frozen=True)
class Header:
    layers: int
    experts: int
    top_k: int
    lo: int
    hi: int
    hidden: int
    ff: int
    timestamp: int
    commit: str


@dataclass(frozen=True)
class Seed:
    layer: int
    pos: int
    cap: int
    block: int
    by_heat: bool
    clock: int
    slots: tuple
    ages: tuple
    history: tuple


@dataclass(frozen=True)
class Route:
    prefill: bool
    layer: int
    pos: int
    tokens: int
    cap: int
    requested: int
    misses: int
    bytes: int
    ids: tuple
    missed: tuple


def read_exact(file, count):
    data = file.read(count)
    if len(data) != count:
        raise ValueError(f"truncated trace at byte {file.tell()}")
    return data


def unpack(file, layout):
    return layout.unpack(read_exact(file, layout.size))


def read_trace(path):
    records = []
    with open(path, "rb") as file:
        magic, version, layers, experts, top_k, lo, hi, hidden, ff, timestamp, commit = unpack(file, HEADER)
        if magic != b"DS41RTRC" or version != 1:
            raise ValueError("unsupported route trace magic or version")
        if not (0 <= lo < hi <= layers and 0 < top_k <= experts and hidden and ff and timestamp):
            raise ValueError("invalid model geometry")
        header = Header(layers, experts, top_k, lo, hi, hidden, ff, timestamp, commit.rstrip(b"\0").decode("ascii"))
        while kind := file.read(1):
            if kind == b"\1":
                layer, pos, cap, block, by_heat, clock = unpack(file, SEED)
                if not (lo <= layer < hi and top_k <= cap <= experts and by_heat in (0, 1)):
                    raise ValueError("invalid bank seed")
                slots, ages = zip(*(unpack(file, SLOT) for _ in range(cap)))
                resident = [expert for expert in slots if expert != 65535]
                if (any(expert >= experts for expert in resident) or len(resident) != len(set(resident))
                        or max(ages) > clock or (resident and not block)):
                    raise ValueError("invalid bank residency")
                history = tuple(unpack(file, HISTORY) for _ in range(experts))
                if any(not math.isfinite(heat) or heat < 0 for heat, _, _ in history):
                    raise ValueError("invalid bank heat")
                records.append(Seed(layer, pos, cap, block, bool(by_heat), clock,
                                    tuple(-1 if e == 65535 else e for e in slots), ages, history))
                continue
            if kind not in (b"\2", b"\3"):
                raise ValueError(f"unknown record type at byte {file.tell() - 1}")
            prefill = kind == b"\3"
            layer, pos, tokens, cap, requested, misses, size = unpack(file, ROUTE)
            count = tokens * top_k
            if not (lo <= layer < hi and (cap == 0 or top_k <= cap <= experts)
                    and 0 < count <= (4 << 20) and tokens >= 1
                    and 0 <= misses <= requested <= count and bool(misses) == bool(size)
                    and (cap or not misses)):
                raise ValueError("invalid route record")
            ids = struct.unpack(f"<{count}H", read_exact(file, count * 2))
            if any(expert >= experts for expert in ids):
                raise ValueError("routed expert out of range")
            missed = ()
            if not prefill:
                mask = int.from_bytes(read_exact(file, (count + 7) // 8), "little")
                missed = tuple(dict.fromkeys(expert for i, expert in enumerate(ids) if mask & (1 << i)))
                if mask >> count or len(missed) != misses or len(set(ids)) != requested:
                    raise ValueError("decode miss mask or request count disagrees with route")
            records.append(Route(prefill, layer, pos, tokens, cap, requested, misses, size, ids, missed))
    return header, records


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


# The production PCIe bank accumulates powers in float32; preserve that
# rounding and the 256-use cutoff to reproduce its tie-breaking.
HEAT_POW = [1.]
for _ in range(255):
    HEAT_POW.append(f32(HEAT_POW[-1] * f32(.9)))
LONG_DECAY = 0.5 ** (1 / 32)


class Bank:
    def __init__(self, seed, top_k, policy):
        self.slots = list(seed.slots)
        self.ages = list(seed.ages)
        self.block = seed.block
        self.by_heat = seed.by_heat
        self.policy = policy
        self.heat = [heat for heat, _, _ in seed.history]
        self.touched = [-elapsed for _, elapsed, _ in seed.history]
        self.frequency = [frequency for _, _, frequency in seed.history]
        self.slow = [self.short_heat(e, 0) for e in range(len(self.heat))]
        self.reserve = min(seed.cap, top_k)
        self.use = 0

    def short_heat(self, expert, now):
        gap = now - self.touched[expert]
        return f32(self.heat[expert] * HEAT_POW[gap]) if gap < len(HEAT_POW) else 0.

    def access(self, route, clock):
        if route.cap != len(self.slots):
            raise ValueError(f"layer {route.layer} changed cap without a seed")
        self.use += 1
        needed = set(route.ids)
        where = {e: slot for slot, e in enumerate(self.slots) if e >= 0}
        missing = needed - where.keys()
        if self.policy in ("decayed", "protected"):
            self.slow = [score * LONG_DECAY for score in self.slow]
        protected = set()
        if self.policy == "protected":
            # Causal: keep up to cap - top-k hot residents based on past uses.
            # K scratch slots guarantee that all K assignments can coexist.
            hot = sorted(where, key=lambda e: (-self.slow[e], -self.ages[where[e]], e))
            protected = set(hot[:len(self.slots) - self.reserve])

        def victim_key(slot):
            expert, age = self.slots[slot], self.ages[slot]
            if self.policy == "current":
                if self.by_heat:
                    return self.short_heat(expert, self.use), age, slot
                return self.frequency[expert] / (1 + .05 * (clock - age)), -age, slot
            if self.policy == "decayed":
                return self.slow[expert], age, slot
            return expert in protected, age, slot

        for expert in sorted(missing):
            if -1 in self.slots:
                slot = self.slots.index(-1)
            else:
                slot = min((i for i, e in enumerate(self.slots) if e not in needed), key=victim_key)
            self.slots[slot] = expert
            where[expert] = slot
        for i, expert in enumerate(route.ids, 1):
            self.ages[where[expert]] = clock + i
            self.frequency[expert] += 1
        for expert in needed:
            self.heat[expert] = f32(self.short_heat(expert, self.use) + 1.)
            self.touched[expert] = self.use
            self.slow[expert] += 1
        if not self.block and route.misses:
            self.block = route.bytes // route.misses
        return missing


@dataclass
class Totals:
    requested: int = 0
    misses: int = 0
    bytes: int = 0
    previous: int = 0

    def add(self, requested, misses, size, previous=0):
        self.requested += requested
        self.misses += misses
        self.bytes += size
        self.previous += previous


@dataclass
class Layer:
    totals: dict = field(default_factory=lambda: {name: Totals() for name in ("observed", *POLICIES)})
    prefill: Totals = field(default_factory=Totals)
    reuse: Counter = field(default_factory=Counter)
    caps: set = field(default_factory=set)
    current_mismatches: int = 0
    steps: int = 0


def analyze(header, records):
    layers = {layer: Layer() for layer in range(header.lo, header.hi)}
    banks, previous, recency = {}, {}, {}
    clock = 0
    for record in records:
        layer = record.layer
        result = layers[layer]
        if isinstance(record, Seed):
            banks[layer] = {name: Bank(record, header.top_k, name) for name in POLICIES}
            clock = record.clock
            previous.pop(layer, None)
            recency.pop(layer, None)
            continue
        if record.prefill:
            result.prefill.add(record.requested, record.misses, record.bytes)
            previous.pop(layer, None)
            recency.pop(layer, None)
            continue
        result.steps += 1
        result.caps.add(record.cap)
        last_pos, last_ids = previous.get(layer, (-2, set()))
        if record.pos != last_pos + 1:
            last_ids = set()
            recency.pop(layer, None)
        observed = set(record.missed)
        result.totals["observed"].add(record.requested, record.misses, record.bytes, len(observed & last_ids))
        order = recency.setdefault(layer, [])
        for expert in record.ids:
            if expert in order:
                distance = order.index(expert)
                order.pop(distance)
                bucket = sum(distance > limit for limit in DISTANCE_LIMITS) + 1
                result.reuse[DISTANCE_BUCKETS[bucket]] += 1
            else:
                result.reuse["cold"] += 1
            order.insert(0, expert)
        previous[layer] = (record.pos, set(record.ids))
        if record.cap and layer not in banks:
            raise ValueError(f"layer {layer} has decode routes without a bank seed")
        for name in POLICIES:
            bank = banks[layer][name] if record.cap else None
            missed = bank.access(record, clock) if bank else set()
            size = len(missed) * bank.block if bank else 0
            if name == "current" and (missed != observed or size != record.bytes):
                result.current_mismatches += 1
            result.totals[name].add(record.requested, len(missed), size, len(missed & last_ids))
        if record.cap:
            clock += len(record.ids) + 1
    return layers


def print_tables(header, layers):
    print(f"\nDS41 `{header.commit}`, layers [{header.lo},{header.hi}), "
          f"{header.experts} experts, top-{header.top_k}; timestamp {header.timestamp} UTC seconds.")
    print("\n| Layer | Cap | Steps | Policy | Requests | Misses | Miss bytes | Hit % | DMA bytes | Misses in prev token |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    sums = {}
    for label, totals in [(i, r.totals) for i, r in layers.items() if r.steps] + [("all", sums)]:
        cap = "/".join(map(str, sorted(layers[label].caps))) if label != "all" else "-"
        steps = layers[label].steps if label != "all" else max(r.steps for r in layers.values())
        for name, row in totals.items():
            rate = 100 * (1 - row.misses / row.requested) if row.requested else 0
            print(f"| {label} | {cap} | {steps} | {name} | {row.requested} | {row.misses} | {row.bytes} | "
                  f"{rate:.2f} | {row.bytes} | {row.previous} |")
            if label != "all":
                sums.setdefault(name, Totals()).add(row.requested, row.misses, row.bytes, row.previous)
    print("\nMiss bytes are the remaining H2D payload (no separate prefetch traffic modeled).")
    mismatches = sum(r.current_mismatches for r in layers.values())
    print(f"Current-policy miss set/byte mismatches: {mismatches} layer-steps.")
    print("\nReuse distance = distinct experts since the previous assignment, in router order.")
    print("\n| Layer | " + " | ".join(DISTANCE_BUCKETS) + " |")
    print("|---|" + "---:|" * len(DISTANCE_BUCKETS))
    total_reuse = Counter()
    for layer, r in layers.items():
        if r.steps:
            print(f"| {layer} | " + " | ".join(str(r.reuse[b]) for b in DISTANCE_BUCKETS) + " |")
            total_reuse.update(r.reuse)
    print("| all | " + " | ".join(str(total_reuse[b]) for b in DISTANCE_BUCKETS) + " |")
    if any(r.prefill.requested for r in layers.values()):
        print("\nPrefill is observed only (lot/wave requests):\n\n| Layer | Requests | Misses | Miss bytes |")
        print("|---|---:|---:|---:|")
        for layer, r in layers.items():
            if r.prefill.requested:
                print(f"| {layer} | {r.prefill.requested} | {r.prefill.misses} | {r.prefill.bytes} |")
    return mismatches


def simulate_decode_capacity(layer_routes, cap, seed_slots=(), policy="opt"):
    """Simulate decode-round cache misses at capacity `cap` for `opt` (Belady) or `lru`."""
    if cap <= 0 or not layer_routes:
        return 0
    rounds = [tuple(dict.fromkeys(r.ids)) for r in layer_routes]
    res = set(e for e in seed_slots if e >= 0)
    if len(res) > cap:
        res = set(list(seed_slots)[:cap])
    # Precompute next-use round index per expert for Belady OPT.
    next_use = {}
    if policy == "opt":
        for idx in range(len(rounds) - 1, -1, -1):
            for e in rounds[idx]:
                next_use.setdefault(e, []).append(idx)
    age = {e: i for i, e in enumerate(res)}
    clock = len(res)
    misses = 0
    for idx, req in enumerate(rounds):
        needed = set(req)
        if policy == "opt":
            for e in needed:
                stk = next_use.get(e)
                if stk and stk[-1] == idx:
                    stk.pop()
        missing = [e for e in req if e not in res]
        misses += len(missing)
        for e in missing:
            if len(res) >= cap:
                cands = [x for x in res if x not in needed]
                if not cands:
                    cands = list(res)
                if policy == "opt":
                    victim = max(cands, key=lambda x: (next_use[x][-1] if next_use.get(x) else 10**9, -age.get(x, 0), x))
                else:
                    victim = min(cands, key=lambda x: (age.get(x, 0), x))
                res.remove(victim)
                age.pop(victim, None)
            res.add(e)
            clock += 1
            age[e] = clock
        for e in req:
            clock += 1
            age[e] = clock
    return misses


def working_set_report(trace_list, caps=(80, 90, 100, 120, 140, 160, 180)):
    """Compute exact prefill working-set union U, window overlap, and OPT/LRU decode miss curves."""
    by_layer_pf = {}
    by_layer_dec = {}
    by_layer_seed = {}
    by_layer_block = {}
    for header, records in trace_list:
        for rec in records:
            if isinstance(rec, Seed):
                by_layer_seed.setdefault(rec.layer, rec.slots)
                if rec.block:
                    by_layer_block[rec.layer] = rec.block
            elif rec.prefill:
                by_layer_pf.setdefault(rec.layer, []).append(rec)
                if rec.misses and rec.bytes:
                    by_layer_block.setdefault(rec.layer, rec.bytes // rec.misses)
            else:
                by_layer_dec.setdefault(rec.layer, []).append(rec)
                if rec.misses and rec.bytes:
                    by_layer_block.setdefault(rec.layer, rec.bytes // rec.misses)

    all_layers = sorted(set(by_layer_pf) | set(by_layer_dec) | set(by_layer_seed))
    print("\n## Working-set union U and decode miss curves (Phase 0)")
    print("\n| Layer | Block B | PF windows | PF union U (exp) | PF union U (MB) | W0&W1 overlap | Dec rounds | Dec union (exp) | Dec in PF U | Obs dec misses |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot_pf_u_exp = 0
    tot_pf_u_bytes = 0
    tot_w0 = 0
    tot_w1 = 0
    tot_overlap = 0
    tot_dec_u_exp = 0
    tot_dec_in_pf = 0
    tot_obs_dec_misses = 0
    for l in all_layers:
        blk = by_layer_block.get(l, 0)
        pfs = by_layer_pf.get(l, [])
        decs = by_layer_dec.get(l, [])
        pf_sets = [set(r.ids) for r in pfs]
        pf_u = set().union(*pf_sets) if pf_sets else set()
        ov = len(pf_sets[0] & pf_sets[1]) if len(pf_sets) >= 2 else 0
        if len(pf_sets) >= 1:
            tot_w0 += len(pf_sets[0])
        if len(pf_sets) >= 2:
            tot_w1 += len(pf_sets[1])
        dec_u = set().union(*(set(r.ids) for r in decs)) if decs else set()
        dec_in_pf = len(dec_u & pf_u)
        obs_m = sum(r.misses for r in decs)
        tot_pf_u_exp += len(pf_u)
        tot_pf_u_bytes += len(pf_u) * blk
        tot_overlap += ov
        tot_dec_u_exp += len(dec_u)
        tot_dec_in_pf += dec_in_pf
        tot_obs_dec_misses += obs_m
        print(f"| {l} | {blk} | {len(pfs)} | {len(pf_u)} | {len(pf_u) * blk / 1e6:.1f} | {ov} | "
              f"{len(decs)} | {len(dec_u)} | {dec_in_pf} | {obs_m} |")
    print(f"| **all** | - | - | **{tot_pf_u_exp}** | **{tot_pf_u_bytes / 1e6:.1f}** ({tot_pf_u_bytes / 1e9:.2f} GB) | "
          f"**{tot_overlap}** (W0={tot_w0}, W1={tot_w1}) | - | **{tot_dec_u_exp}** | **{tot_dec_in_pf}** | **{tot_obs_dec_misses}** |")

    if any(by_layer_dec.values()):
        print("\n### Decode miss curves across capacities (seeded from observed prefill end vs cold)")
        print("\n| Cap (slots/layer) | Belady OPT (seeded) | LRU (seeded) | Belady OPT (cold) | LRU (cold) |")
        print("|---:|---:|---:|---:|---:|")
        for cap in caps:
            opt_s = sum(simulate_decode_capacity(by_layer_dec.get(l, []), cap, by_layer_seed.get(l, ()), "opt") for l in all_layers)
            lru_s = sum(simulate_decode_capacity(by_layer_dec.get(l, []), cap, by_layer_seed.get(l, ()), "lru") for l in all_layers)
            opt_c = sum(simulate_decode_capacity(by_layer_dec.get(l, []), cap, (), "opt") for l in all_layers)
            lru_c = sum(simulate_decode_capacity(by_layer_dec.get(l, []), cap, (), "lru") for l in all_layers)
            print(f"| {cap} | {opt_s} | {lru_s} | {opt_c} | {lru_c} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traces", nargs="+", help="per-rank trace files")
    parser.add_argument("--check-current", action="store_true", help="fail if any current-policy replay differs")
    parser.add_argument("--working-set", action="store_true", help="print Phase 0 working-set union U and OPT/LRU miss curves")
    args = parser.parse_args()
    mismatch = 0
    loaded = []
    try:
        for path in args.traces:
            header, records = read_trace(path)
            loaded.append((header, records))
            print(f"## {path}")
            mismatch += print_tables(header, analyze(header, records))
        if args.working_set:
            working_set_report(loaded)
    except (OSError, ValueError) as error:
        print(f"route replay: {error}", file=sys.stderr)
        return 2
    return int(args.check_current and mismatch > 0)


if __name__ == "__main__":
    sys.exit(main())
