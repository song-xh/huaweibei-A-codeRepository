# imports
import os
import json
import random
import time
import heapq
import copy
import math
from collections import defaultdict, deque
import multiprocessing
import matplotlib.pyplot as plt

# config parameters
BASE_PATH = "../Json版本/"
OUTPUT_DIR = "Problem1_GA_Key_Priority_Parallel"
L0_TYPES = ['L0A', 'L0B', 'L0C']

POP_SIZE = 20
NGEN = 200
CX_PB = 0.7
MUT_PB = 0.7
PENALTY_ADD = 10000
MAX_DECODE_RETRIES = 6
MAX_DECODE_STEPS_FACTOR = 12
RANDOM_SEED = 1

NO_IMPROVE_THRESHOLD = 6
STRONG_MUT_PROB = 0.6

random.seed(RANDOM_SEED)
WORKER_CTX = None

# Function: greedy_full_schedule
# Inputs: ctx (context with nodes,node_map,adj,indeg_init)
# Outputs: schedule (list of node ids) representing a topological order respecting L0 boolean blocking
# Role: deterministic greedy scheduler that blocks ALLOCs on occupied L0 types and wakes waiting ALLOCs when FREE occurs


def random_topo_schedule(ctx):
    indeg = ctx['indeg_init'].copy()
    adj = ctx['adj']
    node_map = ctx['node_map']
    seq = []
    l0_active = {l: False for l in L0_TYPES}
    l0_waiting = {l: deque() for l in L0_TYPES}
    heap = []
    tie = 0
    for nid, d in indeg.items():
        if d == 0:
            tie += 1
            heapq.heappush(heap, (random.random(), tie, nid))
    while heap or any(l0_waiting.values()):
        if not heap:
            for l in L0_TYPES:
                if not l0_active[l] and l0_waiting[l]:
                    _, nid = l0_waiting[l].popleft()
                    tie += 1
                    heapq.heappush(heap, (random.random(), tie, nid))
                    break
            continue
        _, _, nid = heapq.heappop(heap)
        if nid in seq:
            continue
        node = node_map[nid]
        op = node.get('Op')
        tp = node.get('Type', '')
        if op == 'ALLOC' and tp in L0_TYPES and l0_active[tp]:
            l0_waiting[tp].append((random.random(), nid))
            continue
        seq.append(nid)
        if tp in L0_TYPES:
            if op == 'ALLOC':
                l0_active[tp] = True
            elif op == 'FREE':
                l0_active[tp] = False
                if l0_waiting[tp]:
                    _, nxt = l0_waiting[tp].popleft()
                    tie += 1
                    heapq.heappush(heap, (random.random(), tie, nxt))
        for s in adj.get(nid, []):
            indeg[s] -= 1
            if indeg[s] == 0:
                tie += 1
                heapq.heappush(heap, (random.random(), tie, s))
    return seq


def greedy_full_schedule(ctx):
    nodes = ctx['nodes']
    node_map = ctx['node_map']
    adj = ctx['adj']
    indeg = ctx['indeg_init'].copy()

    def base_pr(nid):
        n = node_map[nid]
        op = n.get('Op')
        tp = n.get('Type', '')
        if op == 'FREE':
            if tp in L0_TYPES:
                return 100
        return 300

    heap = []
    tie = 0
    for nid, d in indeg.items():
        if d == 0:
            tie += 1
            heapq.heappush(heap, (base_pr(nid), tie, nid))

    schedule = []
    l0_active = {l: False for l in L0_TYPES}
    l0_waiting = {l: deque() for l in L0_TYPES}

    while heap or any(l0_waiting.values()):
        while heap:
            pr, _, nid = heapq.heappop(heap)
            if nid in schedule:
                continue
            n = node_map[nid]
            op = n.get('Op')
            tp = n.get('Type', '')
            if op == 'ALLOC' and tp in L0_TYPES and l0_active[tp]:
                l0_waiting[tp].append((pr, nid))
                continue
            schedule.append(nid)
            if tp in L0_TYPES:
                if op == 'ALLOC':
                    l0_active[tp] = True
                elif op == 'FREE':
                    l0_active[tp] = False
                    if l0_waiting[tp]:
                        nxt_pr, nxt_id = l0_waiting[tp].popleft()
                        tie += 1
                        heapq.heappush(heap, (base_pr(nxt_id), tie, nxt_id))
            for s in adj.get(nid, []):
                indeg[s] -= 1
                if indeg[s] == 0:
                    tie += 1
                    heapq.heappush(heap, (base_pr(s), tie, s))

        if not heap:
            for l in L0_TYPES:
                if not l0_active[l] and l0_waiting[l]:
                    _, nid = l0_waiting[l].popleft()
                    tie += 1
                    heapq.heappush(heap, (base_pr(nid), tie, nid))
                    break

    return schedule

# ---------------------- memory curve simulation matching test.py ----------------------


# Function: compute_memory_curve_fast_local
# Inputs: schedule (list of node ids), ctx
# Outputs: (curve_list, peak, ok_flag) where ok_flag is False when L0 overlap or inconsistent sizes detected
# Role: simulate ALLOC/FREE semantics matching local/test.py conventions
def compute_memory_curve_fast_local(schedule, ctx):
    node_map = ctx['node_map']
    l0_active = {l: False for l in L0_TYPES}
    v = 0
    peak = 0
    curve = []
    for nid in schedule:
        n = node_map[nid]
        op = n.get('Op')
        tp = n.get('Type', '')
        size = int(n.get('Size', 0))
        check = True
        if op == 'ALLOC':
            if tp in L0_TYPES:
                if l0_active[tp]:
                    check = False
                l0_active[tp] = True
            elif tp in ('L1', 'UB'):
                v += size
                if v > peak:
                    peak = v
        elif op == 'FREE':
            if tp in L0_TYPES:
                l0_active[tp] = False
            elif tp in ('L1', 'UB'):
                v -= size
                if v < 0:
                    check = False
        curve.append(v)
    return curve, peak, check

# ---------------------- decode (with greedy_pos fallback) and L0 boolean logic ----------------------


# Function: decode_with_priorities_partial
# Inputs: priority_map (dict mapping node id -> priority), ctx, max_retries (int)
# Outputs: (seq, completed_bool) where seq is (possibly partial) decoded schedule; completed_bool True if full schedule produced
# Role: Kahn-based priority decode with L0 blocking; allows randomized retries to avoid deadlock
def decode_with_priorities_partial(priority_map, ctx, max_retries=MAX_DECODE_RETRIES):
    greedy_pos = ctx.get('greedy_pos', {})
    total_nodes = len(ctx['node_map'])
    for attempt in range(max_retries):
        indeg = ctx['indeg_init'].copy()
        node_map = ctx['node_map']
        adj = ctx['adj']
        heap = []
        tie = 0
        jitter = 0.0 if attempt == 0 else random.random()*1e-4
        for nid, d in indeg.items():
            if d == 0:
                pr = priority_map.get(nid, greedy_pos.get(
                    nid, 0.5)) + random.random()*jitter
                tie += 1
                heapq.heappush(heap, (pr, tie, nid))
        seq = []
        l0_active = {l: False for l in L0_TYPES}
        l0_waiting = {l: deque() for l in L0_TYPES}
        steps = 0
        max_steps = MAX_DECODE_STEPS_FACTOR * total_nodes
        deadlocked = False
        while heap or any(l0_waiting.values()):
            steps += 1
            if steps > max_steps:
                deadlocked = True
                break
            if not heap:
                woke = False
                for l in L0_TYPES:
                    if not l0_active[l] and l0_waiting[l]:
                        _, wn = l0_waiting[l].popleft()
                        tie += 1
                        pr = priority_map.get(wn, greedy_pos.get(
                            wn, 0.5)) + random.random()*jitter
                        heapq.heappush(heap, (pr, tie, wn))
                        woke = True
                        break
                if not woke:
                    deadlocked = True
                    break
                continue
            pr, _, nid = heapq.heappop(heap)
            node = node_map[nid]
            op = node.get('Op')
            tp = node.get('Type', '')
            if op == 'ALLOC' and tp in L0_TYPES and l0_active[tp]:
                l0_waiting[tp].append((pr, nid))
                continue
            seq.append(nid)
            if tp in L0_TYPES:
                if op == 'ALLOC':
                    l0_active[tp] = True
                elif op == 'FREE':
                    l0_active[tp] = False
                    if l0_waiting[tp]:
                        nxt_pr, nxt_id = l0_waiting[tp].popleft()
                        tie += 1
                        pr2 = priority_map.get(nxt_id, greedy_pos.get(
                            nxt_id, 0.5)) + random.random()*jitter
                        heapq.heappush(heap, (pr2, tie, nxt_id))
            for s in adj.get(nid, []):
                indeg[s] -= 1
                if indeg[s] == 0:
                    tie += 1
                    pr_s = priority_map.get(s, greedy_pos.get(
                        s, 0.5)) + random.random()*jitter
                    heapq.heappush(heap, (pr_s, tie, s))
        if not deadlocked and len(seq) == total_nodes:
            return seq, True
        if seq:
            return seq, False
    return [], False

# ---------------------- worker init/eval ----------------------


# Function: init_worker
# Inputs: worker_ctx (context object)
# Outputs: None (sets global WORKER_CTX)
# Role: initializer for multiprocessing workers to set shared context
def init_worker(worker_ctx):
    global WORKER_CTX
    WORKER_CTX = worker_ctx


# Function: worker_eval_struct
# Inputs: pmap (priority map), uses global WORKER_CTX
# Outputs: tuple (completed_bool, scheduled_count, peak_or_None, seq_or_None)
# Role: worker-side evaluation of a priority map producing partial/full schedule and memory peak if legal
def worker_eval_struct(pmap):
    global WORKER_CTX
    ctx = WORKER_CTX
    seq, completed = decode_with_priorities_partial(
        pmap, ctx, max_retries=MAX_DECODE_RETRIES)
    if not seq:
        return (False, 0, None, None)
    curve, peak, ok = compute_memory_curve_fast_local(seq, ctx)
    if not ok:
        return (completed, len(seq), None, seq)
    return (completed, len(seq), peak, seq)

# ---------------------- init population (seed-heavy) ----------------------


# Function: get_key_nodes
# Inputs: ctx
# Outputs: list of node ids considered 'key' (ALLOC/FREE of L1 or UB)
# Role: identify priority variables for GA (only L1/UB alloc/free nodes)
def get_key_nodes(ctx):
    keys = []
    for n in ctx['nodes']:
        if n.get('Op') in ('ALLOC', 'FREE') and n.get('Type') in ('L1', 'UB'):
            keys.append(n['Id'])
    return keys


# Function: init_population_priorities_mixed_better
# Inputs: ctx, pop_size
# Outputs: population (list of priority maps) seeded by greedy positions and random variants
# Role: create initial GA population focusing on key nodes with some seeded exploitation and random exploration
def init_population_priorities_mixed_better(ctx, pop_size):
    key_nodes = get_key_nodes(ctx)
    greedy_pos = ctx.get('greedy_pos', {})
    seed_prior = {}
    if greedy_pos:
        for k in key_nodes:
            seed_prior[k] = greedy_pos.get(k, 0.5)
    else:
        seed_prior = {k: 0.5 for k in key_nodes}
    pop = [seed_prior.copy()]
    n_seed = max(1, int(pop_size * 0.8))
    attempts = 0
    while len(pop) < n_seed and attempts < pop_size*200:
        attempts += 1
        newp = seed_prior.copy()
        keys = list(newp.keys())
        for _ in range(max(1, int(0.03 * max(1, len(keys))))):
            k = random.choice(keys)
            newp[k] = min(1.0, max(0.0, newp[k] + random.gauss(0, 0.02)))
        if random.random() < 0.2 and len(keys) >= 2:
            a, b = random.sample(keys, 2)
            newp[a], newp[b] = newp[b], newp[a]
        tup = tuple(sorted(newp.items()))
        if any(tuple(sorted(x.items())) == tup for x in pop):
            continue
        seq, completed = decode_with_priorities_partial(
            newp, ctx, max_retries=2)
        if completed:
            pop.append(newp)
    while len(pop) < pop_size:
        rp = {k: random.random() for k in key_nodes}
        pop.append(rp)
    return pop

# ---------------------- genetic operators / local search ----------------------


# Function: blend_crossover
# Inputs: p1, p2 (priority maps), alpha (blend factor)
# Outputs: child priority map
# Role: continuous blend crossover with small gaussian noise
def blend_crossover(p1, p2, alpha=0.3):
    child = {}
    for k in p1.keys():
        child[k] = min(1.0, max(0.0, (1-alpha)*p1[k] +
                                alpha*p2[k] + random.gauss(0, 0.005)))
    return child


# Function: aggressive_mutation
# Inputs: pmap (priority map)
# Outputs: mutated priority map with several entries fully randomized
# Role: strong mutation operator for diversity when search stagnates
def aggressive_mutation(pmap):
    newp = pmap.copy()
    ks = list(newp.keys())
    m = max(1, int(0.05 * len(ks)))
    for _ in range(m):
        k = random.choice(ks)
        newp[k] = random.random()
    for k in ks:
        newp[k] = min(1.0, max(0.0, newp[k] + random.gauss(0, 0.01)))
    return newp


# Function: guided_mutation_on_priorities
# Inputs: pmap (priority map), ctx
# Outputs: modified priority map aimed at reducing peak memory by adjusting priorities around active buffers
# Role: local guided mutation that shifts priorities of alloc/free involved in peak-resident buffers
def guided_mutation_on_priorities(pmap, ctx):
    seq, completed = decode_with_priorities_partial(pmap, ctx, max_retries=1)
    if not seq:
        return {k: min(1.0, max(0.0, v + random.gauss(0, 0.03))) for k, v in pmap.items()}
    curve, peak, ok = compute_memory_curve_fast_local(seq, ctx)
    if not ok:
        return {k: min(1.0, max(0.0, v + random.gauss(0, 0.03))) for k, v in pmap.items()}
    peak_idx = max(range(len(curve)), key=lambda i: curve[i])
    pos = {nid: i for i, nid in enumerate(seq)}
    buf_alloc = ctx['buf_alloc']
    buf_free = ctx['buf_free']
    active_bufs = []
    for b, anid in buf_alloc.items():
        fnid = buf_free.get(b)
        if anid in pos and fnid in pos and pos[anid] <= peak_idx < pos[fnid]:
            active_bufs.append(b)
    if not active_bufs:
        return {k: min(1.0, max(0.0, v + random.gauss(0, 0.01))) for k, v in pmap.items()}
    newp = pmap.copy()
    for b in random.sample(active_bufs, min(3, len(active_bufs))):
        anid = buf_alloc.get(b)
        fnid = buf_free.get(b)
        if anid in newp:
            newp[anid] = min(1.0, newp[anid] + abs(random.gauss(0.03, 0.02)))
        if fnid in newp:
            newp[fnid] = max(0.0, newp[fnid] - abs(random.gauss(0.03, 0.02)))
    for k in newp:
        newp[k] = min(1.0, max(0.0, newp[k] + random.gauss(0, 0.005)))
    return newp


# Function: fitness_tuple_from_worker_result
# Inputs: result tuple from worker_eval_struct, total_nodes, greedy_peak
# Outputs: fitness tuple used for GA sorting: (feasible_flag, primary_metric, secondary_metric)
# Role: map worker evaluation into comparable fitness tuple; infeasible schedules get penalized
def fitness_tuple_from_worker_result(result, total_nodes, greedy_peak):
    completed, scheduled_count, peak, seq = result
    if completed and peak is not None:
        return (0, peak, 0)
    else:
        pending = total_nodes - scheduled_count
        partial_peak = peak if peak is not None else (
            greedy_peak + PENALTY_ADD)
        return (1, pending, partial_peak)


# Function: evaluate_priority_locally_struct
# Inputs: pmap (priority map), ctx
# Outputs: tuple (completed_bool, scheduled_count, peak_or_None, seq_or_None)
# Role: local evaluation wrapper used both in worker and main thread
def evaluate_priority_locally_struct(pmap, ctx):
    seq, completed = decode_with_priorities_partial(
        pmap, ctx, max_retries=MAX_DECODE_RETRIES)
    if not seq:
        return (False, 0, None, None)
    curve, peak, ok = compute_memory_curve_fast_local(seq, ctx)
    if not ok:
        return (completed, len(seq), None, seq)
    return (completed, len(seq), peak, seq)


# Function: memetic_local_search_struct
# Inputs: pmap, ctx, greedy_peak, max_iters
# Outputs: (best_pmap, best_res) where best_res is evaluation tuple from evaluate_priority_locally_struct
# Role: perform a few guided local improvements and return improved priority map if found
def memetic_local_search_struct(pmap, ctx, greedy_peak, max_iters=3):
    best = pmap.copy()
    best_res = evaluate_priority_locally_struct(best, ctx)
    best_tup = fitness_tuple_from_worker_result(
        best_res, len(ctx['node_map']), greedy_peak)
    for _ in range(max_iters):
        cand = guided_mutation_on_priorities(best, ctx)
        res = evaluate_priority_locally_struct(cand, ctx)
        cand_tup = fitness_tuple_from_worker_result(
            res, len(ctx['node_map']), greedy_peak)
        if cand_tup < best_tup:
            return cand, res
    return best, best_res


# Function: format_value_safe
# Inputs: v (numeric or None)
# Outputs: string representation handling None and non-finite
# Role: safe formatting helper for printing stats
def format_value_safe(v):
    if v is None:
        return "None"
    if isinstance(v, (int, float)) and not math.isfinite(v):
        return "inf"
    try:
        return str(int(v))
    except:
        try:
            return f"{float(v):.1f}"
        except:
            return str(v)

# ---------------------- main GA routine (parallel) with plotting ----------------------


# Function: ga_key_priorities_parallel
# Inputs: ctx, pop_size, ngen, nprocs
# Outputs: (best_ind, best_seq, best_peak, stats) where stats contain evolution traces and final curve
# Role: main parallel GA loop managing population, selection, crossover, mutation, memetic search and replacement strategies
def ga_key_priorities_parallel(ctx, pop_size=POP_SIZE, ngen=NGEN, nprocs=None):
    key_nodes = get_key_nodes(ctx)
    if not key_nodes:
        raise RuntimeError("No key nodes found")
    # with greedy
    greedy_seq = greedy_full_schedule(ctx)
    ctx['greedy_seq'] = greedy_seq
    total = max(1, len(greedy_seq)-1)
    ctx['greedy_pos'] = {nid: (i/total) for i, nid in enumerate(greedy_seq)}
    curve_g, greedy_peak, ok = compute_memory_curve_fast_local(greedy_seq, ctx)

    # No greedy, just random
    # greedy_seq = random_topo_schedule(ctx)
    # ctx['greedy_seq'] = greedy_seq
    # total = max(1, len(greedy_seq)-1)
    # ctx['greedy_pos'] = {nid: (i/total) for i, nid in enumerate(greedy_seq)}
    # curve_g, greedy_peak, ok = compute_memory_curve_fast_local(greedy_seq, ctx)
    if not ok or not math.isfinite(greedy_peak):
        ub = 0
        for n in ctx['nodes']:
            if n.get('Type') in ('L1', 'UB') and n.get('Op') == 'ALLOC':
                ub += int(n.get('Size', 0))
        if ub == 0:
            ub = 10**7
        print("Warning: greedy_full simulated as illegal (L0 conflict) -> using finite upper bound:", ub)
        greedy_peak = ub

    print("[GA] key_count:", len(key_nodes), "greedy_peak:", greedy_peak)
    pop = init_population_priorities_mixed_better(ctx, pop_size)
    total_nodes = len(ctx['node_map'])
    if nprocs is None:
        nprocs = max(1, (multiprocessing.cpu_count() or 2) - 1)
    pool = multiprocessing.Pool(
        processes=nprocs, initializer=init_worker, initargs=(ctx,))
    try:
        results = pool.map(worker_eval_struct, pop)
        fitness_tuples = [fitness_tuple_from_worker_result(
            r, total_nodes, greedy_peak) for r in results]
        best_idx = min(range(len(fitness_tuples)),
                       key=lambda i: fitness_tuples[i])
        best_tup = fitness_tuples[best_idx]
        best_ind = pop[best_idx].copy()
        best_seq = results[best_idx][3]
        best_hist = []
        avg_hist = []
        infeas_hist = []
        curve_final = None
        no_improve = 0
        stagn_unique_count = 0
        for g in range(1, ngen+1):
            def display_val(t):
                if t[0] == 0:
                    return t[1]
                else:
                    return greedy_peak + PENALTY_ADD + t[1]
            avg = sum(display_val(t)
                      for t in fitness_tuples)/len(fitness_tuples)
            unique = len({tuple(sorted(p.items())) for p in pop})
            infeasible_count = sum(1 for t in fitness_tuples if t[0] == 1)
            print(
                f"Gen {g}/{ngen} | best {best_tup} | avg {format_value_safe(avg)} | infeasible {infeasible_count} | unique {unique}")
            best_hist.append(best_tup[1] if best_tup[0] ==
                             0 else greedy_peak + PENALTY_ADD + best_tup[1])
            avg_hist.append(avg)
            infeas_hist.append(infeasible_count)
            offspring = []
            while len(offspring) < pop_size:
                a, b = random.sample(range(pop_size), 2)
                offspring.append(copy.deepcopy(
                    pop[a] if fitness_tuples[a] < fitness_tuples[b] else pop[b]))
            children = []
            for i in range(0, pop_size, 2):
                if i+1 >= pop_size:
                    children.append(offspring[i])
                    break
                p1 = offspring[i]
                p2 = offspring[i+1]
                if random.random() < CX_PB:
                    c1 = blend_crossover(
                        p1, p2, alpha=random.uniform(0.2, 0.5))
                    c2 = blend_crossover(
                        p2, p1, alpha=random.uniform(0.2, 0.5))
                    children.extend([c1, c2])
                else:
                    children.extend([p1, p2])
            offspring = children[:pop_size]
            strong_mut = (no_improve >= NO_IMPROVE_THRESHOLD)
            for i in range(pop_size):
                if random.random() < MUT_PB * (2.0 if strong_mut else 1.0):
                    if strong_mut and random.random() < STRONG_MUT_PROB:
                        offspring[i] = aggressive_mutation(offspring[i])
                    else:
                        offspring[i] = guided_mutation_on_priorities(
                            offspring[i], ctx)
            results_off = pool.map(worker_eval_struct, offspring)
            tuples_off = [fitness_tuple_from_worker_result(
                r, total_nodes, greedy_peak) for r in results_off]
            combined = list(zip(pop, fitness_tuples)) + \
                list(zip(offspring, tuples_off))
            combined.sort(key=lambda x: x[1])
            combined = combined[:pop_size]
            pop = [c[0] for c in combined]
            fitness_tuples = [c[1] for c in combined]
            for k in range(min(2, len(pop))):
                ind = pop[k]
                cand, res = memetic_local_search_struct(
                    ind, ctx, greedy_peak, max_iters=3)
                cand_tup = fitness_tuple_from_worker_result(
                    res, total_nodes, greedy_peak)
                if cand_tup < fitness_tuples[k]:
                    pop[k] = cand
                    fitness_tuples[k] = cand_tup
            cur_best_idx = min(range(len(fitness_tuples)),
                               key=lambda i: fitness_tuples[i])
            cur_best_tup = fitness_tuples[cur_best_idx]
            if cur_best_tup < best_tup:
                best_tup = cur_best_tup
                best_ind = copy.deepcopy(pop[cur_best_idx])
                best_seq = evaluate_priority_locally_struct(best_ind, ctx)[3]
                no_improve = 0
            else:
                no_improve += 1
            unique = len({tuple(sorted(p.items())) for p in pop})
            if unique <= 2:
                stagn_unique_count += 1
            else:
                stagn_unique_count = 0
            if stagn_unique_count >= 3 or (no_improve >= NO_IMPROVE_THRESHOLD * 2):
                num_replace = max(1, pop_size // 3)
                for r in range(1, num_replace+1):
                    pop[-r] = {k: random.random() for k in get_key_nodes(ctx)}
                    fitness_tuples[-r] = (1, total_nodes,
                                          greedy_peak + PENALTY_ADD)
                stagn_unique_count = 0
                no_improve = 0
        pool.close()
        pool.join()
        seq_best, completed = decode_with_priorities_partial(
            best_ind, ctx, max_retries=4)
        if not completed or not seq_best:
            seq_best = greedy_seq
        curve_final, final_peak, ok = compute_memory_curve_fast_local(
            seq_best, ctx)
        return best_ind, seq_best, final_peak, (best_hist, avg_hist, infeas_hist, curve_final)
    finally:
        try:
            pool.terminate()
        except:
            pass

# ---------------------- wrapper to build ctx ----------------------


# Function: load_graph_build_ctx
# Inputs: json_path (path to json file containing Nodes and Edges)
# Outputs: ctx dict with nodes, node_map, edges, adj, pred, succ, indeg_init, buf_alloc, buf_free, buf_size
# Role: load graph file and precompute adjacency, predecessors and buffer mappings
def load_graph_build_ctx(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    nodes = data['Nodes']
    edges = data['Edges']
    node_map = {n['Id']: n for n in nodes}
    adj = defaultdict(list)
    pred = defaultdict(set)
    succ = defaultdict(set)
    indeg = {n['Id']: 0 for n in nodes}
    for s, d in edges:
        adj[s].append(d)
        indeg[d] += 1
        pred[d].add(s)
        succ[d].add(d)
    buf_alloc = {}
    buf_free = {}
    buf_size = {}
    for n in nodes:
        if n.get('Op') == 'ALLOC' and 'BufId' in n:
            buf_alloc[n['BufId']] = n['Id']
            buf_size[n['BufId']] = int(n.get('Size', 0))
        if n.get('Op') == 'FREE' and 'BufId' in n:
            buf_free[n['BufId']] = n['Id']
    ctx = {
        'nodes': nodes, 'node_map': node_map, 'edges': edges,
        'adj': adj, 'pred': pred, 'succ': succ, 'indeg_init': indeg,
        'buf_alloc': buf_alloc, 'buf_free': buf_free, 'buf_size': buf_size
    }
    return ctx

# ---------------------- main driver ----------------------


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(BASE_PATH) if f.endswith('.json')]
    if not files:
        print("No JSON files in", BASE_PATH)
        return
    for fn in files:
        print("\nProcessing:", fn)
        ctx = load_graph_build_ctx(os.path.join(BASE_PATH, fn))
        start = time.time()
        best_prior, best_sched, best_peak, stats = ga_key_priorities_parallel(
            ctx, pop_size=POP_SIZE, ngen=NGEN)
        elapsed = time.time() - start
        print("Result:", fn, "best_peak=", best_peak,
              "time(s)=", round(elapsed, 1))
        # save schedule
        out = os.path.join(OUTPUT_DIR, fn.replace('.json', '_schedule.txt'))
        with open(out, 'w', encoding='utf-8') as fo:
            for nid in best_sched:
                fo.write(str(nid) + "\n")
        print("Saved schedule to", out)
        # save plots
        best_hist, avg_hist, infeas_hist, curve = stats
        x = list(range(1, len(best_hist)+1))
        plt.figure(figsize=(8, 4))
        plt.plot(x, best_hist, label='best (mapped)')
        plt.plot(x, avg_hist, label='avg (mapped)')
        plt.xlabel('Generation')
        plt.ylabel('Mapped objective')
        plt.title(f"GA Evolution {fn}")
        plt.legend()
        plt.grid(True)
        evo_file = os.path.join(
            OUTPUT_DIR, f"evolution_{fn.replace('.json','')}.png")
        plt.tight_layout()
        plt.savefig(evo_file)
        plt.close()
        if curve:
            plt.figure(figsize=(8, 3))
            plt.plot(curve, linewidth=1)
            plt.xlabel('Step')
            plt.ylabel('L1+UB resident size')
            plt.title(f"Memory trace {fn}")
            plt.grid(True)
            mem_file = os.path.join(
                OUTPUT_DIR, f"memtrace_{fn.replace('.json','')}.png")
            plt.tight_layout()
            plt.savefig(mem_file)
            plt.close()
            print("Saved memtrace to", mem_file)


if __name__ == '__main__':
    main()
