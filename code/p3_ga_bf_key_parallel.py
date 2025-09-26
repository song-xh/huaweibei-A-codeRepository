#!/usr/bin/env python3
# coding: utf-8

import os
import json
import copy
import random
import math
import multiprocessing
from collections import defaultdict
from functools import lru_cache
import matplotlib.pyplot as plt

try:
    from deap import base, creator, tools, algorithms
except Exception as e:
    raise ImportError("Please install deap: pip install deap") from e

BASE_PATH = "../Json版本"
SCHEDULE_DIR = "./Problem1"
OUTPUT_DIR = "Problem3"
# Conv_Case0
# Conv_Case1
# Matmul_Case0
# Matmul_Case1
# FlashAttention_Case0
# FlashAttention_Case1
GRAPH_NAME = "Matmul_Case1"
JSON_FILE = os.path.join(BASE_PATH, GRAPH_NAME + ".json")
SCHEDULE_FILE = os.path.join(SCHEDULE_DIR, GRAPH_NAME + "_schedule.txt")

CACHE_SIZES = {'L1': 4096, 'UB': 1024, 'L0A': 256, 'L0B': 256, 'L0C': 512}
L0_TYPES = ['L0A', 'L0B', 'L0C']

POP_SIZE = 40
NGEN = 40
CX_PB = 0.6
MUT_PB = 0.4
MUT_INDPB = 0.05
TOURN_SIZE = 3
RANDOM_SEED = 42
NUM_WORKERS = max(1, multiprocessing.cpu_count() - 1)

random.seed(RANDOM_SEED)


class BestFitAllocator:
    def __init__(self, size, cache_type):
        self.size = size
        self.cache_type = cache_type
        self.free_list = [(0, size)]
        self.allocations = {}  # buf_id -> (offset, size)

    def _merge_free_blocks(self):
        if not self.free_list:
            return
        self.free_list.sort(key=lambda x: x[0])
        merged = []
        for s, e in self.free_list:
            if not merged:
                merged.append((s, e))
            else:
                ls, le = merged[-1]
                if s <= le:
                    merged[-1] = (ls, max(le, e))
                else:
                    merged.append((s, e))
        self.free_list = merged

    def allocate(self, alloc_size):
        best_i = None
        best_waste = None
        for i, (s, e) in enumerate(self.free_list):
            block_size = e - s
            if block_size >= alloc_size:
                waste = block_size - alloc_size
                if best_waste is None or waste < best_waste:
                    best_waste = waste
                    best_i = i
                    if waste == 0:
                        break
        if best_i is None:
            return None
        s, e = self.free_list.pop(best_i)
        offset = s
        if s + alloc_size < e:
            self.free_list.append((s+alloc_size, e))
            self.free_list.sort(key=lambda x: x[0])
        return offset

    def free(self, offset, size):
        if offset is None or size is None:
            print(f"警告: 尝试释放一个无效的内存块 (offset={offset}, size={size})")
            return
        new_start, new_end = offset, offset + size
        self.free_list.append((new_start, new_end))
        self._merge_free_blocks()
        to_remove = [buf for buf, (off, sz) in list(
            self.allocations.items()) if off == offset and sz == size]
        for buf in to_remove:
            del self.allocations[buf]

    def record_allocation(self, buf_id, offset, size):
        self.allocations[buf_id] = (offset, size)

    def remove_allocation_record(self, buf_id):
        if buf_id in self.allocations:
            del self.allocations[buf_id]

    def get_largest_free_block(self):
        if not self.free_list:
            return 0
        return max(e-s for s, e in self.free_list)


class GraphManager:
    def __init__(self, nodes, edges):
        self.nodes = {n['Id']: copy.deepcopy(n) for n in nodes}
        self.edges = copy.deepcopy(edges)
        self.next_node_id = max(self.nodes.keys()) + 1 if self.nodes else 0
        self.successors = defaultdict(list)
        self.predecessors = defaultdict(list)
        for a, b in self.edges:
            self.successors[a].append(b)
            self.predecessors[b].append(a)

    def add_spill_operation(self, buf_id, size, is_used_by_copy_in, alloc_node_id, free_node_id, users_before, users_after):
        so_id = self.next_node_id
        si_id = self.next_node_id + 1
        self.next_node_id += 2
        so_node = {'Id': so_id, 'Op': 'SPILL_OUT', 'Pipe': 'MTE3',
                   'Cycles': size*2 + 150, 'Bufs': [buf_id]}
        si_node = {'Id': si_id, 'Op': 'SPILL_IN', 'Pipe': 'MTE2',
                   'Cycles': size*2 + 150, 'Bufs': [buf_id]}
        self.nodes[so_id] = so_node
        self.nodes[si_id] = si_node
        new_edges = []
        if alloc_node_id is not None:
            new_edges.append((alloc_node_id, so_id))
        new_edges.append((so_id, si_id))
        if free_node_id is not None:
            new_edges.append((si_id, free_node_id))
        for u in users_before:
            new_edges.append((u, so_id))
        for u in users_after:
            new_edges.append((si_id, u))
        for e in new_edges:
            if e not in self.edges:
                self.edges.append(e)
                self.successors[e[0]].append(e[1])
                self.predecessors[e[1]].append(e[0])
        return so_id, si_id

    def get_node(self, nid):
        return self.nodes.get(nid)

    def get_graph_data(self):
        return {'Nodes': list(self.nodes.values()), 'Edges': self.edges}


def load_graph_and_schedule(json_path, schedule_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    nodes = data['Nodes']
    edges = data['Edges']
    with open(schedule_path, 'r', encoding='utf-8') as f:
        schedule = [int(line.strip()) for line in f if line.strip()]
    return nodes, edges, schedule


def analyze_graph(nodes, schedule):
    alloc_nodes = {}
    free_nodes = {}
    buf_sizes = {}
    buf_types = {}
    buf_users = defaultdict(list)
    copy_in_bufs = set()
    id2node = {n['Id']: n for n in nodes}
    for n in nodes:
        op = n.get('Op')
        if op == 'ALLOC':
            b = n['BufId']
            alloc_nodes[b] = n['Id']
            buf_sizes[b] = int(n.get('Size', 0))
            buf_types[b] = n.get('Type')
        elif op == 'FREE':
            b = n['BufId']
            free_nodes[b] = n['Id']
        if 'Bufs' in n and op != 'ALLOC' and op != 'FREE':
            for b in n['Bufs']:
                buf_users[b].append(n['Id'])
        if op == 'COPY_IN' and 'Bufs' in n:
            for b in n['Bufs']:
                copy_in_bufs.add(b)
    return alloc_nodes, free_nodes, buf_sizes, buf_types, buf_users, copy_in_bufs, id2node


def get_spill_priority(buf_info, copy_in_bufs, required_size, all_candidates):
    buf_id, cache_type, offset, size, is_copy = buf_info
    copy_in_larger_sizes = [c[3]
                            for c in all_candidates if c[4] and c[3] > required_size]
    if copy_in_larger_sizes:
        min_size_larger = min(copy_in_larger_sizes)
        if is_copy and size == min_size_larger:
            return 0
    if is_copy and size >= 512:
        return 1
    elif is_copy and size < 512:
        return 2
    elif not is_copy and size >= 512:
        return 3
    else:
        return 4


def continuous_spill_strategy_pref(active_buffers, cache_type, required_size, copy_in_bufs, allocator, allowed_set):
    """
    Modified to match better2.py's contiguous strategy, but prefer buffers in allowed_set as highest priority.
    - Collect candidates.
    - Compute priority key: (0 if in allowed else 1, get_spill_priority(...))
    - Sort by priority asc to get starting candidate.
    - Sort candidates by offset.
    - Start spilling contiguously from the starting index (forward then backward).
    """
    candidates = []
    for b, (ct, off, sz) in active_buffers.items():
        if ct == cache_type:
            is_copy = (b in copy_in_bufs)
            candidates.append((b, ct, off, sz, is_copy))
    if not candidates:
        return [], None

    def prio_key(x):
        is_allowed = 0 if x[0] in allowed_set else 1
        sub_prio = get_spill_priority(
            x, copy_in_bufs, required_size, candidates)
        return (is_allowed, sub_prio)

    priority_candidates = sorted(candidates, key=prio_key)
    if not priority_candidates:
        return [], None

    start_cand = priority_candidates[0]  # Highest priority

    offset_sorted = sorted(candidates, key=lambda x: x[2])

    start_index = next((i for i, c in enumerate(
        offset_sorted) if c[0] == start_cand[0]), None)
    if start_index is None:
        return [], None

    temp_alloc = copy.deepcopy(allocator)
    freed_chain = []

    for i in range(start_index, len(offset_sorted)):
        buf_id, ct, off, sz, is_copy = offset_sorted[i]
        temp_alloc.free(off, sz)
        freed_chain.append((buf_id, off, sz, is_copy))
        if temp_alloc.get_largest_free_block() >= required_size:
            new_off = temp_alloc.allocate(required_size)
            if new_off is not None:
                return freed_chain, new_off

    for i in range(start_index - 1, -1, -1):
        buf_id, ct, off, sz, is_copy = offset_sorted[i]
        temp_alloc.free(off, sz)
        freed_chain.append((buf_id, off, sz, is_copy))
        if temp_alloc.get_largest_free_block() >= required_size:
            new_off = temp_alloc.allocate(required_size)
            if new_off is not None:
                return freed_chain, new_off

    return [], None


def baseline_bestfit_run(nodes, edges, schedule):
    alloc_nodes, free_nodes, buf_sizes, buf_types, buf_users, copy_in_bufs, id2node = analyze_graph(
        nodes, schedule)
    allocators = {'L1': BestFitAllocator(CACHE_SIZES['L1'], 'L1'),
                  'UB': BestFitAllocator(CACHE_SIZES['UB'], 'UB')}
    active_buffers = {}
    memory_allocations = {}
    spill_operations = []
    extra_data_movement = 0
    node_processed = set()

    for nid in schedule:
        if nid in node_processed:
            continue
        node = id2node.get(nid)
        if node is None:
            continue
        op = node.get('Op')
        if op == 'ALLOC':
            b = node['BufId']
            size = int(node.get('Size', 0))
            ctype = node.get('Type')
            if ctype in L0_TYPES:
                off = 0
                memory_allocations[b] = off
                active_buffers[b] = (ctype, off, size)
            else:
                allocator = allocators[ctype]
                off = allocator.allocate(size)
                if off is None:
                    spilled, new_off = continuous_spill_strategy_pref(
                        active_buffers, ctype, size, copy_in_bufs, allocator, set())
                    if new_off is not None:
                        for buf_id_spill, old_off, spill_size, is_copy in spilled:
                            if buf_id_spill in active_buffers:
                                del active_buffers[buf_id_spill]
                            if buf_id_spill in allocator.allocations:
                                allocator.remove_allocation_record(
                                    buf_id_spill)
                            allocator.free(old_off, spill_size)
                            spill_operations.append(
                                (buf_id_spill, old_off, spill_size, is_copy))
                            extra_data_movement += spill_size if is_copy else 2*spill_size
                        off = allocator.allocate(size)
                    else:
                        off = None
                if off is not None:
                    allocator.record_allocation(b, off, size)
                    memory_allocations[b] = off
                    active_buffers[b] = (ctype, off, size)
        elif op == 'FREE':
            b = node['BufId']
            if b in active_buffers:
                ctype, off, size = active_buffers[b]
                if ctype not in L0_TYPES:
                    allocator = allocators[ctype]
                    allocator.free(off, size)
                del active_buffers[b]
        node_processed.add(nid)

    candidate_set = set([x[0] for x in spill_operations])
    candidates = sorted(candidate_set)

    baseline_info = {
        'memory_allocations': memory_allocations,
        'spills': spill_operations,
        'extra_data': extra_data_movement
    }

    return baseline_info, candidates, (alloc_nodes, free_nodes, buf_sizes, buf_types, buf_users, copy_in_bufs, id2node)


def evaluate_individual(individual, context):
    nodes, edges, schedule, candidates, analyze_tuple = context
    alloc_nodes, free_nodes, buf_sizes, buf_types, buf_users, copy_in_bufs, id2node = analyze_tuple
    preferred_spill = set()
    for i, bit in enumerate(individual):
        if bit:
            preferred_spill.add(candidates[i])
    allocators = {'L1': BestFitAllocator(CACHE_SIZES['L1'], 'L1'),
                  'UB': BestFitAllocator(CACHE_SIZES['UB'], 'UB')}
    active_buffers = {}  # buf -> (ct, offset, size)
    memory_allocations = {}
    spill_operations = []
    extra_data_movement = 0
    node_processed = set()

    for nid in schedule:
        if nid in node_processed:
            continue
        node = id2node.get(nid)
        if node is None:
            node_processed.add(nid)
            continue
        op = node.get('Op')
        if op == 'ALLOC':
            b = node['BufId']
            size = int(node.get('Size', 0))
            ctype = node.get('Type')
            if ctype in L0_TYPES:
                off = 0
                memory_allocations[b] = off
                active_buffers[b] = (ctype, off, size)
            else:
                allocator = allocators[ctype]
                off = allocator.allocate(size)
                if off is None:
                    spilled, new_off = continuous_spill_strategy_pref(
                        active_buffers, ctype, size, copy_in_bufs, allocator, preferred_spill)
                    if new_off is not None:
                        for buf_id_spill, old_off, spill_size, is_copy in spilled:
                            if buf_id_spill in active_buffers:
                                del active_buffers[buf_id_spill]
                            if buf_id_spill in allocator.allocations:
                                allocator.remove_allocation_record(
                                    buf_id_spill)
                            if old_off is not None:
                                allocator.free(old_off, spill_size)
                            spill_operations.append(
                                (buf_id_spill, old_off, spill_size, is_copy))
                            extra_data_movement += spill_size if is_copy else 2*spill_size
                        off = allocator.allocate(size)
                    else:
                        off = None
                if off is not None:
                    allocator.record_allocation(b, off, size)
                    memory_allocations[b] = off
                    active_buffers[b] = (ctype, off, size)
        elif op == 'FREE':
            b = node['BufId']
            if b in active_buffers:
                ctype, off, size = active_buffers[b]
                if ctype not in L0_TYPES:
                    allocator = allocators[ctype]
                    allocator.free(off, size)
                del active_buffers[b]
        node_processed.add(nid)

    num_spills = len(spill_operations)
    penalty = 0
    if any(off is None or off == -1 for off in memory_allocations.values()):
        penalty += 10**9

    total_extra = extra_data_movement + penalty
    fitness_value = total_extra + 1.0 * num_spills
    return (fitness_value,)


EVAL_CONTEXT = None


def evaluate_for_pool(individual):
    return evaluate_individual(individual, EVAL_CONTEXT)


def setup_ga(candidates, context):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()

    def attr_from_baseline(i=0):
        return 0
    toolbox.register("attr_bool", attr_from_baseline)

    def init_individual_from_baseline(baseline_bits):
        ind = creator.Individual(baseline_bits[:])
        return ind

    toolbox.register("individual", init_individual_from_baseline)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=MUT_INDPB)
    toolbox.register("select", tools.selTournament, tournsize=TOURN_SIZE)

    global EVAL_CONTEXT
    EVAL_CONTEXT = context

    pool = multiprocessing.Pool(NUM_WORKERS)
    toolbox.register("map", pool.map)

    toolbox.register("evaluate", evaluate_for_pool)
    return toolbox, pool


def build_initial_population(baseline_bits, toolbox, pop_size):
    pop = []
    baseline_ind = toolbox.individual(baseline_bits)
    pop.append(baseline_ind)
    for _ in range(int(pop_size*0.6)-1):
        ind_bits = baseline_bits[:]
        for i in range(len(ind_bits)):
            if random.random() < 0.05:
                ind_bits[i] ^= 1
        pop.append(toolbox.individual(ind_bits))
    for _ in range(pop_size - len(pop)):
        rand_bits = [1 if random.random(
        ) < 0.2 else 0 for _ in range(len(baseline_bits))]
        pop.append(toolbox.individual(rand_bits))
    return pop


def run_ga_pipeline():
    nodes, edges, schedule = load_graph_and_schedule(JSON_FILE, SCHEDULE_FILE)
    baseline_info, candidates, analyze_tuple = baseline_bestfit_run(
        nodes, edges, schedule)
    print("Baseline extra data:", baseline_info['extra_data'], "baseline spills:", len(
        baseline_info['spills']))
    print("Candidate spill buffer count:", len(candidates))
    if len(candidates) == 0:
        print("No candidate buffers found; nothing to optimize.")
        return

    candidate_index = {b: i for i, b in enumerate(candidates)}
    baseline_bits = [0]*len(candidates)
    for s in baseline_info['spills']:
        b = s[0]
        if b in candidate_index:
            baseline_bits[candidate_index[b]] = 1

    context = (nodes, edges, schedule, candidates, analyze_tuple)

    toolbox, pool = setup_ga(candidates, context)

    pop = build_initial_population(baseline_bits, toolbox, POP_SIZE)

    hof = tools.HallOfFame(3)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", lambda x: min(v[0] for v in x))
    stats.register("avg", lambda x: sum(v[0] for v in x)/len(x))

    fitnesses = list(toolbox.map(toolbox.evaluate, pop))
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit

    min_history = []
    avg_history = []

    STAGNATION_MAX = 5
    stagnation_counter = 0
    best_so_far = None
    FORCE_MUT_RATE = 0.2
    FORCE_FLIP_FRAC = 0.25
    LOW_DIVERSITY_THRESHOLD = max(2, int(0.1 * POP_SIZE))

    for gen in range(NGEN):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CX_PB:
                toolbox.mate(child1, child2)
                if hasattr(child1, "fitness"):
                    try:
                        del child1.fitness.values
                    except Exception:
                        pass
                if hasattr(child2, "fitness"):
                    try:
                        del child2.fitness.values
                    except Exception:
                        pass

        for mutant in offspring:
            if random.random() < MUT_PB:
                toolbox.mutate(mutant)
                try:
                    alloc_nodes, free_nodes, buf_sizes, buf_types, buf_users, copy_in_bufs, id2node = analyze_tuple
                    for i in range(len(mutant)):
                        if random.random() < 0.01:
                            buf = candidates[i]
                            sz = buf_sizes.get(buf, 0)
                            prob = min(0.5, 0.02 + (sz / 2000.0))
                            if random.random() < prob:
                                mutant[i] ^= 1
                except Exception:
                    pass
                if hasattr(mutant, "fitness"):
                    try:
                        del mutant.fitness.values
                    except Exception:
                        pass

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = list(toolbox.map(toolbox.evaluate, invalid_ind))
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        pop[:] = offspring
        hof.update(pop)
        record = stats.compile(pop)

        distinct = len({tuple(ind) for ind in pop})
        print(
            f"Gen {gen}: min={record['min']:.2f}, avg={record['avg']:.2f}, distinct={distinct}")

        min_history.append(record['min'])
        avg_history.append(record['avg'])

        if best_so_far is None or record['min'] < best_so_far:
            best_so_far = record['min']
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        if distinct <= LOW_DIVERSITY_THRESHOLD:
            num_reseed = max(1, int(0.1 * POP_SIZE))
            for _ in range(num_reseed):
                idx = random.randrange(len(pop))
                rand_bits = [1 if random.random(
                ) < 0.2 else 0 for _ in range(len(pop[idx]))]
                pop[idx][:] = rand_bits
                try:
                    del pop[idx].fitness.values
                except Exception:
                    pass
            print(
                f"  >> Low diversity ({distinct}), reseeded {num_reseed} individuals")

        if stagnation_counter >= STAGNATION_MAX:
            stagnation_counter = 0
            num_force = max(1, int(len(pop) * FORCE_MUT_RATE))
            idxs = random.sample(range(len(pop)), num_force)
            mutated_inds = []
            for i in idxs:
                ind = pop[i]
                num_genes = len(ind)
                num_flips = max(1, int(num_genes * FORCE_FLIP_FRAC))
                flip_positions = random.sample(range(num_genes), num_flips)
                for p in flip_positions:
                    ind[p] ^= 1
                try:
                    del ind.fitness.values
                except Exception:
                    pass
                mutated_inds.append(ind)
            fitnesses = list(toolbox.map(toolbox.evaluate, mutated_inds))
            for ind, fit in zip(mutated_inds, fitnesses):
                ind.fitness.values = fit
            hof.update(pop)
            record = stats.compile(pop)
            print(
                f"  >> Stagnation: forced-mutate {num_force} individuals; new min={record['min']:.2f}, avg={record['avg']:.2f}")

    best = hof[0]
    print("Best individual fitness:", best.fitness.values)
    final_res = evaluate_individual(best, context)  # returns (fitness,)
    final_details = run_decoder_return_details(best, context)
    output_results(final_details, candidates)

    chart_dir = os.path.join(OUTPUT_DIR + "_charts")
    os.makedirs(chart_dir, exist_ok=True)

    cost_timeline = final_details.get('cost_timeline', [])
    if cost_timeline:
        from itertools import accumulate
        cumulative = list(accumulate(cost_timeline))
        plt.figure(figsize=(10, 4))
        plt.plot(range(len(cost_timeline)), cost_timeline,
                 label='per-step extra cost', linewidth=1)
        plt.plot(range(len(cumulative)), cumulative,
                 label='cumulative cost', linewidth=2)
        plt.xlabel('Schedule step index')
        plt.ylabel('Extra data movement cost')
        plt.title(f'{GRAPH_NAME} - Spill cost timeline (best individual)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, f"{GRAPH_NAME}_cost_timeline.png"))
        plt.close()

    if min_history and avg_history:
        gens = list(range(len(min_history)))
        plt.figure(figsize=(8, 4))
        plt.plot(gens, min_history, label='min fitness', marker='o')
        plt.plot(gens, avg_history, label='avg fitness', marker='o')
        plt.xlabel('Generation')
        plt.ylabel('Fitness (lower better)')
        plt.title(f'{GRAPH_NAME} - GA fitness trends')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, f"{GRAPH_NAME}_ga_trends.png"))
        plt.close()

    pool.close()
    pool.join()
    return best, final_details


def run_decoder_return_details(individual, context):
    nodes, edges, schedule, candidates, analyze_tuple = context
    alloc_nodes, free_nodes, buf_sizes, buf_types, buf_users, copy_in_bufs, id2node = analyze_tuple
    preferred_spill = set([candidates[i]
                          for i, bit in enumerate(individual) if bit])
    allocators = {'L1': BestFitAllocator(CACHE_SIZES['L1'], 'L1'),
                  'UB': BestFitAllocator(CACHE_SIZES['UB'], 'UB')}
    active_buffers = {}
    memory_allocations = {}
    spill_operations = []
    extra_data_movement = 0
    node_processed = set()

    cost_timeline = [0] * len(schedule)
    step_idx = -1

    for nid in schedule:
        step_idx += 1
        if nid in node_processed:
            continue
        node = id2node.get(nid)
        if node is None:
            node_processed.add(nid)
            continue
        op = node.get('Op')
        if op == 'ALLOC':
            b = node['BufId']
            size = int(node.get('Size', 0))
            ctype = node.get('Type')
            if ctype in L0_TYPES:
                off = 0
                memory_allocations[b] = off
                active_buffers[b] = (ctype, off, size)
            else:
                allocator = allocators[ctype]
                off = allocator.allocate(size)
                if off is None:
                    spilled, new_off = continuous_spill_strategy_pref(
                        active_buffers, ctype, size, copy_in_bufs, allocator, preferred_spill)
                    if new_off is not None:
                        for buf_id_spill, old_off, spill_size, is_copy in spilled:
                            if buf_id_spill in active_buffers:
                                del active_buffers[buf_id_spill]
                            if buf_id_spill in allocator.allocations:
                                allocator.remove_allocation_record(
                                    buf_id_spill)
                            if old_off is not None:
                                allocator.free(old_off, spill_size)
                            spill_operations.append(
                                (buf_id_spill, old_off, spill_size, is_copy))
                            cost_timeline[step_idx] += spill_size if is_copy else 2*spill_size
                            extra_data_movement += spill_size if is_copy else 2*spill_size
                        off = allocator.allocate(size)
                    else:
                        off = None
                if off is not None:
                    allocator.record_allocation(b, off, size)
                    memory_allocations[b] = off
                    active_buffers[b] = (ctype, off, size)
        elif op == 'FREE':
            b = node['BufId']
            if b in active_buffers:
                ctype, off, size = active_buffers[b]
                if ctype not in L0_TYPES:
                    allocator = allocators[ctype]
                    allocator.free(off, size)
                del active_buffers[b]
        node_processed.add(nid)

    gm = GraphManager(nodes, edges)
    buffer_spill_info = {}
    for buf_id, old_off, sz, is_copy in spill_operations:
        alloc_n = alloc_nodes.get(buf_id)
        free_n = free_nodes.get(buf_id)
        users = buf_users.get(buf_id, [])
        users_before, users_after = users, users
        so, si = gm.add_spill_operation(
            buf_id, sz, is_copy, alloc_n, free_n, users_before, users_after)
        buffer_spill_info[buf_id] = {
            'spill_out_id': so, 'spill_in_id': si, 'old_offset': old_off, 'size': sz, 'is_copy': is_copy}
    final_offsets = memory_allocations.copy()
    for b in buf_sizes.keys():
        final_offsets.setdefault(b, 0)

    details = {
        'spill_operations': spill_operations,
        'extra_data_movement': extra_data_movement,
        'final_offsets': final_offsets,
        'updated_graph': gm.get_graph_data(),
        'buffer_spill_info': buffer_spill_info,
        'cost_timeline': cost_timeline
    }
    return details


def output_results(details, candidates):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, f"{GRAPH_NAME}_memory.txt"), 'w', encoding='utf-8') as f:
        for b, off in sorted(details['final_offsets'].items()):
            f.write(f"{b}:{off}\n")

    with open(os.path.join(OUTPUT_DIR, f"{GRAPH_NAME}_spill.txt"), 'w', encoding='utf-8') as f:
        buffer_spill_info = details['buffer_spill_info']
        for buf_id, spill_info in sorted(buffer_spill_info.items()):
            new_offset = details['final_offsets'].get(buf_id, 0)
            f.write(f"{buf_id}:{new_offset}\n")

    with open(os.path.join(OUTPUT_DIR, f"{GRAPH_NAME}_updated_graph.json"), 'w', encoding='utf-8') as f:
        json.dump(details['updated_graph'], f, indent=2, ensure_ascii=False)

    graph_data = details['updated_graph']
    nodes = graph_data['Nodes']
    edges = graph_data['Edges']

    successors = defaultdict(list)
    predecessors = defaultdict(list)
    for src, dst in edges:
        successors[src].append(dst)
        predecessors[dst].append(src)

    in_degree = {n['Id']: 0 for n in nodes}
    for _, dst in edges:
        in_degree[dst] += 1

    queue = [n['Id'] for n in nodes if in_degree[n['Id']] == 0]
    schedule = []

    while queue:
        current = queue.pop(0)
        schedule.append(current)

        for succ in successors[current]:
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)

    if len(schedule) != len(nodes):
        print("警告: 图中可能存在环，调度可能不完整")

    with open(os.path.join(OUTPUT_DIR, f"{GRAPH_NAME}_schedule.txt"), 'w', encoding='utf-8') as f:
        for node_id in schedule:
            f.write(f"{node_id}\n")

    print(f"Outputs written to {OUTPUT_DIR}")
    print(f"Schedule contains {len(schedule)} nodes ({len(nodes)} total)")


if __name__ == "__main__":
    best, final_details = run_ga_pipeline()
    print("GA finished. See outputs in", OUTPUT_DIR)
