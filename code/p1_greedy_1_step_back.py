#!/usr/bin/env python3
# coding: utf-8
"""
Problem1 调度器（资源感知 + 1-step cheap lookahead + 有限回溯）
优化点：用更廉价的一步前瞻 (cheap lookahead) 替代昂贵的 ready_sim 模拟，
显著加速在回溯或候选多时的性能。
"""

import json
import heapq
import os
import random
from collections import defaultdict
import time
import matplotlib.pyplot as plt

# ---------------------- 配置 ----------------------
BASE_PATH = "../Json版本/"  # 根据实际修改
OUTPUT_DIR = "Problem1_backtrack_fast"
L0_TYPES = ['L0A', 'L0B', 'L0C']
MAX_BACKTRACKS = 20000
TRIALS_PER_GRAPH = 8
random.seed(42)


# ---------------------- 优先级 ----------------------
def calculate_priority(node):
    op = node['Op']
    node_type = node.get('Type', '')
    if op == 'FREE':
        return 100 if node_type in L0_TYPES else 200
    if op == 'ALLOC':
        if node_type in L0_TYPES:
            return 400
        else:
            return 500 + int(node.get('Size', 0))
    return 300


# ---------------------- 内存曲线计算 ----------------------
def compute_memory_curve(sequence, nodes):
    node_map = {n['Id']: n for n in nodes}
    alloc_size = {}
    active = {}
    active_L0 = {l: None for l in L0_TYPES}
    buf_alloc_level = {}
    for n in nodes:
        if n.get('Op') == 'ALLOC' and 'BufId' in n:
            buf_alloc_level[n['BufId']] = n.get('Type', 'L1')

    curve = []
    cur = 0
    peak = 0
    for nid in sequence:
        node = node_map[nid]
        op = node.get('Op')
        ntype = node.get('Type', '')
        if op == 'ALLOC':
            buf = node.get('BufId')
            size = int(node.get('Size', 0))
            level = ntype if buf is None else buf_alloc_level.get(buf, ntype)
            alloc_size[buf] = size
            active[buf] = True
            if level in ('L1', 'UB'):
                cur += size
            elif level in L0_TYPES:
                if active_L0[level] is not None:
                    return curve, None, False
                active_L0[level] = buf
        elif op == 'FREE':
            buf = node.get('BufId')
            if active.get(buf, False):
                level = buf_alloc_level.get(buf, 'L1')
                if level in ('L1', 'UB'):
                    cur -= alloc_size.get(buf, 0)
                elif level in L0_TYPES:
                    if active_L0.get(level) == buf:
                        active_L0[level] = None
                active[buf] = False
        curve.append(cur)
        if cur > peak:
            peak = cur
    return curve, peak, True


# ---------------------- cheap lookahead（核心优化） ----------------------
def cheap_will_deadend(nid, allowed, blocked, indeg, active_L0, nodes_map, adj):
    """
    廉价的一步前瞻判定：
    - allowed: 当前的 allowed 列表（就绪且资源可满足）
    - blocked: 当前 blocked 列表（就绪但资源不足）
    - 若在执行 nid 后一步内（只考虑 nid 的直接后继）会导致 allowed_sim == [] 且 blocked_sim != []，
      则返回 True（表示会立刻死锁）
    代价 O(outdeg(nid))，不做 full ready_sim 拷贝。
    """
    # initial allowed after removing nid if it's in allowed
    allowed_after = len(allowed) - (1 if nid in allowed else 0)
    new_blocked = 0
    new_allowed = 0

    # simulate nid's effect on direct successors only
    for succ in adj.get(nid, []):
        # will succ become ready after decrement?
        if indeg.get(succ, 0) == 1:
            sn = nodes_map[succ]
            if sn.get('Op') == 'ALLOC' and sn.get('Type', '') in L0_TYPES:
                lvl = sn.get('Type')
                if active_L0.get(lvl) is None:
                    new_allowed += 1
                else:
                    new_blocked += 1
            else:
                # non-L0 alloc or other op becomes allowed
                new_allowed += 1

    allowed_after += new_allowed
    blocked_total_after = len(blocked) + new_blocked

    # if no allowed remains and some blocked exist -> short-term deadend
    if allowed_after == 0 and blocked_total_after > 0:
        return True
    return False


# ---------------------- APPLY / UNDO 日志 ----------------------
def apply_node_with_log(nid, indeg, ready, alloc_size, active, active_L0, nodes_map, adj, op_log):
    entry = {"nid": nid, "succ_changes": [],
             "added_ready": [], "alloced": None, "freed": None}
    node = nodes_map[nid]
    op = node.get('Op')
    ntype = node.get('Type', '')

    if op == 'ALLOC':
        buf = node.get('BufId')
        size = int(node.get('Size', 0))
        level = ntype
        alloc_size[buf] = size
        prev_active = active.get(buf, False)
        active[buf] = True
        prev_L0 = None
        if level in L0_TYPES:
            prev_L0 = active_L0.get(level)
            active_L0[level] = buf
        entry['alloced'] = (buf, size, level, prev_L0)

    elif op == 'FREE':
        buf = node.get('BufId')
        prev_active = active.get(buf, False)
        level = 'L1'
        for m in nodes_map.values():
            if m.get('Op') == 'ALLOC' and m.get('BufId') == buf:
                level = m.get('Type', 'L1')
                break
        entry['freed'] = (buf, level, prev_active)
        if prev_active:
            if level in L0_TYPES:
                if active_L0.get(level) == buf:
                    active_L0[level] = None
            active[buf] = False

    for succ in adj.get(nid, []):
        prev = indeg.get(succ, 0)
        indeg[succ] = prev - 1
        became_ready = False
        if indeg[succ] == 0:
            ready.append(succ)
            entry['added_ready'].append(succ)
            became_ready = True
        entry['succ_changes'].append((succ, prev, became_ready))

    if nid in ready:
        try:
            ready.remove(nid)
        except ValueError:
            pass

    op_log.append(entry)
    return


def undo_to_log_length(op_log, target_len, indeg, ready, alloc_size, active, active_L0, nodes_map):
    while len(op_log) > target_len:
        entry = op_log.pop()
        for succ, prev_indeg, became_ready in reversed(entry['succ_changes']):
            if became_ready and succ in ready:
                try:
                    ready.remove(succ)
                except ValueError:
                    pass
            indeg[succ] = prev_indeg
        if entry['alloced'] is not None:
            buf, size, level, prev_L0 = entry['alloced']
            if buf in alloc_size:
                del alloc_size[buf]
            if buf in active:
                del active[buf]
            if level in L0_TYPES:
                active_L0[level] = prev_L0
        if entry['freed'] is not None:
            buf, level, prev_active = entry['freed']
            if prev_active:
                active[buf] = True
                if level in L0_TYPES:
                    active_L0[level] = buf
            else:
                if buf in active:
                    del active[buf]
    return


# ---------------------- 主调度器（使用 cheap lookahead） ----------------------
def greedy_with_backtracking_with_cheaplook(nodes_list, adj, indeg_init, random_tie=True, max_backtracks=MAX_BACKTRACKS):
    nodes_map = {n['Id']: n for n in nodes_list}
    N = len(nodes_list)

    indeg = indeg_init.copy()
    ready = [v for v, d in indeg.items() if d == 0]

    scheduled = []
    alloc_size = {}
    active = {}
    active_L0 = {l: None for l in L0_TYPES}

    op_log = []
    decision_stack = []
    backtracks = 0

    def partition_allowed(ready_list):
        allowed = []
        blocked = []
        for nid in ready_list:
            n = nodes_map[nid]
            if n.get('Op') == 'ALLOC' and n.get('Type', '') in L0_TYPES:
                lvl = n.get('Type')
                if active_L0.get(lvl) is None:
                    allowed.append(nid)
                else:
                    blocked.append(nid)
            else:
                allowed.append(nid)
        return allowed, blocked

    while len(scheduled) < N:
        allowed, blocked = partition_allowed(ready)

        if not allowed:
            if not decision_stack:
                return None
            while decision_stack:
                saved_len, candidates = decision_stack.pop()
                undo_to_log_length(op_log, saved_len, indeg, ready,
                                   alloc_size, active, active_L0, nodes_map)
                scheduled = [e['nid'] for e in op_log]
                if not candidates:
                    backtracks += 1
                    if backtracks > max_backtracks:
                        return None
                    continue
                chosen = candidates.pop(0)
                if candidates:
                    decision_stack.append((len(op_log), candidates[:]))
                apply_node_with_log(
                    chosen, indeg, ready, alloc_size, active, active_L0, nodes_map, adj, op_log)
                scheduled.append(chosen)
                break
            continue

        # cheap lookahead: only check based on nid's direct successors
        penalties = {}
        for c in allowed:
            # only run cheap check (very fast)
            will_dead = cheap_will_deadend(
                c, allowed, blocked, indeg, active_L0, nodes_map, adj)
            penalties[c] = 1000000 if will_dead else 0

        # sort allowed by (priority + penalty)
        def score_node(nid):
            return calculate_priority(nodes_map[nid]) + penalties.get(nid, 0)

        allowed_sorted = sorted(allowed, key=score_node)

        if random_tie and len(allowed_sorted) > 1:
            # small randomness: shuffle the tail to avoid deterministic traps
            top = allowed_sorted[:]
            random.shuffle(top)
            allowed_sorted = top

        if len(allowed_sorted) > 1:
            snapshot_len = len(op_log)
            candidates = allowed_sorted[:]
            chosen = candidates.pop(0)
            if candidates:
                decision_stack.append((snapshot_len, candidates))
        else:
            chosen = allowed_sorted[0]

        apply_node_with_log(chosen, indeg, ready, alloc_size,
                            active, active_L0, nodes_map, adj, op_log)
        scheduled.append(chosen)

    return scheduled


# ---------------------- process_graph + 输出 ----------------------
def process_graph(json_file_path, output_schedule_path, output_plot_path):
    start_t = time.time()
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    nodes_list = data['Nodes']
    edges_list = data['Edges']
    adj = defaultdict(list)
    indeg = {n['Id']: 0 for n in nodes_list}
    for src, dst in edges_list:
        adj[src].append(dst)
        indeg[dst] = indeg.get(dst, 0) + 1

    best_seq = None
    best_peak = float('inf')
    best_curve = None

    for t in range(TRIALS_PER_GRAPH):
        seq = greedy_with_backtracking_with_cheaplook(
            nodes_list, adj, indeg, random_tie=True, max_backtracks=MAX_BACKTRACKS)
        if seq is None:
            continue
        curve, peak, legal = compute_memory_curve(seq, nodes_list)
        if not legal:
            continue
        if peak < best_peak:
            best_peak = peak
            best_seq = seq
            best_curve = curve

    if best_seq is None:
        raise RuntimeError("未能找到合法调度序列（请检查回溯上限或图的可行性）")

    with open(output_schedule_path, 'w', encoding='utf-8') as f:
        for nid in best_seq:
            f.write(f"{nid}\n")

    plt.figure(figsize=(10, 4))
    plt.plot(best_curve, linewidth=1)
    plt.title(f"{os.path.basename(json_file_path)}")
    plt.xlabel("Execution Step")
    plt.ylabel("L1+UB memory (bytes)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_plot_path)
    plt.close()

    elapsed = time.time() - start_t
    print(
        f"Processed {os.path.basename(json_file_path)} in {elapsed:.2f}s, peak={best_peak}")
    return best_peak


# ---------------------- main ----------------------
def main():
    graph_files = [
        'Matmul_Case0.json',
        'Matmul_Case1.json',
        'FlashAttention_Case0.json',
        'FlashAttention_Case1.json',
        'Conv_Case0.json',
        'Conv_Case1.json'
    ]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {}

    for file_name in graph_files:
        json_path = os.path.join(BASE_PATH, file_name)
        if not os.path.exists(json_path):
            print(f"文件 {json_path} 不存在，跳过")
            continue

        out_name = file_name.replace('.json', '') + '_schedule.txt'
        out_path = os.path.join(OUTPUT_DIR, out_name)
        plot_name = file_name.replace('.json', '') + '_mem_trace.png'
        plot_path = os.path.join(OUTPUT_DIR, plot_name)

        try:
            peak = process_graph(json_path, out_path, plot_path)
            results[file_name] = peak
            print(f"{file_name}: v_stay_max={peak}")
        except Exception as e:
            print(f"处理 {file_name} 时出错: {e}")


if __name__ == '__main__':
    main()
