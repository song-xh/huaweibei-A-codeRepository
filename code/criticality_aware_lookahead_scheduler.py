import json
import os
from collections import deque, defaultdict
import time
import matplotlib.pyplot as plt

BASE_PATH = "../Json版本/"
OUTPUT_DIR = "Problem1_CALS_Fixed"
L0_TYPES = ['L0A', 'L0B', 'L0C']

# Criticality-Aware Lookahead Scheduler (CALS)
# Reference: "Criticality-Aware Scheduling for Reducing Memory Footprint in DNN Accelerators"
# For preparations of Problem 3...
class CALS_Scheduler:
    def __init__(self, json_file_path):
        self.nodes, self.adj, self.pred, self.indeg = {
        }, defaultdict(list), defaultdict(list), {}
        self.node_count, self.total_alloc_size = 0, 0
        self._load_graph(json_file_path)

        self.static_criticality, self.lookahead_reward = defaultdict(
            float), defaultdict(float)
        self.norm_c, self.norm_l, self.norm_alloc_cost = {}, {}, {}
        self._precompute_cals_metrics()

    def _load_graph(self, json_file_path):
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for n in data['Nodes']:
            self.nodes[n['Id']] = n
        self.node_count = len(self.nodes)
        self.indeg = {nid: 0 for nid in self.nodes.keys()}
        for src, dst in data['Edges']:
            self.adj[src].append(dst)
            self.pred[dst].append(src)
            self.indeg[dst] += 1
        self.total_alloc_size = sum(
            n.get('Size', 0) for n in self.nodes.values()
            if n['Op'] == 'ALLOC' and n.get('Type') in ['L1', 'UB']
        )
        if self.total_alloc_size == 0:
            self.total_alloc_size = 1

    def _precompute_cals_metrics(self):
        outdeg = {nid: len(self.adj[nid]) for nid in self.nodes}
        q = deque([nid for nid, d in outdeg.items() if d == 0])
        reversed_topo_order = []
        while q:
            nid = q.popleft()
            reversed_topo_order.append(nid)
            for pred_id in self.pred[nid]:
                outdeg[pred_id] -= 1
                if outdeg[pred_id] == 0:
                    q.append(pred_id)

        for node_id in reversed_topo_order:
            node = self.nodes[node_id]
            cycles = node.get('Cycles', 1)
            max_succ_criticality = max(
                (self.static_criticality[s_id] for s_id in self.adj[node_id]), default=0)
            self.static_criticality[node_id] = cycles + max_succ_criticality

        for node_id in self.nodes:
            self.lookahead_reward[node_id] = sum(
                self.nodes[s_id].get('Size', 0) for s_id in self.adj[node_id]
                if self.indeg[s_id] == 1 and self.nodes[s_id]['Op'] == 'FREE' and self.nodes[s_id].get('Type') in ['L1', 'UB']
            )
        c_vals = self.static_criticality.values()
        l_vals = self.lookahead_reward.values()
        alloc_sizes = [n.get('Size', 0) for n in self.nodes.values(
        ) if n['Op'] == 'ALLOC' and n.get('Type') in ['L1', 'UB']]

        c_min, c_max = min(c_vals, default=0), max(c_vals, default=1)
        l_min, l_max = min(l_vals, default=0), max(l_vals, default=1)
        alloc_max = max(alloc_sizes, default=1)

        for nid in self.nodes:
            self.norm_c[nid] = (self.static_criticality[nid] -
                                c_min) / (c_max - c_min) if c_max > c_min else 0
            self.norm_l[nid] = (self.lookahead_reward[nid] - l_min) / \
                (l_max - l_min) if l_max > l_min else 0

            node = self.nodes[nid]
            if node['Op'] == 'ALLOC' and node.get('Type') in ['L1', 'UB']:
                self.norm_alloc_cost[nid] = node.get(
                    'Size', 0) / alloc_max if alloc_max > 0 else 0
            else:
                self.norm_alloc_cost[nid] = 0

    def solve(self):
        indeg = self.indeg.copy()
        ready_nodes = [nid for nid, d in indeg.items() if d == 0]
        schedule_sequence = []
        v_stay, v_stay_max = 0, 0
        mem_trace = []
        l0_active = {l0: False for l0 in L0_TYPES}
        l0_waiting_queues = {l0: deque() for l0 in L0_TYPES}

        while len(schedule_sequence) < self.node_count:
            eligible_nodes, temp_ready_nodes = [], []
            for node_id in ready_nodes:
                node = self.nodes[node_id]
                if node['Op'] == 'ALLOC' and node.get('Type') in L0_TYPES and l0_active[node.get('Type')]:
                    l0_waiting_queues[node.get('Type')].append(node_id)
                else:
                    eligible_nodes.append(node_id)
            ready_nodes = eligible_nodes

            if not ready_nodes:
                return [], -1

            best_node_to_schedule = -1
            eligible_free_nodes = [
                nid for nid in ready_nodes if self.nodes[nid]['Op'] == 'FREE']
            if eligible_free_nodes:
                best_node_to_schedule = max(eligible_free_nodes, key=lambda nid: (
                    self.nodes[nid].get('Size', 0) if self.nodes[nid].get(
                        'Type') in ['L1', 'UB'] else -1,
                    1 if self.nodes[nid].get('Type') in L0_TYPES else 0
                ))
            else:
                memory_pressure = v_stay / self.total_alloc_size
                best_score = -float('inf')
                for node_id in ready_nodes:
                    benefit = (1 - memory_pressure) * \
                        self.norm_c[node_id] + \
                        memory_pressure * self.norm_l[node_id]
                    penalty = memory_pressure * self.norm_alloc_cost[node_id]
                    score = benefit - penalty

                    if score > best_score:
                        best_score, best_node_to_schedule = score, node_id

            node_id = best_node_to_schedule
            schedule_sequence.append(node_id)
            ready_nodes.remove(node_id)
            node = self.nodes[node_id]
            op, node_type, size = node['Op'], node.get(
                'Type', ''), node.get('Size', 0)

            if node_type in ['L1', 'UB']:
                if op == 'ALLOC':
                    v_stay += size
                elif op == 'FREE':
                    v_stay -= size
                v_stay_max = max(v_stay_max, v_stay)
            mem_trace.append(v_stay)

            if node_type in L0_TYPES:
                if op == 'ALLOC':
                    l0_active[node_type] = True
                elif op == 'FREE':
                    l0_active[node_type] = False
                    if l0_waiting_queues[node_type]:
                        ready_nodes.append(
                            l0_waiting_queues[node_type].popleft())

            for succ_id in self.adj[node_id]:
                indeg[succ_id] -= 1
                if indeg[succ_id] == 0:
                    ready_nodes.append(succ_id)

        return schedule_sequence, v_stay_max, mem_trace


def main():
    graph_files = [f for f in os.listdir(BASE_PATH) if f.endswith('.json')]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {}
    for file_name in graph_files:
        json_path = os.path.join(BASE_PATH, file_name)
        if not os.path.exists(json_path):
            continue
        print(f"\n--- Processing {file_name} ---")
        start_t = time.time()
        scheduler = CALS_Scheduler(json_path)
        schedule, peak_mem, mem_trace = scheduler.solve()
        end_t = time.time()
        if schedule:
            results[file_name] = peak_mem
            print(
                f"Finished in {end_t - start_t:.2f}s. Peak L1/UB Memory (maxVstay) = {peak_mem}")
            out_name = file_name.replace('.json', '')
            schedule_path = os.path.join(
                OUTPUT_DIR, out_name + '_schedule.txt')
            plot_path = os.path.join(OUTPUT_DIR, out_name + '_mem_trace.png')
            with open(schedule_path, 'w', encoding='utf-8') as f:
                for nid in schedule:
                    f.write(f"{nid}\n")
            plt.figure(figsize=(12, 5))
            plt.plot(mem_trace, linewidth=1.5,
                     label=f"Peak Memory: {peak_mem}")
            plt.title(f"Memory Usage Trace for {out_name}")
            plt.xlabel("Execution Step")
            plt.ylabel("L1+UB Memory Usage (bytes)")
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.legend()
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()
            print(
                f"Schedule and memory plot saved to '{OUTPUT_DIR}' directory.")
    print("\n" + "="*50)
    print("           CALS Algorithm (Cost-Aware) Final Summary")
    print("="*50)
    for name, peak in results.items():
        print(f"{name:<25}: {peak}")
    print("="*50)


if __name__ == '__main__':
    main()
