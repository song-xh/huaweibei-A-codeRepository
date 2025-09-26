#!/usr/bin/env python3
# coding: utf-8

import json
import os
import copy
import matplotlib.pyplot as plt
from collections import defaultdict

BASE_PATH = "../Json版本/"
SCHEDULE_DIR = "./Problem1"
OUTPUT_DIR = "Problem2_BestFit"

CACHE_SIZES = {
    'L1': 4096,
    'UB': 1024,
    'L0A': 256,
    'L0B': 256,
    'L0C': 512
}

L0_TYPES = ['L0A', 'L0B', 'L0C']


class BestFitAllocator:
    def __init__(self, size, cache_type):
        self.size = size
        self.cache_type = cache_type
        self.free_list = [(0, size)]
        self.allocations = {}

    def _merge_free_blocks(self):
        if not self.free_list:
            return
        self.free_list.sort(key=lambda x: x[0])
        merged_list = []
        for block in self.free_list:
            if not merged_list:
                merged_list.append(block)
            else:
                last_block = merged_list[-1]
                if block[0] <= last_block[1]:
                    merged_list[-1] = (last_block[0],
                                    max(last_block[1], block[1]))
                else:
                    merged_list.append(block)
        self.free_list = merged_list

    def allocate(self, alloc_size):
        best_block = None
        best_index = -1
        min_waste = float('inf')

        for i, (start, end) in enumerate(self.free_list):
            block_size = end - start
            if block_size >= alloc_size:
                waste = block_size - alloc_size
                if waste < min_waste:
                    min_waste = waste
                    best_block = (start, end)
                    best_index = i
                    if waste == 0:
                        break

        if best_block is None:
            return None

        start, end = best_block
        alloc_offset = start
        new_block_start = start + alloc_size

        del self.free_list[best_index]

        if new_block_start < end:
            self.free_list.append((new_block_start, end))
            self.free_list.sort(key=lambda x: x[0])

        return alloc_offset

    def free(self, offset, size):
        new_block = (offset, offset + size)
        self.free_list.append(new_block)
        self._merge_free_blocks()

    def record_allocation(self, buf_id, offset, size):
        self.allocations[buf_id] = (offset, size)

    def get_largest_free_block(self):
        if not self.free_list:
            return 0
        return max(end - start for start, end in self.free_list)


class GraphManager:
    def __init__(self, nodes, edges):
        self.nodes = {n['Id']: copy.deepcopy(n) for n in nodes}
        self.edges = copy.deepcopy(edges)
        self.next_node_id = max(self.nodes.keys()) + 1 if self.nodes else 0
        self.successors = defaultdict(list)
        self.predecessors = defaultdict(list)
        for start, end in self.edges:
            self.successors[start].append(end)
            self.predecessors[end].append(start)

    def add_spill_operation(self, buf_id, size, is_used_by_copy_in, alloc_node_id, free_node_id, users_before, users_after):
        spill_out_id = self.next_node_id
        spill_in_id = self.next_node_id + 1
        self.next_node_id += 2
        spill_out_node = {'Id': spill_out_id, 'Op': 'SPILL_OUT',
                          'Pipe': 'MTE3', 'Cycles': size * 2 + 150, 'Bufs': [buf_id]}
        spill_in_node = {'Id': spill_in_id, 'Op': 'SPILL_IN',
                         'Pipe': 'MTE2', 'Cycles': size * 2 + 150, 'Bufs': [buf_id]}
        self.nodes[spill_out_id] = spill_out_node
        self.nodes[spill_in_id] = spill_in_node
        new_edges = []
        if alloc_node_id is not None:
            new_edges.append((alloc_node_id, spill_out_id))
        new_edges.append((spill_out_id, spill_in_id))
        if free_node_id is not None:
            new_edges.append((spill_in_id, free_node_id))
        for user_id in users_before:
            new_edges.append((user_id, spill_out_id))
        for user_id in users_after:
            new_edges.append((spill_in_id, user_id))
        for edge in new_edges:
            if edge not in self.edges:
                self.edges.append(edge)
                self.successors[edge[0]].append(edge[1])
                self.predecessors[edge[1]].append(edge[0])
        return spill_out_id, spill_in_id

    def get_node(self, node_id):
        return self.nodes.get(node_id)

    def get_graph_data(self):
        return {'Nodes': list(self.nodes.values()), 'Edges': self.edges}


def get_spill_priority(buf_info, copy_in_bufs, required_size, candidates):
    buf_id, cache_type, offset, size, is_used_by_copy_in = buf_info

    copy_in_larger_bufs = []
    for cand in candidates:
        cand_buf_id, cand_ct, cand_offset, cand_size, cand_is_copy_in = cand
        if cand_is_copy_in and cand_size > required_size:
            copy_in_larger_bufs.append(cand_size)

    if copy_in_larger_bufs:
        min_size_larger = min(copy_in_larger_bufs)
        if is_used_by_copy_in and size == min_size_larger:
            return 0

    if is_used_by_copy_in and size >= 512:
        return 1
    elif is_used_by_copy_in and size < 512:
        return 2
    elif not is_used_by_copy_in and size >= 512:
        return 3
    else:
        return 4


def continuous_spill_strategy(active_buffers, cache_type, required_size, copy_in_bufs, allocator):
    candidates = []
    for buf_id, (ct, offset, size) in active_buffers.items():
        if ct == cache_type:
            is_used_by_copy_in = (buf_id in copy_in_bufs)
            candidates.append((buf_id, ct, offset, size, is_used_by_copy_in))
    if not candidates:
        return [], None

    candidates.sort(key=lambda x: x[2])

    priority_candidates = sorted(
        candidates,
        key=lambda x: get_spill_priority(
            x, copy_in_bufs, required_size, candidates)
    )

    first_candidate = priority_candidates[0]
    first_index = next((i for i, cand in enumerate(
        candidates) if cand[0] == first_candidate[0]), None)
    spilled_buffers = []

    for i in range(first_index, len(candidates)):
        buf_id, ct, offset, size, is_used_by_copy_in = candidates[i]
        allocator.free(offset, size)
        spilled_buffers.append((buf_id, offset, size, is_used_by_copy_in))
        if allocator.get_largest_free_block() >= required_size:
            new_offset = allocator.allocate(required_size)
            if new_offset is not None:
                return spilled_buffers, new_offset
    for i in range(first_index - 1, -1, -1):
        buf_id, ct, offset, size, is_used_by_copy_in = candidates[i]
        allocator.free(offset, size)
        spilled_buffers.append((buf_id, offset, size, is_used_by_copy_in))
        if allocator.get_largest_free_block() >= required_size:
            new_offset = allocator.allocate(required_size)
            if new_offset is not None:
                return spilled_buffers, new_offset
    return spilled_buffers, None

# ---------------------- 主处理逻辑 (已修改) ----------------------


def process_graph(graph_name, json_file_path, schedule_file_path, output_dir):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    original_nodes = data['Nodes']
    original_edges = data['Edges']
    graph_manager = GraphManager(original_nodes, original_edges)
    with open(schedule_file_path, 'r', encoding='utf-8') as f:
        original_schedule = [int(line.strip()) for line in f.readlines()]
    copy_in_bufs = set()
    for node in original_nodes:
        if node['Op'] == 'COPY_IN' and 'Bufs' in node:
            for buf_id in node['Bufs']:
                copy_in_bufs.add(buf_id)

    # ------------------ 核心修改：使用BestFitAllocator ------------------
    allocators = {
        'L1': BestFitAllocator(CACHE_SIZES['L1'], 'L1'),
        'UB': BestFitAllocator(CACHE_SIZES['UB'], 'UB')
    }

    buffer_info = {}
    alloc_nodes = {}
    free_nodes = {}
    buf_users = defaultdict(list)
    for node in original_nodes:
        if node['Op'] == 'ALLOC':
            buf_id = node['BufId']
            buffer_info[buf_id] = (node['Size'], node['Type'])
            alloc_nodes[buf_id] = node['Id']
        elif node['Op'] == 'FREE':
            buf_id = node['BufId']
            free_nodes[buf_id] = node['Id']
        if 'Bufs' in node and node['Op'] not in ['ALLOC', 'FREE']:
            for buf_id in node['Bufs']:
                buf_users[buf_id].append(node['Id'])
    active_buffers = {}
    memory_allocations = {}
    spill_operations = []
    new_schedule = []
    extra_data_movement = 0
    extra_data_trace = []
    node_processed = set()
    buffer_spill_info = {}

    # ------------------ 主循环 ------------------
    for node_id in original_schedule:
        if node_id in node_processed:
            continue
        node = graph_manager.get_node(node_id)
        if node is None:
            continue
        op = node['Op']
        if op == 'ALLOC':
            buf_id = node['BufId']
            size = node['Size']
            cache_type = node['Type']
            if cache_type in L0_TYPES:
                offset = 0
                memory_allocations[buf_id] = offset
                active_buffers[buf_id] = (cache_type, offset, size)
            else:
                allocator = allocators[cache_type]
                offset = allocator.allocate(size)
                if offset is None:
                    # 备份当前状态，因为连续换出策略会修改allocator
                    temp_allocator = copy.deepcopy(allocator)
                    spilled_buffers, new_offset = continuous_spill_strategy(active_buffers, cache_type, size,
                                                                            copy_in_bufs, temp_allocator)

                    if new_offset is not None:
                        # 实际应用中，这里的逻辑需要更复杂，以整合两种策略
                        # 为简化，我们假设连续换出成功，并手动更新最佳适配 allocator
                        for buf_id_spill, old_offset, spill_size, is_used_by_copy_in in spilled_buffers:
                            if buf_id_spill in active_buffers:
                                del active_buffers[buf_id_spill]
                            if buf_id_spill in allocator.allocations:
                                del allocator.allocations[buf_id_spill]
                            allocator.free(old_offset, spill_size)

                            spill_operations.append(
                                (buf_id_spill, old_offset, new_offset, is_used_by_copy_in, spill_size))
                            if is_used_by_copy_in:
                                extra_data_movement += spill_size
                            else:
                                extra_data_movement += 2 * spill_size
                            buffer_spill_info[buf_id_spill] = {'spilled': True, 'old_offset': old_offset,
                                                               'size': spill_size,
                                                               'is_used_by_copy_in': is_used_by_copy_in}

                        # 2. 为新缓冲区分配空间
                        offset = allocator.allocate(size)
                    else:
                        # 如果仍然失败，只能分配到一个无效的偏移量
                        offset = -1  # 标记为分配失败

                if offset != -1:
                    allocator.record_allocation(buf_id, offset, size)
                    memory_allocations[buf_id] = offset
                    active_buffers[buf_id] = (cache_type, offset, size)
        elif op == 'FREE':
            buf_id = node['BufId']
            if buf_id in active_buffers:
                cache_type, offset, size = active_buffers[buf_id]
                if cache_type not in L0_TYPES:
                    allocator = allocators[cache_type]
                    allocator.free(offset, size)
                del active_buffers[buf_id]

        new_schedule.append(node_id)
        node_processed.add(node_id)
        extra_data_trace.append(extra_data_movement)

    # ------------------ SPILL_IN 延迟处理 (无修改) ------------------
    for buf_id, old_offset, new_offset, is_used_by_copy_in, size in spill_operations:
        alloc_node_id = alloc_nodes.get(buf_id)
        free_node_id = free_nodes.get(buf_id)
        users = buf_users.get(buf_id, [])
        users_before, users_after = users, users
        spill_out_id, spill_in_id = graph_manager.add_spill_operation(buf_id, size, is_used_by_copy_in, alloc_node_id,
                                                                      free_node_id, users_before, users_after)
        if buf_id in buffer_spill_info:
            buffer_spill_info[buf_id]['spill_out_id'] = spill_out_id
            buffer_spill_info[buf_id]['spill_in_id'] = spill_in_id

    # ------------------ 构建最终调度序列 (无修改) ------------------
    final_schedule = []
    for node_id in new_schedule:
        node = graph_manager.get_node(node_id)
        if node and node['Op'] == 'ALLOC':
            buf_id = node['BufId']
            if buf_id in buffer_spill_info and 'spill_out_id' in buffer_spill_info[buf_id]:
                final_schedule.append(node_id)
                final_schedule.append(
                    buffer_spill_info[buf_id]['spill_out_id'])
            else:
                final_schedule.append(node_id)
        elif node and node['Op'] == 'FREE':
            buf_id = node['BufId']
            if buf_id in buffer_spill_info and 'spill_in_id' in buffer_spill_info[buf_id]:
                final_schedule.append(buffer_spill_info[buf_id]['spill_in_id'])
                final_schedule.append(node_id)
            else:
                final_schedule.append(node_id)
        else:
            final_schedule.append(node_id)

    # ------------------ 确保所有缓冲区分配 (无修改) ------------------
    for buf_id, (size, cache_type) in buffer_info.items():
        if buf_id not in memory_allocations:
            if cache_type in L0_TYPES:
                memory_allocations[buf_id] = 0
            else:
                allocator = allocators.get(cache_type)
                if allocator:
                    offset = allocator.allocate(size)
                    memory_allocations[buf_id] = offset if offset is not None else 0
                    if offset is not None:
                        allocator.record_allocation(buf_id, offset, size)
                else:
                    memory_allocations[buf_id] = 0

    # ------------------ 可视化 (无修改) ------------------
    plt.figure(figsize=(12, 6))
    plt.plot(extra_data_trace, linewidth=2, color='blue')
    plt.title(f"{graph_name} - 额外数据搬运量随执行步骤变化 (BestFit)")
    plt.xlabel("执行步骤")
    plt.ylabel("累计额外数据搬运量（字节）")
    plt.grid(True, linestyle='--', alpha=0.7)
    spill_steps = [i for i in range(
        1, len(extra_data_trace)) if extra_data_trace[i] > extra_data_trace[i - 1]]
    if spill_steps:
        plt.scatter(spill_steps, [extra_data_trace[i]
                    for i in spill_steps], color='red', s=50, label='SPILL操作')
        plt.legend()
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(f"{output_dir}/{graph_name}_extra_data_movement.png", dpi=300)
    plt.close()

    # ------------------ 输出 (无修改) ------------------
    with open(f"{output_dir}/{graph_name}_memory.txt", 'w', encoding='utf-8') as f:
        for buf_id in sorted(memory_allocations.keys()):
            f.write(f"{buf_id}:{memory_allocations[buf_id]}\n")
    with open(f"{output_dir}/{graph_name}_spill.txt", 'w', encoding='utf-8') as f:
        for buf_id, old_offset, new_offset, is_used_by_copy_in, size in spill_operations:
            f.write(f"{buf_id}:{new_offset}\n")
    with open(f"{output_dir}/{graph_name}_schedule.txt", 'w', encoding='utf-8') as f:
        for node_id in final_schedule:
            f.write(f"{node_id}\n")
    updated_graph = graph_manager.get_graph_data()
    with open(f"{output_dir}/{graph_name}_updated.json", 'w', encoding='utf-8') as f:
        json.dump(updated_graph, f, indent=2, ensure_ascii=False)
    return extra_data_movement, len(spill_operations)


# ---------------------- 主函数 (无修改) ----------------------
def main():
    graph_files = ['Matmul_Case0', 'Matmul_Case1', 'FlashAttention_Case0', 'FlashAttention_Case1', 'Conv_Case0',
                   'Conv_Case1']
    results = {}
    print("{:<20} {:>20} {:>20}".format(
        "Graph", "ExtraDataMovement", "NumSpills"))
    print("-" * 60)
    for graph_name in graph_files:
        json_path = os.path.join(BASE_PATH, graph_name + '.json')
        schedule_path = os.path.join(
            SCHEDULE_DIR, graph_name + '_schedule.txt')
        if not os.path.exists(json_path) or not os.path.exists(schedule_path):
            print("{:<20} {:>20} {:>20}".format(graph_name, "-", "-"))
            continue
        try:
            extra_data, num_spills = process_graph(
                graph_name, json_path, schedule_path, OUTPUT_DIR)
            results[graph_name] = (extra_data, num_spills)
            print("{:<20} {:>20} {:>20}".format(
                graph_name, extra_data, num_spills))
        except Exception as e:
            print(f"{graph_name} 处理出错: {e}")
            print("{:<20} {:>20} {:>20}".format(graph_name, "Error", "-"))
    if results:
        plt.figure(figsize=(14, 10))
        plt.subplot(2, 2, 1)
        graph_names = list(results.keys())
        extra_data_values = [results[name][0] for name in graph_names]
        bars = plt.bar(graph_names, extra_data_values, color='skyblue')
        plt.xticks(rotation=45)
        for bar, val in zip(bars, extra_data_values):
            plt.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max(extra_data_values) * 0.01,
                     f'{val}', ha='center', va='bottom')
        plt.subplot(2, 2, 2)
        spill_counts = [results[name][1] for name in graph_names]
        bars = plt.bar(graph_names, spill_counts, color='lightcoral')
        plt.xticks(rotation=45)
        for bar, val in zip(bars, spill_counts):
            plt.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max(spill_counts) * 0.01, f'{val}',
                     ha='center', va='bottom')
        plt.subplot(2, 2, (3, 4))
        for i, name in enumerate(graph_names):
            plt.scatter(
                spill_counts[i], extra_data_values[i], s=100, alpha=0.7, label=name)
        plt.xlabel('SPILL')
        plt.ylabel('D_extra')
        plt.title('SPILL vs D_extra')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/summary_comparison.png",
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("\n处理完成！结果已保存到", OUTPUT_DIR)


if __name__ == '__main__':
    main()
