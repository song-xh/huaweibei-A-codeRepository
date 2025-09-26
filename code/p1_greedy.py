#!/usr/bin/env python3
# coding: utf-8
"""
Problem1 调度器
- 仅统计 L1 与 UB 的驻留内存（用于峰值计算）
- 满足 L0A/L0B/L0C 每类同时最多一个缓冲区驻留的约束
- 使用基于优先级的堆 (heap) 做拓扑调度
- 新增：绘制每个计算图的 L1+UB 内存占用变化图
"""

import json
import heapq
import os
from collections import deque, defaultdict
import time
import matplotlib.pyplot as plt  # 新增绘图库

# ---------------------- 配置参数 ----------------------
BASE_PATH = "../Json版本/"  # JSON 文件目录
OUTPUT_DIR = "Problem1"  # 输出目录
L0_TYPES = ['L0A', 'L0B', 'L0C']


# ---------------------- 优先级函数 ----------------------
def calculate_priority(node):
    """
    计算节点优先级（数值越小越先执行）
    node: 节点字典，含 'Op', 'Type', 'Size'
    """
    op = node['Op']
    node_type = node.get('Type', '')
    node_size = node.get('Size', 0)

    # HIGHER priority => smaller numeric value
    if op == 'FREE':
        if node_type in L0_TYPES:
            return 100  # L0 FREE
        else:
            return 200

    if op == 'ALLOC':
        if node_type in L0_TYPES:
            return 400  # L0 ALLOC
        else:
            # 非L0 ALLOC，分配越大优先级越低
            return 500

    # 其他操作节点
    return 300


# def calculate_priority(node):
#     """
#     计算节点优先级（数值越小越先执行）
#     node: 节点字典，含 'Op', 'Type', 'Size'
#     """
#     op = node['Op']
#     node_type = node.get('Type', '')
#     node_size = node.get('Size', 0)

#     # HIGHER priority => smaller numeric value
#     if op == 'FREE':
#         if node_type in L0_TYPES:
#             return 100  # L0 FREE
#         else:
#             return 200-node_size/1000

#     if op == 'ALLOC':
#         if node_type in L0_TYPES:
#             return 400  # L0 ALLOC
#         else:
#             # 非L0 ALLOC，分配越大优先级越低
#             return 500+node_size/1000

#     # 其他操作节点
#     return 300

# ---------------------- 主处理逻辑 ----------------------
def process_graph(json_file_path, output_schedule_path, output_plot_path):
    """
    处理单个 JSON 计算图，返回最大 L1+UB 驻留值（bytes）
    并将调度序列写入 output_schedule_path
    """
    # 读取JSON文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    nodes_list = data['Nodes']
    edges_list = data['Edges']

    # 构建节点字典
    nodes = {}
    for n in nodes_list:
        nodes[n['Id']] = n

    # 构建邻接表和入度字典
    adj = defaultdict(list)
    indeg = {nid: 0 for nid in nodes.keys()}
    for src, dst in edges_list:
        adj[src].append(dst)
        indeg[dst] += 1

    # 初始化堆
    heap = []
    tie_counter = 0  # 用于处理优先级相同的情况

    # 当前内存占用跟踪
    v_stay = 0
    v_stay_max = 0
    mem_trace = []  # 新增：记录每一步内存占用，用于绘图

    # L0 状态跟踪
    l0_active = {l0: False for l0 in L0_TYPES}
    l0_waiting = {l0: deque() for l0 in L0_TYPES}

    # 初始入度为0的节点入堆
    for nid, d in indeg.items():
        if d == 0:
            node = nodes[nid]
            pr = calculate_priority(node)
            tie_counter += 1
            heapq.heappush(heap, (pr, tie_counter, nid))

    schedule_sequence = []
    processed = set()

    while heap:
        pr, tie, node_id = heapq.heappop(heap)
        if node_id in processed:
            continue

        node = nodes[node_id]
        op = node['Op']
        node_type = node.get('Type', '')

        # 检查L0约束
        if op == 'ALLOC' and node_type in L0_TYPES and l0_active[node_type]:
            l0_waiting[node_type].append(node_id)
            continue

        # 执行节点
        schedule_sequence.append(node_id)
        processed.add(node_id)

        # 更新内存占用（仅L1和UB）
        if node_type in ['L1', 'UB']:
            if op == 'ALLOC':
                v_stay += node['Size']
                if v_stay > v_stay_max:
                    v_stay_max = v_stay
            elif op == 'FREE':
                v_stay -= node['Size']

        mem_trace.append(v_stay)  # 记录每步内存占用

        # 更新L0状态
        if node_type in L0_TYPES:
            if op == 'ALLOC':
                l0_active[node_type] = True
            elif op == 'FREE':
                l0_active[node_type] = False
                # 释放后，检查是否有等待的L0 ALLOC节点
                if l0_waiting[node_type]:
                    nxt_id = l0_waiting[node_type].popleft()
                    if nxt_id not in processed:
                        nxt_node = nodes[nxt_id]
                        tie_counter += 1
                        heapq.heappush(heap, (calculate_priority(
                            nxt_node), tie_counter, nxt_id))

        # 更新后继节点
        for succ_id in adj[node_id]:
            indeg[succ_id] -= 1
            if indeg[succ_id] == 0:
                succ_node = nodes[succ_id]
                succ_type = succ_node.get('Type', '')
                succ_op = succ_node['Op']

                # 检查L0约束
                if succ_op == 'ALLOC' and succ_type in L0_TYPES and l0_active[succ_type]:
                    l0_waiting[succ_type].append(succ_id)
                else:
                    tie_counter += 1
                    heapq.heappush(heap, (calculate_priority(
                        succ_node), tie_counter, succ_id))

    # 输出调度序列到文件
    with open(output_schedule_path, 'w', encoding='utf-8') as f:
        for nid in schedule_sequence:
            f.write(f"{nid}\n")

    # 绘制内存占用变化图
    plt.figure(figsize=(10, 4))
    plt.plot(mem_trace, linewidth=1)  # linewidth=1 细线
    plt.title(f"{os.path.basename(json_file_path)}")
    plt.xlabel("Execution Step")
    plt.ylabel("v_stay_max")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_plot_path)
    plt.close()

    return v_stay_max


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

    start_time = time.time()
    for file_name in graph_files:
        json_path = os.path.join(BASE_PATH, file_name)
        if not os.path.exists(json_path):
            print(f"文件 {json_path} 不存在，跳过")
            continue

        out_name = file_name.replace('.json', '') + '_schedule.txt'
        out_path = os.path.join(OUTPUT_DIR, out_name)

        plot_name = file_name.replace('.json', '') + '_mem_trace.png'  # 内存图输出
        plot_path = os.path.join(OUTPUT_DIR, plot_name)

        try:
            peak = process_graph(json_path, out_path, plot_path)
            results[file_name] = peak
            print(f"{file_name}:v_stay_max={peak}")
        except Exception as e:
            print(f"处理 {file_name} 时出错: {e}")


if __name__ == '__main__':
    main()
