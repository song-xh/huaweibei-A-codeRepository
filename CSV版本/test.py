import pandas as pd
import heapq
from collections import defaultdict


def load_graph_from_csv(nodes_filepath: str, edges_filepath: str) -> dict:
    """
    使用 pandas 从 CSV 文件加载计算图数据。
    """
    print(f"Loading data from {nodes_filepath} and {edges_filepath}...")
    try:
        nodes_df = pd.read_csv(nodes_filepath)
        edges_df = pd.read_csv(edges_filepath)
    except FileNotFoundError as e:
        print(
            f"Error: {e}. Make sure the script and CSV files are in the same directory.")
        return None

    nodes_map = {row['Id']: row.to_dict() for _, row in nodes_df.iterrows()}
    successors_map = defaultdict(list)
    in_degree_map = defaultdict(int)

    for _, edge in edges_df.iterrows():
        start_node = edge['StartNodeId']
        end_node = edge['EndNodeId']
        successors_map[start_node].append(end_node)
        in_degree_map[end_node] += 1

    print("Graph data loaded and processed successfully.")

    return {
        "nodes": nodes_map,
        "successors": successors_map,
        "in_degree": in_degree_map
    }


def solve_with_constrained_greedy(graph: dict) -> tuple:
    """
    修正版：使用考虑了L0资源约束的贪心算法解决问题一，并避免死锁。

    Args:
        graph (dict): 图信息字典。

    Returns:
        tuple: (调度序列, 最小峰值内存) 或在失败时返回 (None, -1)。
    """
    if not graph:
        return None, -1

    nodes_map = graph["nodes"]
    successors_map = graph["successors"]
    in_degree_map = graph["in_degree"].copy()

    # L0资源锁
    l0_resource_locks = {'L0A': False, 'L0B': False, 'L0C': False}

    # 优先级函数
    def get_priority(node_id: int) -> tuple:
        node = nodes_map[node_id]
        op, size, type= node.get('Op', ''), node.get('Size', 0), node.get('Type', '')
        p1 = 2 if op == 'ALLOC' and type == 'L1' or 'UB' else (0 if op == 'FREE' else 1)
        p2 = -size if op == 'FREE' else size
        p3 = -len(successors_map.get(node_id, []))
        return (p1, p2, p3, node_id)

    # --- 修正后的主调度逻辑 ---

    # 1. 初始化一个列表，存放所有拓扑就绪（入度为0）的节点
    ready_nodes = [nid for nid, deg in in_degree_map.items() if deg == 0]

    schedule = []
    current_vstay = 0
    max_vstay = 0

    print("Starting constrained greedy scheduling (deadlock-fixed)...")

    # 循环 N 次，直到所有节点都被调度
    while len(schedule) < len(nodes_map):

        # 2. 构建一个临时的优先级队列，只包含当前“可执行”的节点
        eligible_priority_queue = []
        for node_id in ready_nodes:
            node = nodes_map[node_id]
            node_type = node.get('Type')

            # 检查资源约束，判断节点是否可执行 (eligible)
            is_eligible = True
            if node.get('Op') == 'ALLOC' and node_type in l0_resource_locks:
                if l0_resource_locks[node_type]:
                    is_eligible = False  # L0资源被占用，此ALLOC节点不可执行

            if is_eligible:
                heapq.heappush(eligible_priority_queue,
                               (get_priority(node_id), node_id))

        # 3. 检查死锁
        if not eligible_priority_queue:
            # 如果就绪节点列表不为空，但可执行队列为空，则发生死锁
            print("\n" + "="*50)
            print("Error: Deadlock detected.")
            print(
                "This means all topologically ready nodes are blocked by L0 resource constraints.")
            print(f"Current L0 Locks: {l0_resource_locks}")
            print(f"Ready but blocked nodes: {ready_nodes}")
            print("="*50)
            return None, -1

        # 4. 从可执行队列中弹出最优节点进行调度
        _, best_node_to_schedule = heapq.heappop(eligible_priority_queue)

        # a. 更新调度序列和就绪列表
        schedule.append(best_node_to_schedule)
        ready_nodes.remove(best_node_to_schedule)

        # b. 更新资源锁和内存占用
        node = nodes_map[best_node_to_schedule]
        node_type = node.get('Type')
        op = node.get('Op')
        size = node.get('Size', 0)

        if node_type in l0_resource_locks:
            if op == 'ALLOC':
                l0_resource_locks[node_type] = True
            elif op == 'FREE':
                l0_resource_locks[node_type] = False

        if node_type in ('L1', 'UB'):
            if op == 'ALLOC':
                current_vstay += size
            elif op == 'FREE':
                current_vstay -= size
            max_vstay = max(max_vstay, current_vstay)

        # c. 更新后继节点，将新就绪的节点加入列表
        for successor_id in successors_map.get(best_node_to_schedule, []):
            in_degree_map[successor_id] -= 1
            if in_degree_map[successor_id] == 0:
                ready_nodes.append(successor_id)

    print("Constrained greedy scheduling finished successfully.")
    return schedule, max_vstay


if __name__ == "__main__":
    NODES_FILE = "F:\Res\A\CSV版本\Conv_Case0_Nodes.csv"
    EDGES_FILE = "F:\Res\A\CSV版本\Conv_Case0_Edges.csv"

    computation_graph = load_graph_from_csv(NODES_FILE, EDGES_FILE)

    final_schedule, min_peak_memory = solve_with_constrained_greedy(
        computation_graph)

    if final_schedule:
        print("\n" + "="*50)
        print("      Constrained Greedy Algorithm Results")
        print("="*50)
        task_name = NODES_FILE.replace('_Nodes.csv', '')
        print(f"Task Name:             {task_name}")
        print(f"Total Nodes Scheduled: {len(final_schedule)}")
        print(f"Min Peak Memory (L1+UB only): {min_peak_memory}")
        print("="*50)

        # 保存满足峰值最小的调度序列
        output_filename = f"{task_name}_schedule.txt"
        with open(output_filename, 'w') as f:
            for node_id in final_schedule:
                f.write(f"{node_id}\n")
        print(f"Schedule saved to '{output_filename}'")
