import random
from dataclasses import dataclass
from typing import List, Dict, Deque
from collections import deque

COST_MESSAGE = 0.1
COST_CENTER = 1000.0
COST_OPERATION = 0.01
COST_MEMORY = 0.1

MIN_AGENTS = 5
MAX_AGENTS = 20
MAX_CONNECTIONS = 3
RELATIVE_EPS = 0.01
MAX_ITERATIONS = 30000
DELTA_EPSILON = 1e-6
LOG_INTERVAL = 1


@dataclass
class DataPacket:
    source: int
    value: float
    timestamp: int

class ResourceTracker:
    def __init__(self):
        self.messages = 0
        self.center_calls = 0
        self.operations = 0
        self.memory_units = 0
    
    def total_cost(self) -> float:
        return (
            self.messages * COST_MESSAGE +
            self.center_calls * COST_CENTER +
            self.operations * COST_OPERATION +
            self.memory_units * COST_MEMORY
        )

class NetworkNode:
    def __init__(self, identifier: int, initial_value: float):
        self.id = identifier
        self.current_value = initial_value
        self.neighbors: List[int] = []
        self.inbox: Deque[DataPacket] = deque()


def create_network_topology(node_count: int) -> Dict[int, List[int]]:
    connections = {i: set() for i in range(node_count)}
    
    for i in range(node_count - 1):
        connections[i].add(i + 1)
        connections[i + 1].add(i)
    
    for i in range(node_count):
        while len(connections[i]) < MAX_CONNECTIONS:
            random_node = random.randrange(node_count)
            if random_node != i and len(connections[random_node]) < MAX_CONNECTIONS:
                connections[i].add(random_node)
                connections[random_node].add(i)
            else:
                break
    
    return {node: list(neighbors) for node, neighbors in connections.items()}


def print_agent_states(iteration: int, nodes: Dict[int, NetworkNode]):
    print(f"\nШаг {iteration}:")
    print("-" * 60)
    
    for node_id in sorted(nodes.keys()):
        node = nodes[node_id]
        neighbors_str = ", ".join(str(n) for n in node.neighbors)
        print(f"Агент {node_id:2d}: значение = {node.current_value:8.4f}, соседи = [{neighbors_str}]")


def execute_distributed_averaging():
    random_generator = random.Random()
    resource_monitor = ResourceTracker()
    
    agent_count = random_generator.randint(MIN_AGENTS, MAX_AGENTS)
    initial_values = [random_generator.uniform(0, 100) for _ in range(agent_count)]
    target_average = sum(initial_values) / agent_count
    
    topology = create_network_topology(agent_count)
    
    network_nodes: Dict[int, NetworkNode] = {}
    for idx in range(agent_count):
        network_nodes[idx] = NetworkNode(idx, initial_values[idx])
        network_nodes[idx].neighbors = topology[idx]
    
    resource_monitor.memory_units += agent_count * 2
    previous_values = [network_nodes[i].current_value for i in range(agent_count)]
    
    print("=" * 60)
    print("НАЧАЛО РАСПРЕДЕЛЕННОГО УСРЕДНЕНИЯ")
    print("=" * 60)
    print(f"Количество агентов: {agent_count}")
    print(f"Целевое среднее: {target_average:.4f}")
    print(f"Допустимая погрешность: {RELATIVE_EPS * 100:.1f}%")
    
    print("\nНАЧАЛЬНЫЕ ЗНАЧЕНИЯ:")
    for i in range(agent_count):
        print(f"Агент {i}: {initial_values[i]:.4f}")
    
    print("\nТОПОЛОГИЯ СЕТИ:")
    for i in range(agent_count):
        neighbors_str = ", ".join(str(n) for n in topology[i])
        print(f"Агент {i}: соединен с [{neighbors_str}]")
    
    iteration = 0
    converged = False
    
    print_agent_states(iteration, network_nodes)
    
    while iteration < MAX_ITERATIONS and not converged:
        for node_id, node in network_nodes.items():
            for neighbor_id in node.neighbors:
                packet = DataPacket(
                    source=node_id,
                    value=node.current_value,
                    timestamp=iteration
                )
                network_nodes[neighbor_id].inbox.append(packet)
                resource_monitor.messages += 1
                resource_monitor.memory_units += 1
        
        updated_values = {}
        maximum_error = 0.0
        
        for node_id, node in network_nodes.items():
            sum_values = node.current_value
            count = 1
            
            current_packets = []
            while node.inbox and node.inbox[0].timestamp == iteration:
                packet = node.inbox.popleft()
                current_packets.append(packet)
                resource_monitor.memory_units -= 1
            
            for packet in current_packets:
                sum_values += packet.value
                count += 1
                resource_monitor.operations += 1
            
            resource_monitor.operations += 1
            new_value = sum_values / count
            updated_values[node_id] = new_value
            
            current_error = abs(new_value - target_average)
            if current_error > maximum_error:
                maximum_error = current_error
        
        for node_id in network_nodes:
            network_nodes[node_id].current_value = updated_values[node_id]
        
        if iteration % LOG_INTERVAL == 0:
            print_agent_states(iteration + 1, network_nodes)
        
        max_change = max(
            abs(network_nodes[i].current_value - previous_values[i]) 
            for i in range(agent_count)
        )
        previous_values = [network_nodes[i].current_value for i in range(agent_count)]
        
        if max_change < DELTA_EPSILON:
            print(f"\nКРИТЕРИЙ ОСТАНОВА: максимальное изменение ({max_change:.2e}) < {DELTA_EPSILON:.1e}")
            converged = True
        
        if maximum_error <= RELATIVE_EPS * target_average:
            print(f"\nКРИТЕРИЙ ОСТАНОВА: погрешность ({maximum_error:.4f}) < {RELATIVE_EPS * target_average:.4f}")
            converged = True
        
        iteration += 1
    
    if not converged:
        print(f"\nДОСТИГНУТ ПРЕДЕЛ ИТЕРАЦИЙ: {MAX_ITERATIONS}")
    
    resource_monitor.center_calls += 1
    
    final_sum = sum(node.current_value for node in network_nodes.values())
    computed_average = final_sum / agent_count
    
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ")
    print("=" * 60)
    
    print(f"\nИтоговое количество итераций: {iteration}")
    print(f"Истинное среднее:    {target_average:12.6f}")
    print(f"Вычисленное среднее: {computed_average:12.6f}")
    
    if target_average != 0:
        relative_error = abs(computed_average - target_average) / target_average
        print(f"Относительная погрешность: {relative_error:12.6%}")
    else:
        print(f"Абсолютная погрешность:    {abs(computed_average):12.6f}")
    
    print(f"\nИтоговые значения агентов:")
    for i in range(agent_count):
        print(f"Агент {i}: {network_nodes[i].current_value:.6f}")
    
    print(f"\nАНАЛИЗ РЕСУРСОВ:")
    print(f"Количество сообщений:  {resource_monitor.messages:8d} (стоимость: {resource_monitor.messages * COST_MESSAGE:8.2f})")
    print(f"Центральные вызовы:    {resource_monitor.center_calls:8d} (стоимость: {resource_monitor.center_calls * COST_CENTER:8.2f})")
    print(f"Арифметические операции: {resource_monitor.operations:8d} (стоимость: {resource_monitor.operations * COST_OPERATION:8.2f})")
    print(f"Использование памяти:  {resource_monitor.memory_units:8d} (стоимость: {resource_monitor.memory_units * COST_MEMORY:8.2f})")
    print(f"ОБЩАЯ СТОИМОСТЬ: {resource_monitor.total_cost():.2f}")
    
    print("\n" + "=" * 60)
    print("ВЫЧИСЛЕНИЯ ЗАВЕРШЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    execute_distributed_averaging()