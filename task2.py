import random
from dataclasses import dataclass
from typing import Dict, List, Deque
from collections import deque, defaultdict

COST_MESSAGE = 0.1
COST_CENTER = 1000.0
COST_OPERATION = 0.01
COST_MEMORY = 0.1

MIN_AGENTS = 5
MAX_AGENTS = 20
MAX_CONNECTIONS = 3

RELATIVE_EPS = 0.01
MAX_ITERATIONS = 20000

LOSS_PROBABILITY = 0.10
OFFLINE_PROBABILITY = 0.05
OFFLINE_DURATION = (1, 2)
DELAY_RANGE = (1, 2)

ALPHA = 0.25

PRINT_INTERVAL = 10
DELTA_EPSILON = 1e-5


@dataclass
class Message:
    source: int
    destination: int
    value: float
    delivery_time: int


class ResourceTracker:
    def __init__(self):
        self.messages_sent = 0
        self.messages_lost = 0
        self.messages_delayed = 0
        self.center_calls = 0
        self.operations = 0
        self.memory_units = 0
    
    def total_cost(self) -> float:
        return (
            self.messages_sent * COST_MESSAGE +
            self.center_calls * COST_CENTER +
            self.operations * COST_OPERATION +
            self.memory_units * COST_MEMORY
        )


class Agent:
    def __init__(self, identifier: int, initial_value: float):
        self.id = identifier
        self.current_value = initial_value
        self.neighbors: List[int] = []
        self.inbox: Deque[Message] = deque()
        self.offline_until = -1
    
    def is_offline(self, current_time: int) -> bool:
        return current_time <= self.offline_until
    
    def check_failure(self, current_time: int):
        if self.is_offline(current_time):
            return
        if random.random() < OFFLINE_PROBABILITY:
            self.offline_until = current_time + random.choice(OFFLINE_DURATION)
    
    def update_state(self, current_time: int, resource_tracker: ResourceTracker) -> float:
        if self.is_offline(current_time):
            self.inbox.clear()
            return self.current_value
        
        received_values = []
        while self.inbox and self.inbox[0].delivery_time <= current_time:
            message = self.inbox.popleft()
            received_values.append(message.value)
        
        if not received_values:
            return self.current_value
        
        sum_differences = 0.0
        for value in received_values:
            sum_differences += (value - self.current_value)
        resource_tracker.operations += 2 * len(received_values)
        
        delta = ALPHA * sum_differences
        resource_tracker.operations += 1
        new_value = self.current_value + delta
        resource_tracker.operations += 1
        return new_value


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


class CommunicationNetwork:
    def __init__(self):
        self.delivery_schedule: Dict[int, List[Message]] = defaultdict(list)
    
    def send_message(self, source: int, destination: int, value: float, 
                     current_time: int, resource_tracker: ResourceTracker):
        resource_tracker.messages_sent += 1
        
        if random.random() < LOSS_PROBABILITY:
            resource_tracker.messages_lost += 1
            return
        
        delay = random.choice(DELAY_RANGE)
        if delay > 0:
            resource_tracker.messages_delayed += 1
        
        delivery_time = current_time + delay
        message = Message(source, destination, value, delivery_time)
        self.delivery_schedule[delivery_time].append(message)
        resource_tracker.memory_units += 1
    
    def deliver_messages(self, current_time: int) -> Dict[int, List[Message]]:
        messages = self.delivery_schedule.pop(current_time, [])
        result = defaultdict(list)
        
        for message in messages:
            result[message.destination].append(message)
        
        return result


def print_agent_states(time_step: int, agents: Dict[int, Agent], 
                       offline_status: bool = False):
    print(f"\nШаг {time_step}:")
    print("-" * 80)
    
    for agent_id in sorted(agents.keys()):
        agent = agents[agent_id]
        status = " (оффлайн)" if agent.is_offline(time_step) else ""
        neighbors_str = ", ".join(str(n) for n in agent.neighbors)
        print(f"Агент {agent_id:2d}: значение = {agent.current_value:8.4f}{status}, соседи = [{neighbors_str}]")


def run_distributed_averaging_with_failures(seed: int = 42):
    random.seed(seed)
    resource_tracker = ResourceTracker()
    
    agent_count = random.randint(MIN_AGENTS, MAX_AGENTS)
    initial_values = [random.uniform(0, 100) for _ in range(agent_count)]
    target_average = sum(initial_values) / agent_count
    
    topology = create_network_topology(agent_count)
    
    agents: Dict[int, Agent] = {}
    for idx in range(agent_count):
        agents[idx] = Agent(idx, initial_values[idx])
        agents[idx].neighbors = topology[idx]
    
    resource_tracker.memory_units += agent_count * 2
    
    network = CommunicationNetwork()
    
    print("=" * 80)
    print("НАЧАЛО РАСПРЕДЕЛЕННОГО УСРЕДНЕНИЯ С ОТКАЗАМИ")
    print("=" * 80)
    print(f"Количество агентов: {agent_count}")
    print(f"Целевое среднее: {target_average:.4f}")
    print(f"Допустимая погрешность: {RELATIVE_EPS * 100:.1f}%")
    print(f"Вероятность потери сообщения: {LOSS_PROBABILITY * 100:.1f}%")
    print(f"Вероятность отказа агента: {OFFLINE_PROBABILITY * 100:.1f}%")
    
    print("\nНАЧАЛЬНЫЕ ЗНАЧЕНИЯ:")
    for i in range(agent_count):
        print(f"Агент {i}: {initial_values[i]:.4f}")
    
    print("\nТОПОЛОГИЯ СЕТИ:")
    for i in range(agent_count):
        neighbors_str = ", ".join(str(n) for n in topology[i])
        print(f"Агент {i}: соединен с [{neighbors_str}]")
    
    time_step = 0
    converged = False
    
    print_agent_states(time_step, agents)
    
    while time_step < MAX_ITERATIONS and not converged:
        for agent in agents.values():
            agent.check_failure(time_step)
        
        for agent_id, agent in agents.items():
            if agent.is_offline(time_step):
                continue
            for neighbor_id in agent.neighbors:
                network.send_message(agent_id, neighbor_id, agent.current_value, 
                                    time_step, resource_tracker)
        
        delivered_messages = network.deliver_messages(time_step)
        for destination_id, messages in delivered_messages.items():
            agents[destination_id].inbox.extend(messages)
        
        updated_values = {}
        maximum_error = 0.0
        maximum_change = 0.0
        
        for agent_id, agent in agents.items():
            new_value = agent.update_state(time_step, resource_tracker)
            updated_values[agent_id] = new_value
            
            change = abs(new_value - agent.current_value)
            if change > maximum_change:
                maximum_change = change
            
            error = abs(new_value - target_average)
            if error > maximum_error:
                maximum_error = error
        
        for agent_id in agents:
            agents[agent_id].current_value = updated_values[agent_id]
        
        if time_step % PRINT_INTERVAL == 0 or (time_step > 0 and maximum_change < DELTA_EPSILON):
            print_agent_states(time_step, agents, offline_status=True)
        
        if time_step > 5 and (maximum_error <= RELATIVE_EPS * target_average or maximum_change < DELTA_EPSILON):
            if maximum_error <= RELATIVE_EPS * target_average:
                print(f"\nКРИТЕРИЙ ОСТАНОВА: достигнута требуемая точность")
                print(f"  Погрешность: {maximum_error:.6f}")
                print(f"  Требуемая погрешность: {RELATIVE_EPS * target_average:.6f}")
            else:
                print(f"\nКРИТЕРИЙ ОСТАНОВА: изменения значений стали слишком малы")
                print(f"  Максимальное изменение: {maximum_change:.2e}")
                print(f"  Порог: {DELTA_EPSILON:.1e}")
            converged = True
        
        time_step += 1
    
    if not converged:
        print(f"\nДОСТИГНУТ ПРЕДЕЛ ИТЕРАЦИЙ: {MAX_ITERATIONS}")
    
    resource_tracker.center_calls += 1
    
    final_values = [agent.current_value for agent in agents.values()]
    computed_average = sum(final_values) / agent_count
    
    print("\n" + "=" * 80)
    print("РЕЗУЛЬТАТЫ")
    print("=" * 80)
    
    print(f"\nИтоговое количество итераций: {time_step}")
    print(f"Истинное среднее:    {target_average:12.6f}")
    print(f"Вычисленное среднее: {computed_average:12.6f}")
    
    if target_average != 0:
        relative_error = abs(computed_average - target_average) / target_average
        print(f"Относительная погрешность: {relative_error:12.6%}")
    else:
        print(f"Абсолютная погрешность:    {abs(computed_average):12.6f}")
    
    print(f"\nИтоговые значения агентов:")
    for i in range(agent_count):
        offline_status = " (оффлайн)" if agents[i].is_offline(time_step) else ""
        print(f"Агент {i}: {agents[i].current_value:.6f}{offline_status}")
    
    print(f"\nАНАЛИЗ РЕСУРСОВ:")
    print(f"Отправлено сообщений:   {resource_tracker.messages_sent:8d} (стоимость: {resource_tracker.messages_sent * COST_MESSAGE:8.2f})")
    print(f"Потеряно сообщений:     {resource_tracker.messages_lost:8d}")
    print(f"Задержанных сообщений:  {resource_tracker.messages_delayed:8d}")
    print(f"Центральные вызовы:     {resource_tracker.center_calls:8d} (стоимость: {resource_tracker.center_calls * COST_CENTER:8.2f})")
    print(f"Арифметические операции: {resource_tracker.operations:8d} (стоимость: {resource_tracker.operations * COST_OPERATION:8.2f})")
    print(f"Использование памяти:   {resource_tracker.memory_units:8d} (стоимость: {resource_tracker.memory_units * COST_MEMORY:8.2f})")
    print(f"ОБЩАЯ СТОИМОСТЬ: {resource_tracker.total_cost():.2f}")
    
    print("\n" + "=" * 80)
    print("ВЫЧИСЛЕНИЯ ЗАВЕРШЕНЫ")
    print("=" * 80)


if __name__ == "__main__":
    seed_value = random.randint(0, 10**9)
    run_distributed_averaging_with_failures(seed=seed_value)