from dataclasses import dataclass, field
import numpy as np

@dataclass
class Node:
    id: int
    position: np.ndarray
    velocity: np.ndarray
    mass: float
    is_fixed: bool
    springs: list = field(default_factory=list)
    old_position: np.ndarray | None = None

@dataclass
class Spring:
    node1: Node
    node2: Node
    k: float
    rest_length: float

class System:
    def __init__(self):
        self.nodes: dict[int, Node] = {}
        self.springs: list[Spring] = []
    
    def add_node(self, node: Node):
        self.nodes[node.id] = node
    
    def add_spring(self, spring: Spring):
        self.springs.append(spring)
        spring.node1.springs.append(spring)
        spring.node2.springs.append(spring)
    
    def movable_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if not n.is_fixed]