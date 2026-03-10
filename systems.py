import numpy as np
from model import Node, Spring, System

def node(id: int, x: float, y: float, mass: float = 1.0, is_fixed: bool = False, vx: float = 0.0, vy: float = 0.0) -> Node:
    return Node(id=id, position=np.array([x, y]), velocity=np.array([vx, vy]), mass=mass, is_fixed=is_fixed)

def spring(node1: Node, node2: Node, k: float = 10.0, rest_length: float = 1.0) -> Spring:
    return Spring(node1=node1, node2=node2, k=k, rest_length=rest_length)

def system_two_springs():
    system = System()
    f1 = node(0, 0.0, 0.0, is_fixed=True)
    f2 = node(1, 4.0, 0.0, is_fixed=True)
    ball = node(2, 1.0, 0.5)
    system.add_node(f1)
    system.add_node(f2)
    system.add_node(ball)
    system.add_spring(spring(f1, ball))
    system.add_spring(spring(f2, ball))
    return system

def system_three_springs():
    system = System()
    f1 = node(0, 0.0, 0.0, is_fixed=True)
    f2 = node(1, 4.0, 0.0, is_fixed=True)
    f3 = node(2, 2.0, 3.0, is_fixed=True)
    ball = node(3, 1.0, 0.5)
    system.add_node(f1)
    system.add_node(f2)
    system.add_node(f3)
    system.add_node(ball)
    system.add_spring(spring(f1, ball))
    system.add_spring(spring(f2, ball))
    system.add_spring(spring(f3, ball))
    return system

def system_two_balls():
    system = System()
    f1 = node(0, 0.0, 0.0, is_fixed=True)
    f2 = node(1, 4.0, 0.0, is_fixed=True)
    b1 = node(2, 1.0, 0.2)
    b2 = node(3, 3.0, 0.3)
    system.add_node(f1)
    system.add_node(f2)
    system.add_node(b1)
    system.add_node(b2)
    system.add_spring(spring(f1, b1))
    system.add_spring(spring(b1, b2))
    system.add_spring(spring(b2, f2))
    return system

ALL_SYSTEMS = [
    ("two_springs", system_two_springs),
    ("three_springs", system_three_springs),
    ("two_balls", system_two_balls),
]