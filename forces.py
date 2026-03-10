import numpy as np
from model import Node, Spring

def spring_force(spring: Spring, node: Node) -> np.ndarray:
    other = spring.node2 if spring.node1 == node else spring.node1
    r = node.position - other.position
    dist = np.linalg.norm(r)
    if dist < 1e-10:
        return np.zeros(2)
    r_hat = r / dist
    force_magnitude = -spring.k * (dist - spring.rest_length)
    return force_magnitude * r_hat

def force_on_node(node: Node) -> np.ndarray:
    total = np.zeros(2)
    for spring in node.springs:
        total += spring_force(spring, node)
    return total