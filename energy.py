import numpy as np
from model import Node, System

def kinetic_energy(node: Node) -> float:
    return 0.5 * node.mass * np.dot(node.velocity, node.velocity)

def potential_energy(node: Node) -> float:
    pe = 0.0
    for spring in node.springs:
        other = spring.node2 if spring.node1 == node else spring.node1
        dist = np.linalg.norm(node.position - other.position)
        pe += 0.5 * spring.k * (dist - spring.rest_length) ** 2
    return pe

def total_energy(system: System) -> tuple[float, float]:
    ke_total = sum(kinetic_energy(n) for n in system.nodes.values())
    pe_total = sum(potential_energy(n) for n in system.nodes.values()) / 2
    return ke_total, pe_total