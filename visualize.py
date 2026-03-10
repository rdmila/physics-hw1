import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from IPython.display import display, HTML

def animate_simulation(method_func, system_func, steps, dt, 
                       interval=20, figsize=(8, 8), dpi=100,
                       frame_step=1):
    # Если передана функция - вызываем её для получения системы
    if callable(system_func) and not hasattr(system_func, 'nodes'):
        system = system_func()
        system_name = system_func.__name__
    else:
        system = system_func
        system_name = "unknown"
    
    # Симуляция
    from simulate import simulate
    history = simulate(system, dt, steps, method_func)
    times = np.arange(steps) * dt
    step_numbers = np.arange(steps)

    positions_over_time = [state.positions for state in history]
    ke_list = [state.KE for state in history]
    pe_list = [state.PE for state in history]
    total_energy = [k + p for k, p in zip(ke_list, pe_list)]

    # Определяем границы графика движения
    all_x = []
    all_y = []
    for pos_dict in positions_over_time:
        for (x, y) in pos_dict.values():
            all_x.append(x)
            all_y.append(y)
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    margin = 0.2 * max(x_max - x_min, y_max - y_min, 1.0)
    x_lim = (x_min - margin, x_max + margin)
    y_lim = (y_min - margin, y_max + margin)

    # Создание фигуры
    fig = plt.figure(figsize=figsize, dpi=dpi)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.25)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- График движения ----
    ax1.set_xlim(x_lim)
    ax1.set_ylim(y_lim)
    ax1.set_aspect('equal')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.set_title(f'Method: {method_func.__name__}, System: {system_name}, dt={dt}')

    # Линии пружин
    spring_lines = []
    for spring in system.springs:
        line, = ax1.plot([], [], 'b-', lw=1.5, alpha=0.7)
        spring_lines.append(line)

    # Точки узлов
    fixed_nodes = [node for node in system.nodes.values() if node.is_fixed]
    movable_nodes = [node for node in system.nodes.values() if not node.is_fixed]

    fixed_scat = ax1.scatter([], [], c='red', s=80, zorder=5, label='fixed')
    movable_scat = ax1.scatter([], [], c='blue', s=80, zorder=5, label='movable')
    ax1.legend()

    # Текст с информацией
    time_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=10,
                         verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # ---- График энергии ----
    ax2.set_xlim(0, steps - 1)
    ax2.set_ylim(0, max(total_energy) * 1.2 if total_energy else 1)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Energy')
    ax2.grid(True, linestyle='--', alpha=0.5)
    line_ke, = ax2.plot([], [], 'g-', label='KE')
    line_pe, = ax2.plot([], [], 'r-', label='PE')
    line_total, = ax2.plot([], [], 'k--', label='Total')
    ax2.legend(loc='upper right', fontsize=8)

    # Кадры для анимации (прореживание)
    frames = range(0, steps, frame_step)

    def init():
        for line in spring_lines:
            line.set_data([], [])
        fixed_scat.set_offsets(np.empty((0, 2)))
        movable_scat.set_offsets(np.empty((0, 2)))
        time_text.set_text('')
        line_ke.set_data([], [])
        line_pe.set_data([], [])
        line_total.set_data([], [])
        return spring_lines + [fixed_scat, movable_scat, time_text,
                               line_ke, line_pe, line_total]

    def animate(i):
        # i – исходный индекс кадра (0, frame_step, 2*frame_step, ...)
        pos_dict = positions_over_time[i]

        # Обновляем пружины
        for spring, line in zip(system.springs, spring_lines):
            p1 = pos_dict[spring.node1.id]
            p2 = pos_dict[spring.node2.id]
            line.set_data([p1[0], p2[0]], [p1[1], p2[1]])

        # Обновляем узлы
        fixed_xy = np.array([pos_dict[n.id] for n in fixed_nodes])
        movable_xy = np.array([pos_dict[n.id] for n in movable_nodes])
        fixed_scat.set_offsets(fixed_xy)
        movable_scat.set_offsets(movable_xy)

        # Текст с текущим временем и энергиями
        time_text.set_text(f'step = {i}\nKE = {ke_list[i]:.3f}\nPE = {pe_list[i]:.3f}\nTotal = {total_energy[i]:.3f}')

        # Обновляем график энергии (показываем все точки от начала до i)
        line_ke.set_data(step_numbers[:i+1], ke_list[:i+1])
        line_pe.set_data(step_numbers[:i+1], pe_list[:i+1])
        line_total.set_data(step_numbers[:i+1], total_energy[:i+1])

        return spring_lines + [fixed_scat, movable_scat, time_text,
                               line_ke, line_pe, line_total]

    anim = animation.FuncAnimation(fig, animate, frames=frames,
                                   init_func=init, interval=interval,
                                   blit=True, repeat=False)

    plt.close(fig)
    return anim