"""Human-like mouse path generation: Bezier curve + WindMouse velocity."""
import math
import random
import numpy as np


def bezier_curve(p0, p1, p2, p3, steps=30):
    """Cubic bezier curve from p0 to p3 with control points p1, p2."""
    t = np.linspace(0, 1, steps)
    t_ = 1 - t
    x = t_ ** 3 * p0[0] + 3 * t_ ** 2 * t * p1[0] + 3 * t_ * t ** 2 * p2[0] + t ** 3 * p3[0]
    y = t_ ** 3 * p0[1] + 3 * t_ ** 2 * t * p1[1] + 3 * t_ * t ** 2 * p2[1] + t ** 3 * p3[1]
    return list(zip(x.astype(int), y.astype(int)))


def generate_path(start, end, control_points=2, smoothness=0.7, max_step=5, jitter=1.5):
    """
    Generate waypoints from start to end with human-like movement.
    start: (0, 0) — crosshair center
    end: (dx, dy) — offset to target
    smoothness: 0.0 = direct line, 1.0 = very curved
    """
    dx, dy = end[0], end[1]
    dist = math.sqrt(dx * dx + dy * dy)

    if dist < 2:
        return [(end[0], end[1])]

    # Generate control points offset perpendicular to start-end line
    angle = math.atan2(dy, dx) if dist > 0 else 0
    perp_angle = angle + math.pi / 2

    p0 = (0, 0)
    p3 = (dx, dy)

    # Control points: offset along perpendicular direction
    offset_mag = dist * 0.3 * smoothness
    c1_offset = random.uniform(-1, 1) * offset_mag
    c2_offset = random.uniform(-1, 1) * offset_mag

    p1 = (int(p0[0] + dist * 0.33 * math.cos(angle) + c1_offset * math.cos(perp_angle)),
          int(p0[1] + dist * 0.33 * math.sin(angle) + c1_offset * math.sin(perp_angle)))
    p2 = (int(p0[0] + dist * 0.66 * math.cos(angle) + c2_offset * math.cos(perp_angle)),
          int(p0[1] + dist * 0.66 * math.sin(angle) + c2_offset * math.sin(perp_angle)))

    # Use cubic bezier if control_points >= 2, else quadratic
    if control_points >= 2:
        curve = bezier_curve(p0, p1, p2, p3, steps=max(10, int(dist / 3)))
    else:
        mid = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        curve = [(int((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * mid[0] + t ** 2 * p3[0]),
                  int((1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * mid[1] + t ** 2 * p3[1]))
                 for t in np.linspace(0, 1, max(10, int(dist / 3)))]

    # Apply WindMouse-like velocity: slow start, fast middle, slow end
    steps = []
    n = len(curve)
    for i, (cx, cy) in enumerate(curve):
        if i == 0:
            steps.append((cx, cy))
            continue
        prev_x, prev_y = steps[-1]

        # Calculate step distance
        sx = cx - prev_x
        sy = cy - prev_y
        step_dist = math.sqrt(sx * sx + sy * sy)

        # Clamp step size
        if step_dist > max_step:
            scale = max_step / step_dist
            sx *= scale
            sy *= scale

        # Add micro-jitter
        if jitter > 0 and i < n - 1:
            sx += random.gauss(0, jitter)
            sy += random.gauss(0, jitter)

        steps.append((prev_x + sx, prev_y + sy))

    # Ensure final point is exactly the target
    if steps:
        steps[-1] = (dx, dy)

    return steps


def generate_aim_steps(offset, smoothness=0.7, reaction_delay_ms=(50, 150), overshoot_chance=0.15, **kwargs):
    """
    Full aim sequence: reaction delay + path + optional overshoot correction.
    Returns list of (dx, dy, delay_ms) tuples.
    """
    steps = []

    # Reaction delay (first step carries the delay)
    delay = random.randint(*reaction_delay_ms) if isinstance(reaction_delay_ms, (list, tuple)) else reaction_delay_ms

    # Generate main path
    path = generate_path((0, 0), offset, smoothness=smoothness, **kwargs)

    # Overshoot simulation: occasionally overshoot then correct
    if random.random() < overshoot_chance and len(path) > 5:
        overshoot_dx = offset[0] * random.uniform(1.05, 1.15)
        overshoot_dy = offset[1] * random.uniform(1.05, 1.15)
        path_overshoot = generate_path((0, 0), (overshoot_dx, overshoot_dy), smoothness=smoothness * 0.5, **kwargs)
        path_correct = generate_path((overshoot_dx, overshoot_dy), offset, smoothness=smoothness, **kwargs)
        path = path_overshoot[:-3] + path_correct

    # Convert to (dx, dy, delay) — calculate delay proportional to step distance
    for i, (tx, ty) in enumerate(path):
        if i == 0:
            step_delay = delay
        else:
            prev = path[i - 1]
            step_dist = math.sqrt((tx - prev[0]) ** 2 + (ty - prev[1]) ** 2)
            step_delay = max(1, int(step_dist * 0.5))

        steps.append((int(tx - (path[i - 1][0] if i > 0 else 0)),
                      int(ty - (path[i - 1][1] if i > 0 else 0)),
                      step_delay))

    return steps
