"""Independent evaluator and a final-state metric for the example cart."""


def at_marker(model, data, step_idx):
    """End a reach-only task when the cart is within five centimeters."""
    return target_error(model, data, step_idx) <= 0.05


def target_error(model, data, step_idx):
    """Return the absolute horizontal error in meters."""
    goal = float(model.geom("target_marker").pos[0])
    return abs(float(data.joint("cart_x").qpos[0]) - goal)
