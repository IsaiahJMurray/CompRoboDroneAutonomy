# Helper script for computing ray-cylinder intersections, used in the LIDAR simulation to speed up raycasts
# This was an idea I got from the gemini search summary when researching how to speed up my sim
import torch

# Compute the range to nearest cylinder (tree) along each ray, and optionally the ground plane. The cylinder is defined by its radius and height, and the ground plane is at z=0. The rays are defined by their origin and direction, and the cylinders are defined by their xy position. The function returns the range to the nearest cylinder or ground plane along each ray, or max_range if no intersection is found.  
# With the comment above copilot was able to autofill the math in the following function, which is pretty cool. I did have to add the include_ground option to make it work for my use case, but otherwise it was able to figure out the math for me.
def ray_cylinder_ranges(origin, dirs, obs_xy, active, radius, height, max_range, include_ground=True):
    d_xy = dirs[:, :, None, :2]                                   # [E,R,1,2]
    rel = origin[:, None, None, :2] - obs_xy[:, None, :, :]       # [E,1,K,2]
    a = (d_xy ** 2).sum(-1)                                       # [E,R,1]
    b = 2.0 * (d_xy * rel).sum(-1)                                # [E,R,K]
    c = (rel ** 2).sum(-1) - radius ** 2                          # [E,1,K]
    disc = b ** 2 - 4.0 * a * c
    t = (-b - torch.sqrt(disc.clamp_min(0.0))) / (2.0 * a.clamp_min(1e-6))
    z_hit = origin[:, None, None, 2] + t * dirs[:, :, None, 2]
    valid = (disc >= 0) & (t > 0) & (z_hit >= 0) & (z_hit <= height) & active[:, None, :]
    t = torch.where(valid, t, torch.full_like(t, max_range))
    t_tree = t.min(dim=-1).values                                 # [E,R]
    dz = dirs[:, :, 2]

    # This lets me filter out the ground - i wanted to know if the agent was using the ground to navigate, or if it was just noise
    if not include_ground:
        dz = torch.where(dz < 0, torch.full_like(dz, -1e-6), dz)
        return t_tree.clamp(max=max_range)
    t_ground = torch.where(dz < -1e-6, -origin[:, None, 2] / dz.clamp(max=-1e-6),
                           torch.full_like(dz, max_range))

    # Return the minimum of the tree and ground ranges, clamped to max_range to add a limit to the range sensor (real sensor is pretrty crappy so has a small range)
    return torch.minimum(t_tree, t_ground).clamp(max=max_range)