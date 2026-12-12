# This script modelevations the ST VL53L5CX ToF sensor in 8x8 continuous mode. It is used in the QuadcopterEnv to simulate the sensor's readings based on the environment. The modelevation takes into account the fielevationd of view, range limits based on lighting and target reflectance, and adds Gaussian noise to the readings.
import math
import torch

# The following tables are derived via ST VL53L5CX datasheet. It provides the maximum range and accuracy of the sensor under different lighting conditions and target reflectance.
MAX_RANGE_M = {
    ("dark", "white"): (3.5, 3.1),
    ("dark", "gray"): (1.3, 1.1),
    ("5klx", "white"): (1.1, 1.0),
    ("5klx", "gray"): (0.8, 0.65),
}
ACC_FRAC = {
    ("dark", "white"): 0.05,
    ("dark", "gray"): 0.05,
    ("5klx", "white"): 0.08,
    ("5klx", "gray"): 0.11,
}
# Minimum accuracy
ACC_NEAR_M = 0.015
# classifies the 15mm error when target is closer than 20cm
NEAR_LIMIT_M = 0.2
# Accuracy is defined as a standard deviation from the datasheet
ACC_SIGMAS = 2.7 
# Min range of sensor
MIN_RANGE_M = 0.02

# This just checks that the vals provided are valid keys.
def check(ambient: str, target: str):
    if (ambient, target) not in MAX_RANGE_M:
        raise ValueError(f"keys must be one of {list(MAX_RANGE_M.keys())}, got {(ambient, target)}")

# builds out a list of vectors representing each ray vector cast by the sensor
def zone_geometry(fov_deg: float, res: int, sub: int, pitch_deg: float, device="cpu"):
    # Sensors FOV is divided into zones for each pixel
    zone_w = fov_deg / res
    centers = (torch.arange(res, device=device) - (res - 1) / 2) * zone_w                    # [res] deg
    # offset from centerr for each subray in a pixel
    offsets = (torch.arange(sub, device=device) - (sub - 1) / 2) * (zone_w / sub)               # [sub] deg
    # Angle of each ray is calculated
    ang = torch.deg2rad(centers[:, None] + offsets[None, :])                                    # [res, sub]
    azimuth = ang[:, None, :, None].expand(res, res, sub, sub)
    elevation = ang[None, :, None, :].expand(res, res, sub, sub)
    # Final direction vectors for each ray
    dirs = torch.stack([torch.cos(elevation) * torch.cos(azimuth), torch.cos(elevation) * torch.sin(azimuth), torch.sin(elevation)], dim=-1)

    # This changes the sensor pitch, which lets us angle the sensor to look forwards while cruising, wee keep this at zero though (after testing, seemed to have little impact)
    p = math.radians(pitch_deg)
    c, s = math.cos(p), math.sin(p)
    R = torch.tensor([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], device=device)
    dirs = dirs.reshape(-1, 3) @ R.T

    o = torch.arange(res, device=device) - (res - 1) / 2
    # corner_factor blends between the center and corner range limits described in DS
    corner_factor = torch.hypot(o[:, None], o[None, :]) / math.hypot((res - 1) / 2, (res - 1) / 2)
    return dirs, corner_factor.reshape(-1)


def zone_max_range(ambient: str, target: str, corner_factor: torch.Tensor) -> torch.Tensor:
    check(ambient, target)
    # Take into account the differing range limits based on sensor geometry
    center, corner = MAX_RANGE_M[(ambient, target)]
    return center + (corner - center) * corner_factor


def apply_limits_and_noise(r: torch.Tensor, zone_max: torch.Tensor, ambient: str, target: str, no_return: float):
    check(ambient, target)
    # Applies the physical limits of the senser and adds Gaussian noise to the readings to simmulate innacuracy.
    valid = (r <= zone_max) & (r >= MIN_RANGE_M)
    sigma = torch.where(r < NEAR_LIMIT_M, torch.full_like(r, ACC_NEAR_M), ACC_FRAC[(ambient, target)] * r) / ACC_SIGMAS
    noisy = (r + sigma *torch.randn_like(r)).clamp(min=0.0, max=no_return)
    return torch.where(valid, noisy, torch.full_like(r, no_return))