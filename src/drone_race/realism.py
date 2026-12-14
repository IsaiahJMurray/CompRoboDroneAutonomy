# Helpers for adding more realistic textures and camera effects to the environment.
import torch
import torch.nn.functional as F
from pxr import Sdf, UsdShade
import math
import os
import imageio.v3 as iio
import numpy as np
import isaaclab.sim as sim_utils
TEXTURE_DIR = os.path.join(os.path.dirname(__file__), "textures")
# Base bark colors, coolors.co was used fro these vals
BARK_COLORS = [(92, 68, 48), (112, 96, 78), (70, 56, 46), (138, 128, 112)]

# Helper function for creating tileable fractal noiuse, created by copilot
def _noise(rng, h, w, beta, stretch_y=1.0):
    fy = np.fft.fftfreq(h)[:, None] * stretch_y
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) / f**beta).real
    return (n - n.min()) / (n.max() - n.min())

# Ditto V
def _mix(a, b, t):
    return a * (1 - t[..., None]) + np.asarray(b, dtype=float) * t[..., None]


def Textures():
    # Macros for texture path generation. We cache these features so i dont have to regenerate them every time the environmnet is initialized.
    # Also shouldve used fstring but too lazy to change :
    texture_names = ["bark" + str(i) for i in range(len(BARK_COLORS))] + ["ground", "sky"]
    paths = {name: os.path.join(TEXTURE_DIR, name + ".png").replace("\\", "/") for name in texture_names}

    # We dont want to generate if the textures already exist.
    if all(os.path.exists(p) for p in paths.values()):
        return paths
    # They dont exist, so we generate them
    os.makedirs(TEXTURE_DIR, exist_ok=True)
    rng = np.random.default_rng(0)

    # Macro for writing to disk
    def save_texture(name, image):
        iio.imwrite(paths[name], image.clip(0, 255).astype(np.uint8))

    # Generates a texture for each bark color. We add grain and streaks for realism
    for i, color in enumerate(BARK_COLORS):
        # Was considering using warped noise, but it was lowkey too complex and copilot gave me a good enough solution, def worth revisiting if I come back to this
        # Check out this cool video on noise: https://www.youtube.com/watch?v=lctXaT9pxA0
        streak = _noise(rng, 512, 512, 1.3, stretch_y=7.0)
        grain = _noise(rng, 512, 512, 0.6)
        shade = (0.25 + 1.5 * streak) * (0.75 + 0.5 * grain)
        save_texture(f"bark{i}", np.asarray(color, dtype=float) * shade[..., None])

    size = 1024

    # Creating the ground texture, with patches of different collors mimicking leaves, dirt, and grass
    ground = np.full((size, size, 3), (68, 52, 36), dtype=float)
    ground_patches = [((122, 86, 44), 1.1, 0.55), ((62, 82, 36), 1.6, 0.60), ((150, 128, 86), 0.9, 0.66)]
    # We mix patches with the base ground color, using noise as the control.
    for color, beta, threshold in ground_patches:
        patch_noise = _noise(rng, size, size, beta)
        ground = _mix(ground, color, np.clip((patch_noise - threshold) * 8, 0, 1))
    ground_shade =0.6 + 0.8 * _noise(rng, size, size, 0.5)

    # Gotta save it ofc :P
    save_texture("ground", ground * ground_shade[..., None])

    # Now we do the sky, same principle as ground - more noise makes the camera more robust. I handwrote this poorly (blue with white noise, but copilot added the gradient to increase realism)
    height, width = 512, 1024
    elevation = np.linspace(90, -90, height)[:, None] * np.ones((1, width))
    base_sky = np.full((height, width, 3), (196, 208, 220), dtype=float)
    # Our sky is a gradient from blue to white like a normal sky
    sky = _mix(base_sky, (98, 140, 200), np.clip(elevation / 60, 0, 1))

    cloud_pattern = _noise(rng, height, width, 1.8, stretch_y=2.0)
    cloud_mask = np.clip((cloud_pattern - 0.5) * 3, 0, 1) * (elevation > 0)
    # Pretty similar to the trees, we mix the cloud color onto the sky using the mask generated from noise
    # I think nodes mog for ts (Shoutout blender!)
    sky = _mix(sky, (232, 232, 234), cloud_mask)

    # Create a skyline by combining multiple noise functions
    # Also a copilot addition, no clue why at first, but what this does is add noise to our horizontal skyline, which adds variation to the horizon and makes it look more realistic. I think this is a good idea, good job copilot :D
    skyline = 3 + 9 * _noise(rng, 1, width, 1.2) + 4 * _noise(rng, 1, width, 0.4)
    
    # This adds foliage to the lower part of the skyline, part of the copilot addition. another copilot W
    foliage_noise = _noise(rng, height, width, 0.8)
    foliage = np.asarray((66, 80, 62)) * (0.7 + 0.6 * foliage_noise)[..., None]
    sky = np.where((elevation < skyline)[..., None], foliage, sky)
    sky = np.where((elevation < 0)[..., None], np.asarray((80, 64, 46)), sky)
    # Gotta save that texture 
    save_texture("sky", sky)
    return paths

# Naterial macro for IsaacSim materials
def _material(path, texture, scale, world_space):
    # Default settings, nothing pretty here :P
    cfg = sim_utils.MdlFileCfg(mdl_path="OmniPBR.mdl", texture_scale=(scale, scale), project_uvw=True)

    # Configure our shader! Shoutout shadertoy (unrelated but love the site)
    shader = UsdShade.Shader(cfg.func(path, cfg))

    # This is also boring, but just sets the requirements for the shader
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
    shader.CreateInput("world_or_object",Sdf.ValueTypeNames.Bool).Set(world_space)
    shader.CreateInput("reflection_roughness_constant",Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.0)


def apply_materials():
    # Jesus i need to lint tf outta this repo
        # this applies the materials to the environment (called in env scirpt)

    # I added this prefix so i didnt have to type out world, but it lowkey just increased complexity :P
    prefix = "/World/"
    textures = Textures()
    # This ones easy, we set the ground to our ground texture :)
    _material(f"{prefix}Looks/ground",textures["ground"], 0.25, True)
    sim_utils.bind_visual_material(f"{prefix}ground", f"{prefix}Looks/ground")
    for i in range(len(BARK_COLORS)):
        _material(f"{prefix}Looks/bark{i}", textures[f"bark{i}"], 1.0, False)
    # this applies the bark texture to every tree
    for path in sim_utils.find_matching_prim_paths(f"{prefix}envs/env_.*/Obstacle_.*"):
        # This is a copilot addition, it uses the tree index to select a bark color
        k = int(path.rsplit("_", 1)[1]) % len(BARK_COLORS)
        sim_utils.bind_visual_material(path, f"{prefix}Looks/bark{k}")
# We apply the sky textuire to the dome light
def add_lights():
    # Learned from our mistakes and dindt use {prefix} here
    dome = sim_utils.DomeLightCfg(intensity=1000.0, texture_file=Textures()["sky"], texture_format="latlong")
    dome.func("/World/Light", dome)
    # Also want to randomize the sun (makign it harder for the ToF sensor)
    sun = sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0, color=(1.0, 0.94, 0.84))
    sun.func("/World/Sun", sun, orientation=(math.cos(math.radians(22)), math.sin(math.radians(22)), 0.0, 0.0))

# This applies cam effects to the agents camera
class CameraEffects:
    def __init__(self, num_envs, device, hfov_deg, width, exposure_s=0.004, noise_std=0.02, light=1.0):
        # Pixels per radian used for blur
        self.px_per_rad = width /math.radians(hfov_deg)
        self.exposure_s = exposure_s
        self.noise_std = noise_std
        self.light = light
        # Initalize our effect params.
        self.gain = torch.ones(num_envs, 1, 1, 1, device=device)
        self.gamma = torch.ones_like(self.gain)
        self.offset = torch.zeros_like(self.gain)
        self.resample(torch.arange(num_envs, device=device))
    # Reset the camnera effects for some envs, this keeps the camera effects different for each ep.
    def resample(self, ids):
        n = len(ids)
        rand = lambda lo, hi: torch.empty(n, 1, 1, 1, device=self.gain.device).uniform_(lo, hi)
        self.gain[ids] = rand(0.7,1.3)
        self.gamma[ids] = rand(0.8,1.25)
        self.offset[ids] = rand(-0.05,0.05)

    # Applies camera effects to the output image. Graciously estimated to be 50% copilot.
    def __call__(self, gray, ang_vel_b):
        # our initial gray image
        x = gray.permute(0, 3, 1, 2)
        # We apply motion blur by shifting the image based on the drones ang. vel.
        N, _, H, W = x.shape
        shift = ang_vel_b[:, [2,1]] * self.exposure_s * self.px_per_rad
        theta = torch.zeros(N, 2, 3, device=x.device)
        theta[:, 0, 0] = theta[:, 1, 1] = 1.0
        blurred = x.clone()

        # We apply a the motion blur by shifting the image in both directions and averaging the results.
        for s in (-0.5, 0.5):
            theta[:,0,2] = s * shift[:,0] * 2 / W
            theta[:,1,2] = s * shift[:,1] * 2 / H
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            blurred += F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        # Make sure the image is in range
        x = (blurred / 3).clamp(0, 1)

        # We apply gain, gamma, and offset to the image to simulate different lighting conditions.
        x = (x * self.gain).clamp(0, 1) ** self.gamma + self.offset
        # Messed the polarization of these two up (had to swap the yx and xs)
        ys =torch.linspace(-1, 1, H, device=x.device)[:, None]
        xs =torch.linspace(-1, 1, W, device=x.device)[None, :]

        # this is the vigenette
        x = x * (1 - 0.125 * (xs**2 + ys**2))
        x = x * self.light + self.noise_std * torch.randn_like(x)
        # return to og shape and clamp again
        return x.clamp(0, 1).permute(0, 2, 3, 1)
