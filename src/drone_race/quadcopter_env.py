# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import math

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers import VisualizationMarkers
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab.envs import ViewerCfg
from isaaclab.assets import RigidObjectCfg, RigidObjectCollection, RigidObjectCollectionCfg
from isaaclab.utils.math import quat_apply
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from . import realism
from .ranges import ray_cylinder_ranges
from .tof_sensor import apply_limits_and_noise, zone_geometry, zone_max_range
##
# Pre-defined configs
##
from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip
from isaaclab.markers import CUBOID_MARKER_CFG  # isort: skip


class QuadcopterEnvWindow(BaseEnvWindow):
    """Window manager for the Quadcopter environment."""

    def __init__(self, env: QuadcopterEnv, window_name: str = "IsaacLab"):
        """Initialize the window.

        Args:
            env: The environment object.
            window_name: The name of the window. Defaults to "IsaacLab".
        """
        # initialize base window
        super().__init__(env, window_name)
        # add custom UI elements
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    # add command manager visualization
                    self._create_debug_vis_ui_element("targets", self.env)


@configclass
class QuadcopterEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 25.0
    decimation = 2
    action_space = 4
    state_space = 0
    debug_vis = True
    obstacle_radius: float = 0.25
    obstacle_height: float = 3.0
    # tgus can be tuned to keep drone "safer"
    drone_radius: float = 0.12
    tof_pitch_deg: float = 20.0

    # curriculum
    num_obstacles: int = 500
    min_obstacles: int = 150
    curriculum_steps: int = 20000

    #motor details 
    motor_alpha: float = 0.6          # lag filter, roughly a 40 ms time constant at dt = 0.02
    action_rate_scale: float = -0.5
    render_trees: bool = False
    realistic_scene: bool = False    # textures, sky and sun; physics and ToF unchanged
    camera_effects: bool = False     # noise, exposure error and motion blur on the camera drone's image
    cam_noise_std: float = 0.02      # per-pixel noise (with camera_effects)
    cam_light: float = 1.0           # < 1 darkens the image before noise is added (with camera_effects)

    # onboard POV camera, for playback video only (needs --enable_cameras); off during training
    pov_cam: bool = False
    cam_pitch_deg: float = 0.0       # + = camera tilted up relative to the body
    cam_hfov_deg: float = 0.0        # > 0 overrides the focal length
    pov_cam_cfg: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/body/pov_cam",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.03, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=20.955, clipping_range=(0.05, 100.0)),
        width=320,
        height=240,
    )

    # ToF sensor: ST VL53L5CX, 8x8 continuous mode (see tof_sensor.py for the datasheet numbers)
    observation_space = 76          # 12 + 64 ranges
    tof_fov_deg: float = 45.0       # per axis; the datasheet's 65 deg is the diagonal
    tof_res: int = 8
    tof_max_range: float = 4.0      # chip's hard limit, also the "no return" value and the normaliser
    tof_rate_hz: float = 15.0       # 8x8 mode tops out at 15 Hz (the policy runs at 50 Hz and sees the last frame)
    tof_subrays: int = 2            # rays per zone axis (2 -> 4 rays/zone); the zone reports its closest hit
    tof_ambient: str = "dark"       # "dark" (indoors, shade) or "5klx" (bright daylight)
    tof_target: str = "gray"        # "gray" (17 % reflectance) or "white" (88 %); sets range limit and noise
    death_weight: int = 100
    reach_bonus: int = 150

    ui_window_class_type = QuadcopterEnvWindow

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # Added thius to track the quad position in playback
    viewer: ViewerCfg = ViewerCfg(
        eye=(0.0, -5.0, 8.0),
        lookat=(0.0, 0.0, 0.0),
        origin_type="asset_root", asset_name="robot", env_index=0,
        resolution=(1280, 720),
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=256, env_spacing=45, replicate_physics=True, clone_in_fabric=True
    )

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    thrust_to_weight = 9
    moment_scale = 0.01

    # reward scales
    time_reward_scale: float = -1
    lin_vel_reward_scale = 0
    progress_reward_scale: float = 5.0
    ang_vel_reward_scale = -0.05
    distance_to_goal_reward_scale = 2
    align_reward_scale: float = 0.5
    yaw_moment_scale: float = 0.3

@configclass
class QuadcopterCamEnvCfg(QuadcopterEnvCfg):
    # we downscale cheap global shutter camera to a grayscale 48x48 image, which is then fed to a CNN policy
    observation_space = {"state": 12, "camera": [48,48,1]}
    cam_res: int = 48               # square image side; overrides the sizes above and below
    render_trees: bool = True
    pov_cam: bool = True

    # I asked claude for the camera config (apropriate transform relative to body & the cameras parameters based on the datasheet)
    pov_cam_cfg: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/body/pov_cam",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.03, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=25.3, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)),
        width=48, height=48,
    )

    # We drop env count due to complexity of rendering the cam images
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=45, replicate_physics=True, clone_in_fabric=False)


class QuadcopterEnv(DirectRLEnv):
    cfg: QuadcopterEnvCfg

    def __init__(self, cfg: QuadcopterEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._obstacle_xy = torch.zeros(self.num_envs, self.cfg.num_obstacles, 2, device=self.device)
        self._obstacle_active = torch.zeros(self.num_envs, self.cfg.num_obstacles, dtype=torch.bool, device=self.device)
        self._prev_dist = torch.zeros(self.num_envs, device=self.device)
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._died = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cruise = {}
        self._cam_metrics = {}
        # Goal position
        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)

        # Logging, these metrics are used for ptotocol comparison
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "lin_vel",
                "ang_vel",
                "distance_to_goal",
                "progress",
                "action_rate",
                "align",
                "time",
                "reach",
                "death",
            ]
        }
        # Get specific body indices
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()

        # Handling for real-world motor inconsistencies
        self._prev_actions = torch.zeros_like(self._actions)
        self._thrust_f = torch.full((self.num_envs,), self._robot_weight, device=self.device)
        self._moment_f = torch.zeros(self.num_envs, 3, device=self.device)

        #  handle for debug vis.
        self.set_debug_vis(self.cfg.debug_vis)
        # Deoth sensor: rays for every zone
        self._ray_dirs_b, rho = zone_geometry(self.cfg.tof_fov_deg, self.cfg.tof_res, self.cfg.tof_subrays, self.cfg.tof_pitch_deg, self.device)
        self._tof_zone_max = zone_max_range(self.cfg.tof_ambient, self.cfg.tof_target, rho)
        self._tof_zones = self.cfg.tof_res ** 2
        self._tof_obs = torch.ones(self.num_envs, self._tof_zones, device=self.device)
        self._tof_timer = torch.zeros(self.num_envs, device=self.device)
        p = math.radians(self.cfg.tof_pitch_deg)
        self._fwd_b = torch.tensor([math.cos(p), 0.0, math.sin(p)], device=self.device).expand(self.num_envs, 3)

    def _compute_ranges(self) -> torch.Tensor:
        self._tof_timer -= self.step_dt
        due = (self._tof_timer <= 0).nonzero(as_tuple=True)[0]
        if len(due) > 0:
            self._tof_timer[due] += 1.0 / self.cfg.tof_rate_hz
            self._tof_obs[due] = self._measure_tof(due)
        return self._tof_obs

    def _measure_tof(self, ids: torch.Tensor) -> torch.Tensor:
        E, S = len(ids), self._tof_zones * self.cfg.tof_subrays ** 2
        q = self._robot.data.root_quat_w[ids][:, None, :].expand(E, S, 4).reshape(-1, 4)
        v = self._ray_dirs_b[None].expand(E, S, 3).reshape(-1, 3)
        dirs = quat_apply(q, v).reshape(E, S, 3)                                  # rays in the world frame
        ranges = ray_cylinder_ranges(
            self._robot.data.root_pos_w[ids], dirs, self._obstacle_xy[ids], self._obstacle_active[ids],
            self.cfg.obstacle_radius, self.cfg.obstacle_height, self.cfg.tof_max_range,
        )
        closest = ranges.reshape(E, self._tof_zones, -1).min(dim=-1).values       # [E, 64]
        reading = apply_limits_and_noise(
            closest, self._tof_zone_max, self.cfg.tof_ambient, self.cfg.tof_target, self.cfg.tof_max_range
        )
        return reading / self.cfg.tof_max_range

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self._setup_forest()
        # This enables the realism materials.
        if self.cfg.realistic_scene:
            realism.apply_materials()

        # this allows for changing the camera pitch, i tested this and found that 30 degrees of pitch performed worse
        if self.cfg.pov_cam:
            cam = self.cfg.pov_cam_cfg
            half = math.radians(self.cfg.cam_pitch_deg) / 2
            cam.offset.rot = (math.cos(half), 0.0, -math.sin(half), 0.0)
            if self.cfg.cam_hfov_deg > 0:
                cam.spawn.focal_length = cam.spawn.horizontal_aperture / 2 / math.tan(math.radians(self.cfg.cam_hfov_deg) / 2)
            self._pov = TiledCamera(cam)
        # clone and replication for parallel sims
        self.scene.clone_environments(copy_from_source=False)
        if self.cfg.pov_cam:
            self.scene.sensors["pov_cam"] = self._pov

        # we need to explicitly filter collisions for CPU simulation (GPU cant really do this)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        # add lights :)
        if self.cfg.realistic_scene:
            realism.add_lights()
        else:
            light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
            light_cfg.func("/World/Light", light_cfg)

    def _setup_forest(self):
        if not self.cfg.render_trees:
            return
        trees = {}
        for i in range(self.cfg.num_obstacles):
            # I <3 copilot for this chunk
            trees[f"tree_{i}"] = RigidObjectCfg(
                prim_path = f"/World/envs/env_.*/Obstacle_{i}",
                spawn = sim_utils.CylinderCfg(
                    radius = self.cfg.obstacle_radius,
                    axis = "Z",
                    height = self.cfg.obstacle_height,
                    collision_props = sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                    rigid_props = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    # Had to add this to enable the realistic materials, otherwise the trees are just clear cylinders
                    visual_material = None if self.cfg.realistic_scene else sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 0.2)),
                ),
                init_state = RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, self.cfg.obstacle_height/2)),
            )
        self._forest = RigidObjectCollection(RigidObjectCollectionCfg(rigid_objects=trees))
        self.scene.rigid_object_collections["forest"] = self._forest


    # adopted from former quadcopter example, but modified to use realism in the form of thge lag filter
    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev_actions = self._actions.clone()
        self._actions = actions.clone().clamp(-1.0, 1.0)
        thrust_target = self.cfg.thrust_to_weight * self._robot_weight * (self._actions[:, 0] + 1.0) / 2.0
        moment_target = self.cfg.moment_scale * self._actions[:, 1:]
        moment_target[:, 2] *= self.cfg.yaw_moment_scale
        a = self.cfg.motor_alpha
        self._thrust_f = a * self._thrust_f + (1 - a) * thrust_target
        self._moment_f = a * self._moment_f + (1 - a) * moment_target
        self._thrust[:, 0, 2] = self._thrust_f
        self._moment[:, 0, :] = self._moment_f
        

    def _apply_action(self):
        # Beatufully simple chunk right here, we just apply our forces to the body
        self._robot.permanent_wrench_composer.set_forces_and_torques(body_ids=self._body_id, forces=self._thrust, torques=self._moment)

    # We split observations into a state and dictionary of observations, so that we can re-use state when training the camera policy
    def _get_state(self) -> torch.Tensor:
        # This following chunk is autofilled from copilot (taken from original observation function)
        desired_pos_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w, self._robot.data.root_quat_w, self._desired_pos_w
        )
        state = torch.cat(
            [
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                desired_pos_b
            ],
            dim=-1,
        )
        return state

    def _get_observations(self) -> dict:
        # Add the depth sensor readings to our obs.
        return {"policy": torch.cat([self._get_state(), self._compute_ranges()], dim=-1)}

    def _get_rewards(self) -> torch.Tensor:
        lin_vel = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
        ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
        progress = self._prev_dist - distance_to_goal       # positive when it gets closer (I messed this up early on, pretty funny issue)
        vel_w = self._robot.data.root_lin_vel_w
        speed = vel_w.norm(dim=1)
        fwd_w = quat_apply(self._robot.data.root_quat_w, self._fwd_b)
        # align in the horizontal plane only, so the tilted sensor boresight doesn't reward climbing
        v_xy, f_xy = vel_w[:, :2], fwd_w[:, :2]
        align = (v_xy * f_xy).sum(dim=1) / (v_xy.norm(dim=1).clamp_min(0.5) * f_xy.norm(dim=1).clamp_min(1e-3))

        # attitude metrics (deg), averaged over envs that are actually moving fast
        g = self._robot.data.projected_gravity_b

        # Following calcs were first implimented by me incorrectly, but claude caught the error and fixed it.
        pitch = torch.rad2deg(torch.asin(g[:, 0].clamp(-1, 1)))         # + = nose down
        tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))       # lean in any direction
        heading_err = torch.rad2deg(torch.acos(align.clamp(-1, 1)))     # nose vs. travel direction

        # Determining if the drone is cruisng, this tells us if we should be logging cruise metrics
        fast = speed > 2.0
        if fast.any():
            self._cruise = {
                "pitch_deg": pitch[fast].mean(),
                "abs_pitch_deg": pitch[fast].abs().mean(),
                "tilt_deg": tilt[fast].mean(),
                "heading_err_deg": heading_err[fast].mean(),
                "cruise_yaw_rate": self._robot.data.root_ang_vel_b[fast, 2].abs().mean(),
            }
        self._prev_dist = distance_to_goal.clone()
        rewards = {
            "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
            "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
            "progress": progress * self.cfg.progress_reward_scale,
            "align": align * speed.clamp(max=3.0) / 3.0 * self.cfg.align_reward_scale * self.step_dt,
            "action_rate": torch.sum((self._actions - self._prev_actions) ** 2, dim=1) * self.cfg.action_rate_scale * self.step_dt,
            "time": torch.full((self.num_envs,), self.cfg.time_reward_scale * self.step_dt, device=self.device),
            "reach": self.cfg.reach_bonus * self._reached.float(),
            "death": -self.cfg.death_weight * self._died.float()
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        
        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward

    # Basically changed this function to differentiate between dying and reaching the goal, and terminating episode when stable at goal so we dont hover forever
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        z = self._robot.data.root_pos_w[:, 2]
        # distance to goal
        dist = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        speed = self._robot.data.root_lin_vel_w.norm(dim=1)
        reached = (dist < 0.5) & (speed < 1.0)
        died = torch.logical_or(z < 0.1, z > self.cfg.obstacle_height)
        died = died | self._check_collisions()
        reached = reached & ~died
        self._died |= died
        self._reached |= reached
        return died | reached, time_out

    def _check_collisions(self) -> torch.Tensor:
        pos = self._robot.data.root_pos_w
        d = torch.linalg.norm(self._obstacle_xy - pos[:, None, :2], dim=-1)      # [envs, K]
        hit = (d < self.cfg.obstacle_radius + self.cfg.drone_radius) & self._obstacle_active
        hit &= (pos[:, 2] < self.cfg.obstacle_height)[:, None]
        return hit.any(dim=1)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        # Logging
        final_distance_to_goal = torch.linalg.norm(
            self._desired_pos_w[env_ids] - self._robot.data.root_pos_w[env_ids], dim=1
        ).mean()
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()

        # This is a bit of a hack, but we want ti log these metrics in the final episode state. I dont like having all my metrics seperate though
        for name, value in {**self._cruise, **self._cam_metrics}.items():
            extras["Metrics/" + name] = value
        extras["Episode_Termination/died"] = torch.count_nonzero(self._died[env_ids]).float()
        extras["Episode_Termination/reached"] = torch.count_nonzero(self._reached[env_ids]).float()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).float()
        extras["Metrics/final_distance_to_goal"] = final_distance_to_goal
        extras["Metrics/yaw_rate"] = self._robot.data.root_ang_vel_b[env_ids, 2].abs().mean()
        self.extras["log"].update(extras)

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

        self._actions[env_ids] = 0.0
        self._tof_timer[env_ids] = 0.0      # take a fresh ToF frame on the first observation
        self._died[env_ids] = False
        self._reached[env_ids] = False

        # Reset the obstacles & the goal position
        K = self.cfg.num_obstacles
        n = len(env_ids)
        start = self._terrain.env_origins[env_ids,:2]
        L = 22.0

        # Sample new goal pos
        dist = torch.empty(n, device=self.device).uniform_(10.0, 20.0)
        heading = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
        self._desired_pos_w[env_ids, 0] = dist * torch.cos(heading)
        self._desired_pos_w[env_ids, 1] = dist * torch.sin(heading)
        self._desired_pos_w[env_ids, :2] += self._terrain.env_origins[env_ids, :2]
        self._desired_pos_w[env_ids, 2] = torch.empty(n, device=self.device).uniform_(0.5, 1.5)

        # Size of clearings around our start and goals
        clear_start, clear_goal = 1.0, 1.5

        xy = start[:, None] + torch.empty(n, K, 2, device=self.device).uniform_(-L, L)

        # make sure to slowly increase the number of obstacles over time (curriculum)
        level = min(1.0, self.common_step_counter / self.cfg.curriculum_steps)
        n_active = int(self.cfg.min_obstacles + level * (K - self.cfg.min_obstacles))
        active = (torch.arange(K, device=self.device) < n_active)[None, :].expand(n, K)
        self._obstacle_active[env_ids] = active

        # this makes a clearing around the drone start and goals.
        for ref, clear in ((start, clear_start), (self._desired_pos_w[env_ids, :2], clear_goal)):
            delta = xy - ref[:, None]
            d = delta.norm(dim=-1, keepdim=True).clamp_min(1e-3)
            push = (clear - d).clamp_min(0.0)       # zero where already clear
            xy = xy + delta / d * push

        # update the obstacle positions in the tensor
        self._obstacle_xy[env_ids] = xy
        if self.cfg.render_trees:
            pose = torch.zeros(n, K, 7, device=self.device)
            pose[..., :2] = xy
            pose[..., 2] = torch.where(active, self.cfg.obstacle_height / 2, -50.0)    # inactive trees go underground
            pose[..., 3] = 1.0
            self._forest.write_object_pose_to_sim(pose, env_ids=env_ids)

        # Reset robot state for new episode
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]

        # Addiitional resets including the lag filter for the motors
        self._thrust_f[env_ids] = self._robot_weight
        self._moment_f[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0

        self._prev_dist[env_ids] = torch.linalg.norm(self._desired_pos_w[env_ids] - default_root_state[:, :3], dim=1)
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first time
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.markers["cuboid"].size = (0.05, 0.05, 0.05)
                # -- goal pose
                marker_cfg.prim_path = "/Visuals/Command/goal_position"
                self.goal_pos_visualizer = VisualizationMarkers(marker_cfg)
            # set their visibility to true
            self.goal_pos_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # update the markers
        self.goal_pos_visualizer.visualize(self._desired_pos_w)


# Subclass to painleslly make a camera class
class QuadcopterCamEnv(QuadcopterEnv):
    cfg: QuadcopterCamEnvCfg

    def __init__(self, cfg: QuadcopterCamEnvCfg, render_mode: str | None = None, **kwargs):
        # Overrides the observation spafe to include the camera image
        cfg.observation_space = {"state": 12, "camera": [cfg.cam_res, cfg.cam_res, 1]}
        cfg.pov_cam_cfg.width = cfg.cam_res
        cfg.pov_cam_cfg.height = cfg.cam_res
        super().__init__(cfg, render_mode, **kwargs)
        self._blank_frames = torch.zeros((), device=self.device)
        self._total_frames = 0
        self._effects = None
        # This applies the camera effects if enabled. This means noise + blur which is impotant for gneralization.
        if self.cfg.camera_effects:
            spawn = self.cfg.pov_cam_cfg.spawn
            hfov = math.degrees(2*math.atan(spawn.horizontal_aperture/2/spawn.focal_length))
            self._effects = realism.CameraEffects(self.num_envs, self.device, hfov, self.cfg.pov_cam_cfg.width,
                                                  noise_std=self.cfg.cam_noise_std, light=self.cfg.cam_light)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)
        if self._effects is not None:
            self._effects.resample(self._robot._ALL_INDICES if env_ids is None else env_ids)

    def _get_observations(self) -> dict:
        # Copilot gave me this really clean way to convert the RGB camera image to grayscale, and then return it as part of the observation dictionary.
        # (Dont worry, i know why we do this, the CNN policy is trained on grayscale images, and this is a simple way to convert the RGB image to grayscale without adding any extra dependencies.)
        rgb = self._pov.data.output["rgb"][..., :3].float() / 255.0
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).unsqueeze(-1)
        blank = rgb.flatten(1).amax(dim=1) == 0
        
        # In playback i noticed some of the vids had black frames in their POV view, I wanna make sure im not wasting training time so I log the number of blank frames per episode
        self._blank_frames += blank.sum()
        self._total_frames += blank.numel()
        self._cam_metrics = {"cam_blank_frac": self._blank_frames / self._total_frames}
        # I added this because I was losing runs to the camera returning blank frames
        # I also finally found what the issue was, it happens when i run independent tests across both GPUs instead of running a single test across both
        if self._total_frames == 50 * blank.numel() and self._cam_metrics["cam_blank_frac"].item() > 0.02:
            raise RuntimeError("camera is returning blank frames")
        # This appleis the camera effect
        if self._effects is not None:
            gray = self._effects(gray, self._robot.data.root_ang_vel_b)
        self._policy_gray = gray
        return {"policy": {"state": self._get_state(), "camera": gray}}