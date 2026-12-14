import gymnasium as gym
import numpy as np
from matplotlib import cm
# Friendship ended with viridis, turbo is my new best friend
_cmap = cm.get_cmap("turbo_r")


class LidarOverlay(gym.Wrapper):
    # This wrapper overlays the lidar sensor output on top of the rendered image. It also adds a flash effect when the drone reaches the goal or dies.
    def __init__(self, env, env_index=0, cell=20, margin=10, flash_s=0.4, flash_px=14):
        super().__init__(env)
        self.env_index, self.cell, self.margin = env_index, cell, margin
        self.flash_px = flash_px
        self.flash_len = max(1, round(flash_s / env.unwrapped.step_dt))   # in rendered steps
        self._flash_color, self._flash_left = None, 0

        # We need to catch a death or reset before the env's _get_dones() is called, so we monkey-patch it here. lowkey hate this but it works and is simple (KISS)
        u = env.unwrapped
        orig_get_dones = u._get_dones
        def _get_dones_and_note():
            out = orig_get_dones()
            i = self.env_index
            if u._reached[i]:
                # Green on reach
                self._flash_color, self._flash_left = (0, 255, 0), self.flash_len
            elif u._died[i]:
                # Red on death
                self._flash_color, self._flash_left = (255, 0, 0), self.flash_len
            return out
        u._get_dones = _get_dones_and_note

    def render(self):
        # Rendering for our frame processing
        frame = self.env.render()
        if frame is None:
            return frame
        # We cipoy the frame for efficiency :D
        u = self.env.unwrapped
        frame = np.array(frame, copy=True)
        m = self.margin
        # We check if the environment uses the policy camera. If it does we use the polcy camera instead of lidar for overlay
        policy_cam = isinstance(u.cfg.observation_space, dict)
        if not policy_cam:
            # We do this for the ToF sensor overlay
            n = u.cfg.tof_res
            # the sensor's latest frame
            tof = u._tof_obs[self.env_index].reshape(n, n).cpu().numpy()
            # Jesus ts is basically matlab
            tof_img = tof.T[::-1, ::-1]
            rgb = (_cmap(tof_img)[..., :3] * 255).astype(np.uint8)

            # Scale to make more visible
            rgb = np.repeat(rgb, self.cell, axis=0)
            rgb = np.repeat(rgb, self.cell, axis=1)
            h, w = rgb.shape[:2]
            # we make the border white
            frame[m - 2 : m + h + 2, m - 2 : m + w + 2] = 255   # white border
            # throw in the top left
            frame[m : m + h, m : m + w] = rgb
        if hasattr(u, "_pov"):
            # If we have the onboard camera, we overlay it in the top right corner, pretty similarly to the ToF sensor.
            pov = u._pov.data.output["rgb"][self.env_index, ..., :3].cpu().numpy()
            print(f"DBG ep_step={int(u.episode_length_buf[self.env_index])} z={float(u._robot.data.root_pos_w[self.env_index, 2]):.2f} tilt={float(u._robot.data.projected_gravity_b[self.env_index, 2]):.2f} pov_mean={pov.mean():.1f}", flush=True)
            if policy_cam:
                # Gray conbvertion courtesy of copilot.
                gray = (pov @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
                pov = np.repeat(np.repeat(np.repeat(gray[..., None], 3, axis=-1), 6, axis=0), 6, axis=1)
            ph, pw = pov.shape[:2]
            x0 = frame.shape[1] - m - pw
            frame[m - 2 : m + ph + 2, x0 - 2 : x0 + pw + 2] = 255
            frame[m : m + ph, x0 : x0 + pw] = pov
        if self._flash_left > 0:
            frame = self._draw_flash(frame)
        return frame

# This draws the flash, and was laregly made by copilot.
# I know how it works though; it just takes the current frame and overlays a color on top of it, with the alpha value decreasing over time.
    def _draw_flash(self, frame):
        a = self._flash_left / self.flash_len
        self._flash_left -= 1
        color = np.array(self._flash_color, dtype=np.float32)
        f = frame[..., :3].astype(np.float32)
        f = f * (1 - 0.25 * a) + color * 0.25 * a
        p = self.flash_px
        border = np.zeros(f.shape[:2], dtype=bool)
        border[:p], border[-p:], border[:, :p], border[:, -p:] = True, True, True, True
        f[border] = f[border] * (1 - a) + color * a
        frame[..., :3] = f.astype(np.uint8)
        return frame