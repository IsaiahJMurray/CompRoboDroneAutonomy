import gymnasium as gym
import numpy as np

try:
    from matplotlib import cm
    _cmap = cm.get_cmap("turbo_r")      # near = warm, far = cool
except Exception:
    _cmap = None


class LidarOverlay(gym.Wrapper):
    """Draws the 8x8 range image of env `env_index` in the top-left of rendered frames."""

    def __init__(self, env, env_index=0, cell=20, margin=10, flash_s=0.4, flash_px=14):
        super().__init__(env)
        self.env_index, self.cell, self.margin = env_index, cell, margin
        self.flash_px = flash_px
        self.flash_len = max(1, round(flash_s / env.unwrapped.step_dt))   # in rendered steps
        self._flash_color, self._flash_left = None, 0

        # The env clears _reached/_died when it resets inside step(), so by the time step() returns
        # the outcome is gone. Peek at them right after _get_dones() computes them instead.
        u = env.unwrapped
        orig_get_dones = u._get_dones

        def _get_dones_and_note():
            out = orig_get_dones()
            i = self.env_index
            if u._reached[i]:
                self._flash_color, self._flash_left = (0, 255, 0), self.flash_len
            elif u._died[i]:
                self._flash_color, self._flash_left = (255, 0, 0), self.flash_len
            return out

        u._get_dones = _get_dones_and_note

    def render(self):
        frame = self.env.render()
        if frame is None:
            return frame
        env = self.env.unwrapped
        frame = np.array(frame, copy=True)
        m = self.margin
        policy_cam = isinstance(env.cfg.observation_space, dict)      # camera task: no ToF inset
        if not policy_cam:
            n = env.cfg.tof_res
            # the sensor's latest frame as the policy sees it (held, range-limited, noisy); don't call
            # _compute_ranges() here, that would advance the sensor's timer and draw new noise
            r = env._tof_obs[self.env_index].reshape(n, n).cpu().numpy()      # 0..1, 1 = no return
            img = r.T[::-1, ::-1]               # rows = elevation (up on top), cols = azimuth (left on left)
            if _cmap is not None:
                rgb = (_cmap(img)[..., :3] * 255).astype(np.uint8)
            else:
                rgb = np.repeat((img * 255).astype(np.uint8)[..., None], 3, axis=-1)
            rgb = np.repeat(np.repeat(rgb, self.cell, axis=0), self.cell, axis=1)
            h, w = rgb.shape[:2]
            frame[m - 2 : m + h + 2, m - 2 : m + w + 2] = 255   # white border
            frame[m : m + h, m : m + w] = rgb
        if hasattr(env, "_pov"):            # onboard camera, top right
            pov = env._pov.data.output["rgb"][self.env_index, ..., :3].cpu().numpy()
            if policy_cam:                  # what the policy sees: grayscale, blown up with hard pixels
                gray = (pov @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
                pov = np.repeat(np.repeat(np.repeat(gray[..., None], 3, axis=-1), 6, axis=0), 6, axis=1)
            ph, pw = pov.shape[:2]
            x0 = frame.shape[1] - m - pw
            frame[m - 2 : m + ph + 2, x0 - 2 : x0 + pw + 2] = 255
            frame[m : m + ph, x0 : x0 + pw] = pov
        if self._flash_left > 0:
            frame = self._draw_flash(frame)
        return frame

    def _draw_flash(self, frame):
        """Coloured border round the whole frame plus a light tint, fading out over flash_len steps."""
        a = self._flash_left / self.flash_len          # 1 -> 0
        self._flash_left -= 1
        color = np.array(self._flash_color, dtype=np.float32)
        f = frame[..., :3].astype(np.float32)
        f = f * (1 - 0.25 * a) + color * 0.25 * a      # tint
        p = self.flash_px
        border = np.zeros(f.shape[:2], dtype=bool)
        border[:p], border[-p:], border[:, :p], border[:, -p:] = True, True, True, True
        f[border] = f[border] * (1 - a) + color * a     # solid edge
        frame[..., :3] = f.astype(np.uint8)
        return frame