# Visual vs. Geometric Autonomy
Isaiah Murray, Olin College of Engineering, Computational Robotics final project.
[Project page with full videos and milestones](https://isaiah-murray.com/projects/drone-reinforcement-learning)
I trained a simulated quadrotor to fly through a forest of cylindrical "trees" to a waypoint in NVIDIA Isaac Lab. The two sensors we looked at were a low cost multizone ToF depth sensor and a low cost grayscale global shutter camera.
under the conditions they each protocol was trained in, both ended up in the same ballpark accuracy (around 65-70% of flights got to the goal), a drone without an obstacle sensor did incredibly poorly and never met the goal.

| Camera policy flying | ToF policy flying |
| :--- | :--- |
| ![Camera policy flying through the trees](media/camera_flight.gif) | ![ToF policy flying through the trees](media/tof_flight.gif) |

Top right of each clip is the POV view with the top left of the ToF clip showcasing the lidar grid. A green border indicates the drone has reached its goal, a red border indicates it has crashed.
## Results
In the table below, we showcase reach rate is the percentage of flights that get within 0.5m of the goal and can stabilize under 1.0m/s prior to a collision or 25 second timeout.
### Training Comparison
Each run is a separate training from scratch (256 parallel environments, 4000 PPO iterations).

| Policy | Training seed 42 | Training seed 1 | Mean |
| :--- | :--- | :--- | :--- |
| Camera 48x48, plain scene | 68.1% | 63.6% | 65.9% |
| ToF 8x8, shade | 57.6% | 71.9% | 64.7% |
| No obstacle sensor | 0% | not run | |

### Further Validation
These models were then flown through numerous identical forests with one attempt per course.

| Policy | Training seed 42 | Training seed 1 | Mean |
| :--- | :--- | :--- | :--- |
| Camera 48x48 | 67.4% | 66.1% | 66.8% |
| ToF 8x8 | 64.6% | 74.7% | 69.7% |
| No obstacle sensor | 0% | not run | |

ToF is 2.9 better on average, but its own two training runs are 10 points apart so its hard to declare a winner.
### Scene Realism
"Textured" adds in bark, ground texture, sky and sun. "Effects" adds noise, exposure error, vignetting and motion blur. One training run per row. The textured trained models got 2000 iterations rather than 4000.

| Camera model | Plain test | Textured test with effects |
| :--- | :--- | :--- |
| 48x48, trained plain | 68.1% | 7.2% |
| 48x48, trained textured | 13.6% | 29.6% |
| 96x96, trained textured | 1.1% | 38.5% |

### ToF in daylight
The range of the sensor goes from roughly 1.3 m in the shade down to 0.8 m at 5,000 lux. The shade trained model went from 57.6% to 18.4% (139/757). The model trained at 5,000 lux (2000 iterations) got 0 of 151.
### What the sensors see
Both clips show the same set of flights (flown by a ToF model) through each sensor in the textured scene. The red cube that occasionally appears is the goal marker.
![48x48 and 96x96 camera inputs](media/camera_inputs.gif)
![ToF grid in shade and in daylight](media/tof_inputs.gif)
## How it works

```mermaid
flowchart LR
    sim[Isaac Lab<br>quadrotor and forest] --> state[12 state and goal values]
    sim --> tof[ToF model<br>8x8 ranges, 15 Hz]
    sim --> cam[Camera<br>48x48 grayscale, 50 Hz]
    cam --> cnn[3-layer CNN]
    state --> policy[PPO policy<br>256-128-64]
    tof -->|ToF drone| policy
    cnn -->|camera drone| policy
    policy -->|thrust and 3 moments, 50 Hz| lag[motor lag] --> sim
```
Each model is given the state values plus exactly one of the two sensors as an input.
**State:** linear velocity, angular velocity, gravity direction and goal position all in the drone's frame.
**ToF sensor** ([tof_sensor.py](src/drone_race/tof_sensor.py), [ranges.py](src/drone_race/ranges.py)): a model of the ST VL53L5CX used as a 8x8 distance sensor.
**Camera** ([quadcopter_env.py](src/drone_race/quadcopter_env.py), [realism.py](src/drone_race/realism.py)): rendered via isaacSim and converted to grayscale.
Notably, the camera processing layer is much more complex than just passing into a 64 element vector (as it is for the ToF sensor). We send the grayscale pixels through a convolutional neural network, which "learns" the best way to package the vector for the PPO policy. (Note, the 12 state and goal values remain unchanged)
**Forest:** Training starts with 150 trees and ramps to 500 over the first 20k steps. The goal is 10-20m away in a random direction.
**Reward:**

| Term | Weight | Purpose |
| :--- | :--- | :--- |
| Progress toward goal | 5.0 per metre closer | reach the goal, incremental process helps with gradual learning. |
| Near the goal | 2.0 | Proximity award when approaching |
| Heading along velocity | 0.5 | Keep sensor faced along flight path |
| Action change | -0.5 | Prevent insane changes in motor outputs |
| Angular velocity | -0.05 | Prevent spinning |
| Time | -1 per second | This makes the drone hustle :D |
| Reach the goal | +150 | A flat bonus for reaching a goal point |
| Crash | -100 | A flat demerit for hitting a tree / floor |

An episode terminates on reaching the goal, hitting a trunk, going below 0.1m or above 3m. It also has a 25s timeout.
## Repository layout

| Path | Contents |
| :--- | :--- |
| `src/drone_race/` | environment, sensor models, scene,  & network configs (`agents/`) |
| `src/train.py`, `src/play.py` | training, and playback + evaluation |
| `src/lidar_overlay.py` | ToF grid and camera image annotations |
| `checkpoints/` | the trained models behind the tables above |
| `media/` | GIFs and images used here |

## Setup
Windows 11 with NVIDIA RTX GPU (developed on RTX 3090s), Python 3.11, Isaac Sim 5.1.0 and Isaac Lab v2.3.2. See [SETUP.md](SETUP.md).
## Running
Every command runs from the `IsaacLab` folder
```
.\.venv\Scripts\Activate.ps1
cd IsaacLab
```
```
.\isaaclab.bat -p ..\src\play.py --task=Race-Quad-v0 --num_envs 4 --real-time --checkpoint ..\checkpoints\tof_shade_seed1.pt env.tof_pitch_deg=0.0
```
```
.\isaaclab.bat -p ..\src\play.py --task=Race-Quad-Cam-v0 --num_envs 4 --real-time --enable_cameras --device cuda:0 --checkpoint ..\checkpoints\camera48_plain_seed42.pt
```

**Training commands** (will take hours on an RTX 3090 although my code definitely could be sped up):
```
.\isaaclab.bat -p ..\src\train.py --task=Race-Quad-v0 --headless --num_envs 256 --max_iterations 4000 env.tof_pitch_deg=0.0
```
```
.\isaaclab.bat -p ..\src\train.py --task=Race-Quad-Cam-v0 --headless --enable_cameras --device cuda:0 --num_envs 256 --max_iterations 4000
```
## Takeaways
**Training**
- My very first custom drone kept on crashing as I'd got the thrust to weight ratio completely the wrong way round (entered it as 1:9 rather than 9:1). Check the physics before you go off and blame the policy.
- The drone was slow as a result of how I'd spread the progress reward over the frames (giving it an 'optimal' speed). The reward details ended up setting the behaviour in a way that wasn't at all what I'd intended.
- The first policy with range readings was very crash prone and didn't know where it was going. A large crash penalty and a small heading reward resulted in the first instance of any obstacle avoidance.
- Tilting the camera 30 degrees up did significantly worse than level in our short test.
**Measurements**
- One training run per sensor made the camera look better, a second seed would reverse that. Small gaps between the individual runs are noise.
- Good results in the training conditions told us nothing about what would happen in any other conditions (a new scene or brighter light would both break both sensors).
- At times the camera would just return black frames for an entire run. The environment now stops early in that situation so it doesn't just waste my computer’s compute.
## Limitations and next steps
- Converting sim to real is obviously an interesting next step and definitely very hard to do.
- Two training runs per sensor to determine how much the seed affects performance.
- Neither sensor has any processing delay. An easy way to further generalize the protocol.
- To make the policies more robust, train on a mixture of scenes and light levels rather than just one.
## Contributions and AI use
This was a solo project. It starts from the Isaac Lab quadcopter example (BSD-3-Clause), and I've adapted it into a forest waypoint task with retuned drone properties, obstacles, rewards, motor lag, and two sensor variants.
- **GitHub Copilot** filled in chunks of the environment, I’ve noted this in the comments for each script. Additionally populated the system diagram in this writup and formatted my tables.