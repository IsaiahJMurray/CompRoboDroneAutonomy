# Setup (Windows 11)
- NVIDIA driver 580.88 (newer drivers crash rtx.scenedb.plugin.dll; disable driver auto-updates)
- Python 3.11, then:
  python -m venv .venv ; .\.venv\Scripts\Activate.ps1
  pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
  pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu128
- git clone https://github.com/isaac-sim/IsaacLab.git ; git -C IsaacLab checkout <COMMIT>
- pip install setuptools==75.8.0 wheel ; pip install flatdict==4.0.1 --no-build-isolation
- pip install -e IsaacLab\source\isaaclab -e IsaacLab\source\isaaclab_assets -e IsaacLab\source\isaaclab_tasks -e IsaacLab\source\isaaclab_rl[skrl]
- pip install -r requirements.txt   (do this LAST; isaaclab installs bump packaging)
# Run
cd IsaacLab
.\isaaclab.bat -p ..\src\train.py --task=Race-Quad-v0 --headless --max_iterations 150