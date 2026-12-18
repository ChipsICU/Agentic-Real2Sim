<h1 align="center">Agentic-Real2Sim</h1>

<p align="center">
  <strong>Real-to-sim manipulation with two PiPER arms</strong><br>
</p>

<p align="center">
  <a href="#experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="#replay-results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#documentation">Documentation</a> &nbsp;·&nbsp;
  <a href="#acknowledgments">Acknowledgments</a>
</p>

Agentic-Real2Sim replays recorded robot demonstrations in Isaac Sim. The arms follow the recorded joint targets while PhysX determines how the plug, door, and lid move in response to contact.

## Experiments

Each loop pairs **real camera footage on the left** with **the simulated replay on the right**. Both views use the same HDF5 frame numbers. The speed label applies to both sides.

### 01 &nbsp; Plug insertion

![A PiPER gripper moves a plug from its holder to a power strip and presses it into the socket, in the lab and in Isaac Sim at 5× speed.](docs/images/replays/plug-insertion.gif)

The gripper transfers the plug, releases it, then presses down. Watch whether the plug stays seated when the arm lifts away.

### 02 &nbsp; Microwave door closure

![The microwave door swings shut and the gripper presses near the latch in both views at 2× speed.](docs/images/replays/microwave.gif)

The door swings freely before the latch engages. The replay measures the force as the gripper presses against the closed door.

### 03 &nbsp; Laptop lid closure

![The right arm lowers the laptop lid and withdraws in the recording and simulation at 2× speed.](docs/images/replays/laptop.gif)

The right arm pushes the display toward the keyboard, then withdraws. A separate demonstration tests the same task with the left arm.

## Replay results

All four recorded episodes passed the [replay checks](docs/replay/results.md). The table covers each **full episode** at the configured 30 Hz, including the frames outside the clips above.

| Episode | Frames | Joint RMSE (rad) | Max joint error (rad) | Simulated peak / target |
| --- | ---: | ---: | ---: | ---: |
| [Plug insertion](docs/tasks/peg_insertion.md) | 1,500 | 0.00862 | 0.11205 | 41.420 / 41.7 N |
| [Microwave](docs/tasks/close_microwave.md) | 600 | 0.02532 | 0.30225 | 9.416 / 9.6 N |
| [Laptop, right arm](docs/tasks/close_laptop.md) | 500 | 0.00939 | 0.06794 | No target |
| [Laptop, left arm](docs/tasks/close_laptop.md) | 500 | 0.00997 | 0.05512 | No target |

Replay checks cover timing, joint tracking, physical contact, and whether the object holds its final state. The maximum joint error limit is 0.35 rad. Where a force target is available, the simulated peak must fall within ±10% of it. The camera views help inspect motion and timing. Their appearance can differ.

With the local replay data installed, open `data/replays/index.html` for video previews and full reports, or `data/replays/experiments.csv` for the recorded metrics.

## Quick start

### Set up Isaac Sim

Use Linux x86-64 with a compatible NVIDIA GPU and driver, FFmpeg, and ffprobe. The tested environment uses Isaac Sim 6.2.0-rc.14 with Python 3.12. A Git clone includes the GIFs. The SDK, real recordings, and full replay data are distributed separately.

Place the SDK under `.venv-isaac62/runtime/` or set `ISAAC_SIM_PATH` in a local `.env` using [.env.example](.env.example). Run the following commands from the repository root. The wrapper uses Isaac Sim's Python interpreter.

```bash
# Install extra dependencies once if needed
./scripts/install_deps.sh

# Verify the scene and its assets, then open the insertion task
./scripts/python.sh scripts/verify_environment.py
./view.sh
```

See the [environment guide](docs/setup/environment.md) for setup details and the [transfer guide](docs/setup/server_upload.md) for moving a complete project between machines.

### Replay a demonstration

Restore the source recordings under `data/real/` and choose a fresh output directory for each run. The microwave viewer reads the states saved by the preceding replay.

```bash
./scripts/close_microwave.sh replay --output data/validation/microwave_dynamic
./scripts/close_microwave.sh view --overview --output data/validation/microwave_dynamic

# Select right, left, or both
./scripts/close_laptop.sh replay --episode right --output data/validation/laptop_dynamic
```

The [replay guide](docs/replay/results.md) covers frozen configurations and their caches. [Parallel replay](docs/replay/parallel.md) uses two workers by default.

### Run an expert policy

An expert policy uses the current simulation state and contact feedback to choose its next action. It shares the [physics models](envs/common/physics/) with replay.

```bash
# Run a fixed insertion trial without rendering
./scripts/peg_insertion.sh --headless --no-cameras --fixed-task --diagnostic \
  --output data/validation/peg_trial

# Inspect the collection command without starting a simulation
./collect_data.sh peg_insertion default 0 --dry-run
```

Formal dataset collection requires [independent physics validation](docs/reference/task_contract.md). Diagnostic trials stay under `data/validation/`. Only accepted episodes count toward the dataset.

## More scenes and tools

| Scene | Entry point | What to expect |
| --- | --- | --- |
| [Toolbox](docs/tasks/imported_object_tasks.md) | `./scripts/toolbox.sh view --animate` | Preview drawer travel |
| [Computer](docs/tasks/imported_object_tasks.md) | `./scripts/computer.sh view` | Inspect the static model |
| [Power cable](docs/tasks/imported_object_tasks.md) | `./scripts/computer_plug.sh view --animate` | Preview connector motion |
| [Office](assets/environments/company/README.md) | `./scripts/python.sh scripts/company.py check` | Check the map and both replay cameras |
| [Elevator lobby](assets/environments/elevator_lobby/README.md) | `./scripts/python.sh scripts/elevator_lobby.py gaussian --view` | Explore the scan or switch to `agent --view` |

<details>
<summary>Expert runs, asset building, and camera calibration</summary>

Run `./scripts/toolbox.sh expert` or `./scripts/computer_plug.sh expert` for dynamic trials. Use the same script with `replay --output <run-directory>` to inspect the saved trajectory. The `--animate` previews show kinematic motion.

Launch [Object Builder](object_builder/README.md) with `./scripts/object_builder.sh`. Install exported packages with [install_object_asset.py](scripts/install_object_asset.py).

[Camera extrinsics](robots/split_aloha/configs/camera_extrinsics.json) use RGB optical axes (right, down, forward) and translations in meters. `T_A_from_B` maps homogeneous column vectors from frame B to frame A. The wrist-to-link6 and top-to-base transforms come from CAD and mounting data. Task alignment and replay fitting may adjust the camera poses.

The December 7 v3 top-to-LiDAR calibration and December 11 office replay calibration are stored separately. The office comparison video is available locally at `data/validation/company/latest/comparison.mp4`.

</details>

## Documentation

Browse the [documentation index](docs/README.md) for task guides and the repository layout. Most guides are in Chinese.

| Topic | Resources |
| --- | --- |
| Robot and scenes | [Split Aloha](robots/split_aloha/README.md) · [Lab](docs/reference/lab_room.md) · [Laptop model](assets/tasks/laptop/README.md) · [Rendering](docs/reference/rendering.md) |
| Tasks | [Configuration](docs/reference/configuration.md) · [Imported objects](docs/tasks/imported_object_tasks.md) · [Manipulation experts](docs/tasks/manipulation_experts.md) |
| Experiments | [Physics and collection](docs/reference/task_contract.md) · [Replay calibration](docs/replay/calibration.md) · [Parallel replay](docs/replay/parallel.md) |
| Repository and data | [Project structure](docs/README.md) · [Data format](docs/reference/data_format.md) · [Storage locations](data/README.md) |

## Acknowledgments

We thank the teams behind [PiPER-Expsort](https://github.com/Peaceful-World-X/PiPER-Expsort), [RoboTwin](https://robotwin-platform.github.io/), [GSWorld](https://github.com/luccachiang/GSWorld), and [DISCOVERSE](https://github.com/discoverse-dev/DISCOVERSE) for sharing their work.
