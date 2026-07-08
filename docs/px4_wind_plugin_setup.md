# PX4 Wind Plugin Setup

This note documents where the four PX4 wind-plugin reference files from
`docs/px4_wind_reference/` must be placed inside a PX4 checkout.

The file set is intended for the PX4 revision pinned by `install_px4.sh`:

```bash
2fd4150b389b0bac3812d577be0db70b3360587f
```

## File Mapping

Copy the files as follows relative to the `PX4-Autopilot/` root:

| FCML file | PX4 destination |
|---|---|
| `docs/px4_wind_reference/CMakeLists.txt` | `Tools/simulation/gazebo-classic/sitl_gazebo-classic/CMakeLists.txt` |
| `docs/px4_wind_reference/windy.world` | `Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds/windy.world` |
| `docs/px4_wind_reference/gazebo_dynwind_plugin.cpp` | `Tools/simulation/gazebo-classic/sitl_gazebo-classic/src/gazebo_dynwind_plugin.cpp` |
| `docs/px4_wind_reference/gazebo_dynwind_plugin.h` | `Tools/simulation/gazebo-classic/sitl_gazebo-classic/include/gazebo_dynwind_plugin.h` |

## What These Files Do

- `CMakeLists.txt` builds `gazebo_dynwind_plugin` as a Gazebo Classic plugin.
- `windy.world` loads `libgazebo_dynwind_plugin.so` and sets its wind publish
  rate to `250.0`.
- `gazebo_dynwind_plugin.cpp` subscribes to `~/mean_wind_cmd` and
  `~/gust_params_cmd`, which matches `scripts/set_wind.sh`.
- `gazebo_dynwind_plugin.h` declares the plugin interface and wind state.

## Logger Topic Override

FCML uses the same logger-topic override written by
`scripts/auto_collect_split.sh` to force full-rate recording of key topics.
The generated file is:

```bash
$PX4_DIR/build/px4_sitl_default/rootfs/log/logger_topics.txt
```

This changes PX4 logger recording intervals. It does not change Gazebo's wind
publish rate. The wind publish rate is still defined inside `windy.world`.

## One-Step Setup

Use the helper script from the FCML repository root:

```bash
export PX4_DIR=/path/to/PX4-Autopilot
bash scripts/setup_px4_wind_plugin_env.sh "$PX4_DIR"
```

The script:

- copies the four PX4 wind-plugin files into the expected PX4 locations,
- writes `logger_topics.txt` with the same topic list used by
  `scripts/auto_collect_split.sh`,
- checks that the target PX4 tree still contains the expected Gazebo Classic
  support files, and
- validates the copied plugin, world, and logger settings with `grep`.

## Recommended Follow-Up

After the setup script succeeds, rebuild and run:

```bash
cd "$PX4_DIR"
make px4_sitl_default gazebo_iris__windy
```
