#!/usr/bin/env python
"""Dump what the policy commanded while an agent was stalled, from rendered replay HTML files.

Usage:
    python replay_stall_dump.py <replay.html or directory> [more paths...] [--figure out.png]

--figure writes a horizontal bar chart of the stall classes (counts from this run, policy versus environment).

For every controlled agent in every replay, find intervals where speed stays below STALL_SPEED_MPS for at
least STALL_MIN_STEPS steps, and print the mean commanded action (clipped jerk_long, jerk_lat), the raw
policy output, the simulator's accel_long state, the value estimate, and the benchmark infraction flags
("no at fault", "no offroad", "no red light", 1.0 means clean) during the stall, next to the same means over
the PRE_WINDOW_STEPS steps before it.

Each stall is classified (agent_i32 columns per constants.h: id, type, sim_valid, active_agent, stopped,
removed, lane_idx, active_idx):
    REMOVED_FROM_SIM       agent_i32 removed flag set during the stall (goal regeneration failure or removal)
    ENV_STOPPED            agent_i32 stopped flag set during the stall (apply_infraction_behavior)
    FROZEN_BY_INFRACTION   an infraction flag dropped below 1.0 during the stall (benchmark stop behavior)
    POLICY_COMMANDED_STOP  flags clean, mean clipped jerk_long <= COMMAND_THRESHOLD
    COMMAND_IGNORED        flags clean, policy commanded positive jerk_long on most steps, accel stayed flat
    CREEPING               flags clean, agent moved slowly but was not pinned

Payload decoding follows pufferlib/viz.py: several base64 script chunks, zlib, a 4 byte header length,
a JSON header, then raw arrays. The header is padded so typed arrays start aligned; the alignment is
detected from the agent_i32 slot column (values must be -1 or a valid active slot).
"""
import base64
import glob
import json
import os
import re
import struct
import sys
import zlib

import numpy as np

STALL_SPEED_MPS = 0.2
STALL_MIN_STEPS = 30
PRE_WINDOW_STEPS = 20
SKIP_INITIAL_STEPS = 5
COMMAND_THRESHOLD = 0.01
IGNORED_COMMAND_SHARE = 0.8
IGNORED_ACCEL_RANGE = 0.01

AGENT_F32_SPEED = 6
AGENT_F32_ACCEL_LONG = 8
AGENT_I32_ID = 0
AGENT_I32_SIM_VALID = 2
AGENT_I32_STOPPED = 4
AGENT_I32_REMOVED = 5
AGENT_I32_SLOT = 7
METRIC_COLLISION = 0
METRIC_OFFROAD = 1
METRIC_RED_LIGHT = 2
METRIC_REACHED_GOAL = 4
METRIC_AT_FAULT = 12
PUFFER_F32_NO_AT_FAULT = 1
PUFFER_F32_NO_OFFROAD = 2
PUFFER_F32_NO_RED_LIGHT = 3

PAYLOAD_PATTERN = re.compile(
    r'<script type="application/octet-stream" class="payload-chunk">(.*?)</script>', re.S)


def decode_chunks(header, raw_bytes, base_offset):
    chunks = {}
    for chunk_name, chunk_info in header["chunks"].items():
        start = base_offset + chunk_info["offset"]
        stop = start + chunk_info["nbytes"]
        array = np.frombuffer(raw_bytes[start:stop], dtype=np.dtype(chunk_info["dtype"]))
        chunks[chunk_name] = array.reshape(chunk_info["shape"])
    return chunks


def slot_column_is_valid(chunks, active_count):
    slot_column = chunks["agent_i32"][:, :, AGENT_I32_SLOT]
    if slot_column.min() < -1 or slot_column.max() >= active_count:
        return False
    present_slots = set(np.unique(slot_column).tolist())
    return all(slot_index in present_slots for slot_index in range(active_count))


def load_replay(html_path):
    with open(html_path, encoding="utf-8") as handle:
        html_text = handle.read()
    raw_bytes = zlib.decompressobj().decompress(b"".join(
        base64.b64decode(re.sub(r"\s", "", chunk_text)) for chunk_text in PAYLOAD_PATTERN.findall(html_text)))
    header_length = struct.unpack("<I", raw_bytes[:4])[0]
    header = json.loads(raw_bytes[4:4 + header_length].decode())
    unpadded = 4 + header_length
    candidate_bases = sorted({unpadded, -(-unpadded // 4) * 4, -(-unpadded // 8) * 8})
    for base_offset in candidate_bases:
        chunks = decode_chunks(header, raw_bytes, base_offset)
        if slot_column_is_valid(chunks, header["active_count"]):
            return header, chunks, base_offset
    raise ValueError(f"{html_path}: no header alignment in {candidate_bases} gives a valid slot column")


def find_stall_intervals(speed_series):
    intervals = []
    stall_start = None
    for step_index in range(SKIP_INITIAL_STEPS, len(speed_series)):
        is_slow = speed_series[step_index] < STALL_SPEED_MPS
        if is_slow and stall_start is None:
            stall_start = step_index
        elif not is_slow and stall_start is not None:
            if step_index - stall_start >= STALL_MIN_STEPS:
                intervals.append((stall_start, step_index))
            stall_start = None
    if stall_start is not None and len(speed_series) - stall_start >= STALL_MIN_STEPS:
        intervals.append((stall_start, len(speed_series)))
    return intervals


def slot_to_agent_index(agent_i32, slot_index):
    matches = np.argwhere(agent_i32[:, :, AGENT_I32_SLOT] == slot_index)
    if len(matches) == 0:
        return None
    return int(matches[0][1])


def first_step_at_value(column, value, start_step):
    """First step in the episode where column equals value, or None."""
    matches = np.where(column == value)[0]
    if len(matches) == 0:
        return None
    return int(matches[0])


def classify(flag_means, clipped_long_stall, accel_stall, speed_stall, removed_stall, stopped_stall):
    if removed_stall.max() == 1:
        return "REMOVED_FROM_SIM"
    if stopped_stall.max() == 1:
        return "ENV_STOPPED"
    if flag_means.min() < 1.0:
        return "FROZEN_BY_INFRACTION"
    positive_share = float(np.mean(clipped_long_stall > COMMAND_THRESHOLD))
    accel_range = float(accel_stall.max() - accel_stall.min())
    if positive_share >= IGNORED_COMMAND_SHARE and accel_range < IGNORED_ACCEL_RANGE and speed_stall.max() < 0.05:
        return "COMMAND_IGNORED"
    if float(np.mean(clipped_long_stall)) <= COMMAND_THRESHOLD:
        return "POLICY_COMMANDED_STOP"
    return "CREEPING"


def dump_file(html_path, totals):
    header, chunks, base_offset = load_replay(html_path)
    agent_f32 = chunks["agent_f32"]
    agent_i32 = chunks["agent_i32"]
    puffer_f32 = chunks["puffer_f32"]
    clipped_action = chunks["clipped_action"]
    raw_action = chunks["raw_action"]
    value = chunks["value"]
    active_count = header["active_count"]
    frame_count = header["frames"]
    print(f"\n== {os.path.basename(html_path)}  frames={frame_count} active={active_count} base={base_offset} "
          f"dynamics={header['dynamics_model']} action={header['action_type']} "
          f"raw_dims={raw_action.shape[2:]} clipped_dims={clipped_action.shape[2:]}")

    for slot_index in range(active_count):
        agent_index = slot_to_agent_index(agent_i32, slot_index)
        if agent_index is None:
            print(f"  slot {slot_index}: no agent carries this slot")
            continue
        speed_series = agent_f32[:, agent_index, AGENT_F32_SPEED]
        accel_series = agent_f32[:, agent_index, AGENT_F32_ACCEL_LONG]
        clipped_long = clipped_action[:, slot_index, 0]
        clipped_lat = clipped_action[:, slot_index, 1] if clipped_action.shape[2] > 1 else np.zeros(frame_count)
        raw_first = raw_action[:, slot_index, 0]
        value_series = value[:, slot_index]
        flags = puffer_f32[:, agent_index, [PUFFER_F32_NO_AT_FAULT, PUFFER_F32_NO_OFFROAD, PUFFER_F32_NO_RED_LIGHT]]
        agent_id = int(agent_i32[0, agent_index, AGENT_I32_ID])
        totals["agents"] += 1

        for stall_start, stall_stop in find_stall_intervals(speed_series):
            pre_start = max(0, stall_start - PRE_WINDOW_STEPS)
            stall = slice(stall_start, stall_stop)
            pre = slice(pre_start, stall_start)
            stall_steps = stall_stop - stall_start
            flag_means = flags[stall].mean(axis=0)
            stopped_column = agent_i32[:, agent_index, AGENT_I32_STOPPED]
            removed_column = agent_i32[:, agent_index, AGENT_I32_REMOVED]
            label = classify(flag_means, clipped_long[stall], accel_series[stall], speed_series[stall],
                             removed_column[stall], stopped_column[stall])
            positive_command_steps = int(np.sum(clipped_long[stall] > COMMAND_THRESHOLD))
            totals["stalls"] += 1
            totals["stall_steps"] += stall_steps
            totals["positive_command_steps"] += positive_command_steps
            totals["by_label"][label] = totals["by_label"].get(label, 0) + 1
            print(f"  agent id={agent_id} slot={slot_index} steps {stall_start}-{stall_stop} ({stall_steps}) {label}")
            print(f"    speed             pre {np.mean(speed_series[pre]):7.3f}  stall {np.mean(speed_series[stall]):7.3f}  max {np.max(speed_series[stall]):7.3f}")
            print(f"    clipped jerk_long pre {np.mean(clipped_long[pre]):7.3f}  stall {np.mean(clipped_long[stall]):7.3f}  "
                  f"min {np.min(clipped_long[stall]):7.3f} max {np.max(clipped_long[stall]):7.3f}  steps>{COMMAND_THRESHOLD}: {positive_command_steps}/{stall_steps}")
            print(f"    clipped jerk_lat  pre {np.mean(clipped_lat[pre]):7.3f}  stall {np.mean(clipped_lat[stall]):7.3f}")
            print(f"    raw[0]            pre {np.mean(raw_first[pre]):7.3f}  stall {np.mean(raw_first[stall]):7.3f}")
            print(f"    accel_long        pre {np.mean(accel_series[pre]):7.3f}  stall {np.mean(accel_series[stall]):7.3f}  "
                  f"min {np.min(accel_series[stall]):7.3f} max {np.max(accel_series[stall]):7.3f}")
            print(f"    value             pre {np.mean(value_series[pre]):7.3f}  stall {np.mean(value_series[stall]):7.3f}")
            print(f"    flags no_fault/no_offroad/no_red  {flag_means[0]:.3f}/{flag_means[1]:.3f}/{flag_means[2]:.3f}")
            if label in ("REMOVED_FROM_SIM", "ENV_STOPPED"):
                flip_column = removed_column if label == "REMOVED_FROM_SIM" else stopped_column
                flip_step = first_step_at_value(flip_column, 1, stall_start)
                print(f"    {label.lower()} first set at step {flip_step} (stall starts {stall_start})")
                metric_step = 0 if flip_step is None else flip_step
                metric_row = chunks["metrics_f32"][metric_step, agent_index]
                print(f"    metrics at step {metric_step}: collision {metric_row[METRIC_COLLISION]:.0f} "
                      f"offroad {metric_row[METRIC_OFFROAD]:.0f} red_light {metric_row[METRIC_RED_LIGHT]:.0f} "
                      f"reached_goal {metric_row[METRIC_REACHED_GOAL]:.0f} at_fault {metric_row[METRIC_AT_FAULT]:.0f}")
            if label == "COMMAND_IGNORED":
                before_step = max(0, stall_start - 1)
                into_step = min(frame_count - 1, stall_start + 1)
                metrics_f32 = chunks["metrics_f32"]
                np.set_printoptions(linewidth=250, precision=3, suppress=True)
                print(f"    agent_i32  step {before_step}: {agent_i32[before_step, agent_index]}")
                print(f"    agent_i32  step {into_step}: {agent_i32[into_step, agent_index]}")
                print(f"    metrics    step {before_step}: {metrics_f32[before_step, agent_index]}")
                print(f"    metrics    step {into_step}: {metrics_f32[into_step, agent_index]}")
                print(f"    puffer     step {before_step}: {puffer_f32[before_step, agent_index]}")
                print(f"    puffer     step {into_step}: {puffer_f32[into_step, agent_index]}")


LABEL_GROUP = {
    "POLICY_COMMANDED_STOP": "policy", "CREEPING": "policy",
    "REMOVED_FROM_SIM": "environment", "ENV_STOPPED": "environment", "FROZEN_BY_INFRACTION": "environment",
    "COMMAND_IGNORED": "simulator",
}
LABEL_TEXT = {
    "POLICY_COMMANDED_STOP": "Policy commanded stop (jerk 0, flags clean)",
    "CREEPING": "Creeping under %.1f m/s" % STALL_SPEED_MPS,
    "REMOVED_FROM_SIM": "Removed from simulation (goal set exhausted)",
    "ENV_STOPPED": "Stopped by the environment (infraction behavior)",
    "FROZEN_BY_INFRACTION": "Frozen with an infraction flag",
    "COMMAND_IGNORED": "Command ignored by simulator",
}


def write_figure(totals, figure_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"policy": "#2a78d6", "environment": "#eb6834", "simulator": "#898781"}
    order = ["POLICY_COMMANDED_STOP", "CREEPING", "REMOVED_FROM_SIM", "ENV_STOPPED", "FROZEN_BY_INFRACTION", "COMMAND_IGNORED"]
    counts = [totals["by_label"].get(label, 0) for label in order]
    group_totals = {group: sum(c for label, c in zip(order, counts) if LABEL_GROUP[label] == group) for group in colors}
    fig, ax = plt.subplots(figsize=(8.5, 4))
    bars = ax.barh([LABEL_TEXT[label] for label in order], counts, color=[colors[LABEL_GROUP[label]] for label in order], height=0.62)
    for bar, count in zip(bars, counts):
        ax.annotate(str(count), (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(counts), 1) * 1.15)
    ax.set_xlabel(f"stalls ({totals['stalls']} total, speed under {STALL_SPEED_MPS} m/s for at least {STALL_MIN_STEPS} steps)")
    ax.set_title("Replay audit: who stopped the agent")
    ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[group]) for group in colors]
    ax.legend(handles, [f"{group} ({group_totals[group]})" for group in colors], loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    print(f"wrote {figure_path}")


def main(paths):
    figure_path = None
    if "--figure" in paths:
        index = paths.index("--figure")
        figure_path = paths[index + 1]
        paths = paths[:index] + paths[index + 2:]
    html_files = []
    for path in paths:
        if os.path.isdir(path):
            html_files.extend(sorted(glob.glob(os.path.join(path, "**", "*.html"), recursive=True)))
        else:
            html_files.extend(sorted(glob.glob(path)))
    html_files = [path for path in html_files if os.path.basename(path) != "index.html"]
    if not html_files:
        sys.exit("no replay html files found")
    totals = {"agents": 0, "stalls": 0, "stall_steps": 0, "positive_command_steps": 0, "by_label": {}}
    for html_path in html_files:
        try:
            dump_file(html_path, totals)
        except Exception as error:
            print(f"\n== {os.path.basename(html_path)}  FAILED: {error}")
    print(f"\n== totals: files={len(html_files)} controlled agents={totals['agents']} stalls={totals['stalls']} "
          f"stall steps={totals['stall_steps']}")
    for label, count in sorted(totals["by_label"].items()):
        print(f"   {label:<22} {count}")
    if totals["stall_steps"] > 0:
        print(f"   stall steps with clipped jerk_long > {COMMAND_THRESHOLD}: {totals['positive_command_steps']}/{totals['stall_steps']} "
              f"({100.0 * totals['positive_command_steps'] / totals['stall_steps']:.1f} percent)")
    if figure_path:
        write_figure(totals, figure_path)


if __name__ == "__main__":
    main(sys.argv[1:] or ["."])