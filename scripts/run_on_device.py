#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

DEVICE_DIRECTORY = "/data/local/tmp/g4bench"
SENSORS = ("BIG", "MID", "LITTLE", "G3D", "VIRTUAL-SKIN")
FREQUENCY_PROBES = {"little_khz": 0, "mid_khz": 4, "big_khz": 7}
TEMPERATURE = re.compile(r"mValue=([-\d.]+), mType=-?\d+, mName=([\w-]+),")


def shell(serial, command, timeout=None):
    completed = subprocess.run(
        ["adb", "-s", serial, "shell", command], capture_output=True, text=True, timeout=timeout
    )
    return completed.stdout


def temperatures(serial):
    report = shell(serial, "dumpsys thermalservice", timeout=20)
    live = report.split("Current temperatures from HAL:")[-1].split("Current cooling devices")[0]
    return {name: round(float(value), 1) for value, name in TEMPERATURE.findall(live) if name in SENSORS}


def frequencies(serial):
    paths = " ".join(
        f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_cur_freq" for core in FREQUENCY_PROBES.values()
    )
    values = shell(serial, f"cat {paths}", timeout=20).split()
    return {name: int(value) for name, value in zip(FREQUENCY_PROBES, values)}


def memory(serial):
    wanted = ("MemAvailable", "SwapFree")
    lines = shell(serial, "cat /proc/meminfo", timeout=20).splitlines()
    return {
        line.split(":")[0] + "_mb": int(line.split()[1]) // 1024 for line in lines if line.split(":")[0] in wanted
    }


def device_identity(serial):
    properties = {
        "model": "ro.product.model",
        "soc": "ro.soc.model",
        "android": "ro.build.version.release",
        "build": "ro.build.id",
    }
    return {name: shell(serial, f"getprop {key}", timeout=20).strip() for name, key in properties.items()}


def sample_until(stopped, serial, interval, started, samples):
    while not stopped.is_set():
        try:
            sample = {"at_s": round(time.time() - started, 1)}
            sample.update(temperatures(serial))
            sample.update(frequencies(serial))
            samples.append(sample)
        except (subprocess.TimeoutExpired, ValueError):
            pass
        stopped.wait(interval)


def wait_until_cool(serial, core_limit, skin_limit, timeout=1500):
    deadline = time.time() + timeout
    while time.time() < deadline:
        measured = temperatures(serial)
        hottest_core = max(measured.get(name, 0) for name in ("BIG", "MID", "LITTLE"))
        cores_ready = core_limit is None or hottest_core <= core_limit
        skin_ready = skin_limit is None or measured.get("VIRTUAL-SKIN", 0) <= skin_limit
        if cores_ready and skin_ready:
            return
        time.sleep(10)


def parsed(line):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--note", default="")
    parser.add_argument("--cool-below", type=float)
    parser.add_argument("--cool-skin-below", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    device_command = " ".join(part for part in arguments.command if part != "--")

    if arguments.cool_below or arguments.cool_skin_below:
        wait_until_cool(arguments.serial, arguments.cool_below, arguments.cool_skin_below)

    record = {
        "name": arguments.name,
        "note": arguments.note,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "device": device_identity(arguments.serial),
        "memory_before": memory(arguments.serial),
        "temperatures_before": temperatures(arguments.serial),
        "command": device_command,
    }

    samples = []
    stopped = threading.Event()
    started = time.time()
    sampler = threading.Thread(
        target=sample_until, args=(stopped, arguments.serial, arguments.interval, started, samples)
    )
    sampler.start()
    output = shell(arguments.serial, f"cd {DEVICE_DIRECTORY} && export LD_LIBRARY_PATH=. && {{ {device_command}; }} 2>&1")
    stopped.set()
    sampler.join()

    record["seconds"] = round(time.time() - started, 1)
    record["output"] = [parsed(line) for line in output.splitlines() if line.strip()]
    record["memory_after"] = memory(arguments.serial)
    record["samples"] = samples

    results = Path(__file__).resolve().parent.parent / "benchmarks"
    results.mkdir(exist_ok=True)
    target = results / f"{arguments.name}.json"
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(target)
    for line in record["output"]:
        print(json.dumps(line) if not isinstance(line, str) else line)


if __name__ == "__main__":
    main()
