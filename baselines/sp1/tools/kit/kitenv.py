"""Environment capture (Linux and macOS, Python >= 3.8, stdlib only).

machine_info()   static facts: OS, kernel, CPU model and topology, memory, SHA-256 CPU flags,
                 frequency governor, virtualization, power settings.
snapshot()       dynamic state: time, load average, available memory, swap use, CPU frequency.
perf_info()      Linux only: perf binary, version, perf_event_paranoid and the counters that work.
toolchain_info() rustc, cargo, C compiler and Python versions.
tree_rss_kib(pid) resident memory of a process and all its descendants (from ps).
"""
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time

IS_LINUX = sys.platform.startswith("linux")
IS_MAC = sys.platform == "darwin"


def _run(cmd, timeout=20, env=None, cwd=None):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=timeout, env=env, cwd=cwd)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return None, "", str(e)


def _read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _sysctl(name):
    rc, out, _ = _run(["sysctl", "-n", name])
    return out if rc == 0 else None


def kit_platform():
    os_ = "macos" if IS_MAC else ("linux" if IS_LINUX else sys.platform)
    m = platform.machine().lower()
    arch = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64",
            "amd64": "x86_64"}.get(m, m)
    return os_ + "-" + arch


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ----------------------------------------------------------------------------- snapshots

def loadavg():
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def _meminfo():
    out = {}
    txt = _read("/proc/meminfo", "")
    for line in txt.splitlines():
        m = re.match(r"(\w+):\s+(\d+)", line)
        if m:
            out[m.group(1)] = int(m.group(2))  # KiB
    return out


def _mac_swap():
    s = _sysctl("vm.swapusage") or ""
    vals = dict(re.findall(r"(total|used|free) = ([\d.]+)M", s))
    return {k: float(v) for k, v in vals.items()}


def _mac_mem_available_mib():
    rc, out, _ = _run(["vm_stat"])
    if rc != 0:
        return None
    page = 4096
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page = int(m.group(1))
    pages = {}
    for line in out.splitlines()[1:]:
        k, _, v = line.partition(":")
        v = v.strip().rstrip(".")
        if v.isdigit():
            pages[k.strip()] = int(v)
    avail = sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative",
                                          "Pages purgeable"))
    return round(avail * page / 2 ** 20, 1)


def cpu_mhz_avg():
    if not IS_LINUX:
        return None
    vals = []
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        v = _read(p)
        if v and v.isdigit():
            vals.append(int(v) / 1000.0)
    if vals:
        return round(sum(vals) / len(vals), 1)
    txt = _read("/proc/cpuinfo", "")
    mhz = [float(x) for x in re.findall(r"cpu MHz\s*:\s*([\d.]+)", txt)]
    return round(sum(mhz) / len(mhz), 1) if mhz else None


def snapshot():
    s = {"time_utc": utc_now(), "t": time.time(), "loadavg": loadavg()}
    if IS_LINUX:
        mi = _meminfo()
        if mi:
            s["mem_total_mib"] = round(mi.get("MemTotal", 0) / 1024, 1)
            s["mem_available_mib"] = round(mi.get("MemAvailable", 0) / 1024, 1)
            s["swap_total_mib"] = round(mi.get("SwapTotal", 0) / 1024, 1)
            s["swap_used_mib"] = round((mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024, 1)
        s["cpu_mhz_avg"] = cpu_mhz_avg()
    elif IS_MAC:
        sw = _mac_swap()
        s["swap_total_mib"] = sw.get("total")
        s["swap_used_mib"] = sw.get("used")
        s["mem_available_mib"] = _mac_mem_available_mib()
    return s


def tree_rss_kib(root_pid):
    """Sum of RSS (KiB) over root_pid and all its descendants, from one ps call."""
    rc, out, _ = _run(["ps", "-A", "-o", "pid=,ppid=,rss="])
    if rc != 0:
        return None
    kids, rss = {}, {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3 or not all(p.lstrip("-").isdigit() for p in parts):
            continue
        pid, ppid, r = map(int, parts)
        kids.setdefault(ppid, []).append(pid)
        rss[pid] = r
    total, stack, seen = 0, [root_pid], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += rss.get(p, 0)
        stack.extend(kids.get(p, []))
    return total


# ----------------------------------------------------------------------------- machine info

def _linux_cpu():
    info = {}
    rc, out, _ = _run(["lscpu"])
    if rc == 0:
        for line in out.splitlines():
            k, _, v = line.partition(":")
            info[k.strip()] = v.strip()
    cpuinfo = _read("/proc/cpuinfo", "")
    flags = set()
    for line in cpuinfo.splitlines():
        if line.lower().startswith(("flags", "features")):
            flags.update(line.split(":", 1)[1].split())
    model = info.get("Model name")
    if not model:
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
        model = m.group(1) if m else None
    out = {
        "model": model,
        "vendor": info.get("Vendor ID"),
        "lscpu": {k: info[k] for k in ("Architecture", "CPU(s)", "Thread(s) per core",
                                       "Core(s) per socket", "Socket(s)", "NUMA node(s)",
                                       "CPU max MHz", "CPU min MHz", "L1d cache", "L2 cache",
                                       "L3 cache", "Hypervisor vendor", "Virtualization type",
                                       "Model", "Stepping", "BIOS Model name")
                  if k in info},
        "logical_cpus": os.cpu_count(),
        "sha_flags": sorted(f for f in flags if f in ("sha_ni", "sha2", "sha512", "sha3",
                                                      "sha1", "avx2", "avx512f", "asimd",
                                                      "sve", "sve2", "aes", "pmull")),
        "hw_sha256": ("sha_ni" in flags) or ("sha2" in flags),
    }
    return out


def _mac_cpu():
    return {
        "model": _sysctl("machdep.cpu.brand_string"),
        "logical_cpus": int(_sysctl("hw.logicalcpu") or 0) or os.cpu_count(),
        "physical_cpus": int(_sysctl("hw.physicalcpu") or 0) or None,
        "perflevels": [
            {"name": _sysctl("hw.perflevel%d.name" % i),
             "physical_cpus": _sysctl("hw.perflevel%d.physicalcpu" % i),
             "l2_bytes": _sysctl("hw.perflevel%d.l2cachesize" % i)}
            for i in range(int(_sysctl("hw.nperflevels") or 0))],
        "sha_flags": [k for k in ("FEAT_SHA256", "FEAT_SHA512", "FEAT_SHA3")
                      if _sysctl("hw.optional.arm." + k) == "1"],
        "hw_sha256": _sysctl("hw.optional.arm.FEAT_SHA256") == "1"
                     or _sysctl("hw.optional.armv8_2_sha512") == "1"
                     or platform.machine() == "arm64",
    }


def _governor():
    if not IS_LINUX:
        return {"note": "no cpufreq governor on macOS"} if IS_MAC else None
    govs = sorted(set(filter(None, (_read(p) for p in glob.glob(
        "/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")))))
    base = "/sys/devices/system/cpu/cpu0/cpufreq/"
    g = {
        "governors": govs or None,
        "driver": _read(base + "scaling_driver"),
        "epp": _read(base + "energy_performance_preference"),
        "cpuinfo_min_khz": _read(base + "cpuinfo_min_freq"),
        "cpuinfo_max_khz": _read(base + "cpuinfo_max_freq"),
        "scaling_min_khz": _read(base + "scaling_min_freq"),
        "scaling_max_khz": _read(base + "scaling_max_freq"),
        "boost": _read("/sys/devices/system/cpu/cpufreq/boost"),
        "intel_no_turbo": _read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        "smt_active": _read("/sys/devices/system/cpu/smt/active"),
        "thp_enabled": _read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "numa_balancing": _read("/proc/sys/kernel/numa_balancing"),
    }
    if not govs:
        g["note"] = "no cpufreq interface (common in virtual machines)"
    return g


def _virt():
    if IS_LINUX:
        rc, out, _ = _run(["systemd-detect-virt"])
        return {
            "systemd_detect_virt": out if out else None,
            "hypervisor": _read("/sys/hypervisor/type"),
            "dmi_sys_vendor": _read("/sys/class/dmi/id/sys_vendor"),
            "dmi_product_name": _read("/sys/class/dmi/id/product_name"),
            "dmi_board_vendor": _read("/sys/class/dmi/id/board_vendor"),
        }
    if IS_MAC:
        rc, out, _ = _run(["system_profiler", "SPHardwareDataType"], timeout=30)
        name = re.search(r"Model Name:\s*(.+)", out or "")
        return {"model": _sysctl("hw.model"), "model_name": name.group(1).strip() if name else None,
                "vmm_present": _sysctl("kern.hv_vmm_present")}
    return None


def _power():
    if not IS_MAC:
        return None
    rc, batt, _ = _run(["pmset", "-g", "batt"])
    rc2, pm, _ = _run(["pmset", "-g"])
    rc3, therm, _ = _run(["pmset", "-g", "therm"])
    keep = [l.strip() for l in pm.splitlines()
            if re.match(r"\s*(lowpowermode|powermode|highpowermode|sleep|displaysleep)\b", l)]
    return {"source": batt.splitlines()[0] if batt else None, "settings": keep,
            "thermal": [l.strip() for l in therm.splitlines() if l.strip()]}


def _os_release():
    if IS_MAC:
        rc, out, _ = _run(["sw_vers"])
        return dict(re.findall(r"(\w+):\s+(.+)", out)) if rc == 0 else None
    txt = _read("/etc/os-release", "")
    d = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', txt, re.M))
    return {k: d[k] for k in ("PRETTY_NAME", "ID", "VERSION_ID") if k in d} or None


def _memory():
    if IS_LINUX:
        mi = _meminfo()
        return {"total_mib": round(mi.get("MemTotal", 0) / 1024, 1),
                "swap_total_mib": round(mi.get("SwapTotal", 0) / 1024, 1)}
    if IS_MAC:
        return {"total_mib": round(int(_sysctl("hw.memsize") or 0) / 2 ** 20, 1),
                "swap_total_mib": _mac_swap().get("total")}
    return None


def machine_info(label=None):
    host = socket.gethostname()
    cpu = _linux_cpu() if IS_LINUX else (_mac_cpu() if IS_MAC else {})
    return {
        "label": label,
        "platform": kit_platform(),
        # The host name itself is not stored, only a short hash to tell machines apart.
        "hostname_sha256_12": hashlib.sha256(host.encode()).hexdigest()[:12],
        "uname": " ".join(platform.uname()[:1] + platform.uname()[2:3] + platform.uname()[4:5]),
        "kernel": platform.release(),
        "os_release": _os_release(),
        "cpu": cpu,
        "memory": _memory(),
        "frequency": _governor(),
        "virtualization": _virt(),
        "power": _power(),
        "python": sys.version.split()[0],
    }


# ----------------------------------------------------------------------------- tools

PERF_EVENTS = ["instructions:u", "cycles:u", "instructions", "cycles", "task-clock",
               "context-switches", "cpu-migrations", "page-faults"]


def perf_info():
    if not IS_LINUX:
        return None
    perf = shutil.which("perf")
    info = {"path": perf, "paranoid": _read("/proc/sys/kernel/perf_event_paranoid"),
            "events": [], "unsupported": []}
    if not perf:
        info["note"] = "perf not found: instructions and cycles will not be recorded"
        return info
    rc, out, err = _run([perf, "--version"])
    info["version"] = out or err
    for ev in PERF_EVENTS:
        rc, out, err = _run([perf, "stat", "-x", ",", "-e", ev, "--", "true"])
        ok = rc == 0 and err and not re.search(r"<not (supported|counted)>", err)
        (info["events"] if ok else info["unsupported"]).append(ev)
    if not any(e.startswith("instructions") for e in info["events"]):
        info["note"] = ("perf cannot count instructions here (no PMU access in this VM, or "
                        "perf_event_paranoid too high); use a bare-metal instance or "
                        "'sudo sysctl kernel.perf_event_paranoid=1'")
    return info


def toolchain_info(cwd=None):
    out = {}
    cargo = os.environ.get("KIT_CARGO") or shutil.which("cargo") or os.path.expanduser(
        "~/.cargo/bin/cargo")
    rc, v, e = _run([cargo, "-V"], cwd=cwd)
    out["cargo"] = v or e
    rustc = os.path.join(os.path.dirname(cargo), "rustc")
    rc, v, e = _run([rustc if os.path.exists(rustc) else "rustc", "-Vv"], cwd=cwd)
    out["rustc"] = v or e
    rc, v, e = _run(["cc", "--version"])
    out["cc"] = (v or e).splitlines()[0] if (v or e) else None
    out["python"] = sys.version.split()[0]
    rustup = shutil.which("rustup") or os.path.join(os.path.dirname(cargo), "rustup")
    rc, v, e = _run([rustup, "--version"])
    out["rustup"] = (v or e).splitlines()[0] if (v or e) else None
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "machine"
    if what == "machine":
        print(json.dumps(machine_info(), indent=1))
    elif what == "snapshot":
        print(json.dumps(snapshot()))
    elif what == "perf":
        print(json.dumps(perf_info(), indent=1))
    elif what == "toolchain":
        print(json.dumps(toolchain_info(sys.argv[2] if len(sys.argv) > 2 else None), indent=1))
    else:
        raise SystemExit("usage: kitenv.py [machine|snapshot|perf|toolchain [DIR]]")
