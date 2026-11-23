import subprocess
import os
import time
import xml.etree.ElementTree as ET
import json
import hashlib
from collections import defaultdict
import numpy as np

def gpu_snapshot(gpu, loaded, *, allowed=None):
    # Include graphics clients such as other LIBERO EGL workers.
    xml = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '-q', '-x'], text=True)
    device = ET.fromstring(xml).find('gpu')
    pids = [int(x.text) for x in device.findall('processes/process_info/pid')]
    own = os.getpid()
    allowed = {own} if allowed is None else set(allowed)
    if not set(pids) <= allowed or (loaded and set(pids) != allowed):
        raise RuntimeError(f'physical GPU {gpu} not exclusive: active PIDs {pids}, own PID {own}')
    used = device.findtext('fb_memory_usage/used')
    if not loaded and int(used.split()[0]) > 200:
        raise RuntimeError(f'physical GPU {gpu} not idle: {used}')
    return dict(timestamp=time.time(), pids=pids, name=device.findtext('product_name'),
                uuid=device.findtext('uuid'), memory_used=used,
                temperature=device.findtext('temperature/gpu_temp'),
                sm_clock=device.findtext('clocks/sm_clock'))


def choose(manifest, suite):
    m = json.loads(manifest.read_text())
    if m['suite'] != suite:
        raise ValueError('wrong observation manifest')
    by_task = defaultdict(list)
    for episode in m['partitions']['dev']:
        by_task[episode['language']].append(episode)
    if len(by_task) != 10 or min(map(len, by_task.values())) < 2:
        raise ValueError('need at least two development trajectories per task')
    rows = []
    for _, episodes in sorted(by_task.items()):
        chosen = sorted(episodes, key=lambda e: hashlib.sha256(e['id'].encode()).digest())[:2]
        for i, episode in enumerate(chosen):
            rows.append(episode['observations'][1 + i])
    return rows


def stats(xs):
    return dict(n=len(xs), median_ms=float(np.median(xs)),
                p90_ms=float(np.percentile(xs, 90)), mean_ms=float(np.mean(xs)))

