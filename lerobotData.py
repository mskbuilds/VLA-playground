"""
Read one camera of a LeRobot dataset (layout v2.1 or v3.0) without needing the lerobot package.

Decoding video is slow, so the frames are decoded once, resized, and cached in ./data.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

def load_lerobot(repo, camera, every=6, size=224):
    """
    repo: Hugging Face dataset name, or the path of a local dataset.
    every: keep one image out of this many frames. States and actions keep every frame.

    Returns fps and a list of episodes, each a dict with:
      task     the instruction
      images   uint8 (n, size, size, 3), where images[i] belongs to frame i * every
      states   float32 (frames, joints)
      actions  float32 (frames, joints)
    """
    key = f"observation.images.{camera}"
    root = Path(repo)
    if not root.is_dir():
        root = Path(snapshot_download(repo, repo_type="dataset",
                                      allow_patterns=["meta/*", "data/*", f"videos/*{key}/*"]))
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    v3 = info["codebase_version"].startswith("v3")

    if v3:
        tasks = pd.read_parquet(root / "meta/tasks.parquet")["task_index"]
        tasks = {index: task for task, index in tasks.items()}
        meta = pd.concat(map(pd.read_parquet, sorted((root / "meta/episodes").rglob("*.parquet"))))
        meta = meta.set_index("episode_index")
    else:
        lines = (root / "meta/tasks.jsonl").read_text().splitlines()
        tasks = {t["task_index"]: t["task"] for t in map(json.loads, lines)}

    frames = pd.concat(map(pd.read_parquet, sorted((root / "data").rglob("*.parquet"))))
    frames = frames.sort_values(["episode_index", "frame_index"])

    # The commit in the path (downloads) or the time (local folders) gives a changed dataset a new cache
    changed = int((root / "meta/info.json").stat().st_mtime)
    cache = Path("data") / "-".join([*root.resolve().parts[-3:], str(changed), camera, str(every), str(size)])
    cache.mkdir(parents=True, exist_ok=True)

    def load_episode(item):
        index, rows = item
        file = cache / f"{index:06d}.npy"
        if not file.exists():
            start = 0.0  # v3 packs many episodes into one video file, v2.1 has a file for each
            if v3:
                m = meta.loc[index]
                start = float(m[f"videos/{key}/from_timestamp"])
                where = dict(chunk_index=int(m[f"videos/{key}/chunk_index"]),
                             file_index=int(m[f"videos/{key}/file_index"]))
            else:
                where = dict(episode_chunk=index // info["chunks_size"], episode_index=index)
            video = root / info["video_path"].format(video_key=key, **where)
            images = decode(video, start, len(rows), fps, every, size)
            if images is None:
                print(f"Skipping episode {index}: its video is shorter than its recorded actions")
                return None
            partial = file.with_suffix(".tmp")  # so an interrupted run leaves no broken cache
            with open(partial, "wb") as f:
                np.save(f, images)
            partial.rename(file)
        return dict(
            task=tasks[rows["task_index"].iloc[0]],
            images=np.load(file, mmap_mode="r"),
            states=np.stack(rows["observation.state"]).astype(np.float32),
            actions=np.stack(rows["action"]).astype(np.float32),
        )

    with ThreadPoolExecutor(4) as pool:
        episodes = pool.map(load_episode, frames.groupby("episode_index"))
        return fps, [e for e in episodes if e is not None]

def decode(video, start, length, fps, every, size):
    wanted = range(0, length, every)
    images = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream)  # lands at or before start
        for frame in container.decode(stream):
            i = round((frame.time - start) * fps)
            if i == wanted[len(images)]:
                images.append(frame.to_ndarray(format="rgb24", width=size, height=size))
                if len(images) == len(wanted):
                    return np.stack(images)
    return None
