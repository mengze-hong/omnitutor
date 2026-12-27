import json, subprocess, concurrent.futures, os
from pathlib import Path

ROOT = Path(os.environ.get("OMNITUTOR_ROOT", "."))
ds_dir = ROOT / "dataset_v352"
ds = json.loads((ds_dir / "omnitutor.json").read_text(encoding="utf-8"))
mcache = Path(os.environ.get("OMNITUTOR_MEDIA_CACHE", str(Path(__file__).resolve().parent / "media_cache")))
mcache.mkdir(parents=True, exist_ok=True)
todo = []
for r in ds["recordings"]:
    rid = r["recording_id"]
    dst = mcache / f"{rid}.mp4"
    src = ds_dir / r["media_file"]
    if not dst.exists() and src.exists() and src.stat().st_size > 10000:
        todo.append((rid, src, dst))
print(f"Transcoding {len(todo)} remaining videos to H.264 faststart...", flush=True)
def go(t):
    rid, src, dst = t
    tmp = dst.with_suffix(".tmp.mp4")
    r = subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-vf", "scale='if(gte(iw,ih),min(1280,iw),-2)':'if(gte(iw,ih),-2,min(1280,ih))'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(tmp)
    ], capture_output=True)
    if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1000:
        os.replace(tmp, dst)
        return 1
    if tmp.exists(): tmp.unlink()
    return 0
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    ok = sum(ex.map(go, todo))
print(f"Transcode batch done: {ok}/{len(todo)}, total media_cache={len(list(mcache.glob('*.mp4')))}/352", flush=True)
