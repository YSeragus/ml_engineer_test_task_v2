"""Step 4b: manual review in Label Studio (model-assisted labelling, the usual industry workflow).

    python scripts/labelstudio.py serve     # start Label Studio (keep it running), http://localhost:8080
    python scripts/labelstudio.py serve --share   # same, but reachable from other computers on the network
    python scripts/labelstudio.py serve --tunnel  # same, plus a public https:// address (annotators on other networks)
    python scripts/labelstudio.py adduser   # one more annotator account (login/password printed by serve)
    python scripts/labelstudio.py invite    # sign-up link for another annotator (server must run with --share/--tunnel)
    python scripts/labelstudio.py select    # choose the frames to review -> configs/review_frames.csv
    python scripts/labelstudio.py push      # create one project per review set, upload frames + model boxes
    python scripts/labelstudio.py pull      # download the reviewed labels -> data/labels/review/labelstudio/
    python scripts/labelstudio.py status    # how many tasks are done per project

Label Studio runs from its own environment .venv-ls (it pins Django & co., kept apart from .venv-linux)
and keeps its database in .labelstudio/ next to the project. Frames are served from data/frames/ as
local files; nothing leaves the machine (with --share the frames are served to the local network). Login and API token are generated once and stored in
.labelstudio/credentials.json (git-ignored).

What is reviewed (configs/review_frames.csv, written by `select`, fixed seed):
  eval              every frame (153; 5 fps)                         ground truth
  eval_far_oblique  every 2nd frame (~29; 2.5 fps)                    ground truth, main clip for 200-400 m
  eval_far          one frame every 4 s (10)                          ground truth, separate row
  train_audit       3 random frames per train clip (12)               label-quality audit of training data
Metrics are computed only on reviewed eval frames; the training labels are used as the pipeline made
them, and the audit measures how wrong they are.

Pre-annotations are the tracker-cleaned labels (data/labels/tracked/), uploaded as predictions; Label
Studio pre-fills the editor with them. Every region id is "t<track_id>", so after review the track of
each kept box is known (needed for time-to-first-detection); boxes drawn by hand get new ids.
--tunnel uses a Cloudflare quick tunnel (cloudflared, downloaded once into .labelstudio/bin/; no
account, no router or firewall changes): Label Studio itself listens only on localhost, cloudflared
forwards a random https://<words>.trycloudflare.com address to it. The address changes on every start
and dies when serve stops. Anyone with the address sees the login page; sign-up needs the invite link.

Several annotators: each signs up through the `invite` link with their own account (all accounts see
all projects). "Label All Tasks" locks a task while someone has it open, so two people working in the
same project get different frames. If a frame still ends up with two annotations, `pull` takes the
latest one and records who made it.

Counts of added / removed / fixed boxes are not typed by anyone: finalize_labels.py compares model
output with the reviewed labels (one-to-one IoU matching).
"""
import argparse
import csv
import json
import os
import secrets
import subprocess
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LS_DIR = ROOT / ".labelstudio"
CRED = LS_DIR / "credentials.json"
FRAMES = ROOT / "data" / "frames"
SEL = ROOT / "configs" / "review_frames.csv"
OUT = ROOT / "data" / "labels" / "review" / "labelstudio"
URL = "http://localhost:8080"
MODEL_VERSION = "pipeline-tracked"

SETS = {  # project name -> (clips, description)
    "eval": (["eval"], "GT: every frame"),
    "eval_far_oblique": (["eval_far_oblique"], "GT: every 2nd frame"),
    "eval_far": (["eval_far"], "GT: one frame every 4 s"),
    "train_audit": (["train_A", "train_B", "train_C", "train_D"], "audit: 3 random frames per clip"),
}
LABEL_CONFIG = """<View>
  <Header value="$info"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2" opacity="0.15">
    <Label value="car" background="#00d000" hotkey="1"/>
    <Label value="truck" background="#ff8c00" hotkey="2"/>
    <Label value="motorcycle" background="#ff00ff" hotkey="3"/>
  </RectangleLabels>
</View>"""
INSTRUCTION = """<p><b>Fix the boxes so that every vehicle has exactly one tight box with the right class.</b></p>
<ul><li>Not a vehicle / duplicate box: click it, press <b>Backspace</b> (or Delete).</li>
<li>Wrong class: click the box, press <b>1</b> car, <b>2</b> truck (anything bigger than a car, buses too), <b>3</b> motorcycle.</li>
<li>Missed vehicle: press 1/2/3, then drag a box.</li>
<li><b>eval_far_oblique: do not box tiny vehicles shorter than 12 px</b> (farther than 400 m).</li>
<li>Box too big / small / shifted: drag its corners or move it.</li>
<li>Zoom: Ctrl + mouse wheel; pan: hold Space and drag (or use the zoom controls).</li>
<li>Done with the frame: <b>Submit</b> (Ctrl+Enter). Frames you have not submitted count as not reviewed.</li></ul>"""


# ------------------------------------------------------------------------------------ utilities
def venv_bin(name):
    for sub in ("bin", "Scripts"):
        for ext in ("", ".exe"):
            p = ROOT / ".venv-ls" / sub / (name + ext)
            if p.exists():
                return p
    sys.exit(f"{name} not found in .venv-ls; install: python -m venv .venv-ls && "
             f".venv-ls/bin/pip install label-studio==1.23.2")


def credentials():
    LS_DIR.mkdir(exist_ok=True)
    if not CRED.exists():
        CRED.write_text(json.dumps(dict(username="admin@example.com", password=secrets.token_urlsafe(12),
                                        token=secrets.token_hex(20)), indent=1))
    return json.loads(CRED.read_text())


_OPENER = None


def opener():
    """Session login with the generated username/password (legacy API tokens are off by default in
    Label Studio 1.2x); the CSRF cookie is sent back as X-CSRFToken on every API call."""
    global _OPENER
    if _OPENER is None:
        import http.cookiejar
        import re
        import urllib.parse
        jar = http.cookiejar.CookieJar()
        op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        html = op.open(URL + "/user/login/", timeout=60).read().decode()
        m = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', html)
        c = credentials()
        form = urllib.parse.urlencode(dict(csrfmiddlewaretoken=m.group(1) if m else "", email=c["username"],
                                           password=c["password"])).encode()
        op.open(urllib.request.Request(URL + "/user/login/", data=form, headers={"Referer": URL + "/user/login/"}),
                timeout=60)
        op.csrf = next((ck.value for ck in jar if ck.name == "csrftoken"), "")
        if not any(ck.name == "sessionid" for ck in jar):
            sys.exit("Label Studio login failed: check .labelstudio/credentials.json against the running server")
        _OPENER = op
    return _OPENER


def api(method, path, body=None, raw=False):
    op = opener()
    req = urllib.request.Request(URL + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-CSRFToken": op.csrf,
                                          "Referer": URL + "/"})
    with op.open(req, timeout=600) as r:
        data = r.read()
    return data if raw else (json.loads(data) if data else None)


def projects():
    res = api("GET", "/api/projects?page_size=100")
    res = res["results"] if isinstance(res, dict) else res
    return {p["title"]: p for p in res}


def read_index():
    with open(FRAMES / "index.csv", newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------ commands
def lan_addresses():
    """IPv4 addresses of this machine other than loopback (what another computer types in the browser)."""
    import socket
    ips = set()
    try:
        ips |= {i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        pass
    try:  # the address of the default route (works even when the hostname resolves to 127.0.1.1)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:  # Linux: every interface (Wi-Fi hotspot, VPN, ...)
        ips |= set(subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5).stdout.split())
    except (OSError, subprocess.SubprocessError):
        pass
    return sorted(ip for ip in ips if ip.count(".") == 3 and not ip.startswith("127."))


TUNNEL_FILE = LS_DIR / "tunnel_url.txt"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/"


def cloudflared():
    """Path to the cloudflared binary; downloaded once from Cloudflare's GitHub releases into .labelstudio/bin/."""
    import platform
    import shutil
    found = shutil.which("cloudflared")
    if found:
        return found
    win = sys.platform == "win32"
    exe = LS_DIR / "bin" / ("cloudflared.exe" if win else "cloudflared")
    if not exe.exists():
        arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "amd64"
        if sys.platform == "darwin":
            sys.exit("macOS: install cloudflared with `brew install cloudflared`")
        name = f"cloudflared-windows-{arch}.exe" if win else f"cloudflared-linux-{arch}"
        exe.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {CLOUDFLARED_URL + name} -> {exe}")
        tmp = exe.with_suffix(".part")
        urllib.request.urlretrieve(CLOUDFLARED_URL + name, tmp)
        tmp.chmod(0o755)
        tmp.replace(exe)
    return str(exe)


def start_tunnel():
    """Start a Cloudflare quick tunnel to :8080 in the background; prints and stores the public address."""
    import re
    import threading
    proc = subprocess.Popen([cloudflared(), "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8080"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    TUNNEL_FILE.unlink(missing_ok=True)

    def watch():
        for line in proc.stderr:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and not TUNNEL_FILE.exists():
                TUNNEL_FILE.write_text(m.group(0))
                print(f"\n{'=' * 70}\n  LINK FOR BOTH ANNOTATORS:  {m.group(0)}\n{'=' * 70}", flush=True)
                print_accounts()
                print("Keep this window open. Stop with Ctrl+C.\n", flush=True)
    threading.Thread(target=watch, daemon=True).start()
    return proc


def cmd_serve(a):
    c = credentials()
    env = dict(os.environ, LABEL_STUDIO_BASE_DATA_DIR=str(LS_DIR),
               LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true",
               LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=str(FRAMES),
               LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK="true",
               # stay local: no usage statistics, no error reports to external services
               # the browser reaches the server through the tunnel's https address: allow it for CSRF
               CSRF_TRUSTED_ORIGINS="https://*.trycloudflare.com",
               COLLECT_ANALYTICS="false", LABEL_STUDIO_COLLECT_ANALYTICS="false",
               SENTRY_DSN="", FRONTEND_SENTRY_DSN="")
    host = "0.0.0.0" if a.share else "127.0.0.1"  # nosec: --share is an explicit choice
    print(f"Label Studio: {URL}  login {c['username']}  password {c['password']}")
    if a.share:
        print("Shared on the network; other annotators open one of:",
              ", ".join(f"http://{ip}:8080" for ip in lan_addresses()) or "(no network address found)")
        print("Give them a sign-up link: python scripts/labelstudio.py invite   (plain HTTP: use only on a trusted network)")
    import signal
    # pkill / closing the terminal must also stop the children, or orphaned servers keep port 8080
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))
    server = tunnel = None
    try:
        server = subprocess.Popen([str(venv_bin("label-studio")), "start", "--internal-host", host, "--port", "8080",
                                   "--no-browser", "--username", c["username"], "--password", c["password"],
                                   "--user-token", c["token"]], env=env)
        tunnel = start_tunnel() if a.tunnel else None
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (tunnel, server):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
        TUNNEL_FILE.unlink(missing_ok=True)


def cmd_invite(a):
    """Organisation sign-up link: whoever opens it creates their own account and sees all projects."""
    url = api("GET", "/api/invite")["invite_url"]
    print("Send this link to the annotator (they choose their own e-mail and password):")
    if TUNNEL_FILE.exists():
        print(f"  {TUNNEL_FILE.read_text().strip()}{url}      <- from any network (tunnel)")
    for ip in lan_addresses():
        print(f"  http://{ip}:8080{url}      <- same network / VPN only")
    print("Requires the server started with `serve --share` or `serve --tunnel`. Revoke all links: POST /api/invite/reset-token")


def cmd_adduser(a):
    """Create one more annotator account (signs up through the organisation invite link, like a person
    would). Its e-mail/password are kept in .labelstudio/credentials.json and printed by `serve`."""
    import http.cookiejar
    import re
    import urllib.parse
    c = credentials()
    email = a.email or f"annotator{len(c.get('annotators', [])) + 2}@example.com"
    if any(u["email"] == email for u in c.get("annotators", [])):
        sys.exit(f"{email} already exists")
    password = secrets.token_urlsafe(9)
    signup = URL + api("GET", "/api/invite")["invite_url"]
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    html = op.open(signup, timeout=60).read().decode()
    token = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', html).group(1)
    form = urllib.parse.urlencode(dict(csrfmiddlewaretoken=token, email=email, password=password)).encode()
    op.open(urllib.request.Request(signup, data=form, headers={"Referer": signup}), timeout=60)
    users = api("GET", "/api/users")
    users = users["results"] if isinstance(users, dict) else users
    if not any(u["email"] == email for u in users):
        sys.exit(f"sign-up of {email} failed")
    c.setdefault("annotators", []).append(dict(email=email, password=password))
    CRED.write_text(json.dumps(c, indent=1))
    print(f"created account  login {email}  password {password}")


def print_accounts():
    c = credentials()
    print("Accounts (each annotator logs in with their own):")
    print(f"  {c['username']:28s} password {c['password']}")
    for u in c.get("annotators", []):
        print(f"  {u['email']:28s} password {u['password']}")


def cmd_select(a):
    rows = read_index()
    by = defaultdict(list)
    for r in rows:
        by[r["clip"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: int(r["frame_idx"]))
    out = []
    for r in by["eval"]:
        out.append(("eval", "eval", r))
    for i, r in enumerate(by["eval_far_oblique"]):
        if i % 2 == 0:
            out.append(("eval_far_oblique", "eval_far_oblique", r))
    fr = by["eval_far"]
    step = round(4.0 * (len(fr) - 1) / float(fr[-1]["time_s"]))  # 4 s in sampled frames (5 fps -> 20)
    for i, r in enumerate(fr):
        if i % step == 0:
            out.append(("eval_far", "eval_far", r))
    rng = np.random.default_rng(0)
    for clip in SETS["train_audit"][0]:
        for i in sorted(rng.choice(len(by[clip]), 3, replace=False)):
            out.append(("train_audit", clip, by[clip][i]))
    SEL.parent.mkdir(exist_ok=True)
    with open(SEL, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "clip", "frame_idx", "time_s", "split", "path"])
        for s, clip, r in out:
            w.writerow([s, clip, r["frame_idx"], r["time_s"], r["split"], r["path"]])
    n = defaultdict(int)
    for s, _, _ in out:
        n[s] += 1
    print(f"wrote {SEL}: " + ", ".join(f"{k} {v}" for k, v in n.items()))


def tracked_boxes(clip):
    by = defaultdict(list)
    with open(ROOT / "data" / "labels" / "tracked" / f"{clip}.csv", newline="") as f:
        for r in csv.DictReader(f):
            by[int(r["frame_idx"])].append(r)
    return by


def cmd_push(a):
    with open(SEL, newline="") as f:
        sel = list(csv.DictReader(f))
    existing = projects()
    for name, (clips, desc) in SETS.items():
        title = f"{name} - {desc}"
        if title in existing:
            print(f"skip: project '{title}' exists (id {existing[title]['id']}); delete it in the UI to re-push")
            continue
        p = api("POST", "/api/projects", dict(title=title, label_config=LABEL_CONFIG, expert_instruction=INSTRUCTION,
                                              show_instruction=True, show_collab_predictions=True,
                                              model_version=MODEL_VERSION))
        for clip in clips:  # local-file access is granted per folder through a local storage entry
            api("POST", "/api/storages/localfiles", dict(project=p["id"], path=str(FRAMES / clip), title=clip,
                                                         use_blob_urls=False))
        tasks, cache = [], {}
        size = {r["clip"]: (int(r["width"]), int(r["height"])) for r in read_index()}
        for r in (r for r in sel if r["set"] == name):
            clip, k = r["clip"], int(r["frame_idx"])
            if clip not in cache:
                cache[clip] = tracked_boxes(clip)
            boxes = cache[clip].get(k, [])
            W, H = size[clip]
            res = []
            for b in boxes:
                x1, y1, x2, y2 = (float(b[c]) for c in ("x1", "y1", "x2", "y2"))
                res.append(dict(id=f"t{b['track_id']}", from_name="label", to_name="image", type="rectanglelabels",
                                original_width=W, original_height=H, image_rotation=0,
                                value=dict(x=100 * x1 / W, y=100 * y1 / H, width=100 * (x2 - x1) / W,
                                           height=100 * (y2 - y1) / H, rotation=0, rectanglelabels=[b["label"]])))
            rel = Path(r["path"]).relative_to("data/frames").as_posix()
            tasks.append(dict(data=dict(image=f"/data/local-files/?d={rel}", clip=clip, frame_idx=k,
                                        time_s=float(r["time_s"]), info=f"{clip}   frame {k}   t = {float(r['time_s']):.1f} s"
                                        f"   ({len(boxes)} boxes from the model)"),
                              predictions=[dict(model_version=MODEL_VERSION, result=res)]))
        api("POST", f"/api/projects/{p['id']}/import", tasks)
        print(f"project '{title}' (id {p['id']}): {len(tasks)} frames, "
              f"{sum(len(t['predictions'][0]['result']) for t in tasks)} model boxes")


def cmd_status(a):
    for title, p in projects().items():
        print(f"{title}: {p.get('num_tasks_with_annotations', '?')} / {p.get('task_number', '?')} frames submitted")


def cmd_pull(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, done = [], []
    for title, p in projects().items():
        name = title.split(" - ")[0]
        if name not in SETS:
            continue
        data = json.loads(api("GET", f"/api/projects/{p['id']}/export?exportType=JSON&download_all_tasks=true", raw=True))
        (OUT / f"{name}_export.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        n_done = 0
        for t in data:
            anns = [x for x in t.get("annotations", []) if not x.get("was_cancelled")]
            if not anns:
                continue
            ann = max(anns, key=lambda x: x.get("updated_at") or x.get("created_at") or "")
            d = t["data"]
            who = ann.get("completed_by")
            who = who.get("email", who.get("id")) if isinstance(who, dict) else who
            done.append(dict(set=name, clip=d["clip"], frame_idx=d["frame_idx"], time_s=d["time_s"], annotator=who))
            n_done += 1
            for r in ann["result"]:
                if r.get("type") != "rectanglelabels":
                    continue
                v, W, H = r["value"], r["original_width"], r["original_height"]
                x1, y1 = v["x"] * W / 100, v["y"] * H / 100
                rows.append(dict(set=name, clip=d["clip"], frame_idx=d["frame_idx"], x1=f"{x1:.1f}", y1=f"{y1:.1f}",
                                 x2=f"{x1 + v['width'] * W / 100:.1f}", y2=f"{y1 + v['height'] * H / 100:.1f}",
                                 label=v["rectanglelabels"][0], region_id=r.get("id", "")))
        print(f"{title}: {n_done} / {len(data)} frames reviewed")
    with open(OUT / "boxes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "clip", "frame_idx", "x1", "y1", "x2", "y2", "label", "region_id"])
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "reviewed_frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "clip", "frame_idx", "time_s", "annotator"])
        w.writeheader()
        w.writerows(done)
    print(f"wrote {OUT / 'boxes.csv'} ({len(rows)} boxes) and reviewed_frames.csv ({len(done)} frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["serve", "invite", "adduser", "select", "push", "pull", "status"])
    ap.add_argument("--email", help="adduser: login of the new account (default annotatorN@example.com)")
    ap.add_argument("--share", action="store_true", help="serve: listen on all network interfaces, not only localhost")
    ap.add_argument("--tunnel", action="store_true", help="serve: public https address via a Cloudflare quick tunnel")
    a = ap.parse_args()
    try:
        dict(serve=cmd_serve, invite=cmd_invite, adduser=cmd_adduser, select=cmd_select, push=cmd_push, pull=cmd_pull, status=cmd_status)[a.command](a)
    except urllib.error.URLError as e:
        sys.exit(f"cannot reach Label Studio at {URL} ({e}); start it first: python scripts/labelstudio.py serve")


if __name__ == "__main__":
    main()
