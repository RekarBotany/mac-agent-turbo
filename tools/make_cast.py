import json, os, subprocess, sys, time
out = sys.argv[1]
p = subprocess.Popen([sys.executable, "-I", "-u", sys.argv[2]], stdout=subprocess.PIPE, bufsize=0)
events = []; t0 = time.time()
while True:
    chunk = os.read(p.stdout.fileno(), 4096)
    if not chunk: break
    events.append([round(time.time() - t0, 4), "o", chunk.decode("utf-8", "replace").replace("\n", "\r\n")])
p.wait()
with open(out, "w") as f:
    f.write(json.dumps({"version": 2, "width": 110, "height": 32, "timestamp": int(t0), "env": {"SHELL": "/bin/zsh", "TERM": "xterm-256color"}}) + "\n")
    for e in events: f.write(json.dumps(e) + "\n")
print(len(events), "events,", events[-1][0] if events else 0, "s")
