"""benchall.py VIDEO PARTS FORMATS BLOCKS ROUNDS NAME=PLUGIN:NAMESPACE...: bench.py for every combination, one after the other; the first build is the base"""
import sys, subprocess, json, os
v, parts, fmts, blocks, rounds, *b = sys.argv[1:]; here = os.path.dirname(os.path.abspath(__file__)); base = b[0].split("=")[0]
for part in parts.split(","):
    print("one thread, ms per frame of the base, and how much faster the others are: Super | Analyse | Degrain2 | sum of Super + 4 Analyse + Degrain2" if part == "steps" else "all threads: chain with Degrain3", flush=True)
    for f in fmts.split(","):
        for bl in blocks.split(","):
            r = subprocess.run([sys.executable, here + "/bench.py", v, part, f, bl, rounds, *b], capture_output=True, text=True)
            if r.returncode: print(r.stderr[-1500:]); sys.exit(1)
            j = json.loads(r.stdout.splitlines()[-1]); m = j["ms"]
            if part == "steps": m = {k: x + [x[0] + 4 * x[1] + x[2]] for k, x in m.items()}
            print(f"{f:10}{bl:6}{base} " + " ".join(f"{x:7.3f}" for x in m[base]) + "".join(f" | {k} " + " ".join(f"{100 * y / x - 100:+6.1f}" for x, y in zip(m[k], m[base])) for k in m if k != base), "" if len(set(j["pics"].values())) < 2 else "| pictures differ", flush=True)
