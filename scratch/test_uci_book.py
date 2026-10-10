import subprocess

p = subprocess.Popen(['python', 'mahix_uci.py'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdin.write('uci\nisready\nposition startpos\ngo movetime 100\nquit\n')
p.stdin.flush()
out, _ = p.communicate(timeout=5)
print("UCI Output snippet:")
for line in out.splitlines():
    if 'OwnBook' in line or 'bestmove' in line or 'uciok' in line or 'Syzygy' in line:
        print(" ", line)
