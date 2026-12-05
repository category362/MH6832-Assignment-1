"""Recompute all outputs from source. First install the locked requirements."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    for args in (["-m","unittest","-v"], ["pilot.py"], ["task1_vi.py"], ["task2_pi.py"],
                 ["task3_mc.py"], ["report_numbers.py"]):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    subprocess.run(["tectonic","report.tex"], cwd=ROOT/"report", check=True,
                   env={**os.environ,"SOURCE_DATE_EPOCH":"1704067200"})
