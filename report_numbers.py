"""Make report annotations from the same JSON records as the figures."""
import json
from market import RESULTS, START, L, NAMES

def read(name):
    return json.loads((RESULTS/(name+".json")).read_text())

def main():
    vi, pi, mc = map(read, ("vi","pi","mc"))
    nums = dict(Sweeps=len(vi["trace"])-1, ViValue=f'{vi["values"][START-L]:.9f}',
                ViAction=NAMES[vi["policy"][START-L]],
                MaxDiff=f'{pi["max_error"]/1e-9:.3f}', TestSize=f'{mc["tests"]["ES"]["n"]:,}')
    for tag,key in (("ES","ES"),("Small","eps05"),("Large","eps20")):
        snaps=mc["runs"][key]["snapshots"]
        nums[tag+"Choices"] = r"$"+NAMES[snaps[0]["policy"][START-L]]+r"\to "+NAMES[snaps[-1]["policy"][START-L]]+"$"
        nums[tag+"Gap"] = f'{snaps[-1]["gap"]:.3f}'
    (RESULTS/"numbers.tex").write_text("".join("\\newcommand{\\"+k+"}{"+str(v)+"}\n" for k,v in nums.items()))

if __name__ == "__main__":
    main()
