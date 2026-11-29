"""Build compare_island_width_QA_E<E>_B<Bcrit>_q<q>.ipynb from compare_island_width_QA_E1_B6.2_q4.ipynb.
Same workflow; only the case parameters change.  firm3d p/q <-> DESC -p/q (opposite Omega sign).
usage: python make_qa_notebook_param.py --B 5.6 --p 1 --q 2 --smin 0.3 --smax 0.5 [--E 1]"""
import argparse, json

a = argparse.ArgumentParser()
a.add_argument("--B", type=float, required=True)
a.add_argument("--p", type=int, required=True, help="firm3d p (DESC uses -p)")
a.add_argument("--q", type=int, required=True)
a.add_argument("--smin", type=float, required=True)
a.add_argument("--smax", type=float, required=True)
a.add_argument("--E", type=float, default=1.0)
a.add_argument("--load_desc", action="store_true",
               help="skip the DESC build/compute cells and load the DESC npz saved by an earlier run of this notebook")
a.add_argument("--firm3d", default=None, help="firm3d npz file name in island_search/out (default: the s-zoom run name)")
args = a.parse_args()

num_eta = 30
assert num_eta > 2 * args.q, "num_eta must exceed 2*q (aliasing)"
q_max = max(10, args.q)

src = "compare_island_width_QA_E1_B6.2_q4.ipynb"
name = f"QA_E{args.E:g}_B{args.B:g}_q{args.q}"
firm3d_name = args.firm3d or f"QA_E{args.E:g}_B{args.B:g}_scan_s{args.smin:g}-{args.smax:g}.npz"
seed_txt = ("full-radius run, s in (0, 1]" if args.firm3d else f"seeded s in [{args.smin:g}, {args.smax:g}]") + ", eta in {0, pi}"
nb = json.load(open(src))
cells = {c.get("id"): c for c in nb["cells"]}

def sub(cid, pairs):
    c = cells[cid]
    s = "".join(c["source"])
    for x, y in pairs:
        assert x in s, (cid, x)
        s = s.replace(x, y)
    c["source"] = s.splitlines(keepends=True)

sub("eb2b447d", [
    ("Ekin_frac = 1.0\n", f"Ekin_frac = {args.E}\n"),
    ("pp = -1   # DESC Omega has the opposite sign to firm3d's: firm3d 1/4 <-> DESC -1/4",
     f"pp = {-args.p}   # DESC Omega has the opposite sign to firm3d's: firm3d {args.p}/{args.q} <-> DESC {-args.p}/{args.q}"),
    ("qq = 4\n", f"qq = {args.q}\n"),
    ("q_max = 10\n", f"q_max = {q_max}   # must be >= qq\n"),
    ("seeded s in [0.4, 0.6]", seed_txt),
    ("QA_E1_B6.2_scan_s0.4-0.6.npz", firm3d_name),
    ("Bcrit = 6.2 # T", f"Bcrit = {args.B:g} # T"),
    ("s_lim = (0.4, 0.6)", f"s_lim = ({args.smin:g}, {args.smax:g})"),
])
sub("9b45c50b", [("plt.ylim(0, 0.5)", "plt.ylim(0, 2.5*abs(pp)/qq)")])
# the q4 notebook has a hand-tuned DESC band shift in the eta=0 plot; reset it for a new case
sub("2cf8f3ac", [("offset=-0.114\n", "offset = 0.0\n")])

if args.load_desc:
    for cid in ("0f879bbf", "f8195828", "6a76ac2a"):
        cells[cid]["source"] = ["# DESC already computed: results are loaded from desc_out in the next cell (--load_desc)"]
    sub("d6b2e93f", [("np.savez(desc_out, val=val)\n", "")])

for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
out = f"compare_island_width_{name}.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print(out)
