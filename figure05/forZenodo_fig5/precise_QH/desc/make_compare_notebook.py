"""Generate compare_island_width_<case>.ipynb from compare_island_width_E1_B5.6.ipynb,
changing only the parameter cell (resonance, Bcrit, firm3d data, plot limits)."""
import json, sys

CASES = {
    "E1_B5.6_q6": dict(pp=-1, qq=6, Bcrit=5.6, offset=-0.005, Omega_ylim=(0, 0.5),
                       npz="E1_B5.6_target_q5q6.npz", desc="E1.0 x 3.5 MeV, Bcrit = 5.6 T, s in [0.12, 0.22]"),
    "E1_B5.6_q4": dict(pp=-1, qq=4, Bcrit=5.6, offset=0.0, Omega_ylim=(0, 0.5),
                       npz="E1_B5.6_target_q4.npz", desc="E1.0 x 3.5 MeV, Bcrit = 5.6 T, s in [0.08, 0.13]"),
    "E1_B6.2_q0": dict(pp=0, qq=1, Bcrit=6.2, offset=0.0, Omega_ylim=(-0.3, 0.3),
                       npz="E1_B6.2_target_q0.npz", desc="E1.0 x 3.5 MeV, Bcrit = 6.2 T, s in [0.17, 0.26]"),
}

def make(case, c=None):
    c = c or CASES[case]
    E = c.get("E", 1.0)
    nb = json.load(open("compare_island_width_E1_B5.6.ipynb"))
    for cell in nb["cells"]:
        cell["outputs"] = []; cell["execution_count"] = None
        src = "".join(cell["source"])
        if cell["id"] == "eb2b447d":
            src = f'''Ekin_frac = {E:g}
s_min = 0.0
s_max = 1.0
# |B| ~ B(theta + 4 zeta) (dominant Boozer mode m=1, n=-4) -> QH helicity N=1 in TrappedResonance.
# With N=1 DESC's Omega has the opposite sign to firm3d's iota_b, so the resonance is labelled -p/q.
helicity_N = 1
pp = {c["pp"]}
qq = {c["qq"]}
num_rho = 30
knots_per_transit = 40
num_quad = 20
num_transit = 6
num_well = 1
num_eta = {c.get('num_eta', 30)}
q_max = {max(10, c['qq'])}  # TrappedResonance considers p/q up to q_max (default 10)

# firm3d trapped Poincare map output
# (examples/trapped_map/island_search/run_map.py, {c["desc"]})
firm3d_npz = "/pscratch/sd/j/jlabbate/codes/firm3d_revisions/firm3d/examples/trapped_map/island_search/out/{c["npz"]}"

Bcrit = {c["Bcrit"]} # T
desc_out = f"desc_E{{Ekin_frac:g}}_Bcrit_{{Bcrit}}_p{{pp}}q{{qq}}.npz"
offset = {c["offset"]}  # shift of the DESC band in s for visual width comparison (centre offset is a separate issue)
Omega_ylim = {c["Omega_ylim"]}

# rho grid matches TrappedResonance's internal np.linspace(0, 1, num_rho + 1)[1:]
rhos = np.linspace(0, 1, num_rho + 1)[1:]
s_prof = rhos**2'''
        elif cell["id"] == "0f879bbf":
            src = src.replace("KE_frac=Ekin_frac,", "KE_frac=Ekin_frac, q_max=q_max,")
        elif cell["id"] == "9b45c50b":
            src = src.replace("plt.ylim(0, 0.5)", "plt.ylim(*Omega_ylim)\nplt.axhline(-pp/qq, color='gray', lw=0.5)")
        elif cell["id"] == "651539d1":
            src = '''s_poinc = fd['s_all']
etas_poinc = [np.mod(e, 2*np.pi) for e in fd['etas_all']]
sel = (p_arr == pp) & (q_arr == qq)
middle = s_res[sel][0] + offset
width = Delta_s[sel][0]

fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (lo, hi) in zip(axs, [(min(x.min() for x in s_poinc), max(x.max() for x in s_poinc)),
                              (middle - 1.5*width, middle + 1.5*width)]):
    for i in range(len(s_poinc)):
        ax.scatter(etas_poinc[i], s_poinc[i], s=0.1)
    for y in (middle - 0.5*width, middle, middle + 0.5*width):
        ax.axhline(y, color='k', linestyle='--')
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r'$\\eta$')
    ax.set_ylabel('$s$')
axs[0].set_title(f'firm3d Poincare, DESC {-pp}/{qq} band (offset {offset:+g})')
axs[1].set_title(f'zoom: DESC $\\\\Delta s$ = {width:.4f}')
plt.tight_layout()
plt.show()'''
        cell["source"] = src.splitlines(keepends=True)
    out = f"compare_island_width_{case}.ipynb"
    json.dump(nb, open(out, "w"), indent=1)
    print(out)

if __name__ == "__main__":
    # usage: python make_compare_notebook.py PRESET [PRESET ...]
    #    or: python make_compare_notebook.py --new NAME E BCRIT PP QQ NPZ "DESCRIPTION" [OFFSET] [YLO YHI] [NUM_ETA]
    a = sys.argv[1:]
    if a and a[0] == "--new":
        name, E, B, pp, qq, npz, desc = a[1:8]
        off = float(a[8]) if len(a) > 8 else 0.0
        yl = (float(a[9]), float(a[10])) if len(a) > 10 else (-0.3, 0.3)
        ne = int(a[11]) if len(a) > 11 else 30
        make(name, dict(E=float(E), Bcrit=float(B), pp=int(pp), qq=int(qq), npz=npz,
                        desc=desc, offset=off, Omega_ylim=yl, num_eta=ne))
    else:
        for case in a or CASES:
            make(case)
