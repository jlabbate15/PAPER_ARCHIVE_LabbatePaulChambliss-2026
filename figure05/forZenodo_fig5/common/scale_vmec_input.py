# Rescaling of the precise QA / QH VMEC equilibria to ARIES-CS size and field strength.
#
# Archived 2026-11-28 as provided by the author: this is the code the precise QA and QH
# equilibria were most likely scaled with. The code below is unchanged. Notes from
# checking it against the archived equilibria (see check_scaling.py and
# check_scaling_output.txt; this script itself could not be run, since no VMEC build
# was available):
#   * Field: the archived equilibria have sqrt<B^2> (VMEC volavgB) = Bt = 5.8646 T
#     to 5 digits. This matches the phiedge rescaling below.
#   * Length: the archived equilibria have minor radius a = 1.70442 m (the ARIES-CS
#     minor radius), with V = 586.4 m^3 (QA) and 781.9 m^3 (QH), not V = Vt = 444.39 m^3.
#     So the run that produced them matched the minor radius, i.e. used
#         dofs *= a_t / vmec.wout.Aminor_p,  phic *= (a_t / Aminor_p)**2 * (Bt/Bc),
#     with a_t = 1.70442 m, instead of the volume factor (Vt/Vc)**(1/3) used here.
#   * np.savefile does not exist in numpy, so the last line raises an error. The
#     rescaled wout is the file written by the second vmec.run().
import numpy as np
from simsopt.mhd.vmec import Vmec
def scale_vmec_input(fn): # only works with VMEC input, I think, not with VMEC output
    vmec = Vmec(fn)
    vmec.run()
    # Rescale equilibrium
    Vt = 444.385920765916
    Bt = 5.86461234641553
    Vc = vmec.wout.volume_p
    Bc = vmec.wout.volavgB
    phic = vmec.wout.phi[-1]
    boundary = vmec._boundary

    dofs = boundary.get_dofs()
    dofs *= (Vt/Vc)**(1/3)

    boundary.set_dofs(dofs)
    phic *= (Vt/Vc)**(2/3) * (Bt/Bc)
    vmec.phiedge = phic # ?
    vmec.run()
    np.savefile('rescaled_'+fn,vmec)
    # nfp = equil.wout.nfp
