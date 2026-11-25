"""SIGReg (the learner's own Epps-Pulley version; was jepa/my_sigreg.py, wrapped by brain.sigreg).
z (B, D), dirs (D, M) random unit directions -> scalar, 0 when z looks like an isotropic Gaussian."""
import torch

t_knots = torch.linspace(0.2,4,17)
trap = torch.full((17,),float(t_knots[1]-t_knots[0]))
trap[[0,-1]] /= 2
gauss_cf = torch.exp(-t_knots**2/2)
weight = gauss_cf * trap

# z has shape (B,D)
# dir has shape (D,M)
def sigreg(z, dirs):
	dirs = dirs.to(z.device)  # (was brain.sigreg's wrapper)
	t, cf, w = t_knots.to(z.device), gauss_cf.to(z.device), weight.to(z.device)  # constants follow z (cpu or mps)
	h = z @ dirs # (B,M)
	th = h[:,:,None] * t # (B,M,17)
	real = torch.cos(th).mean(dim=0)
	imag = torch.sin(th).mean(dim=0)
	err = (real-cf)**2 + imag**2
	return 2 * (err * w).sum(dim=1).mean()
