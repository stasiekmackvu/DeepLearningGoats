import torch
from torch import Tensor

def sample(mus, log_vars) -> Tensor:
    epsilon = torch.randn_like(mus)
    return mus + torch.exp(0.5 * log_vars) * epsilon

def kl(mu, logvar, mu_p=None, L_p=None):
    if mu_p is None and L_p is None:
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

    d = mu.size(1)
    var_q = logvar.exp()
    log_det_q = logvar.sum(dim=1)
    log_det_p = 2.0 * torch.log(torch.diagonal(L_p)).sum()

    Sigma_p_inv_diag = torch.cholesky_inverse(L_p).diagonal()# diagonal of Sigma_p^{-1} from Cholesky factor L_p
    trace_term = (var_q * Sigma_p_inv_diag).sum(dim=1)
    diff = (mu - mu_p).T  # (d, B)
    sol = torch.linalg.solve_triangular(L_p, diff, upper=False)
    quad_term = sol.pow(2).sum(dim=0)

    return 0.5 * (log_det_p - log_det_q - d + trace_term + quad_term)

mus = torch.zeros(10, 20)
log_vars = torch.zeros(10, 20)
