"""Curve and objective evaluation, exact quadratic RMS separation and hinge quadrature."""
from __future__ import annotations
import numpy as np
from .data import DataModel

PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
GRAM = np.array([[1., 1/2, 1/3], [1/2, 1/3, 1/4], [1/3, 1/4, 1/5]], dtype=float)
# Constraint A @ theta >= margin. theta is flat: [a1,b1,c1,a2,b2,c2,a3,b3,c3,a4,b4,c4].
ENDPOINT_A = np.zeros((6, 12), dtype=float)
ENDPOINT_A[0, 4:6] = 1.0            # T2 F(1)-F(0) = b2+c2 > 0
ENDPOINT_A[1, 10:12] = -1.0         # T4 F(0)-F(1) = -(b4+c4) > 0
ENDPOINT_A[2, 3:6] = 1.0            # T2 F(1) - T4 F(1) > 0
ENDPOINT_A[2, 9:12] = -1.0
ENDPOINT_A[3, 0:3] = 1.0           # T1 F(1) - T4 F(1)
ENDPOINT_A[3, 9:12] = -1.0
ENDPOINT_A[4, 0:3] = 1.0           # T1 F(1) - T3 F(1)
ENDPOINT_A[4, 6:9] = -1.0
ENDPOINT_A[5, 7:9] = -1.0          # T3 F(0) - F(1)


def endpoint_matrix(size: int) -> np.ndarray:
    if size == 3:
        return ENDPOINT_A
    if size != 4:
        raise ValueError("Expected quadratic or cubic coefficients")
    matrix = np.zeros((6, 16))
    for tone in range(4):
        matrix[:, tone*4:tone*4+3] = ENDPOINT_A[:, tone*3:tone*3+3]
        matrix[:, tone*4+3] = ENDPOINT_A[:, tone*3+1]
    return matrix


def constraint_margins(min_gap: float) -> np.ndarray:
    return np.array([min_gap] * 6)


def basis_matrix(t: np.ndarray, size: int = 3) -> np.ndarray:
    return np.stack([t**i for i in range(size)], axis=-1)


def curves(theta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return (4,T) speaker-relative semitone trajectories."""
    v = np.asarray(theta, dtype=float).reshape(4, -1)
    return v @ basis_matrix(t, v.shape[1]).T


def pairwise_rms(theta: np.ndarray) -> np.ndarray:
    """Exact sqrt(integral_0^1 [Fi(t)-Fj(t)]^2 dt) for all six pairs."""
    v = np.asarray(theta, dtype=float).reshape(4, -1)
    d = np.array([v[i]-v[j] for i,j in PAIRS])
    return np.sqrt(np.maximum(np.einsum("pi,ij,pj->p",d,1/(1+np.add.outer(np.arange(v.shape[1]),np.arange(v.shape[1]))),d),0.0))


def trapezoid_weights(n: int) -> np.ndarray:
    if n < 3:
        raise ValueError("integration_points must be at least 3")
    w = np.full(n, 1/(n-1))
    w[0] *= .5
    w[-1] *= .5
    return w


def covariance_inverse(model: DataModel, ridge: float) -> np.ndarray:
    if ridge < 0:
        raise ValueError("covariance_ridge must be >= 0")
    ret=[]
    for cov, sd in zip(model.covariances,model.stds):
        corr = cov / np.outer(sd, sd)
        reg = cov + ridge*np.diag(sd*sd) + 1e-9*np.eye(len(sd))
        ret.append(np.linalg.pinv(reg, hermitian=True))
    return np.asarray(ret)


class ToneObjective:
    def __init__(self, model: DataModel, settings: dict):
        self.model = model
        self.cfg = settings
        self.t = np.linspace(0,1,int(settings["integration_points"]))
        self.size = model.means.shape[1]
        self.gram = 1/(1+np.add.outer(np.arange(self.size),np.arange(self.size)))
        self.basis = basis_matrix(self.t, self.size)
        self.weights = trapezoid_weights(len(self.t))
        self.threshold = float(settings["f0_threshold_st"])
        self.hinge_power = int(settings["hinge_power"])
        if self.hinge_power not in (1, 2):
            raise ValueError("objective.hinge_power must be 1 or 2")
        self.alpha = float(settings["minimum_pair_weight"])
        if not 0<=self.alpha<=1:
            raise ValueError("objective.minimum_pair_weight must be [0,1]")
        self.w_sep = float(settings["separation_weight"])
        self.w_hinge = float(settings["hinge_weight"])
        self.w_b = float(settings.get("b_weight", 0.0))
        self.w_c = float(settings.get("c_weight", 0.0))
        if self.w_b < 0 or self.w_c < 0:
            raise ValueError("objective.b_weight and objective.c_weight must be nonnegative")
        self.nat = settings.get("naturalness",{})
        self.use_nat = bool(self.nat.get("enabled",False))
        self.nat_weight = float(self.nat.get("weight",0.0)) if self.use_nat else 0.0
        self.inv_cov = covariance_inverse(model,float(self.nat.get("covariance_ridge",0.05)))
        self.pair_i = np.array([i for i,j in PAIRS], dtype=int)
        self.pair_j = np.array([j for i,j in PAIRS], dtype=int)

    def scores(self, theta: np.ndarray) -> dict:
        v = np.asarray(theta,dtype=float).reshape(4,-1)
        d = v[self.pair_i]-v[self.pair_j]
        rms = np.sqrt(np.maximum(np.einsum('pi,ij,pj->p',d,self.gram,d),0))
        diff = d @ self.basis.T
        excess = np.maximum(np.abs(diff)-self.threshold,0)
        hinges = (excess**self.hinge_power)@self.weights
        fraction_over = (np.abs(diff)>self.threshold)@self.weights
        if self.use_nat:
            shift=v-self.model.means
            nat_values=np.einsum('ki,kij,kj->k',shift,self.inv_cov,shift)
            nat=float(np.mean(nat_values))
        else:
            nat=0.0
        separation=self.alpha*float(np.min(rms))+(1-self.alpha)*float(np.mean(rms))
        hinge=float(np.mean(hinges))
        b_reward=float(np.mean((v[:,1]-self.model.means[:,1])/self.model.stds[:,1]))
        c_reward=float(np.mean((v[:,2]-self.model.means[:,2])/self.model.stds[:,2]))
        score=self.w_sep*separation-self.w_hinge*hinge-self.nat_weight*nat+self.w_b*b_reward+self.w_c*c_reward
        return dict(score=float(score),separation=float(separation),worst_rms=float(min(rms)),
                    mean_rms=float(np.mean(rms)),hinge=float(hinge),
                    naturalness=float(nat),b_reward=b_reward,c_reward=c_reward,mean_time_above=float(np.mean(fraction_over)),
                    distances=rms,hinge_by_pair=hinges,time_over_by_pair=fraction_over,
                    differences=diff)

    def value(self, theta: np.ndarray) -> float:
        return self.scores(theta)['score']

    def torch_score(self, theta):
        """Differentiable objective for Adam; same terms as numpy implementation."""
        import torch
        mat=theta.reshape(4,self.size)
        gram=torch.as_tensor(self.gram,dtype=theta.dtype,device=theta.device)
        i=torch.as_tensor(self.pair_i,dtype=torch.long,device=theta.device)
        j=torch.as_tensor(self.pair_j,dtype=torch.long,device=theta.device)
        diff_coef=mat[i]-mat[j]
        distances=torch.sqrt(torch.clamp(torch.einsum('pi,ij,pj->p',diff_coef,gram,diff_coef),min=1e-14))
        basis=torch.as_tensor(self.basis,dtype=theta.dtype,device=theta.device)
        weights=torch.as_tensor(self.weights,dtype=theta.dtype,device=theta.device)
        exceed=torch.relu(torch.abs(diff_coef@basis.T)-self.threshold)
        hinge=torch.mean((exceed**self.hinge_power)@weights)
        separation=self.alpha*torch.min(distances)+(1-self.alpha)*torch.mean(distances)
        if self.use_nat:
            mu=torch.as_tensor(self.model.means,dtype=theta.dtype,device=theta.device)
            inv=torch.as_tensor(self.inv_cov,dtype=theta.dtype,device=theta.device)
            dx=mat-mu
            nat=torch.mean(torch.einsum('ki,kij,kj->k',dx,inv,dx))
        else:
            nat=theta.sum()*0
        mu=torch.as_tensor(self.model.means,dtype=theta.dtype,device=theta.device)
        sd=torch.as_tensor(self.model.stds,dtype=theta.dtype,device=theta.device)
        b_reward=torch.mean((mat[:,1]-mu[:,1])/sd[:,1])
        c_reward=torch.mean((mat[:,2]-mu[:,2])/sd[:,2])
        return self.w_sep*separation-self.w_hinge*hinge-self.nat_weight*nat+self.w_b*b_reward+self.w_c*c_reward


def endpoint_values(theta: np.ndarray) -> np.ndarray:
    v = np.asarray(theta).reshape(4, -1)
    return endpoint_matrix(v.shape[1]) @ v.reshape(-1)


def tone3_minimum_time(theta, minimum=0.0, maximum=1.0):
    v = np.asarray(theta).reshape(4, -1)[2]
    derivative = np.arange(1, len(v)) * v[1:]
    roots = np.polynomial.polynomial.polyroots(derivative)
    for root in roots:
        if abs(root.imag) < 1e-9 and 0 < root.real < 1 and minimum <= root.real < maximum:
            t = float(root.real)
            if sum(i*(i-1)*v[i]*t**(i-2) for i in range(2, len(v))) > 1e-8:
                return t
    return None


def constraints_satisfied(theta: np.ndarray, min_gap: float, minimum=0.4, maximum=0.8) -> bool:
    v = np.asarray(theta).reshape(4, -1)
    return bool(np.all(endpoint_values(theta)>=constraint_margins(min_gap)-1e-8)
                and 0.9*abs(v[2,2])-abs(v[0,2]) >= 1e-6-1e-8
                and 1.2*abs(v[0,0])-abs(v[0].sum()) >= 1e-6-1e-8
                and tone3_minimum_time(v, minimum, maximum) is not None)
