import torch
import torch.nn as nn
import torch.nn.functional as F

class FFunc:
    def __init__(self):
        self.eps = 1e-8
    def __call__(self, u):
        pass
    def prime(self, u):
        pass
    def star_prime(self, v):
        pass
    def star(self, v):
        pass

class AlphaFunc(FFunc):
    def __init__(self, alpha):
        super().__init__()
        assert alpha > 0
        self.alpha = alpha

    def __call__(self, u):
        if self.alpha == 1:
            return u*torch.log(u+self.eps) - (u - 1.)
        else:
            num = u**self.alpha - 1. - self.alpha*(u - 1.)
            return num / (self.alpha*(self.alpha - 1.))

    def prime(self, u):
        if self.alpha == 1:
            return torch.log(u+self.eps)
        else:
            # u+self.eps is to avoid 0^(-something): this would yield error
            return ((u+self.eps)**(self.alpha-1.) - 1.) / (self.alpha - 1. + self.eps)

    def star_prime(self, v):
        if self.alpha > 0 and self.alpha < 1:
            return (1. + (self.alpha-1.)*v)**(1./(self.alpha-1.+self.eps))
        elif self.alpha == 1:
            return torch.exp(v)
        else:
            tmp = 1. + (self.alpha-1.)*v
            return torch.clamp(tmp, min=0.0)**(1./(self.alpha-1.+self.eps))

    def star(self, v):
        if self.alpha > 0 and self.alpha < 1:
            tmp = 1. + (self.alpha-1.)*v
            num = tmp**(self.alpha/(self.alpha-1.)) - 1.
            return num/self.alpha
        elif self.alpha == 1:
            return torch.exp(v)
        else:
            tmp = torch.clamp(1. + (self.alpha-1.)*v, min=0.0)
            num = tmp**(self.alpha/(self.alpha-1.)) - 1.
            return num/self.alpha
            

class SoftArgmaxGeneral(nn.Module):
    def __init__(self, num_classes, f_func, num_iter=20, prior=None):
        super().__init__()
        self.num_classes = num_classes
        self.f_func = f_func
        self.num_iter = num_iter
        self.q_prior = prior if prior is not None else 1. / num_classes # TODO: how to deal with it?

    def forward(self, theta, q=None):
        # theta: (batch, classes), i.e. logits
        batch_size = theta.shape[0]
        device = theta.device
        theta_max, max_idx = theta.max(dim=-1) # (B,)

        if q is None:
            q = torch.tensor([[self.q_prior]*self.num_classes]*batch_size, device=device) # (B, classes)
        
        b_idx = torch.arange(batch_size)
        q_star = q[b_idx, max_idx] # (B,)
        tau_min = theta_max - self.f_func.prime(1./(q_star+1e-8))
        tau_max = theta_max - self.f_func.prime(1./(q.sum(dim=-1)+1e-8))

        #<
        f_prime_0 = self.f_func.prime(torch.tensor(0., device=device))
        #>
        
        # Bisection loop with q scaling
        for _ in range(self.num_iter):
            tau = (tau_min + tau_max) / 2 # (B,)
            v = theta - tau.unsqueeze(-1) # (B, cls)
            #<
            v = torch.maximum(v, f_prime_0) # (B, cls)
            #>
            p = q * self.f_func.star_prime(v) # (B, cls)

            sum_p = p.sum(dim=-1) # (B,)
            phi = sum_p - 1.0 # (B,)
            
            mask = phi < 0
            tau_max = torch.where(mask, tau, tau_max)  # (B,)
            tau_min = torch.where(~mask, tau, tau_min) # (B,)
        
        final_tau = (tau_min + tau_max) / 2
        v = theta - final_tau.unsqueeze(-1) # (B, cls)
        v = torch.maximum(v, f_prime_0) # (B, cls)
        p = q * self.f_func.star_prime(v) # (B, cls)

        return p, final_tau


class DivergenceLoss(torch.autograd.Function):
    num_classes = 1
    softargmax = None
    q_prior = 1.

    @staticmethod
    def forward(ctx, theta, targets, q=None): #, q=None):
        # theta: logits, targets: labels
        batch_size = targets.shape[0]

        if q is None:
            q = torch.tensor([[DivergenceLoss.q_prior]*DivergenceLoss.num_classes]*batch_size, device=theta.device) # (B, classes)

        y = F.one_hot(targets, num_classes=theta.shape[-1])
        device = theta.device

        p, tau = DivergenceLoss.softargmax(theta, q) # p: probabilities (B, cls), t: (B,)

        f_func = DivergenceLoss.softargmax.f_func
        
        # Compute softmax_f with q scaling
        f_prime_0 = f_func.prime(torch.tensor(0., device=device)) # (,)
        v = theta - tau.unsqueeze(-1)
        v = torch.maximum(v, f_prime_0) # (B, cls)
        softmax_f = tau + (q * f_func.star(v)).sum(dim=-1) # (B,)
        
        # Compute D_f(y, q=1/n_classes)
        u = y / (q+1e-8) # (B, cls)
        D_f = (f_func(u) * q).sum(dim=-1) # (B,)
        
        loss = softmax_f + D_f - (theta * y).sum(dim=-1) # (B,) # D_f can be pretty huge: around 100

        # Save for backward pass
        ctx.save_for_backward(p, targets)

        return loss.mean()

    @staticmethod
    def backward(ctx, grad_output):
        softmax, targets = ctx.saved_tensors # (B, classes), (B,)
        batch_size = targets.shape[0]

        # Compute gradient of the loss w.r.t. logits
        grad_logits = softmax.clone()
        grad_logits[range(batch_size), targets] -= 1  # Apply ∂L/∂z_i = softmax_i - 1 for correct class
        grad_logits /= batch_size  # Normalize by batch size
        grad_logits *= grad_output  # Chain rule

        return grad_logits, None, None  # None for targets, as they are not differentiable


class DivergenceLossWrapper:
    def __init__(self, num_classes, f_name='AlphaFunc', f_params={'alpha': 1.5}, num_iter=20, q_prior=None):
        self.diverg_loss = DivergenceLoss

        f_func = eval(f_name)(**f_params)
        self.diverg_loss.num_classes = num_classes
        self.diverg_loss.q_prior = q_prior if q_prior is not None else 1.0 #/ num_classes
        self.diverg_loss.softargmax = SoftArgmaxGeneral(num_classes, f_func, num_iter, prior=1.) #, prior=(1./num_classes))

    def __call__(self, theta, y, q=None):
        loss = self.diverg_loss.apply(theta, y, q)
        return loss


if __name__ == '__main__':
    alpha = 1.5
    num_iter = 20
    theta = torch.tensor([[6., 5., 8.], [-2.,-4.,-3.5]], requires_grad=True)
    num_classes = theta.shape[1]
    y = torch.tensor([2, 2])

    diverg_loss = DivergenceLossWrapper(
            num_classes,
            f_name='AlphaFunc',
            f_params={'alpha':alpha},
            num_iter=num_iter) #, q_prior=1)
    loss_val = diverg_loss(theta, y)
    print(loss_val)
    loss_val.backward()
    print(f'grads: {theta.grad}')

    theta = torch.tensor([[6., 5., 8.], [-2.,-4.,-3.5]], requires_grad=True)
    ce = nn.CrossEntropyLoss()
    ce_val = ce(theta, y)
    print(ce_val)
    ce_val.backward()
    print(f'grads: {theta.grad}')


