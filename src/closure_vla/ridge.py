import torch

class RidgeStats:
    """Accumulate sufficient statistics without storing dataset-wide Q/K/V."""
    def __init__(self,x_width,y_width,device):
        self.n=0
        self.x=torch.zeros(x_width,device=device)
        self.y=torch.zeros(y_width,device=device)
        self.xx=torch.zeros(x_width,x_width,device=device)
        self.xy=torch.zeros(x_width,y_width,device=device)

    def add(self,x,y):
        x=x.reshape(-1,x.shape[-1]).float()
        y=y.reshape(-1,y.shape[-1]).float()
        self.n+=len(x)
        self.x+=x.sum(0)
        self.y+=y.sum(0)
        self.xx.addmm_(x.T,x)
        self.xy.addmm_(x.T,y)

    def solve(self,alpha,dtype):
        xm,ym=self.x/self.n,self.y/self.n
        gram=self.xx-self.n*xm[:,None]*xm
        scale=(gram.diagonal()/self.n).clamp_min(1e-8).sqrt()
        gram=gram/(scale[:,None]*scale[None,:])
        gram.diagonal().add_(alpha*self.n)
        rhs=(self.xy-self.n*xm[:,None]*ym)/scale[:,None]
        w=torch.linalg.solve(gram,rhs)/scale[:,None]
        return w.to(dtype),(ym-xm@w).to(dtype)

