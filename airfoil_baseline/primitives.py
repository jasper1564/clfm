"""CST geometry and compact NumPy MLP used by the standalone baseline."""
from __future__ import annotations

import math

import numpy as np


def cst_basis(x):
    x = np.asarray(x)
    return np.column_stack([np.sqrt(x)*(1-x)*math.comb(7, i)*x**i*(1-x)**(7-i)
                            for i in range(8)])


def geometry(a, x):
    b = cst_basis(x)
    return b@a[:8]+x*a[16], b@a[8:16]+x*a[17]


def thickness_matrix(x):
    b = cst_basis(x)
    return np.column_stack([b, -b, x, -x])


class Network:
    def __init__(self, din, dout, rng, hidden=96):
        dims = [din, hidden, hidden, dout]
        self.w = [rng.normal(0, np.sqrt(2/dims[i]), (dims[i], dims[i+1]))
                  for i in range(3)]
        self.b = [np.zeros(dims[i+1]) for i in range(3)]
        self.mw = [np.zeros_like(x) for x in self.w]
        self.vw = [np.zeros_like(x) for x in self.w]
        self.mb = [np.zeros_like(x) for x in self.b]
        self.vb = [np.zeros_like(x) for x in self.b]
        self.step = 0

    def forward(self, x, cache=False):
        h1 = np.tanh(x@self.w[0]+self.b[0])
        h2 = np.tanh(h1@self.w[1]+self.b[1])
        y = h2@self.w[2]+self.b[2]
        return (y, (x, h1, h2)) if cache else y

    def update(self, x, target, lr):
        pred, (x, h1, h2) = self.forward(x, True)
        dy = 2*(pred-target)/len(x)
        gw2, gb2 = h2.T@dy, dy.sum(axis=0)
        dh2 = (dy@self.w[2].T)*(1-h2*h2)
        gw1, gb1 = h1.T@dh2, dh2.sum(axis=0)
        dh1 = (dh2@self.w[1].T)*(1-h1*h1)
        gw0, gb0 = x.T@dh1, dh1.sum(axis=0)
        self.step += 1
        gradients = [(self.w[i], gw, self.mw[i], self.vw[i])
                     for i, gw in enumerate((gw0, gw1, gw2))]
        gradients += [(self.b[i], gb, self.mb[i], self.vb[i])
                      for i, gb in enumerate((gb0, gb1, gb2))]
        for p, g, m, v in gradients:
            np.clip(g, -5, 5, out=g)
            m[:] = .9*m+.1*g
            v[:] = .999*v+.001*g*g
            p -= lr*(m/(1-.9**self.step))/(np.sqrt(v/(1-.999**self.step))+1e-8)
        return float(np.mean((pred-target)**2))
