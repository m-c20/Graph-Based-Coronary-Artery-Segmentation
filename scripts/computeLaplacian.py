from scipy.sparse import coo_matrix, diags
import numpy as np
from getKernel import get_kernel
def compute_laplacian(I,sigma,k,shape):
	h, w = I.shape
	n = h*w
	dy, dx = get_kernel(k, shape)
	offsets = list(zip(dy,dx))
	rows=[]
	cols=[]
	data=[]
	def idx(r,c):
		return r * w + c
	for r in range(h):
		for c in range(w):
			center_idx = idx(r,c)
			for dy,dx in offsets:
				rr = r + dy
				cc = c+ dx
				if 0 <= rr< h and 0 <= cc < w:
					neighbor_idx = idx(rr,cc)
					diff = I[r,c] - I[rr,cc]
					weight = np.exp(-sigma * diff**2)
					rows.append(center_idx)
					cols.append(neighbor_idx)
					data.append(weight)
	W = coo_matrix((data,(rows,cols)),shape=(n,n)).tocsr()
	D = diags(W.sum(axis=1).A.ravel())
	L = D - W
	return L,W	









		



