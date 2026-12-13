import numpy as np

def get_kernel(k, shape):
	size = 2 * k +1
	center = k	
	Y, X = np.meshgrid(np.arange(size),np.arange(size), indexing='ij')
	dy = (Y-center).flatten()
	dx = (X-center).flatten()
	if shape =='box':
		mask = np.ones(size*size,dtype=bool)
	elif shape== 'cross':
		mask = (dy==0) | (dx==0)
	elif shape == 'xcross':
		mask = (dy == dx) | (dy == -dx)
	elif shape == 'star':
		mask = (dy==0) | (dx == 0) | (dy==dx) | (dy==-dx)
	elif shape =='diamond':
		mask = np.abs(dy)+np.abs(dx) <=k
	elif shape == 'circle':
		mask = dy**2 + dx**2 <=k**2
	else:
		raise ValueError("Unkown shape")
	mask[center*size+center]=False
	return dy[mask],dx[mask]






