from computeLaplacian import compute_laplacian
from getKernel import get_kernel
import numpy as np
from skimage.filters import frangi, threshold_otsu, gaussian
from scipy.sparse import diags
from improcess import improcess
from scipy.sparse.linalg import spsolve
from skimage.exposure import rescale_intensity
#from frangiMasks import extract_conn_comp 
def vessel_walker(I, ksize, kshape, ksigma, frangiOpt, frangiThres,alpha ,beta
		, theta=0, showFigs= False, imgNb= 0, Seeds= None):
	h, w = I.shape
	d = h * w
	if Seeds is None:
		Seeds = np.empty((0,4), dtype=int)
		print ("No seeds provided. Automatic segmentation.")
	num_seeds = Seeds.shape[0]
	L, W = compute_laplacian(I, ksigma, ksize, kshape)
	frangiMap = frangi(I, scale_range=(frangiOpt['scaleInf'], frangiOpt['scaleSup']),
			scale_step=frangiOpt['scaleRatio'], alpha=0.5, beta=0.5,gamma=1,
			black_ridges=frangiOpt['BoW'])
	p2, p98 = np.percentile(frangiMap, (2, 98))
	frangiMap = rescale_intensity(frangiMap,in_range=(p2,p98), out_range=(0,1))
	#frangiMap  = gaussian(frangiMap, sigma=2)
	
	vness = frangiMap.copy()
	#vness = vness > 0.2
	if frangiThres > 0:
		vness = (vness > frangiThres).astype(float)
	b = vness.reshape(-1)
	B = diags(b, 0)
	M = L + alpha*diags(np.ones(d, dtype=float)) + (beta-alpha)*B
	if num_seeds > 0:
		SeededPixels = Seeds[:,2]
		UnseededPixels = np.setdiff1d(np.arange(d), SeededPixels)
		Y = Seeds[:,3].astype(float)
		Y = Y* vness.max()
		Mlu = M[SeededPixels,:][:,UnseededPixels]
		Mu = M[UnseededPixels,:][:,UnseededPixels]
		Bu = b[UnseededPixels]
		X = spsolve(Mu, beta*Bu - Mlu.T @ Y)
		ImageProb = np.zeros(d)
		ImageProb[UnseededPixels] = X
		ImageProb[SeededPixels] = Y
		ImageProb = np.clip(ImageProb.reshape(h,w),0,1)
	else: 
		ImageProb = spsolve(M, beta*b)
		ImageProb = ImageProb.reshape(h,w)
	if theta <= 0:
		theta = threshold_otsu(ImageProb)
		ImageSeg = (ImageProb > 0.2).astype(int)
	else:
		ImageSeg = (ImageProb > 0.2).astype(int)
	return ImageProb, ImageSeg, vness, theta, frangiMap, Seeds



 
