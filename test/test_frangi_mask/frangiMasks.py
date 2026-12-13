import os 
import numpy as np
from skimage import img_as_float
from skimage.io import imsave 
from skimage.filters import frangi
from skimage.morphology import remove_small_objects, remove_small_holes
from skimage.exposure import rescale_intensity
from improcess import improcess
from skimage import img_as_ubyte
from skimage.filters import gaussian
from skimage.exposure import equalize_adapthist
from helper_improcess import scale
import matplotlib.pyplot as plt 
def extract_conn_comp(binary_mask, min_size=50,threshold_bw=0.005):
	"""
	Equivalent to MATLAB's extractConnComp:
	- Thresholds mask using threshold_bw
	- Removes small contected components below min_size fraction
	""" 
	
	mask = binary_mask > 0.12
	#mask = remove_small_holes(mask, area_threshold=500)
	mask = remove_small_objects(mask, max_size=int(min_size * mask.size))
	return mask.astype(np.float32)

def frangi_masks(image_paths, output_dir='Frangi Masks/', new_scale=1):
	"""
	Main functino to generate Frangi vesselness masks.
	
	Parameters:
	- image_paths: list of paths to input images
	- output_dir: directory to save results
	- new_scale: optional scaling factor
	"""
	if not os.path.exists(output_dir):
		os.makedirs(output_dir)
	
	thConnComp = 0.005
	thBW = 0.02
	
	for i, j in enumerate(image_paths, start=1):
		# preprocess image using improcess.py
		I = improcess(j, new_scale)
	## incresing contrast 
	#	I = rescale_intensity(I, in_range='image', out_range=(0,1))
	#	I = equalize_adapthist(I, clip_limit=0.03)
		if i >= 4:
			if i == 4 or i>= 7:
				I = I[2:511, 10:502]
			elif i == 5:
				I = I[23:489, 13:498]
			elif i == 6:
				I = I[12:500, 2:504]	
			if new_scale != 1:
				I = scale(I, new_scale)
		
		# save preprocessed image
		imsave(os.path.join(output_dir, f'Original_py_{i}.png'), img_as_ubyte(I))
		# frangi vesselness filter
		IvesselMask = frangi(I, sigmas=range(3,15),alpha=0.5,beta=0.5,gamma=1, black_ridges=True)
		
		p2, p98 = np.percentile(IvesselMask, (2, 98))
		tub = rescale_intensity(IvesselMask,in_range=(p2,p98), out_range=(0,1))
		#tub  = gaussian(tub, sigma=2)
		#tub = IvesselMask  
		imsave(os.path.join(output_dir, f'frangiRlt_py_{i}.png'),img_as_ubyte(tub))
		# extract connected components
		colored = plt.cm.jet(tub)[:, :, :3]  # RGB only

		imsave(os.path.join(output_dir, f'probMap_py_{i}.png'),
			   img_as_ubyte(colored))

		IvesselMask = extract_conn_comp(tub, min_size=thConnComp, 
						threshold_bw=thBW)
		colored = plt.cm.jet(IvesselMask)[:, :, :3]  # RGB only

		imsave(os.path.join(output_dir, f'probMap2_py_{i}.png'),
			img_as_ubyte(colored))

		# save final vessel mask
		imsave(os.path.join(output_dir,f'frangiMask_py_{i}.png'),img_as_ubyte(IvesselMask))
		np.save(os.path.join(output_dir,f'frangiMask_py_{i}.npy'),IvesselMask)

		print(f"Processed image {i}/{len(image_paths)}")
		


# usage:
#from frangiMasks import frangi_masks
# image_paths = ['img1.png', ...]
# frangi_masks(image_paths) 	
if __name__ == "__main__":
	imagepath = ['7_cropped2.png']
	frangi_masks(imagepath,output_dir='Frangi Masks',new_scale=1)

