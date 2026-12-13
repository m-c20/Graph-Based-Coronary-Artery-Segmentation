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
import matplotlib.pyplot as plt  # NEW

def extract_conn_comp(binary_mask, min_size=50,threshold_bw=0.005):
	mask = binary_mask > 0.12
	mask = remove_small_objects(mask, max_size=int(min_size * mask.size))
	return mask.astype(np.float32)

def frangi_masks(image_paths, output_dir='Frangi Masks/', new_scale=1):

	if not os.path.exists(output_dir):
		os.makedirs(output_dir)

	# NEW: create prob_map directory
	prob_dir = os.path.join(output_dir, "prob_map")
	if not os.path.exists(prob_dir):
		os.makedirs(prob_dir)
	
	thConnComp = 0.005
	thBW = 0.02
	
	for i, j in enumerate(image_paths, start=1):

		I = improcess(j, new_scale)
	
		imsave(os.path.join(output_dir, f'Original_py_{i}.png'), img_as_ubyte(I))

		# -------- ORIGINAL FRANGI (UNCHANGED) --------
		IvesselMask = frangi(I, sigmas=range(1,14),
							 alpha=0.5, beta=0.5, gamma=1, black_ridges=True)

		p2, p98 = np.percentile(IvesselMask, (2, 98))
		tub = rescale_intensity(IvesselMask, in_range=(p2,p98), out_range=(0,1))

		imsave(os.path.join(output_dir, f'frangiRlt_py_{i}.png'),
			   img_as_ubyte(tub))

		IvesselMask_bin = extract_conn_comp(tub,
											min_size=thConnComp,
											threshold_bw=thBW)

		imsave(os.path.join(output_dir,f'frangiMask_py_{i}.png'),
			   img_as_ubyte(IvesselMask_bin))
		np.save(os.path.join(output_dir,f'frangiMask_py_{i}.npy'),
				IvesselMask_bin)

		# -------- NEW FRANGI (1–6 SIGMA) --------
		imageProb = frangi(I, sigmas=range(1,7),
						   alpha=0.5, beta=0.5, gamma=1, black_ridges=True)

		# normalize
		p2, p98 = np.percentile(imageProb, (2, 98))
		imageProb = rescale_intensity(imageProb,
									 in_range=(p2,p98),
									 out_range=(0,1))

		# -------- SAVE AS COLOR --------
		colored = plt.cm.jet(imageProb)[:, :, :3]  # RGB only

		imsave(os.path.join(prob_dir, f'probMap_py_{i}.png'),
			   img_as_ubyte(colored))

		print(f"Processed image {i}/{len(image_paths)}")
if __name__ == "__main__":
	imagepath = ['7_cropped2.png']
	frangi_masks(imagepath,output_dir='Frangi Masks',new_scale=1)
