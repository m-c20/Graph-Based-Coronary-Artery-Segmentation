import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from vesselWalker import vessel_walker
import os

# --- INSERT YOUR vesselWalker2 AND compute_laplacian FUNCTIONS HERE ---

def manual_seed_selection(I):
	"""
	Opens a window to click seeds. 
	Click points for Background, press Enter. 
	Then click points for Foreground, press Enter.
	"""
	plt.figure(figsize=(10,10))
	plt.imshow(I, cmap='gray')
	plt.title("STEP 1: Click BACKGROUND points (Press Enter when done)")
    
	# Select Background (Label 0)
	bg_pts = plt.ginput(n=-1, timeout=0)
    
	plt.title("STEP 2: Click FOREGROUND (Vessel) points (Press Enter when done)")
	# Select Foreground (Label 1)
	fg_pts = plt.ginput(n=-1, timeout=0)
	plt.close()

	seeds_list = []
	m, n = I.shape

	# Process Background
	for x, y in bg_pts:
		ix, iy = int(x), int(y)
		linear_idx = iy * n + ix
		seeds_list.append([ix, iy, linear_idx, 0])

	# Process Foreground
	for x, y in fg_pts:
		ix, iy = int(x), int(y)
		linear_idx = iy * n + ix
		seeds_list.append([ix, iy, linear_idx, 1])

	return np.array(seeds_list)

# --- EXECUTION BLOCK ---
if __name__ == "__main__":
	# 1. Load your specific image
	img_path = '672_cropped2.png' # Update this!
	if not os.path.exists(img_path):
		print(f"Error: Could not find image at {img_path}")
	else:
		I_raw = imread(img_path, as_gray=True)

		# 2. Get Seeds (Either manually or provide a pre-saved numpy array)
		# To simulate the MATLAB logic:
		try:
			# Try to load existing seeds if you have them saved
			seeds = np.load('seeds_for_image.npy')
			print("Loaded seeds from file.")
		except:
			print("No seed file found. Starting manual selection...")
			seeds = manual_seed_selection(I_raw)
			# Optional: Save them for next time
			# np.save('seeds_for_image.npy', seeds)

			# 3. Run the Algorithm
			# Adjust alpha/beta/sigma based on your dataset's noise and contrast
		Prob, Seg, Vness, FinalTheta, FMap, SeedsOut = vessel_walker(
		I_raw,
		ksize = 1,
		kshape='box',
		ksigma=1.0,
		alpha=1.0,
		beta=1.0,
		frangiOpt={'scaleInf':1, 'scaleSup':5, 'scaleRatio':1, 'BoW':True},
		frangiThres = 0.12,
		theta = 0,
		Seeds = seeds
		)

		# 4. Visualize Results
		fig, ax = plt.subplots(1, 3, figsize=(15, 5))
		ax[0].imshow(I_raw, cmap='gray')
		ax[0].set_title("Original")
	
		# Overlay seeds on Probability map for verification
		ax[1].imshow(Prob, cmap='hot')
		ax[1].scatter(seeds[seeds[:,3]==0, 0], seeds[seeds[:,3]==0, 1], c='blue', s=10, label='BG')
		ax[1].scatter(seeds[seeds[:,3]==1, 0], seeds[seeds[:,3]==1, 1], c='green', s=10, label='FG')
		ax[1].set_title("Probability Map + Seeds")
	
		ax[2].imshow(Seg, cmap='gray')
		ax[2].set_title(f"Final Segmentation (Theta: {FinalTheta:.3f})")
		plt.imshow(frangiMap, cmap='gray'); plt.title('FrangiMap'); plt.show()
		plt.imshow(vness, cmap='hot'); plt.title('Vesselness'); plt.show()
		plt.imshow(ImageProb, cmap='hot'); plt.title('Probability map'); plt.show()
		plt.show()
