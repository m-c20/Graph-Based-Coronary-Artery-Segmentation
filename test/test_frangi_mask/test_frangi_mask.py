import numpy as np
import matplatlib.pyplot as plt
from skimage.io import imread
from skiamge import img_as_float

def dice_cofficient(mask1, mask2):
	"""
	Computes dice similarity between two binary masks
	"""
	mask1 = mask1.astype(bool)
	mask2 = mask2.astype(bool)
	intersection = np.sum(mask1 & mask2)
	dice_score = 2 * intersection / (np.sum(mask1) + np.sum(mask2) + 1e-10)
	return dice_score

def compare_masks(matlab_mask_path, python_mask_path, threshold=0.02):
	"""
	Plots the masks and their difference similar to script in test_improcess
	"""
	# load images as array of floats
	mat_mask = img_as_float(imread(matlab_mask_path))
	py_mask = img_as_float(imread(python_mask_path))
	
	mat_bin = mat_mask > threshold
	py_bin = py_mask > threshold


	diff = np.abs(mat_bin.astype(float) - py_bin.astype(float))

	print(f"Mean absolute difference: {diff.mean():.4f}")
	print(f"Max difference: {diff.max():.4f}")
	print(f"Dice coefficient: {dice_coefficient(mat_bin, py_bin):.4f}")

	plt.figure(figsize=(12,4))
	plt.subplot(1,3,1)
	plt.imshow(mat_bin, cmap='gray')
	plt.title('MATLAB Mask')
	plt.axis('off')

	plt.subplot(1,3,2)
	plt.imshow(py_bin, cmap='gray')
	plt.title('Python Mask')
	plt.axis('off')

	plt.subplot(1,3,3)
	plt.imshow(diff, cmap='hot')
	plt.title('Difference')
	plt.axis('off')
	plt.show()

def __name__ = "__main__":

	


	





