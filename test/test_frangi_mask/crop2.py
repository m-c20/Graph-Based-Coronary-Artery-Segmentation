from skimage.io import imread, imsave
import matplotlib.pyplot as plt

# Load the original image
image = imread('546_cropped2.png')

# Get image dimensions
rows, cols = image.shape[:2]

# Define crop amounts (example: crop 10 pixels from top, 20 pixels from right)
crop_top = 5
crop_right = 20

# Crop: remove top `crop_top` rows and right `crop_right` columns
cropped_image = image[10:rows -5, 0:cols]

# Save the cropped image
imsave('546_cropped2.png', cropped_image)

# Optional: visualize to check
plt.imshow(cropped_image, cmap='gray')
plt.title('Cropped Image')
plt.show()

print("Image cropped from top and right, saved as '7_cropped.png'")

