from skimage.io import imread, imsave

image = imread('628.png')

# index difference between MATLAB and Python
cropped_image = image[20:500,28:490]

imsave('628_cropped.png',cropped_image)



