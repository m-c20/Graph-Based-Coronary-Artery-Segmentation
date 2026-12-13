import os
import numpy as np
from skimage.io import imread, imsave
from skimage import img_as_ubyte
from skimage.exposure import rescale_intensity
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# -----------------------------
# Function to convert grayscale to infrared probability map
# -----------------------------
def grayscale_to_infrared(input_path, output_path=None, colormap='inferno', gamma=1.0):
    """
    Converts a grayscale image to an infrared-like probability map.

    Parameters:
    - input_path: path to the input grayscale image
    - output_path: path to save the output RGB image (optional)
    - colormap: matplotlib colormap name (default 'inferno')
    - gamma: float, gamma correction to emphasize high values (>1 darkens, <1 brightens)
    """

    # Load image
    img = imread(input_path)
    img = img.astype(np.float32)
    
    # Normalize to 0-1
    img_norm = rescale_intensity(img, in_range=(img.min(), img.max()), out_range=(0,1))
    
    # Apply gamma correction
    img_norm = img_norm ** gamma
    
    # Map to RGB using colormap
    cmap = cm.get_cmap(colormap)
    img_rgb = cmap(img_norm)[:, :, :3]  # drop alpha channel
    
    # Convert to 8-bit for saving
    img_rgb_8bit = img_as_ubyte(img_rgb)
    
    # Determine output path
    if output_path is None:
        dirname, basename = os.path.split(input_path)
        name, ext = os.path.splitext(basename)
        output_path = os.path.join(dirname, f"{name}_infrared.png")
    
    # Save the RGB image
    imsave(output_path, img_rgb_8bit)
    print(f"Saved infrared map to {output_path}")

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    input_image = "833_cropped2_frangi_sig4-19_alpha0.5_beta0.4_gamma10.png"
    grayscale_to_infrared(input_image, gamma=0.6)  # gamma<1 brightens vessels
