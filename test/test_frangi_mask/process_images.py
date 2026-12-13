import os
import numpy as np
from skimage import img_as_float, img_as_ubyte
from skimage.io import imsave
from skimage.filters import frangi, gaussian
from skimage.morphology import remove_small_objects, closing, disk
from skimage.exposure import rescale_intensity, equalize_adapthist
from improcess import improcess
from helper_improcess import scale

# -----------------------------
# Connected Components Function
# -----------------------------
def extract_conn_comp(binary_mask, min_pixels=200, threshold_bw=0.08):
    """
    Threshold the vesselness map and remove small objects.
    """
    mask = binary_mask > threshold_bw
    mask = closing(mask, disk(2))
    mask = remove_small_objects(mask, min_size=min_pixels)
    return mask.astype(np.float32)

# -----------------------------
# Main Frangi Function
# -----------------------------
def frangi_masks_param(image_paths, output_base='Frangi_Results', new_scale=1,
                       sigmas_range=range(1,6), alpha=0.5, beta=0.5, gamma=1,
                       threshold=0.08, gaussian_sigma=1.2, min_size=200,
                       use_clahe=True):
    """
    Processes a list of images using Frangi filter and saves results under
    folders specific to each image with parameter values in filenames.
    """

    if not os.path.exists(output_base):
        os.makedirs(output_base)

    for idx, img_path in enumerate(image_paths, start=1):
        # Load and preprocess
        I = improcess(img_path, new_scale)
        if use_clahe:
            I = equalize_adapthist(I, clip_limit=0.03)
        if new_scale != 1:
            I = scale(I, new_scale)

        # Create folder for this image
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        img_folder = os.path.join(output_base, f'image_{img_name}')
        os.makedirs(img_folder, exist_ok=True)

        # Save original preprocessed image
        imsave(os.path.join(img_folder, f'{img_name}_original.png'), img_as_ubyte(I))

        # -----------------------------
        # Apply Frangi vesselness filter
        # -----------------------------
        IvesselMask = frangi(
            I,
            sigmas=sigmas_range,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            black_ridges=True
        )

        # Rescale intensity using percentiles
        p2, p98 = np.percentile(IvesselMask, (2, 98))
        tub = rescale_intensity(IvesselMask, in_range=(p2, p98), out_range=(0,1))

        # Smooth vessel response
        tub = gaussian(tub, sigma=gaussian_sigma)

        # Save vesselness map with parameters in filename
        fn_vesselness = f'{img_name}_frangi_sig{list(sigmas_range)[0]}-{list(sigmas_range)[-1]}_alpha{alpha}_beta{beta}_gamma{gamma}.png'
        imsave(os.path.join(img_folder, fn_vesselness), img_as_ubyte(tub))

        # -----------------------------
        # Extract binary vessel mask
        # -----------------------------
        IvesselMask_binary = extract_conn_comp(
            tub,
            min_pixels=min_size,
            threshold_bw=threshold
        )

        # Save binary mask
        fn_mask = f'{img_name}_mask_sig{list(sigmas_range)[0]}-{list(sigmas_range)[-1]}_alpha{alpha}_beta{beta}_gamma{gamma}_th{threshold}.png'
        imsave(os.path.join(img_folder, fn_mask), img_as_ubyte(IvesselMask_binary))

        # Also save numpy array for future analysis
        fn_mask_np = os.path.splitext(fn_mask)[0] + '.npy'
        np.save(os.path.join(img_folder, fn_mask_np), IvesselMask_binary)

        print(f"Processed {idx}/{len(image_paths)}: {img_name}")

# -----------------------------
# Example Usage
# -----------------------------
if __name__ == "__main__":
    images = ['833_cropped2.png']  # List your images here
    frangi_masks_param(
        images,
        output_base='Frangi_Results',
        new_scale=1,
        sigmas_range=range(4,20),
        alpha=0.5,
        beta=0.4,
        gamma=10,
        threshold=0.12,
        gaussian_sigma=2.5,
        min_size=650,
        use_clahe=False
    )
