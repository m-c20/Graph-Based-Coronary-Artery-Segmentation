import matplotlib.pyplot as plt
import numpy as np
from improcess import improcess
from walker2frangi import vessel_walker  # adjust name if needed

# --- Load image ---
img_path = "672_cropped2.png"  # change this
I = improcess(img_path, new_scale=1)

# --- Run vessel walker (no seeds) ---
Prob, Seg, Vness, Theta, FMap, _ = vessel_walker(
    I,
    ksize=1,
    kshape='box',
    ksigma=1.0,
    alpha=1.0,
    beta=1.0,
    frangiOpt={'scaleInf':1,'scaleSup':30,'scaleRatio':1,'BoW':True},
    frangiThres=0.0,
    Seeds=np.empty((0,4), dtype=int)
)

# --- Display ONLY one image (choose what you want) ---
plt.imshow(Seg, cmap='gray')   # خيارات: Seg / Prob / FMap / Vness
plt.title("Segmentation")
plt.axis('off')
plt.show()
