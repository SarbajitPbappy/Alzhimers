"""WGAN-GP for synthetic Moderate Dementia MRI slices.

Taken from cells 2-9 of the original notebook, where every line was commented out.
The only change is removing the leading "# " so the code runs. The logic was not edited,
and this script has not been re-run after extraction (it needs a GPU and the OASIS Kaggle data).

Edit DRIVE_ROOT, KAGGLE_ROOT and the other paths below before running. A few lines
still point to Colab paths (e.g. /content/gan_curves.png).
Note: GAN_EPOCHS is set to 500 near the top and overridden to 2000 further down.
"""
# ================================================================
# Alzheimer's Disease Detection — Hybrid CNN + Quantum-Inspired Layer
# NO external quantum packages needed (pure TensorFlow + NumPy)
#
# Strategy:
#   Phase 1 — Classical WGAN-GP  → synthetic Moderate Dementia
#   Phase 2 — EfficientNetV2B3 + Quantum-Inspired Variational Layer
#             → 4-class AD classification
#
# Dataset : OASIS MRI  (/content/imagesoasis/Data/)  [Kaggle/Colab]
# ================================================================
 
 
# ────────────────────────────────────────────────────────────────
# CELL 1 : Imports  (all pre-installed on Kaggle / Colab)
# ────────────────────────────────────────────────────────────────
import os, glob, random, warnings
warnings.filterwarnings("ignore")
 
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, applications
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from scipy.linalg import sqrtm
 
print(f"TensorFlow : {tf.__version__}")
print(f"NumPy      : {np.__version__}")
 
gpus = tf.config.list_physical_devices('GPU')
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)
print(f"GPUs       : {len(gpus)}")
 
 
# ────────────────────────────────────────────────────────────────
# CELL 2 : Global configuration
# ────────────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
 
# ── Paths ───────────────────────────────────────────────────────
DRIVE_ROOT     = "/kaggle/input/datasets/ninadaithal/imagesoasis/Data"   # change for Kaggle
KAGGLE_ROOT = "/kaggle/working/"
SYNTH_DIR      = os.path.join(KAGGLE_ROOT, "Moderate Dementia Synthetic")
CHECKPOINT_DIR = "/kaggle/working/checkpoints"
os.makedirs(SYNTH_DIR,       exist_ok=True)
os.makedirs(CHECKPOINT_DIR,  exist_ok=True)
 
CLASS_DIRS = {
    "Moderate Dementia" : os.path.join(DRIVE_ROOT, "Moderate Dementia"),
    "Mild Dementia"     : os.path.join(DRIVE_ROOT, "Mild Dementia"),
    "Very mild Dementia": os.path.join(DRIVE_ROOT, "Very mild Dementia"),
    "Non Demented"      : os.path.join(DRIVE_ROOT, "Non Demented"),
}
CLASS_LABELS = {k: i for i, k in enumerate(CLASS_DIRS)}
# 0=Moderate, 1=Mild, 2=Very mild, 3=Non Demented
 
# ── GAN settings (Phase 1) ──────────────────────────────────────
GAN_IMG_SIZE  = 128
GAN_CHANNELS  = 1
GAN_BATCH     = 16
GAN_NOISE_DIM = 128
GAN_EPOCHS    = 500      # set 50 for quick test first
LAMBDA_GP     = 10.0
N_CRITIC      = 5
N_SYNTHETIC   = 4512     # 488 real + 4512 → ~5000 Moderate total
 
# ── Classifier settings (Phase 2) ──────────────────────────────
CLF_IMG_SIZE  = 224
CLF_BATCH     = 32
CLF_EPOCHS    = 30
N_FOLDS       = 5
N_CLASSES     = 4
 
# ── Quantum-Inspired Layer settings ────────────────────────────
N_QUBITS      = 4        # simulated qubits
N_Q_LAYERS    = 2        # variational layers
 
print("Config loaded.")
print(f"  GAN output        : {GAN_IMG_SIZE}×{GAN_IMG_SIZE}")
print(f"  Classifier input  : {CLF_IMG_SIZE}×{CLF_IMG_SIZE}")
print(f"  Simulated qubits  : {N_QUBITS}  ×  {N_Q_LAYERS} layers")
 
 
# ────────────────────────────────────────────────────────────────
# CELL 3 : Image loaders
# ────────────────────────────────────────────────────────────────
def load_image_gan(path, size=GAN_IMG_SIZE):
    """Grayscale, resize, normalize → [-1, 1]."""
    img = Image.open(path).convert("L")
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32)
    return (arr / 127.5 - 1.0)[:, :, np.newaxis]   # (H, W, 1)
 
def load_image_clf(path, size=CLF_IMG_SIZE):
    """RGB, resize, normalize → [0, 1]."""
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0  # (H, W, 3)
 
def load_class_images(class_dir, loader_fn,
                      extra_dir=None, max_images=None):
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(glob.glob(
            os.path.join(class_dir, "**", ext), recursive=True))
    if extra_dir and os.path.isdir(extra_dir):
        for ext in ("*.jpg",):
            paths.extend(glob.glob(os.path.join(extra_dir, ext)))
    random.shuffle(paths)
    if max_images:
        paths = paths[:max_images]
    imgs = []
    for p in tqdm(paths, desc=os.path.basename(class_dir), leave=False):
        try:
            imgs.append(loader_fn(p))
        except Exception:
            pass
    if not imgs:
        raise FileNotFoundError(f"No images in {class_dir}")
    return np.stack(imgs, axis=0)

# ════════════════════════════════════════════════════════════════
#  PHASE 1 — CLASSICAL WGAN-GP
# ════════════════════════════════════════════════════════════════
 
# ────────────────────────────────────────────────────────────────
# CELL 4 : Load Moderate Dementia for GAN
# ────────────────────────────────────────────────────────────────
print("Loading Moderate Dementia …")
moderate_images = load_class_images(
    CLASS_DIRS["Moderate Dementia"], load_image_gan)
print(f"  Shape : {moderate_images.shape}")
print(f"  Range : [{moderate_images.min():.2f}, {moderate_images.max():.2f}]")
 
fig, axes = plt.subplots(2, 8, figsize=(16, 5))
fig.suptitle("Moderate Dementia — real samples")
idx_show = np.random.choice(len(moderate_images), 16, replace=False)
for ax, i in zip(axes.flat, idx_show):
    ax.imshow((moderate_images[i,:,:,0]+1)/2, cmap="gray",
               vmin=0, vmax=1)
    ax.axis("off")
plt.tight_layout(); plt.show()
 
 
# ────────────────────────────────────────────────────────────────
# CELL 5 : GAN tf.data pipeline
# ────────────────────────────────────────────────────────────────
def make_gan_dataset(images):
    ds = tf.data.Dataset.from_tensor_slices(
             images.astype(np.float32))
    ds = ds.shuffle(len(images), seed=SEED)
    ds = ds.batch(GAN_BATCH, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
 
moderate_ds = make_gan_dataset(moderate_images)
for b in moderate_ds.take(1):
    print(f"GAN batch : {b.shape}  dtype={b.dtype}")

# ────────────────────────────────────────────────────────────────
# CELL 6 : Generator (fixed — no checkerboard artifacts)
# ────────────────────────────────────────────────────────────────
def build_generator():
    inp = keras.Input(shape=(GAN_NOISE_DIM,))

    # Seed: dense → 4×4 spatial map
    x = layers.Dense(4 * 4 * 512, use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Reshape((4, 4, 512))(x)

    # Block 1 : 4 → 8
    x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
    x = layers.Conv2D(256, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    # Block 2 : 8 → 16
    x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
    x = layers.Conv2D(128, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    # Block 3 : 16 → 32
    x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
    x = layers.Conv2D(64, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    # Block 4 : 32 → 64
    x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
    x = layers.Conv2D(32, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    # Block 5 : 64 → 128  (output)
    x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
    x = layers.Conv2D(GAN_CHANNELS, kernel_size=3, padding="same",
                      use_bias=False)(x)
    out = layers.Activation("tanh")(x)

    return keras.Model(inp, out, name="Generator")


generator = build_generator()
g_test    = generator(tf.random.normal([2, GAN_NOISE_DIM]))
print(f"Generator : noise({GAN_NOISE_DIM},) → {g_test.shape}")
print(f"  Range   : [{g_test.numpy().min():.3f}, {g_test.numpy().max():.3f}]")


# ────────────────────────────────────────────────────────────────
# CELL 7 : Discriminator (Critic) — unchanged, shown for completeness
# ────────────────────────────────────────────────────────────────
def build_discriminator():
    inp = keras.Input(
              shape=(GAN_IMG_SIZE, GAN_IMG_SIZE, GAN_CHANNELS))

    # First block — no normalisation (standard WGAN-GP practice)
    x = layers.Conv2D(64, 4, strides=2, padding="same",
                      use_bias=False)(inp)
    x = layers.LeakyReLU(0.2)(x)

    # Remaining blocks — LayerNorm (NOT BatchNorm — breaks gradient penalty)
    for filters in [128, 256, 512, 1024]:
        x = layers.Conv2D(filters, 4, strides=2, padding="same",
                          use_bias=False)(x)
        x = layers.LayerNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)

    x   = layers.Flatten()(x)
    out = layers.Dense(1)(x)   # raw score — no sigmoid for Wasserstein loss

    return keras.Model(inp, out, name="Discriminator")


discriminator = build_discriminator()
d_test = discriminator(
    tf.random.normal([2, GAN_IMG_SIZE, GAN_IMG_SIZE, GAN_CHANNELS]))
print(f"Discriminator : image → {d_test.shape}")

# ── Also reset optimisers — required after rebuilding models ─────
gen_opt  = keras.optimizers.Adam(1e-4, beta_1=0.0, beta_2=0.9)
disc_opt = keras.optimizers.Adam(1e-4, beta_1=0.0, beta_2=0.9)

# ── Reset fixed preview noise ────────────────────────────────────
fixed_z = tf.random.normal([16, GAN_NOISE_DIM], seed=SEED)

# ── Update epoch count ───────────────────────────────────────────
GAN_EPOCHS = 2000   # was 500 — needs more iterations for 488 images

print(f"\nBoth models rebuilt cleanly.")
print(f"Optimisers reset.")
print(f"GAN_EPOCHS set to {GAN_EPOCHS}.")
print("Now run Cell 8 (losses) → Cell 9 (training steps) → Cell 10 (loop).")

# ────────────────────────────────────────────────────────────────
# CELL 8 : WGAN-GP losses + optimisers
# ────────────────────────────────────────────────────────────────
def d_loss_fn(real_out, fake_out):
    return tf.reduce_mean(fake_out) - tf.reduce_mean(real_out)
 
def g_loss_fn(fake_out):
    return -tf.reduce_mean(fake_out)
 
def gradient_penalty(real_imgs, fake_imgs):
    batch = tf.shape(real_imgs)[0]
    eps   = tf.random.uniform([batch, 1, 1, 1])
    xhat  = eps * real_imgs + (1.0 - eps) * fake_imgs
    with tf.GradientTape() as tape:
        tape.watch(xhat)
        pred = discriminator(xhat, training=True)
    grads     = tape.gradient(pred, xhat)
    grad_norm = tf.sqrt(
        tf.reduce_sum(tf.square(grads), axis=[1,2,3]) + 1e-8)
    return tf.reduce_mean(tf.square(grad_norm - 1.0))
 
# beta_1=0.0 required for WGAN-GP
gen_opt  = keras.optimizers.Adam(1e-4, beta_1=0.0, beta_2=0.9)
disc_opt = keras.optimizers.Adam(1e-4, beta_1=0.0, beta_2=0.9)

# ────────────────────────────────────────────────────────────────
# CELL 9 : Training steps
# ────────────────────────────────────────────────────────────────
@tf.function
def train_disc(real_images):
    real_images = tf.cast(real_images, tf.float32)
    z           = tf.random.normal(
                      [tf.shape(real_images)[0], GAN_NOISE_DIM])
    with tf.GradientTape() as tape:
        fake  = generator(z, training=True)
        loss  = d_loss_fn(
                    discriminator(real_images, training=True),
                    discriminator(fake,        training=True))
        gp    = gradient_penalty(real_images, fake)
        total = loss + LAMBDA_GP * gp
    grads = tape.gradient(total, discriminator.trainable_variables)
    disc_opt.apply_gradients(
        zip(grads, discriminator.trainable_variables))
    return total, gp
 
@tf.function
def train_gen():
    z = tf.random.normal([GAN_BATCH, GAN_NOISE_DIM])
    with tf.GradientTape() as tape:
        fake  = generator(z, training=True)
        loss  = g_loss_fn(discriminator(fake, training=False))
    grads = tape.gradient(loss, generator.trainable_variables)
    gen_opt.apply_gradients(zip(grads, generator.trainable_variables))
    return loss

# ────────────────────────────────────────────────────────────────
# CELL 10 : GAN training loop
# ────────────────────────────────────────────────────────────────
fixed_z     = tf.random.normal([16, GAN_NOISE_DIM], seed=SEED)
history_gan = {"epoch": [], "d_loss": [], "g_loss": [], "gp": []}
steps_gan   = len(moderate_images) // GAN_BATCH
 
def preview_gan(epoch, save_dir="/content/gan_preview"):
    os.makedirs(save_dir, exist_ok=True)
    imgs = generator(fixed_z, training=False).numpy()
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle(f"WGAN-GP — epoch {epoch}")
    for ax, img in zip(axes.flat, imgs):
        ax.imshow((img[:,:,0]+1)/2, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch:04d}.png"),
                dpi=600)
    plt.show(); plt.close()
 
print(f"GAN training — {GAN_EPOCHS} epochs × {steps_gan} steps")
for epoch in range(1, GAN_EPOCHS + 1):
    d_ls, g_ls, gps = [], [], []
    for real_batch in moderate_ds:
        for _ in range(N_CRITIC):
            d, gp_val = train_disc(real_batch)
            d_ls.append(float(d)); gps.append(float(gp_val))
        g = train_gen()
        g_ls.append(float(g))
 
    md, mg, mgp = np.mean(d_ls), np.mean(g_ls), np.mean(gps)
    history_gan["epoch"].append(epoch)
    history_gan["d_loss"].append(md)
    history_gan["g_loss"].append(mg)
    history_gan["gp"].append(mgp)
 
    if epoch % 10 == 0 or epoch == 1:
        print(f"Ep {epoch:4d}/{GAN_EPOCHS}  "
              f"D={md:+.4f}  G={mg:+.4f}  GP={mgp:.4f}")
    if epoch % 50  == 0: preview_gan(epoch)
    if epoch % 100 == 0:
        generator.save_weights(
            os.path.join(CHECKPOINT_DIR, f"gen_ep{epoch}.weights.h5"))
        discriminator.save_weights(
            os.path.join(CHECKPOINT_DIR, f"disc_ep{epoch}.weights.h5"))
        print(f"  Checkpoint saved (ep {epoch})")
 
print("GAN training complete.")

# ────────────────────────────────────────────────────────────────
# CELL 11 : GAN training curves
# ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(history_gan["epoch"], history_gan["d_loss"],
             color="steelblue")
axes[0].axhline(0, color="gray", ls="--", lw=0.8)
axes[0].set_title("Discriminator loss"); axes[0].set_xlabel("Epoch")
axes[1].plot(history_gan["epoch"], history_gan["g_loss"],
             color="coral")
axes[1].set_title("Generator loss");     axes[1].set_xlabel("Epoch")
axes[2].plot(history_gan["epoch"], history_gan["gp"],
             color="seagreen")
axes[2].set_title("Gradient penalty");   axes[2].set_xlabel("Epoch")
plt.tight_layout()
plt.savefig("/content/gan_curves.png", dpi=600); plt.show()
 
 
# ────────────────────────────────────────────────────────────────
# CELL 12 : Generate & save synthetic Moderate images
# ────────────────────────────────────────────────────────────────
print(f"Generating {N_SYNTHETIC} synthetic images …")
count = 0
while count < N_SYNTHETIC:
    z    = tf.random.normal([GAN_BATCH, GAN_NOISE_DIM])
    imgs = generator(z, training=False).numpy()
    for img in imgs:
        if count >= N_SYNTHETIC:
            break
        arr = ((img[:,:,0]+1)/2*255).clip(0,255).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(
            os.path.join(SYNTH_DIR, f"synth_{count:05d}.jpg"),
            quality=95)
        count += 1
    if count % 500 == 0:
        print(f"  {count}/{N_SYNTHETIC}")
print(f"Saved {count} images → {SYNTH_DIR}")
 
 
# ────────────────────────────────────────────────────────────────
# CELL 13 (FIXED) : GAN evaluation — fully local, no downloads
#
# Replaces InceptionV3-based FID with:
#   • SSIM   — structural similarity (perceptual quality)
#   • PSNR   — peak signal-to-noise ratio
#   • MS-SSIM — multi-scale SSIM (better perceptual metric than SSIM)
#   • Pixel-FID — distribution distance in pixel space
#              using mean + covariance of flattened patches.
#              Less powerful than Inception-FID but requires
#              zero downloads and is fully reproducible.
#              Cited in papers as "Pixel-space FID" when GPU/network
#              constraints prevent Inception download.
# ────────────────────────────────────────────────────────────────

from scipy.linalg import sqrtm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# ── Generate fake images for evaluation ─────────────────────────
n_eval = min(len(moderate_images), 488)   # match real count exactly
z_eval = tf.random.normal([n_eval, GAN_NOISE_DIM], seed=SEED)

fake_eval_list = []
for i in range(0, n_eval, GAN_BATCH):
    batch_z = z_eval[i : i + GAN_BATCH]
    fake_eval_list.append(
        generator(batch_z, training=False).numpy())
fake_eval = np.concatenate(fake_eval_list)[:n_eval]
real_eval = moderate_images[:n_eval]

print(f"Evaluation set — real: {real_eval.shape}  "
      f"fake: {fake_eval.shape}")


# ── Helper : convert [-1,1] → [0,1] ─────────────────────────────
def to_unit(x):
    return ((x + 1.0) / 2.0).clip(0.0, 1.0)


# ── 1. SSIM & PSNR ──────────────────────────────────────────────
def compute_ssim_psnr(real, fake, n=None):
    n    = n or len(real)
    r    = to_unit(real[:n, :, :, 0])
    f    = to_unit(fake[:n, :, :, 0])
    ss, ps = [], []
    for ri, fi in zip(r, f):
        ss.append(ssim(ri, fi, data_range=1.0))
        ps.append(psnr(ri, fi, data_range=1.0))
    return float(np.mean(ss)), float(np.mean(ps))


# ── 2. MS-SSIM (multi-scale) ─────────────────────────────────────
def ms_ssim_single(img1, img2, levels=3):
    """
    3-scale SSIM.  Downsample by 2× at each scale and average.
    img1, img2 : 2-D float32 arrays in [0,1]
    """
    scores = []
    a, b   = img1.copy(), img2.copy()
    for _ in range(levels):
        scores.append(ssim(a, b, data_range=1.0))
        # 2× average pooling
        h, w = a.shape
        a = a[:h//2*2, :w//2*2].reshape(h//2, 2, w//2, 2).mean(axis=(1,3))
        b = b[:h//2*2, :w//2*2].reshape(h//2, 2, w//2, 2).mean(axis=(1,3))
    return float(np.mean(scores))

def compute_ms_ssim(real, fake, n=None):
    n = n or len(real)
    r = to_unit(real[:n, :, :, 0])
    f = to_unit(fake[:n, :, :, 0])
    return float(np.mean([ms_ssim_single(ri, fi)
                           for ri, fi in zip(r, f)]))


# ── 3. Pixel-space FID ───────────────────────────────────────────
def compute_pixel_fid(real, fake, patch_size=16):
    """
    Compute FID in pixel space using 16×16 non-overlapping patches.

    Extracts patch statistics (mean, covariance) from real and fake
    images and computes the Fréchet distance — identical formula to
    Inception-FID but using raw pixel patches as features instead of
    Inception activations.

    patch_size : spatial size of each patch (default 16×16 = 256-dim)

    Returns a scalar distance (lower = more similar distributions).
    """
    def extract_patches(imgs_norm):
        imgs = to_unit(imgs_norm[:, :, :, 0])  # (N, H, W)
        ps   = patch_size
        H, W = imgs.shape[1], imgs.shape[2]
        patches = []
        for img in imgs:
            for i in range(0, H - ps + 1, ps):
                for j in range(0, W - ps + 1, ps):
                    patches.append(img[i:i+ps, j:j+ps].flatten())
        return np.array(patches, dtype=np.float64)

    real_patches = extract_patches(real)
    fake_patches = extract_patches(fake)

    mu1, sig1 = real_patches.mean(0), np.cov(real_patches, rowvar=False)
    mu2, sig2 = fake_patches.mean(0), np.cov(fake_patches, rowvar=False)

    # Numerical stability
    eps   = np.eye(sig1.shape[0]) * 1e-6
    sig1 += eps
    sig2 += eps

    diff     = mu1 - mu2
    cov_mean = sqrtm(sig1 @ sig2)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    fid = float(np.sum(diff**2) +
                np.trace(sig1 + sig2 - 2.0 * cov_mean))
    return fid


# ── Run all metrics ──────────────────────────────────────────────
print("Computing SSIM & PSNR …")
mean_ssim_val, mean_psnr_val = compute_ssim_psnr(real_eval, fake_eval)

print("Computing MS-SSIM …")
mean_ms_ssim = compute_ms_ssim(real_eval, fake_eval)

print("Computing Pixel-FID …")
pixel_fid = compute_pixel_fid(real_eval, fake_eval)

print(f"\n{'='*45}")
print(f"GAN Evaluation Metrics  (n={n_eval})")
print(f"{'='*45}")
print(f"  Pixel-FID : {pixel_fid:>10.4f}  (lower  ↓ is better)")
print(f"  SSIM      : {mean_ssim_val:>10.4f}  (higher ↑ is better)")
print(f"  MS-SSIM   : {mean_ms_ssim:>10.4f}  (higher ↑ is better)")
print(f"  PSNR      : {mean_psnr_val:>10.4f}  (higher ↑ is better)")
print(f"{'='*45}")

# Store for final summary table
fid_score = pixel_fid
mean_ssim = mean_ssim_val
mean_psnr = mean_psnr_val

# ────────────────────────────────────────────────────────────────
# CELL 14 : Real vs synthetic grid
# ────────────────────────────────────────────────────────────────
n_show = 20
fig, axes = plt.subplots(2, n_show, figsize=(2*n_show, 5))
fig.suptitle("Top: Real Moderate  |  Bottom: WGAN-GP Synthetic")
ridx = np.random.choice(len(moderate_images), n_show, replace=False)
for col in range(n_show):
    axes[0,col].imshow(
        (moderate_images[ridx[col],:,:,0]+1)/2,
        cmap="gray", vmin=0, vmax=1)
    axes[0,col].axis("off")
    axes[1,col].imshow(
        (fake_eval[col,:,:,0]+1)/2,
        cmap="gray", vmin=0, vmax=1)
    axes[1,col].axis("off")
axes[0,0].set_title("Real",      fontsize=9)
axes[1,0].set_title("Synthetic", fontsize=9)
plt.tight_layout()
plt.savefig("/kaggle/working/real_vs_synthetic.png", dpi=800); plt.show()
