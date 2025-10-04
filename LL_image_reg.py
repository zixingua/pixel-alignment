# LL_image_reg.py — runnable, with transform-saving integrated (tuned)
import os
import cv2
import numpy as np
from skimage import io
from skimage.util import img_as_float32

# -------------------------------
# Save 2x3/3x3 affine-like matrix
# -------------------------------
def save_transform_matrix(matrix, out_path):
    """Save 3x3 homogeneous affine matrix to ITK-style text file."""
    if matrix.shape == (2, 3):
        M = np.vstack([matrix, [0, 0, 1]])
    elif matrix.shape == (3, 3):
        M = matrix
    else:
        raise ValueError("Unsupported transform shape")
    params = list(M[0:3, 0:3].ravel()) + list(M[0:3, 2])
    with open(out_path, "w") as f:
        f.write("#Insight Transform File V1.0\n")
        f.write("#Transform 0\n")
        f.write("Transform: MatrixOffsetTransformBase_double_3_3\n")
        f.write("Parameters: " + " ".join(str(p) for p in params) + "\n")
        f.write("FixedParameters: 0 0 0\n")

# -------------------------------
# Optional SimpleITK
# -------------------------------
try:
    import SimpleITK as sitk
    HAVE_SITK = True
except Exception:
    HAVE_SITK = False

# -------------------------------
# I/O and controls
# -------------------------------
image_folder = "/Users/ClaireG/Downloads/input 2/image"
filenames = sorted([f for f in os.listdir(image_folder) if f.startswith("cam") and f.endswith(".tiff")])
reference_filename = "cam1_trigger_350msexp_500gain.tiff"
reference_image = img_as_float32(io.imread(os.path.join(image_folder, reference_filename)))

output_dir = os.path.join(image_folder, "registered")
os.makedirs(output_dir, exist_ok=True)

ITERATIONS = 5
SAVE_INTERMEDIATE = False

# Cropping pipeline is OFF by default so no cropped files are written.
SAVE_CROPPED_OUTPUTS = False

# Edge-weighted refine (used only if cropping stage is enabled)
BSPLINE_GRID_NODES = 25
EDGE_MAX_DISP = 25.0
CENTER_MAX_DISP = 0.5  # (existing)
TPS_PATTERN = (9, 6)

# ---------- NEW TUNING PARAMETERS (3) ----------
NUM_ORB_FEATURES = 8000        # (1) More features -> better chance of robust matches
AFFINE_RANSAC_THRESH = 2.0     # (2) px; smaller = stricter inlier set, tighter affine
ECC_MAX_ITERS = 150            # (3) allow ECC to fine-tune longer (was 60)

iter_dir = os.path.join(output_dir, f"iter_{ITERATIONS}")
refined_dir = os.path.join(output_dir, f"refined_iter_{ITERATIONS}")
os.makedirs(iter_dir, exist_ok=True)
os.makedirs(refined_dir, exist_ok=True)

# -------------------------------
# Helpers
# -------------------------------
def _sitk_transform_to_affine_2x3(tx):
    """
    Try to convert a SimpleITK transform into a 2x3 affine matrix.
    - If tx is affine: return 2x3.
    - If tx is CompositeTransform: compose any affine sub-transforms (in order) and return 2x3.
    - Otherwise (nonlinear, e.g., BSpline/Displacement): return None.
    """
    try:
        # Direct affine
        mat = np.array(tx.GetMatrix(), dtype=np.float64).reshape(2, 2)
        tr  = np.array(tx.GetTranslation(), dtype=np.float64)
        M3  = np.array([[mat[0,0], mat[0,1], tr[0]],
                        [mat[1,0], mat[1,1], tr[1]],
                        [0, 0, 1]], dtype=np.float64)
        return M3[:2, :]
    except Exception:
        pass

    # Composite? Try to multiply its affine parts.
    try:
        if hasattr(tx, "GetNumberOfTransforms"):
            M = np.eye(3, dtype=np.float64)
            n = tx.GetNumberOfTransforms()
            for i in range(n):
                sub = tx.GetNthTransform(i)
                try:
                    mat = np.array(sub.GetMatrix(), dtype=np.float64).reshape(2, 2)
                    tr  = np.array(sub.GetTranslation(), dtype=np.float64)
                    Mi  = np.array([[mat[0,0], mat[0,1], tr[0]],
                                    [mat[1,0], mat[1,1], tr[1]],
                                    [0, 0, 1]], dtype=np.float64)
                    # Note: order matters; apply sub before accumulated (right-multiply)
                    M = Mi @ M
                except Exception:
                    # Non-affine sub-transform → can’t serialize to a single matrix
                    return None
            return M[:2, :]
    except Exception:
        pass

    return None

def preprocess_for_features(img):
    imgf = img.astype(np.float32)
    lo, hi = np.percentile(imgf, 1), np.percentile(imgf, 99)
    imgn = np.clip((imgf - lo) / max(hi - lo, 1e-6), 0, 1)
    u8 = (imgn * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(u8)
    mask = (eq > 8).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    edges = cv2.Canny(eq, 40, 120, L2gradient=True)
    return eq, edges, mask

def mask_and_bbox(img):
    imgf = img.astype(np.float32)
    lo, hi = np.percentile(imgf, 1), np.percentile(imgf, 99)
    imgn = np.clip((imgf - lo) / max(hi - lo, 1e-6), 0, 1)
    u8 = (imgn * 255).astype(np.uint8)
    mask = (u8 > 8).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        h, w = img.shape
        return mask, (0, h, 0, w)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return mask, (y0, y1, x0, x1)

def affine_params_ok(M, max_rot_deg=12.0, min_scale=0.70, max_scale=1.40, max_skew=0.15):
    a, b, c, d = M[0,0], M[0,1], M[1,0], M[1,1]
    sx = np.hypot(a, b); sy = np.hypot(c, d)
    rot = np.degrees(np.arctan2(b, a))
    skew = abs(b) + abs(c)
    return (min_scale <= sx <= max_scale) and (min_scale <= sy <= max_scale) and (abs(rot) <= max_rot_deg) and (skew <= max_skew)

# --------- SimpleITK pieces (build-safe) ----------
def sitk_affine_mi(fixed_np, moving_np, fixed_mask_np=None, moving_mask_np=None):
    if not HAVE_SITK:
        return None
    fixed = sitk.GetImageFromArray(fixed_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_np.astype(np.float32))
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, sitk.sitkWallClock)
    if fixed_mask_np is not None:
        reg.SetMetricFixedMask(sitk.GetImageFromArray((fixed_mask_np > 0).astype(np.uint8)))
    if moving_mask_np is not None:
        reg.SetMetricMovingMask(sitk.GetImageFromArray((moving_mask_np > 0).astype(np.uint8)))
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100,
                                      convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    initial = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(2),
                                                sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg.SetInitialTransform(initial, inPlace=False)
    try:
        return reg.Execute(fixed, moving)
    except Exception as e:
        print("SimpleITK affine MI failed:", e)
        return None

def sitk_bspline_refine_img(fixed_np, moving_np, initial_affine, max_disp_px=2.5, grid_nodes=8):
    """Optimize a Bspline on top of an initial affine and RETURN a warped image."""
    if not HAVE_SITK:
        return moving_np
    fixed = sitk.GetImageFromArray(fixed_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_np.astype(np.float32))
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, sitk.sitkWallClock)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    bs = sitk.BSplineTransformInitializer(fixed, [grid_nodes, grid_nodes], order=3)
    reg.SetMovingInitialTransform(initial_affine)
    reg.SetInitialTransform(bs, inPlace=False)
    # Optimizer: fall back to GD on restricted builds
    try:
        n_params = bs.GetNumberOfParameters()
        lb = sitk.VectorDouble([-float(max_disp_px)] * n_params)
        ub = sitk.VectorDouble([ float(max_disp_px)] * n_params)
        reg.SetOptimizerAsLBFGSB(1e-5, 50, 5, 500, 1e7, lb, ub)
    except Exception:
        reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=50,
                                          convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    try:
        bs_opt = reg.Execute(fixed, moving)
        comp = sitk.CompositeTransform(2)
        comp.AddTransform(initial_affine)
        comp.AddTransform(bs_opt)
        res = sitk.Resample(moving, fixed, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        return sitk.GetArrayFromImage(res)
    except Exception as e:
        print("SimpleITK B-spline refine failed:", e)
        return moving_np

def sitk_diffeomorphic_refine_img(fixed_np, moving_np, n_iter=50, max_update_step=1.5, sigma_fluid=1.5, sigma_diff=0.5):
    """Demons refine that works across SimpleITK builds: use DisplacementFieldTransform + Resample."""
    if not HAVE_SITK:
        return moving_np
    fixed  = sitk.GetImageFromArray(fixed_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_np.astype(np.float32))
    if isinstance(n_iter, (tuple, list)):
        n_iter = int(sum(n_iter))
    demons = sitk.DiffeomorphicDemonsRegistrationFilter()
    demons.SetNumberOfIterations(int(n_iter))
    demons.SetStandardDeviations(float(sigma_fluid))
    demons.SetMaximumUpdateStepLength(float(max_update_step))
    demons.SetSmoothDisplacementField(True)
    demons.SetSmoothUpdateField(True)
    demons.SetUpdateFieldStandardDeviations(float(sigma_diff))
    try:
        field = demons.Execute(fixed, moving)
        if field.GetPixelID() != sitk.sitkVectorFloat64:
            field = sitk.Cast(field, sitk.sitkVectorFloat64)
        dfield_tx = sitk.DisplacementFieldTransform(field)
        res = sitk.Resample(moving, fixed, dfield_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        return sitk.GetArrayFromImage(res)
    except Exception as e:
        print("Diffeomorphic refine failed:", e)
        return moving_np

# -------------------------------
# Main registration (with saving)
# -------------------------------
def register_image(reference, moving, max_scale=1.40, min_scale=0.70, max_skew=0.15,
                   save_prefix=None, save_dir=None):
    ref_eq, _, ref_mask = preprocess_for_features(reference)
    mov_eq, _, mov_mask = preprocess_for_features(moving)

    # --- use new NUM_ORB_FEATURES
    orb = cv2.ORB_create(NUM_ORB_FEATURES, scaleFactor=1.2, nlevels=8, edgeThreshold=15, patchSize=31, fastThreshold=10)
    kp1, des1 = orb.detectAndCompute(ref_eq, ref_mask)
    kp2, des2 = orb.detectAndCompute(mov_eq, mov_mask)

    M_affine, inlier_ratio = None, 0.0
    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in knn if m.distance < 0.75 * n.distance]
        if len(good) >= 8:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
            # --- use new AFFINE_RANSAC_THRESH
            M_sim, inl = cv2.estimateAffinePartial2D(
                pts2, pts1, method=cv2.RANSAC,
                ransacReprojThreshold=AFFINE_RANSAC_THRESH, maxIters=5000, confidence=0.99
            )
            if M_sim is not None and affine_params_ok(M_sim, 12.0, min_scale, max_scale, max_skew):
                M_affine = M_sim; inlier_ratio = float(np.sum(inl)) / max(len(inl), 1)
                if save_prefix and save_dir:
                    save_transform_matrix(M_affine, os.path.join(save_dir, f"{save_prefix}__affine_sim.txt"))
            else:
                M_full, inl = cv2.estimateAffine2D(
                    pts2, pts1, method=cv2.RANSAC,
                    ransacReprojThreshold=AFFINE_RANSAC_THRESH, maxIters=5000, confidence=0.99
                )
                if M_full is not None and affine_params_ok(M_full, 12.0, min_scale, max_scale, max_skew):
                    M_affine = M_full; inlier_ratio = float(np.sum(inl)) / max(len(inl), 1)
                    if save_prefix and save_dir:
                        save_transform_matrix(M_affine, os.path.join(save_dir, f"{save_prefix}__affine_full.txt"))

    H, W = reference.shape
    aligned = None
    wrote_affine = False

    if M_affine is not None and inlier_ratio >= 0.20:
        aligned = cv2.warpAffine(moving, M_affine, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wrote_affine = True
        if save_prefix and save_dir:
            base = os.path.join(save_dir, f"{save_prefix}__affine.txt")
            if not (os.path.exists(os.path.join(save_dir, f"{save_prefix}__affine_sim.txt")) or
                    os.path.exists(os.path.join(save_dir, f"{save_prefix}__affine_full.txt"))):
                save_transform_matrix(M_affine, base)
    else:
        print("Feature alignment weak -> switching to MI-based affine.")
        tx = sitk_affine_mi(reference, moving, ref_mask, mov_mask) if HAVE_SITK else None
        if tx is not None:
            resampler = sitk.ResampleImageFilter()
            resampler.SetReferenceImage(sitk.GetImageFromArray(reference.astype(np.float32)))
            resampler.SetInterpolator(sitk.sitkLinear)
            resampler.SetTransform(tx)
            out = resampler.Execute(sitk.GetImageFromArray(moving.astype(np.float32)))
            aligned = sitk.GetArrayFromImage(out)
            # --- fix scope for A2x3
            A2x3 = None
            if save_prefix and save_dir:
                A2x3 = _sitk_transform_to_affine_2x3(tx)
            if A2x3 is not None:
                save_transform_matrix(A2x3, os.path.join(save_dir, f"{save_prefix}__sitk.txt"))
            else:
                print(f"[warn] {save_prefix}: MI result is nonlinear or composite-with-nonlinear; skipping __sitk.txt")

            wrote_affine = True
        else:
            print("Falling back to translation-only ECC.")
            warp_matrix = np.eye(2,3, dtype=np.float32)
            try:
                _, warp_matrix = cv2.findTransformECC(reference.astype(np.float32), moving.astype(np.float32),
                                                      warp_matrix, cv2.MOTION_TRANSLATION,
                                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-6), ref_mask)
            except cv2.error:
                pass
            aligned = cv2.warpAffine(moving, warp_matrix, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if save_prefix and save_dir:
                save_transform_matrix(warp_matrix, os.path.join(save_dir, f"{save_prefix}__ecc_trans.txt"))

    # Optional local refine on top of affine result (returns IMAGE)
    if HAVE_SITK and (M_affine is not None):
        try:
            tx_aff = sitk.AffineTransform(2)
            a,b,tx_, c,d,ty_ = M_affine[0,0], M_affine[0,1], M_affine[0,2], M_affine[1,0], M_affine[1,1], M_affine[1,2]
            tx_aff.SetMatrix([a,b,c,d])
            tx_aff.SetTranslation([tx_, ty_])
            aligned = sitk_bspline_refine_img(reference, aligned, tx_aff, max_disp_px=2.5, grid_nodes=8)
        except Exception as e:
            print("Masked B-spline refine skipped due to error:", e)

    # ECC fine-tune (save its small affine) — use new ECC_MAX_ITERS
    try:
        warp_mode = cv2.MOTION_AFFINE
        warp_matrix = np.eye(2,3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_MAX_ITERS, 1e-6)
        _, warp_matrix = cv2.findTransformECC(reference.astype(np.float32), aligned.astype(np.float32),
                                              warp_matrix, warp_mode, criteria, ref_mask)
        aligned = cv2.warpAffine(aligned, warp_matrix, (W, H),
                                 flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if save_prefix and save_dir:
            save_transform_matrix(warp_matrix, os.path.join(save_dir, f"{save_prefix}__ecc.txt"))
    except cv2.error:
        pass

    return aligned

def iterative_register(reference, moving, iterations=1, save_prefix=None, save_dir=None):
    aligned = register_image(reference, moving, save_prefix=save_prefix, save_dir=save_dir)
    for k in range(1, max(1, iterations)):
        iter_prefix = f"{save_prefix}__iter{k+1}" if save_prefix else None
        aligned = register_image(reference, aligned, save_prefix=iter_prefix, save_dir=save_dir)
    return aligned

# -------------------------------
# Drive the pipeline
# -------------------------------
base_once_results = {}

for fname in filenames:
    in_path = os.path.join(image_folder, fname)
    moving_image = img_as_float32(io.imread(in_path))

    # Save reference out once
    if fname == reference_filename:
        io.imsave(os.path.join(output_dir, fname), reference_image)
        io.imsave(os.path.join(iter_dir, fname), reference_image)
        io.imsave(os.path.join(refined_dir, fname), reference_image)
        continue

    base_prefix = os.path.splitext(fname)[0]

    # A) Base single-pass (save image + transforms to output_dir)
    try:
        base_once = register_image(reference_image, moving_image,
                                   save_prefix=base_prefix, save_dir=output_dir)
    except Exception as e:
        print(f"Base pass failed for {fname}: {e}")
        continue
    base_once_results[fname] = base_once
    io.imsave(os.path.join(output_dir, fname), base_once.astype(np.float32))

    # B) Iterative (each iter can write its own transforms to iter_dir)
    try:
        current = moving_image.copy()
        for it in range(ITERATIONS):
            iter_prefix = f"{base_prefix}__iter{it+1}"
            current = register_image(reference_image, current,
                                     save_prefix=iter_prefix, save_dir=iter_dir)
            if SAVE_INTERMEDIATE:
                io.imsave(os.path.join(iter_dir, f"{iter_prefix}.tiff"), current.astype(np.float32))
        final_iter = current
    except Exception as e:
        print(f"Iterative pass failed for {fname}: {e}")
        final_iter = base_once
    io.imsave(os.path.join(iter_dir, fname), final_iter.astype(np.float32))

    # C) Diffeomorphic refine (image-only, no transform file)
    try:
        refined = sitk_diffeomorphic_refine_img(reference_image, final_iter) if HAVE_SITK else final_iter
    except Exception as e:
        print(f"Diffeomorphic refine failed for {fname}: {e}")
        refined = final_iter
    io.imsave(os.path.join(refined_dir, fname), refined.astype(np.float32))

# -------------------------------
# Optional crop/post-crop stages
# -------------------------------
if SAVE_CROPPED_OUTPUTS:
    cam3_name = next((f for f in base_once_results if f.startswith("cam3")), None)
    cam4_name = next((f for f in base_once_results if f.startswith("cam4")), None)
    if not (cam3_name and cam4_name):
        print("Cam3 and/or Cam4 not found among base outputs; skipping crop.")
    else:
        m3, bb3 = mask_and_bbox(base_once_results[cam3_name])
        m4, bb4 = mask_and_bbox(base_once_results[cam4_name])
        inter = cv2.bitwise_and(m3, m4)
        ys, xs = np.where(inter > 0)
        if ys.size and xs.size:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
        else:
            y0 = max(bb3[0], bb4[0]); y1 = min(bb3[1], bb4[1])
            x0 = max(bb3[2], bb4[2]); x1 = min(bb3[3], bb4[3])
            h, w = reference_image.shape
            y0 = max(0, min(y0, h-1)); y1 = max(y0+1, min(y1, h))
            x0 = max(0, min(x0, w-1)); x1 = max(x0+1, min(x1, w))
        crop_bbox = (y0, y1, x0, x1)

        def crop_and_save_folder(src_dir, dst_name):
            dst = os.path.join(output_dir, dst_name)
            os.makedirs(dst, exist_ok=True)
            for fn in filenames:
                p = os.path.join(src_dir, fn)
                if os.path.exists(p):
                    img = img_as_float32(io.imread(p))
                    crop = img[y0:y1, x0:x1]
                    io.imsave(os.path.join(dst, fn), crop.astype(np.float32))
                    # copy any transform text files for tracing
                    base_p = os.path.splitext(fn)[0]
                    for tf in ["affine.txt","affine_sim.txt","affine_full.txt","sitk.txt","ecc.txt","ecc_trans.txt"]:
                        s = os.path.join(src_dir, f"{base_p}__{tf}")
                        if os.path.exists(s):
                            import shutil; shutil.copy(s, os.path.join(dst, f"{base_p}__{tf}"))
            return dst

        cb = crop_and_save_folder(output_dir, "cropped_base")
        ci = crop_and_save_folder(iter_dir, "cropped_iter")
        cr = crop_and_save_folder(refined_dir, "cropped_refined")
        print(f"Cropped images saved to {cb}, {ci}, {cr}")
else:
    print("Cropping disabled; not saving any cropped outputs.")

print("Registration completed. Registered images are in:", output_dir)
