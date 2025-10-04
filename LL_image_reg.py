# LL_image_reg.py — tuned for cam5/6, more knobs, saves 2x3 matrices (plain numeric)
import os
import cv2
import numpy as np
from skimage import io
from skimage.util import img_as_float32

def save_transform_matrix(matrix, out_path):
    """
    Save a transform as a plain 2x3 numeric matrix (no headers).
    If a 3x3 homogeneous matrix is provided, take the top 2 rows.
    """
    if matrix.shape == (3, 3):
        M23 = matrix[:2, :].astype(np.float64)
    elif matrix.shape == (2, 3):
        M23 = matrix.astype(np.float64)
    else:
        raise ValueError(f"Unsupported transform shape {matrix.shape}; expected 2x3 or 3x3.")
    np.savetxt(out_path, M23, fmt="%.10f")

try:
    import SimpleITK as sitk
    HAVE_SITK = True
except Exception:
    HAVE_SITK = False

# -------- I/O --------
image_folder = "/Users/ClaireG/Downloads/input 2"
filenames = sorted([f for f in os.listdir(image_folder) if f.startswith("cam") and f.lower().endswith((".tif",".tiff"))])
reference_filename = "cam1_trigger_350msexp_500gain.tiff"
reference_image = img_as_float32(io.imread(os.path.join(image_folder, reference_filename)))

output_dir = os.path.join(image_folder, "registered")
os.makedirs(output_dir, exist_ok=True)

ITERATIONS = 5
SAVE_INTERMEDIATE = True
SAVE_CROPPED_OUTPUTS = False

# -------- Registration knobs (global defaults) --------
NUM_ORB_FEATURES   = 12000
AFFINE_RANSAC_THRESH = 1.5
KNN_RATIO          = 0.72
ECC_MAX_ITERS      = 300
ECC_GAUSS_SIZE     = 7     # must be odd (5/7/9)
MI_ITER            = 200
MI_HBINS           = 64
BSPLINE_GRID_NODES = 16
BSPLINE_MAX_DISP   = 3.0
EDGE_ECC           = True  # run a 2nd ECC pass focused on edges
EDGE_DILATE        = 5     # pixels to dilate edge mask
INLIER_RATIO_MIN   = 0.20

# Per-camera overrides (cam5/6 tighter)
PER_CAM = {
    "cam5": dict(NUM_ORB_FEATURES=16000, AFFINE_RANSAC_THRESH=1.2, ECC_MAX_ITERS=360, KNN_RATIO=0.70),
    "cam6": dict(NUM_ORB_FEATURES=16000, AFFINE_RANSAC_THRESH=1.2, ECC_MAX_ITERS=360, KNN_RATIO=0.70),
}

# Edge-weighted refine (crop pipeline off by default)
TPS_PATTERN = (9, 6)

iter_dir = os.path.join(output_dir, f"iter_{ITERATIONS}")
refined_dir = os.path.join(output_dir, f"refined_iter_{ITERATIONS}")
os.makedirs(iter_dir, exist_ok=True)
os.makedirs(refined_dir, exist_ok=True)

# -------- Helpers --------
def _sitk_transform_to_affine_2x3(tx):
    """
    Convert a SimpleITK transform into a 2x3 affine (if possible).
    Composite of affines is multiplied in order; nonlinear returns None.
    """
    try:
        mat = np.array(tx.GetMatrix(), dtype=np.float64).reshape(2, 2)
        tr  = np.array(tx.GetTranslation(), dtype=np.float64)
        return np.array([[mat[0,0], mat[0,1], tr[0]],
                         [mat[1,0], mat[1,1], tr[1]]], dtype=np.float64)
    except Exception:
        pass
    try:
        if hasattr(tx, "GetNumberOfTransforms"):
            M = np.eye(3, dtype=np.float64)
            for i in range(tx.GetNumberOfTransforms()):
                sub = tx.GetNthTransform(i)
                try:
                    mat = np.array(sub.GetMatrix(), dtype=np.float64).reshape(2, 2)
                    tr  = np.array(sub.GetTranslation(), dtype=np.float64)
                    Mi  = np.array([[mat[0,0], mat[0,1], tr[0]],
                                    [mat[1,0], mat[1,1], tr[1]],
                                    [0, 0, 1]], dtype=np.float64)
                    M = Mi @ M
                except Exception:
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
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    eq = clahe.apply(u8)
    base_mask = (eq > 8).astype(np.uint8) * 255
    base_mask = cv2.morphologyEx(base_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    edges = cv2.Canny(eq, 38, 120, L2gradient=True)
    return eq, edges, base_mask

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

# -------- SimpleITK pieces --------
def sitk_affine_mi(fixed_np, moving_np, fixed_mask_np=None, moving_mask_np=None):
    if not HAVE_SITK:
        return None
    fixed = sitk.GetImageFromArray(fixed_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_np.astype(np.float32))
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=MI_HBINS)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, sitk.sitkWallClock)
    if fixed_mask_np is not None:
        reg.SetMetricFixedMask(sitk.GetImageFromArray((fixed_mask_np > 0).astype(np.uint8)))
    if moving_mask_np is not None:
        reg.SetMetricMovingMask(sitk.GetImageFromArray((moving_mask_np > 0).astype(np.uint8)))
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=MI_ITER,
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

def sitk_bspline_refine_img(fixed_np, moving_np, initial_affine, max_disp_px=BSPLINE_MAX_DISP, grid_nodes=BSPLINE_GRID_NODES):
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
    if not HAVE_SITK:
        return moving_np
    fixed  = sitk.GetImageFromArray(fixed_np.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_np.astype(np.float32))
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

# -------- Core --------
def _params_for_camera(fname):
    base = os.path.basename(fname)
    camtag = base.split("_")[0]  # e.g., cam5
    p = dict(NUM_ORB_FEATURES=NUM_ORB_FEATURES, AFFINE_RANSAC_THRESH=AFFINE_RANSAC_THRESH,
             ECC_MAX_ITERS=ECC_MAX_ITERS, KNN_RATIO=KNN_RATIO)
    if camtag in PER_CAM:
        p.update(PER_CAM[camtag])
    return p

def register_image(reference, moving, save_prefix=None, save_dir=None,
                   max_scale=1.40, min_scale=0.70, max_skew=0.15,
                   fname_hint=None):
    ref_eq, ref_edges, ref_mask = preprocess_for_features(reference)
    mov_eq, mov_edges, mov_mask = preprocess_for_features(moving)

    # Per-file tuning
    pc = _params_for_camera(fname_hint or "")

    orb = cv2.ORB_create(pc["NUM_ORB_FEATURES"], scaleFactor=1.2, nlevels=8, edgeThreshold=12, patchSize=31, fastThreshold=10)
    kp1, des1 = orb.detectAndCompute(ref_eq, ref_mask)
    kp2, des2 = orb.detectAndCompute(mov_eq, mov_mask)

    M_affine, inlier_ratio = None, 0.0
    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in knn if m.distance < pc["KNN_RATIO"] * n.distance]
        if len(good) >= 8:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
            M_sim, inl = cv2.estimateAffinePartial2D(
                pts2, pts1, method=cv2.RANSAC,
                ransacReprojThreshold=pc["AFFINE_RANSAC_THRESH"], maxIters=7000, confidence=0.995
            )
            if M_sim is not None and affine_params_ok(M_sim, 12.0, min_scale, max_scale, max_skew):
                M_affine = M_sim; inlier_ratio = float(np.sum(inl)) / max(len(inl), 1)
                if save_prefix and save_dir:
                    save_transform_matrix(M_affine, os.path.join(save_dir, f"{save_prefix}__affine_sim.txt"))
            else:
                M_full, inl = cv2.estimateAffine2D(
                    pts2, pts1, method=cv2.RANSAC,
                    ransacReprojThreshold=pc["AFFINE_RANSAC_THRESH"], maxIters=7000, confidence=0.995
                )
                if M_full is not None and affine_params_ok(M_full, 12.0, min_scale, max_scale, max_skew):
                    M_affine = M_full; inlier_ratio = float(np.sum(inl)) / max(len(inl), 1)
                    if save_prefix and save_dir:
                        save_transform_matrix(M_affine, os.path.join(save_dir, f"{save_prefix}__affine_full.txt"))

    H, W = reference.shape
    aligned = None

    if M_affine is not None and inlier_ratio >= INLIER_RATIO_MIN:
        aligned = cv2.warpAffine(moving, M_affine, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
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
            A2x3 = None
            if save_prefix and save_dir:
                A2x3 = _sitk_transform_to_affine_2x3(tx)
            if A2x3 is not None:
                save_transform_matrix(A2x3, os.path.join(save_dir, f"{save_prefix}__sitk.txt"))
            else:
                print(f"[warn] {save_prefix}: MI result is nonlinear; skipping __sitk.txt")
        else:
            print("Falling back to translation-only ECC.")
            warp_matrix = np.eye(2,3, dtype=np.float32)
            try:
                _, warp_matrix = cv2.findTransformECC(reference.astype(np.float32), moving.astype(np.float32),
                                                      warp_matrix, cv2.MOTION_TRANSLATION,
                                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6),
                                                      ref_mask, ECC_GAUSS_SIZE)
            except cv2.error:
                pass
            aligned = cv2.warpAffine(moving, warp_matrix, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if save_prefix and save_dir:
                save_transform_matrix(warp_matrix, os.path.join(save_dir, f"{save_prefix}__ecc_trans.txt"))

    # Optional SITK local refine
    if HAVE_SITK and (M_affine is not None):
        try:
            tx_aff = sitk.AffineTransform(2)
            a,b,tx_, c,d,ty_ = M_affine[0,0], M_affine[0,1], M_affine[0,2], M_affine[1,0], M_affine[1,1], M_affine[1,2]
            tx_aff.SetMatrix([a,b,c,d]); tx_aff.SetTranslation([tx_, ty_])
            aligned = sitk_bspline_refine_img(reference, aligned, tx_aff,
                                              max_disp_px=BSPLINE_MAX_DISP, grid_nodes=BSPLINE_GRID_NODES)
        except Exception as e:
            print("B-spline refine skipped:", e)

    # ECC fine-tune (global mask)
    try:
        warp_mode = cv2.MOTION_AFFINE
        warp_matrix = np.eye(2,3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, pc["ECC_MAX_ITERS"], 1e-6)
        _, warp_matrix = cv2.findTransformECC(reference.astype(np.float32), aligned.astype(np.float32),
                                              warp_matrix, warp_mode, criteria, ref_mask, ECC_GAUSS_SIZE)
        aligned = cv2.warpAffine(aligned, warp_matrix, (W, H),
                                 flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if save_prefix and save_dir:
            save_transform_matrix(warp_matrix, os.path.join(save_dir, f"{save_prefix}__ecc.txt"))
    except cv2.error:
        pass

    # Optional: a second ECC focused on edges to fix tiny rotational/scale drift (great for cam5/6)
    if EDGE_ECC:
        try:
            edge_mask = (ref_edges > 0).astype(np.uint8) * 255
            if EDGE_DILATE > 0:
                edge_mask = cv2.dilate(edge_mask, np.ones((EDGE_DILATE, EDGE_DILATE), np.uint8))
            warp_matrix2 = np.eye(2,3, dtype=np.float32)
            criteria2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(pc["ECC_MAX_ITERS"]*0.6), 5e-7)
            _, warp_matrix2 = cv2.findTransformECC(reference.astype(np.float32), aligned.astype(np.float32),
                                                   warp_matrix2, cv2.MOTION_AFFINE, criteria2, edge_mask, ECC_GAUSS_SIZE)
            aligned = cv2.warpAffine(aligned, warp_matrix2, (W, H),
                                     flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            if save_prefix and save_dir:
                save_transform_matrix(warp_matrix2, os.path.join(save_dir, f"{save_prefix}__ecc_edges.txt"))
        except cv2.error:
            pass

    return aligned

def iterative_register(reference, moving, iterations=1, save_prefix=None, save_dir=None, fname_hint=None):
    aligned = register_image(reference, moving, save_prefix=save_prefix, save_dir=save_dir, fname_hint=fname_hint)
    for k in range(1, max(1, iterations)):
        iter_prefix = f"{save_prefix}__iter{k+1}" if save_prefix else None
        aligned = register_image(reference, aligned, save_prefix=iter_prefix, save_dir=save_dir, fname_hint=fname_hint)
    return aligned

# -------- Drive --------
base_once_results = {}

for fname in filenames:
    in_path = os.path.join(image_folder, fname)
    moving_image = img_as_float32(io.imread(in_path))

    if fname == reference_filename:
        io.imsave(os.path.join(output_dir, fname), reference_image)
        io.imsave(os.path.join(iter_dir, fname), reference_image)
        io.imsave(os.path.join(refined_dir, fname), reference_image)
        continue

    base_prefix = os.path.splitext(fname)[0]

    try:
        base_once = register_image(reference_image, moving_image,
                                   save_prefix=base_prefix, save_dir=output_dir, fname_hint=fname)
    except Exception as e:
        print(f"Base pass failed for {fname}: {e}")
        continue
    base_once_results[fname] = base_once
    io.imsave(os.path.join(output_dir, fname), base_once.astype(np.float32))

    try:
        current = moving_image.copy()
        for it in range(ITERATIONS):
            iter_prefix = f"{base_prefix}__iter{it+1}"
            current = register_image(reference_image, current,
                                     save_prefix=iter_prefix, save_dir=iter_dir, fname_hint=fname)
            if SAVE_INTERMEDIATE:
                io.imsave(os.path.join(iter_dir, f"{iter_prefix}.tiff"), current.astype(np.float32))
        final_iter = current
    except Exception as e:
        print(f"Iterative pass failed for {fname}: {e}")
        final_iter = base_once
    io.imsave(os.path.join(iter_dir, fname), final_iter.astype(np.float32))

    try:
        refined = sitk_diffeomorphic_refine_img(reference_image, final_iter) if HAVE_SITK else final_iter
    except Exception as e:
        print(f"Diffeomorphic refine failed for {fname}: {e}")
        refined = final_iter
    io.imsave(os.path.join(refined_dir, fname), refined.astype(np.float32))

if SAVE_CROPPED_OUTPUTS:
    print("Crop pipeline disabled in this run.")
else:
    print("Cropping disabled; not saving any cropped outputs.")

print("Registration completed. Registered images are in:", output_dir)
