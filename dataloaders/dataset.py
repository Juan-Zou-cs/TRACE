import os
import sys
import math
import random
import itertools
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
from torchvision import transforms

import augmentations as augmentations
from augmentations.ctaugment import OPS


IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def _is_image_file(p):
    return Path(p).suffix.lower() in IMG_EXTS


def _read_gray_image(path):
    img = Image.open(path).convert("L")
    return np.asarray(img)


def _normalize_image(img):
    img = img.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    img = np.clip(img, 0.0, 1.0)
    return img


def _binarize_mask(mask):
    mask = mask.astype(np.float32)
    if mask.max() > 1.5:
        label = (mask > 128).astype(np.uint8)
    else:
        label = (mask > 0.5).astype(np.uint8)
    return label


def _clean_stem(stem):
    s = stem.lower()

    remove_suffixes = [
        "_mask", "-mask", " mask",
        "_masks", "-masks",
        "_label", "-label", " label",
        "_labels", "-labels",
        "_gt", "-gt", " gt",
        "_seg", "-seg",
        "_manual", "-manual",
        "_annotation", "-annotation",
    ]

    changed = True
    while changed:
        changed = False
        for suf in remove_suffixes:
            if s.endswith(suf):
                s = s[: -len(suf)]
                changed = True

    return s


def _list_image_files(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    files = []
    for ext in IMG_EXTS:
        files.extend(folder.rglob(f"*{ext}"))
        files.extend(folder.rglob(f"*{ext.upper()}"))
    files = sorted(list(set(files)))
    return files


def _pair_files(image_files, mask_files):
    mask_map = {}
    for m in mask_files:
        key = _clean_stem(m.stem)
        mask_map[key] = m

    pairs = []
    for img in image_files:
        key = _clean_stem(img.stem)
        if key in mask_map:
            pairs.append((str(img), str(mask_map[key])))

    if len(pairs) == 0 and len(image_files) == len(mask_files):
        pairs = [(str(i), str(m)) for i, m in zip(sorted(image_files), sorted(mask_files))]

    return sorted(pairs, key=lambda x: Path(x[0]).name)


def _find_pairs_from_split_dir(split_dir):
    split_dir = Path(split_dir)
    if not split_dir.exists():
        return []

    image_dir_names = ["images", "image", "imgs", "img"]
    mask_dir_names = ["masks", "mask", "labels", "label", "gt", "gts"]

    for img_name in image_dir_names:
        for mask_name in mask_dir_names:
            img_dir = split_dir / img_name
            mask_dir = split_dir / mask_name
            if img_dir.exists() and mask_dir.exists():
                image_files = _list_image_files(img_dir)
                mask_files = _list_image_files(mask_dir)
                pairs = _pair_files(image_files, mask_files)
                if len(pairs) > 0:
                    return pairs

    all_files = _list_image_files(split_dir)
    image_files = []
    mask_files = []

    for p in all_files:
        parts = [x.lower() for x in p.parts]
        path_str = str(p).lower()

        is_mask = (
            "mask" in path_str
            or "label" in path_str
            or "gt" in parts
            or "gts" in parts
            or "seg" in path_str
        )

        is_image = (
            "image" in path_str
            or "images" in parts
            or "img" in path_str
            or "imgs" in parts
        )

        if is_mask:
            mask_files.append(p)
        elif is_image:
            image_files.append(p)

    pairs = _pair_files(image_files, mask_files)
    return pairs


def _find_pairs_old_train_test_style(base_dir, split):
    """
    兼容旧格式：
        root/
            XXXTrainDataset/
                images/
                masks/
            XXXTestDataset/
                images/
                masks/
    """
    base_dir = Path(base_dir)
    pairs = []

    if split in ["train", "val"]:
        dataset_dirs = [
            base_dir / x
            for x in os.listdir(base_dir)
            if x.endswith("TrainDataset") and (base_dir / x).is_dir()
        ]

        for d in dataset_dirs:
            p = _find_pairs_from_split_dir(d)
            pairs.extend(p)

        pairs = sorted(pairs, key=lambda x: Path(x[0]).name)

        if split == "train":
            pairs = [p for i, p in enumerate(pairs) if i % 5 != 0]
        else:
            pairs = [p for i, p in enumerate(pairs) if i % 5 == 0]

    elif split == "test":
        dataset_dirs = [
            base_dir / x
            for x in os.listdir(base_dir)
            if x.endswith("TestDataset") and (base_dir / x).is_dir()
        ]

        for d in dataset_dirs:
            p = _find_pairs_from_split_dir(d)
            pairs.extend(p)

        pairs = sorted(pairs, key=lambda x: Path(x[0]).name)

    return pairs


def _find_pairs(base_dir, split):
    """
    优先支持新格式：
        root/train/images, root/train/masks
        root/val/images, root/val/masks
        root/test/images, root/test/masks

    若找不到，再兼容旧格式：
        root/*TrainDataset/images, root/*TrainDataset/masks
        root/*TestDataset/images, root/*TestDataset/masks
    """
    base_dir = Path(base_dir)

    split_candidates = [
        base_dir / split,
        base_dir / split.lower(),
        base_dir / split.upper(),
        base_dir / split.capitalize(),
    ]

    for sd in split_candidates:
        pairs = _find_pairs_from_split_dir(sd)
        if len(pairs) > 0:
            return pairs

    pairs = _find_pairs_old_train_test_style(base_dir, split)
    return pairs


class SyntheticSegDataset(Dataset):
    """
    Read diffusion-generated image-mask pairs from a separate folder.

    Expected structure:
        synthetic_path/
            images/
                00000.png
            masks/
                00000.png

    Return:
        image: [1, H, W], float32, range [0, 1]
        label: [H, W], int64, values {0, 1}
    """

    def __init__(self, root, patch_size=(256, 256), max_num=0):
        super().__init__()
        self.root = Path(root)

        if isinstance(patch_size, (list, tuple)):
            self.patch_h, self.patch_w = int(patch_size[0]), int(patch_size[1])
        else:
            self.patch_h, self.patch_w = int(patch_size), int(patch_size)

        self.image_dir = self.root / "images"
        self.mask_dir = self.root / "masks"

        if not self.image_dir.exists() or not self.mask_dir.exists():
            raise FileNotFoundError(
                "Synthetic dataset requires folders: {}/images and {}/masks".format(
                    str(self.root), str(self.root)
                )
            )

        image_files = _list_image_files(self.image_dir)
        mask_files = _list_image_files(self.mask_dir)

        pairs = _pair_files(image_files, mask_files)

        if max_num is not None and int(max_num) > 0:
            pairs = pairs[: int(max_num)]

        if len(pairs) == 0:
            raise RuntimeError(
                "No valid synthetic image-mask pairs found in {}".format(str(self.root))
            )

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def _load_image(self, path):
        img = Image.open(path).convert("L")
        img = img.resize((self.patch_w, self.patch_h), resample=Image.BILINEAR)
        img = np.asarray(img)
        img = _normalize_image(img)
        img = torch.from_numpy(img).unsqueeze(0).float()
        return img

    def _load_mask(self, path):
        mask = Image.open(path).convert("L")
        mask = mask.resize((self.patch_w, self.patch_h), resample=Image.NEAREST)
        mask = np.asarray(mask)
        mask = _binarize_mask(mask)
        mask = torch.from_numpy(mask).long()
        return mask

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = self._load_image(img_path)
        label = self._load_mask(mask_path)
        return {
            "image": image,
            "label": label,
            "idx": idx,
        }


class BaseDataSets(Dataset):
    def __init__(
        self,
        base_dir=None,
        split="train",
        num=None,
        transform=None,
        ops_weak=None,
        ops_strong=None,
    ):
        self._base_dir = base_dir
        self.sample_list = []
        self.split = split
        self.transform = transform
        self.ops_weak = ops_weak
        self.ops_strong = ops_strong

        assert bool(ops_weak) == bool(
            ops_strong
        ), "For using CTAugment learned policies, provide both weak and strong batch augmentation policy"

        if base_dir is None:
            raise ValueError("base_dir is None")

        if not os.path.exists(base_dir):
            raise FileNotFoundError("Dataset root does not exist: {}".format(base_dir))

        self.pairs = _find_pairs(base_dir, split)

        if num is not None and split == "train":
            self.pairs = self.pairs[: int(num)]

        self.image_files = [p[0] for p in self.pairs]
        self.label_files = [p[1] for p in self.pairs]
        self.sample_list = self.image_files

        if len(self.pairs) == 0:
            raise RuntimeError(
                "\nNo image-mask pairs found for split='{}' in root='{}'.\n"
                "Please check your dataset structure. Supported examples:\n"
                "  root/train/images + root/train/masks\n"
                "  root/val/images   + root/val/masks\n"
                "  root/test/images  + root/test/masks\n"
                "or old style:\n"
                "  root/*TrainDataset/images + root/*TrainDataset/masks\n"
                "  root/*TestDataset/images  + root/*TestDataset/masks\n".format(
                    split, base_dir
                )
            )

        print("{} total {} samples".format(split, len(self.sample_list)))

    def __len__(self):
        return len(self.sample_list)

    def _load_pair(self, idx):
        img_path, mask_path = self.pairs[idx]

        img = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        img = img.resize((256, 256), Image.LANCZOS)
        mask = mask.resize((256, 256), Image.NEAREST)

        image = np.asarray(img)
        label = np.asarray(mask)

        image = _normalize_image(image)
        label = _binarize_mask(label)

        return image, label, img_path

    def __getitem__(self, idx):
        image, label, img_path = self._load_pair(idx)

        sample = {
            "image": image,
            "label": label,
            "idx": idx,
            "case": Path(img_path).stem,
        }

        if self.split == "train":
            if None not in (self.ops_weak, self.ops_strong):
                sample = self.transform(sample, self.ops_weak, self.ops_strong)
            elif self.transform is not None:
                sample = self.transform(sample)

        return sample


def random_rot_flip(image, label=None):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()

    if label is not None:
        label = np.rot90(label, k)
        label = np.flip(label, axis=axis).copy()
        return image, label
    else:
        return image


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=1, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


def color_jitter(image):
    if not torch.is_tensor(image):
        np_to_tensor = transforms.ToTensor()
        image = np_to_tensor(image)

    s = 1.0
    jitter = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
    return jitter(image)


def rot90_rand_pair(image: torch.Tensor, label: torch.Tensor):
    k = int(torch.randint(0, 4, (1,)).item())
    image = torch.rot90(image, k, dims=(-2, -1))
    label = torch.rot90(label, k, dims=(-2, -1))
    return image, label


def fft_amplitude_perturb(x: torch.Tensor, strength=0.15):
    if x.dim() == 3:
        X = torch.fft.rfft2(x)
        A = torch.abs(X)
        P = torch.angle(X)
        noise = (torch.randn_like(A) * float(strength)).clamp(-0.5, 0.5)
        A2 = A * (1.0 + noise)
        X2 = A2 * torch.exp(1j * P)
        return torch.fft.irfft2(X2, s=x.shape[-2:])

    if x.dim() == 4:
        ys = [fft_amplitude_perturb(x[b], strength) for b in range(int(x.shape[0]))]
        return torch.stack(ys, dim=0)

    return x


def _sobel_grad_mag(img: torch.Tensor):
    kx = torch.tensor(
        [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
        device=img.device,
        dtype=img.dtype,
    ).view(1, 1, 3, 3)

    ky = torch.tensor(
        [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
        device=img.device,
        dtype=img.dtype,
    ).view(1, 1, 3, 3)

    gx = F.conv2d(img, kx, padding=1)
    gy = F.conv2d(img, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def _dilate(mask: torch.Tensor, k=9):
    k = int(k)
    out = F.max_pool2d(mask.float(), kernel_size=k, stride=1, padding=k // 2)
    return (out[..., : mask.shape[-2], : mask.shape[-1]] > 0).float()


def make_fake_edge_mask(
    img: torch.Tensor,
    gt: torch.Tensor,
    inner_k=5,
    outer_k=23,
    thickness_k=9,
    seed_q=0.85,
    close_k=11,
    min_area=600,
):
    device = img.device
    B, _, H, W = img.shape

    gt1 = gt.unsqueeze(1).float()
    bg = (gt1 < 0.5).float()

    ring_outer = _dilate(gt1, k=outer_k)
    ring_inner = _dilate(gt1, k=inner_k)
    ring_out = (ring_outer - ring_inner).clamp(0, 1) * bg

    edge_core = (_dilate(gt1, k=inner_k) - _dilate(gt1, k=max(1, inner_k - 4))).clamp(0, 1)
    support = (ring_out + edge_core).clamp(0, 1)

    grad = _sobel_grad_mag(img) * support

    outs = []
    st_close = np.ones((int(close_k), int(close_k)), dtype=np.uint8)
    st_thick = np.ones((int(thickness_k), int(thickness_k)), dtype=np.uint8)

    for b in range(B):
        g = grad[b, 0].detach().cpu().numpy()
        vals = g[g > 0]

        if vals.size < 20:
            outs.append(torch.zeros((1, H, W), device=device))
            continue

        thr = np.quantile(vals, float(seed_q))
        seed = (g >= thr).astype(np.uint8)
        seed = ndimage.binary_closing(seed, structure=st_close).astype(np.uint8)
        band = ndimage.binary_dilation(seed, structure=st_thick).astype(np.uint8)

        ring_np = support[b, 0].detach().cpu().numpy().astype(np.uint8)
        band = (band & ring_np).astype(np.uint8)

        edge_np = edge_core[b, 0].detach().cpu().numpy().astype(np.uint8)
        band = np.logical_or(band, edge_np).astype(np.uint8)

        if band.sum() > 0:
            noise = np.random.rand(H, W).astype(np.float32)
            noise = ndimage.gaussian_filter(noise, sigma=1.5)
            thr_n = np.quantile(noise[band > 0], 0.5)
            band = np.logical_and(band, noise >= thr_n).astype(np.uint8)
            band = ndimage.binary_closing(
                band, structure=np.ones((3, 3), dtype=np.uint8)
            ).astype(np.uint8)
            band = ndimage.binary_dilation(
                band, structure=np.ones((3, 3), dtype=np.uint8)
            ).astype(np.uint8)

        cc, n = ndimage.label(band)

        if n == 0:
            outs.append(torch.zeros((1, H, W), device=device))
            continue

        areas = [(cc == i).sum() for i in range(1, n + 1)]
        keep = [i + 1 for i, a in enumerate(areas) if a >= int(min_area)]

        if len(keep) == 0:
            outs.append(torch.zeros((1, H, W), device=device))
            continue

        keep_id = max(keep, key=lambda i: areas[i - 1])
        out = (cc == keep_id).astype(np.uint8)
        outs.append(torch.from_numpy(out).to(device=device).float().unsqueeze(0))

    return torch.stack(outs, dim=0)


def make_decoy_mask_blob(
    img: torch.Tensor,
    gt: torch.Tensor,
    band_k=25,
    num_samples=64,
    min_area=400,
):
    device = img.device
    B, _, H, W = img.shape

    decoys = []

    for b in range(B):
        m = gt[b]

        if float(m.sum().item()) < 1.0:
            decoys.append(torch.zeros((1, H, W), device=device))
            continue

        ys, xs = (m > 0).nonzero(as_tuple=True)
        y0 = int(ys.min().item())
        y1 = int(ys.max().item())
        x0 = int(xs.min().item())
        x1 = int(xs.max().item())

        h = max(4, y1 - y0 + 1)
        w = max(4, x1 - x0 + 1)

        cy0 = 0.5 * (y0 + y1)
        cx0 = 0.5 * (x0 + x1)

        sy = max(4.0, 0.5 * h)
        sx = max(4.0, 0.5 * w)

        ty0 = max(0, int(round(cy0 - sy)))
        ty1 = min(H, int(round(cy0 + sy)))
        tx0 = max(0, int(round(cx0 - sx)))
        tx1 = min(W, int(round(cx0 + sx)))

        template = img[b, 0, ty0:ty1, tx0:tx1]
        th, tw = int(template.shape[-2]), int(template.shape[-1])

        if th < 4 or tw < 4:
            decoys.append(torch.zeros((1, H, W), device=device))
            continue

        gt_np = m.detach().cpu().numpy().astype(np.uint8)
        dist = ndimage.distance_transform_edt(1 - gt_np)
        far = torch.from_numpy((dist > float(band_k)).astype(np.uint8)).to(device=device)

        bg = (m == 0).float()
        cand = (bg * far).float()

        ys_c, xs_c = (cand > 0).nonzero(as_tuple=True)

        if ys_c.numel() == 0:
            decoys.append(torch.zeros((1, H, W), device=device))
            continue

        idx = torch.randperm(ys_c.numel(), device=ys_c.device)[: int(num_samples)]
        ys_c = ys_c[idx].cpu().numpy()
        xs_c = xs_c[idx].cpu().numpy()

        best_loss = None
        best_center = None
        img_b = img[b, 0]

        for yy, xx in zip(ys_c, xs_c):
            cy = int(yy)
            cx = int(xx)

            y_start = cy - th // 2
            x_start = cx - tw // 2
            y_end = y_start + th
            x_end = x_start + tw

            if y_start < 0 or x_start < 0 or y_end > H or x_end > W:
                continue

            if gt[b, y_start:y_end, x_start:x_end].max() > 0:
                continue

            patch = img_b[y_start:y_end, x_start:x_end]

            if patch.shape != template.shape:
                continue

            diff = (patch - template).pow(2).mean().item()

            if best_loss is None or diff < best_loss:
                best_loss = diff
                best_center = (cy, cx)

        if best_center is None:
            decoys.append(torch.zeros((1, H, W), device=device))
            continue

        cy, cx = best_center

        gt_area = float((m > 0).sum().item())
        ry_base = 0.5 * float(th)
        rx_base = 0.5 * float(tw)
        base_est = math.pi * ry_base * rx_base + 1e-6

        if gt_area > 0.0:
            s_max = min(1.0, math.sqrt(gt_area / base_est))
        else:
            s_max = 1.0

        s_min = 0.4

        if s_max < s_min:
            s_max = s_min

        scale = float(np.random.uniform(s_min, s_max))
        aspect = float(np.random.uniform(0.7, 1.3))

        ry = max(2.0, ry_base * scale)
        rx = max(2.0, rx_base * scale * aspect)
        ang = float(np.random.uniform(-30.0, 30.0)) * np.pi / 180.0

        yy_np, xx_np = np.ogrid[:H, :W]
        dy_np = yy_np.astype(np.float32) - float(cy)
        dx_np = xx_np.astype(np.float32) - float(cx)

        dxr = dx_np * np.cos(ang) + dy_np * np.sin(ang)
        dyr = -dx_np * np.sin(ang) + dy_np * np.cos(ang)

        base = (dxr * dxr) / (rx * rx + 1e-6) + (dyr * dyr) / (ry * ry + 1e-6) <= 1.0

        noise = np.random.rand(H, W).astype(np.float32)
        noise = ndimage.gaussian_filter(noise, sigma=2.0)

        if base.sum() > 0:
            thr_n = np.quantile(noise[base], 0.35)
        else:
            thr_n = np.quantile(noise, 0.7)

        blob = (base & (noise >= thr_n)).astype(np.uint8)
        blob = ndimage.binary_closing(
            blob, structure=np.ones((3, 3), dtype=np.uint8)
        ).astype(np.uint8)

        area = int(blob.sum())

        if area < int(min_area):
            decoys.append(torch.zeros((1, H, W), device=device))
            continue

        mask = torch.from_numpy(blob).to(device=device).float()
        decoys.append(mask.unsqueeze(0))

    return torch.stack(decoys, dim=0)


def make_decoy_mask(img: torch.Tensor, gt: torch.Tensor, band_k=9, top_p=0.08):
    return make_decoy_mask_blob(img, gt)


def dnl_loss(logits: torch.Tensor, decoy_mask: torch.Tensor, phase: str, tau=0.7):
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    m = decoy_mask

    if float(m.sum().item()) < 1.0:
        return logits.new_tensor(0.0)

    if phase == "bait":
        return -(torch.log(prob.clamp_min(1e-6)) * m).sum() / (m.sum() + 1e-6)

    confident = (prob > float(tau)).float() * m

    if float(confident.sum().item()) < 1.0:
        return logits.new_tensor(0.0)

    return -(torch.log((1.0 - prob).clamp_min(1e-6)) * confident).sum() / (
        confident.sum() + 1e-6
    )


class MultiViewHardAugmentDNC(object):
    def __init__(
        self,
        output_size,
        fft_strength=0.15,
        rot_prob=1.0,
        labeled_set=None,
    ):
        self.output_size = output_size
        self.fft_strength = float(fft_strength)
        self.rot_prob = float(rot_prob)
        self.labeled_set = set(labeled_set) if labeled_set is not None else None

    def __call__(self, sample):
        idx = sample.get("idx", None)
        is_labeled = (self.labeled_set is None) or (idx in self.labeled_set)

        image, label = sample["image"], sample["label"]
        image = self.resize_img(image)
        label = self.resize_lab(label)

        image_t = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label_t = torch.from_numpy(label.astype(np.uint8)).long()

        if not is_labeled:
            return {
                "image": image_t,
                "label": label_t,
                "image_fft": image_t,
                "image_rot": image_t,
                "label_rot": label_t,
                "idx": idx,
            }

        fft = fft_amplitude_perturb(image_t, strength=self.fft_strength)

        if fft.dim() == 4:
            fft = fft[0]

        rot_img = image_t
        rot_lab = label_t

        if random.random() < self.rot_prob:
            rot_img, rot_lab = rot90_rand_pair(image_t, label_t)

        return {
            "image": image_t,
            "label": label_t,
            "image_fft": fft,
            "image_rot": rot_img,
            "label_rot": rot_lab,
            "idx": idx,
        }

    def resize_img(self, image):
        x, y = image.shape
        if int(x) == int(self.output_size[0]) and int(y) == int(self.output_size[1]):
            return image
        return zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)

    def resize_lab(self, label):
        x, y = label.shape
        if int(x) == int(self.output_size[0]) and int(y) == int(self.output_size[1]):
            return label
        return zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)


class CTATransform(object):
    def __init__(self, output_size, cta):
        self.output_size = output_size

    def __call__(self, sample, ops_weak, ops_strong):
        image, label = sample["image"], sample["label"]
        idx = sample.get("idx", None)

        image = self.resize(image)
        label = self.resize(label)

        to_tensor = transforms.ToTensor()

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))

        image_weak = augmentations.cta_apply(transforms.ToPILImage()(image), ops_weak)
        image_strong = augmentations.cta_apply(image_weak, ops_strong)

        label_aug = augmentations.cta_apply(transforms.ToPILImage()(label), ops_weak)
        label_aug = to_tensor(label_aug).squeeze(0)
        label_aug = torch.round(255 * label_aug).long()

        sample = {
            "image_weak": to_tensor(image_weak),
            "image_strong": to_tensor(image_strong),
            "label_aug": label_aug,
            "idx": idx,
        }
        return sample

    def cta_apply(self, pil_img, ops):
        if ops is None:
            return pil_img
        for op, args in ops:
            pil_img = OPS[op].f(pil_img, *args)
        return pil_img

    def resize(self, image):
        x, y = image.shape
        return zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]
        idx = sample.get("idx", None)
        case = sample.get("case", "")

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)

        x, y = image.shape

        image = zoom(
            image,
            (self.output_size[0] / x, self.output_size[1] / y),
            order=3,
        )

        label = zoom(
            label,
            (self.output_size[0] / x, self.output_size[1] / y),
            order=0,
        )

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0).float()
        label = torch.from_numpy(label.astype(np.uint8)).long()

        sample = {
            "image": image,
            "label": label,
            "idx": idx,
            "case": case,
        }
        return sample


class WeakStrongAugment(object):
    """
    returns weakly and strongly augmented images
    """

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]
        idx = sample.get("idx", None)

        image = self.resize(image)
        label = self.resize(label)

        image_weak, label = random_rot_flip(image, label)
        image_strong = color_jitter(image_weak).type("torch.FloatTensor")

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        image_weak = torch.from_numpy(image_weak.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8)).long()

        sample = {
            "image": image,
            "image_weak": image_weak,
            "image_strong": image_strong,
            "label_aug": label,
            "idx": idx,
        }
        return sample

    def resize(self, image):
        x, y = image.shape
        return zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)


class TwoStreamBatchSampler(Sampler):
    """
    Iterate two sets of indices.

    primary_indices 一般是 labeled indices。
    secondary_indices 一般是 unlabeled indices。

    修复点：
    1. labeled 数量小于 labeled_bs 时，不再 assert 崩溃，而是有放回采样补齐；
    2. 如果 labeled 数量为 0，会给出明确报错；
    3. 如果 unlabeled 数量为 0，也会给出明确报错。
    """

    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = list(primary_indices)
        self.secondary_indices = list(secondary_indices)

        self.secondary_batch_size = int(secondary_batch_size)
        self.primary_batch_size = int(batch_size) - int(secondary_batch_size)

        if self.primary_batch_size <= 0:
            raise ValueError(
                "primary_batch_size must be > 0. "
                "Please check batch_size and labeled_bs."
            )

        if self.secondary_batch_size <= 0:
            raise ValueError(
                "secondary_batch_size must be > 0. "
                "Please check batch_size and labeled_bs."
            )

        if len(self.primary_indices) == 0:
            raise RuntimeError(
                "No labeled samples found. "
                "This is usually caused by int(len(db_train) * labeled_num) == 0 "
                "or dataset path not being loaded correctly."
            )

        if len(self.secondary_indices) == 0:
            raise RuntimeError(
                "No unlabeled samples found. "
                "Please make sure labeled_num is smaller than total train samples."
            )

        if len(self.primary_indices) < self.primary_batch_size:
            print(
                "[Warning] labeled samples ({}) < labeled batch size ({}). "
                "TwoStreamBatchSampler will sample labeled data with replacement.".format(
                    len(self.primary_indices), self.primary_batch_size
                )
            )

        if len(self.secondary_indices) < self.secondary_batch_size:
            print(
                "[Warning] unlabeled samples ({}) < unlabeled batch size ({}). "
                "TwoStreamBatchSampler will reuse unlabeled data across batches.".format(
                    len(self.secondary_indices), self.secondary_batch_size
                )
            )

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices, min_len=self.primary_batch_size)
        secondary_iter = iterate_eternally(self.secondary_indices)

        return (
            list(primary_batch) + list(secondary_batch)
            for (primary_batch, secondary_batch) in zip(
                grouper(primary_iter, self.primary_batch_size),
                grouper(secondary_iter, self.secondary_batch_size),
            )
        )

    def __len__(self):
        return max(1, len(self.primary_indices) // self.primary_batch_size)


def iterate_once(iterable, min_len=None):
    indices = np.asarray(list(iterable))

    if len(indices) == 0:
        raise RuntimeError("iterate_once received empty indices.")

    if min_len is not None and len(indices) < int(min_len):
        return np.random.choice(indices, size=int(min_len), replace=True)

    return np.random.permutation(indices)


def iterate_eternally(indices):
    indices = np.asarray(list(indices))

    if len(indices) == 0:
        raise RuntimeError("iterate_eternally received empty indices.")

    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    args = [iter(iterable)] * int(n)
    return zip(*args)