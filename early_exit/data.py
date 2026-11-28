"""Prepare binary crop labels from PaveCrack1300 pixel masks."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import INPUT_SIZE


BASE = "https://data.mendeley.com/public-files/datasets/8b27pdcxv7/files/"
ARCHIVES = {
    "images": ("04aea321-465d-42cb-8eb9-22208c1bd008",
               "71d6c00dab1b411750ad7fb192b8e32e0f62132bbe538575c93e342583b33969"),
    "masks": ("4bde850a-bd3f-4a66-a2ff-2c3ed7e3e6ae",
              "9e6c4bff7ee8ddacaee62c7b55791c221dc4a90255bfd8d7b67bf177f2acefd8"),
}
CLIENTS = ("clear", "reduced_detail", "low_contrast")
CROP_SIZE = 128


def archive_path(root, name):
    root.mkdir(parents=True, exist_ok=True)
    path = root / (name + ".zip")
    identifier, checksum = ARCHIVES[name]
    if not path.exists():
        temporary = path.with_suffix(".part")
        url = BASE + identifier + "/file_downloaded"
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(path)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {path}. Delete it and download again.")
    return path


def split_parents(root, seed, parent_count):
    with zipfile.ZipFile(archive_path(root, "images")) as image_zip:
        parents = sorted(Path(name).stem for name in image_zip.namelist() if name.endswith(".jpg"))
    if not 30 <= parent_count <= len(parents):
        raise ValueError(f"Choose between 30 and {len(parents)} source images.")
    rng = np.random.default_rng(seed)
    parent_groups = np.array_split(rng.permutation(parents)[:parent_count], len(CLIENTS))
    by_client = {}
    for name, group in zip(CLIENTS, parent_groups):
        end_train, end_val = int(len(group) * 0.70), int(len(group) * 0.85)
        by_client[name] = dict(zip(("train", "val", "test"), np.split(group, [end_train, end_val])))
    return by_client


def prepare(root, selected_parents):
    fingerprint = hashlib.sha256(",".join(sorted(selected_parents)).encode()).hexdigest()[:16]
    cache = root / f"pavecrack-crops-32-{fingerprint}.npz"
    if cache.exists():
        return cache
    images_path = archive_path(root, "images")
    masks_path = archive_path(root, "masks")
    images, labels, parents = [], [], []
    with zipfile.ZipFile(images_path) as image_zip, zipfile.ZipFile(masks_path) as mask_zip:
        for parent in sorted(selected_parents):
            with Image.open(io.BytesIO(image_zip.read(f"images/{parent}.jpg"))) as raw_image:
                image = raw_image.convert("RGB")
            with Image.open(io.BytesIO(mask_zip.read(f"masks/{parent}.png"))) as raw_mask:
                mask = np.asarray(raw_mask.convert("L")) > 0
            height, width = mask.shape
            for top in range(0, height, CROP_SIZE):
                for left in range(0, width, CROP_SIZE):
                    box = (left, top, left + CROP_SIZE, top + CROP_SIZE)
                    coverage = mask[top:box[3], left:box[2]].mean()
                    if 0 < coverage < 0.01:
                        continue
                    crop = image.crop(box).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
                    images.append(np.asarray(crop))
                    labels.append(int(coverage >= 0.01))
                    parents.append(parent)
    temporary = cache.with_suffix(".tmp.npz")
    np.savez(temporary, images=np.asarray(images), labels=np.asarray(labels), parents=np.asarray(parents))
    temporary.replace(cache)
    return cache


def split_clients(root, seed, parent_count):
    parent_splits = split_parents(root, seed, parent_count)
    selected = np.concatenate([ids for splits in parent_splits.values() for ids in splits.values()])
    with np.load(prepare(root, selected)) as data:
        images, labels, parents = data["images"], data["labels"], data["parents"]
    clients = {}
    for client_name, split_groups in parent_splits.items():
        splits = {}
        for split_name, parent_ids in split_groups.items():
            rows = np.isin(parents, parent_ids)
            x = torch.from_numpy(images[rows]).permute(0, 3, 1, 2).float().div_(255)
            if client_name == "reduced_detail":
                x = torch.nn.functional.avg_pool2d(x, 2)
                x = torch.nn.functional.interpolate(x, size=INPUT_SIZE, mode="bilinear", align_corners=False)
            elif client_name == "low_contrast":
                x = 0.36 * x + 0.32
            y = torch.from_numpy(labels[rows])
            if y.unique().numel() != 2:
                raise ValueError(f"Expected both classes in {client_name}/{split_name}.")
            splits[split_name] = x.sub_(0.5).mul_(2), y
        clients[client_name] = splits
    return clients


def pooled(clients, split):
    pairs = [client[split] for client in clients.values()]
    return tuple(torch.cat(items) for items in zip(*pairs))
