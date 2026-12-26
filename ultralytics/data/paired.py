from pathlib import Path

import cv2
import numpy as np


def infrared_path(visible_path):
    path = Path(visible_path)
    for folder in path.parents:
        if folder.name == "images":
            return folder.with_name("image") / path.relative_to(folder)
    raise ValueError(f"Expected a visible file under images/ with a matching infrared file under image/: {path}")


def pair_with_infrared(visible_path, visible):
    if visible is None:
        raise FileNotFoundError(f"Missing or unreadable visible image: {visible_path}")
    path = infrared_path(visible_path)
    infrared = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if infrared is None:
        raise FileNotFoundError(f"Missing or unreadable infrared image: {path}")
    if infrared.shape != visible.shape:
        raise ValueError(f"Paired images must have equal shapes: {path} {infrared.shape}, {visible_path} {visible.shape}")
    if not (np.array_equal(infrared[..., 0], infrared[..., 1]) and np.array_equal(infrared[..., 1], infrared[..., 2])):
        raise ValueError(f"Expected a grayscale infrared image with identical channels: {path}")
    return np.concatenate((infrared, visible), axis=-1)


def swap_rb(image):
    if image.shape[-1] == 6:
        return image[..., [2, 1, 0, 5, 4, 3]]
    return image[..., ::-1]
