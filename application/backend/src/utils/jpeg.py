"""JPEG encoding utilities using OpenCV."""

from __future__ import annotations

import cv2
import numpy as np


def encode_jpeg_rgb(image: np.ndarray, quality: int = 80) -> bytes:
    """Encode an RGB image to JPEG bytes.

    Args:
        image: HxWx3 numpy array in RGB channel order.
        quality: JPEG quality 1-100 (default 80).

    Returns:
        JPEG-encoded bytes.
    """
    # Convert RGB → BGR (OpenCV convention) and ensure contiguous memory layout.
    bgr = np.ascontiguousarray(image[:, :, ::-1])
    success, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        msg = "JPEG encoding failed"
        raise RuntimeError(msg)
    return buf.tobytes()


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """Render a ``uint16`` millimetre depth map as an RGB image for previews.

    Near is red and far is blue (turbo colormap), stretched between the 2nd and
    98th percentile of the valid depths in the frame; pixels without a depth
    reading (0) are black.

    Args:
        depth: HxW or HxWx1 depth map.

    Returns:
        HxWx3 uint8 RGB image.
    """
    depth = depth.reshape(depth.shape[:2])
    valid = depth > 0
    if not valid.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    near, far = np.percentile(depth[valid], (2, 98))
    scaled = (depth.astype(np.float32) - near) / max(float(far - near), 1.0)
    # Near is hot: invert so the colormap's red end is the closest surface.
    codes = (255 * (1.0 - np.clip(scaled, 0.0, 1.0))).astype(np.uint8)
    bgr = cv2.applyColorMap(codes, cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    return np.ascontiguousarray(bgr[:, :, ::-1])


def encode_jpeg_preview(image: np.ndarray, quality: int = 80) -> bytes:
    """Encode a store frame to JPEG for a preview: RGB as is, a ``uint16`` depth map colorized.

    Returns:
        JPEG-encoded bytes.
    """
    if image.dtype == np.uint16:
        image = colorize_depth(image)
    return encode_jpeg_rgb(image, quality)
