from pathlib import Path

import numpy as np
import pydicom
from PIL import Image


def load_dicom(path):
    dicom = pydicom.dcmread(path)
    image = dicom.pixel_array.astype(np.float32)

    if hasattr(dicom, "RescaleSlope"):
        image = image * float(dicom.RescaleSlope)

    if hasattr(dicom, "RescaleIntercept"):
        image = image + float(dicom.RescaleIntercept)

    if hasattr(dicom, "PhotometricInterpretation"):
        if dicom.PhotometricInterpretation == "MONOCHROME1":
            image = image.max() - image

    return image


def load_jpg(path):
    image = Image.open(path).convert("L")
    return np.asarray(image, dtype=np.float32)


def normalize_image(image):
    minimum = image.min()
    maximum = image.max()

    if maximum > minimum:
        image = (image - minimum) / (maximum - minimum)
    else:
        image = np.zeros_like(image)

    return image


def resize_image(image, size=(224, 224)):
    image = Image.fromarray((image * 255).astype(np.uint8))
    image = image.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def preprocess_image(path, size=(224, 224)):
    path = Path(path)

    if path.suffix.lower() == ".dcm":
        image = load_dicom(path)
    elif path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
        image = load_jpg(path)
    else:
        raise ValueError(f"Unsupported image format: {path.suffix}")

    image = normalize_image(image)
    image = resize_image(image, size)

    return image