"""Run the Hugging Face model apart from FAISS's native OpenMP runtime."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from PIL import ImageOps


class ViTEncoder:
    def __init__(self, model_name: str, device: str):
        self.name = model_name
        self.worker = ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn"),
            initializer=_initialise, initargs=(model_name, device),
        )

    def encode(self, images):
        # Resize large captures before pickling the RGB images for the worker.
        # The model processor still performs its own model-specific resize and normalisation.
        bounded = [ImageOps.contain(image, (1024, 1024)) if max(image.size) > 1024 else image
                   for image in images]
        return self.worker.submit(_encode, bounded).result()

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)


def _initialise(name, device):
    import torch
    from transformers import AutoImageProcessor, AutoModel

    global model, processor, model_device
    model_id, separator, revision = name.partition("@")
    options = {"revision": revision} if separator else {}
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    processor = AutoImageProcessor.from_pretrained(model_id, use_fast=False, **options)
    model = AutoModel.from_pretrained(model_id, use_safetensors=True, **options).to(device).eval()
    model_device = device


def _encode(images):
    import torch

    with torch.inference_mode():
        inputs = processor(images=images, return_tensors="pt").to(model_device)
        output = model(**inputs)
        return output.last_hidden_state[:, 0].float().cpu().numpy()
