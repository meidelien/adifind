"""Regression coverage for many WSI workers sharing one model predictor."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models import CustomBatchPredictor, DefaultPredictor


def make_predictor(monkeypatch, device='cpu'):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.peak_active = 0
            self.guard = Lock()
            self.fail_next = False

        def forward(self, inputs):
            with self.guard:
                self.active += 1
                self.peak_active = max(self.peak_active, self.active)
            try:
                # Release the GIL while a forward pass is active, so concurrent
                # worker calls overlap reliably if predictor serialization breaks.
                sleep(0.01)
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError('injected model failure')
                assert not torch.is_grad_enabled()
                return [dict(value=entry['image'].sum(), height=entry['height'],
                             width=entry['width']) for entry in inputs]
            finally:
                with self.guard:
                    self.active -= 1

    def initialize(self, cfg):
        self.model = Model()
        self.input_format = 'BGR'
        self.aug = SimpleNamespace(get_transform=lambda _: SimpleNamespace(apply_image=lambda x: x))

    monkeypatch.setattr(DefaultPredictor, '__init__', initialize)
    return CustomBatchPredictor(SimpleNamespace(MODEL=SimpleNamespace(DEVICE=device)))


def test_shared_predictor_bounds_forward_calls_and_preserves_batches(monkeypatch):
    predictor = make_predictor(monkeypatch)
    barrier = Barrier(12)

    def worker(index):
        barrier.wait(timeout=10)
        images = [np.full((7, 9, 3), index, dtype=np.uint8),
                  np.full((5, 6, 3), index + 1, dtype=np.uint8)]
        return predictor(images)

    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(worker, index) for index in range(12)]
        results = [future.result(timeout=15) for future in futures]
    assert predictor.model.peak_active == 1
    for index, outputs in enumerate(results):
        assert outputs[0]['value'].item() == 7 * 9 * 3 * index
        assert outputs[1]['value'].item() == 5 * 6 * 3 * (index + 1)
        assert (outputs[0]['height'], outputs[0]['width']) == (7, 9)


def test_predictor_releases_lock_after_model_error(monkeypatch):
    predictor = make_predictor(monkeypatch)
    predictor.model.fail_next = True
    image = np.ones((7, 9, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match='injected model failure'):
        predictor([image])
    assert predictor._inference_lock.acquire(blocking=False)
    predictor._inference_lock.release()
    assert predictor([image])[0]['value'].item() == image.sum()


@pytest.mark.cuda
def test_gpu_preprocessing_and_shared_predictor_complete_from_30_workers(monkeypatch):
    from optimizations import gpu_acceleration as gpu

    if not torch.cuda.is_available() or not gpu.CUPY_AVAILABLE:
        pytest.skip('CUDA PyTorch and CuPy required')
    device_id = torch.cuda.current_device()
    predictor = make_predictor(monkeypatch, device=f'cuda:{device_id}')
    image = np.random.default_rng(17).integers(0, 256, (128, 131, 3), dtype=np.uint8)
    expected = gpu.cpu_window_preprocessing(image)
    barrier = Barrier(30)

    def worker(_):
        barrier.wait(timeout=15)
        processed = gpu.gpu_window_preprocessing(image, device_id=device_id, require_gpu=True)
        np.testing.assert_array_equal(processed, expected)
        return predictor([processed])[0]['value'].item()

    with ThreadPoolExecutor(max_workers=30) as executor:
        futures = [executor.submit(worker, index) for index in range(30)]
        assert [future.result(timeout=30) for future in futures] == [expected.sum()] * 30
    assert predictor.model.peak_active == 1
    assert predictor.device == torch.device(f'cuda:{device_id}')
