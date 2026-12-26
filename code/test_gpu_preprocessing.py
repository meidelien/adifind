"""Pixel-exact regression tests for the model's WSI window preprocessing."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from optimizations import gpu_acceleration as gpu


def reference(image, inversion=True, sobel=True, bilateral=False):
    """Independent copy of the original _prepare_window_arrays CPU operations."""
    result = image.copy()
    if inversion:
        result = 255 - result
    if sobel:
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR).astype(np.float32)
        dx = cv2.Sobel(result, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(result, cv2.CV_64F, 0, 1, ksize=3)
        result = np.uint8(np.sqrt(dx ** 2 + dy ** 2))
        if bilateral:
            result = cv2.bilateralFilter(result, 20, 20, 20)
        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    elif bilateral:
        result = cv2.bilateralFilter(result, 20, 20, 20)
    return result


def sample_images():
    rng = np.random.default_rng(235)
    y, x = np.indices((31, 37))
    ramp = np.stack((x * 7, y * 8, (x + y) * 3), axis=2).astype(np.uint8)
    checker = np.repeat((((x // 2 + y // 2) % 2) * 255)[:, :, None], 3, axis=2).astype(np.uint8)
    impulse = np.zeros((13, 17, 3), dtype=np.uint8)
    impulse[0, 0] = [255, 83, 12]
    impulse[-1, -1] = [32, 255, 110]
    impulse[6, 8] = [14, 92, 255]
    random = rng.integers(0, 256, (33, 41, 3), dtype=np.uint8)
    return [
        pytest.param(np.zeros((7, 9, 3), dtype=np.uint8), id='black'),
        pytest.param(np.full((7, 9, 3), 255, dtype=np.uint8), id='white'),
        pytest.param(np.full((7, 9, 3), [24, 101, 209], dtype=np.uint8), id='constant-rgb'),
        pytest.param(ramp, id='rgb-ramp'),
        pytest.param(checker, id='checker-overflow'),
        pytest.param(impulse, id='border-impulses'),
        pytest.param(random, id='random-odd'),
        pytest.param(random[::-1, ::2, ::-1], id='negative-strides'),
        pytest.param(np.asfortranarray(random), id='fortran-order'),
        *[pytest.param(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), id=f'tiny-{h}x{w}')
          for h, w in [(1, 1), (1, 9), (9, 1), (2, 2), (2, 9), (9, 2)]],
    ]


@pytest.fixture(autouse=True)
def reset_failures(monkeypatch):
    monkeypatch.setattr(gpu, '_PREPROCESSING_FAILURES', {})


@pytest.fixture(scope='module')
def cuda_device():
    if not gpu.CUPY_AVAILABLE:
        pytest.skip('CuPy is not installed')
    try:
        if gpu.cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip('No CUDA device')
        return gpu.cp.cuda.runtime.getDevice()
    except Exception as exc:
        pytest.skip(f'CUDA runtime unavailable: {exc}')


@pytest.mark.parametrize('image', sample_images())
@pytest.mark.parametrize('inversion,sobel,bilateral', [
    (i, s, b) for i in [False, True] for s in [False, True] for b in [False, True]
])
def test_cpu_and_missing_cupy_match_original(image, inversion, sobel, bilateral, monkeypatch):
    monkeypatch.setattr(gpu, 'CUPY_AVAILABLE', False)
    original = image.copy()
    options = dict(apply_inversion=inversion, apply_sobel=sobel, apply_bilateral=bilateral)
    expected = reference(image, inversion, sobel, bilateral)
    for result in (gpu.cpu_window_preprocessing(image, **options),
                   gpu.gpu_window_preprocessing(image, **options)):
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.uint8
        assert result.flags.c_contiguous
    np.testing.assert_array_equal(image, original)


@pytest.mark.cuda
@pytest.mark.parametrize('image', sample_images())
@pytest.mark.parametrize('inversion,sobel,bilateral', [
    (i, s, b) for i, s in [(False, True), (True, False), (True, True)] for b in [False, True]
])
def test_cuda_matches_original_byte_for_byte(image, inversion, sobel, bilateral, cuda_device):
    original = image.copy()
    actual = gpu.gpu_window_preprocessing(
        image, apply_inversion=inversion, apply_sobel=sobel, apply_bilateral=bilateral,
        device_id=cuda_device, require_gpu=True,
    )
    np.testing.assert_array_equal(actual, reference(image, inversion, sobel, bilateral))
    np.testing.assert_array_equal(image, original)
    assert actual.dtype == np.uint8
    assert actual.flags.c_contiguous


def test_overflow_is_wrapped_not_clipped():
    image = np.zeros((5, 5, 3), dtype=np.uint8)
    image[:, 2:, 0] = 255
    actual = gpu.cpu_window_preprocessing(image, apply_inversion=False)
    assert actual[2, 1, 0] == 252  # 1020 modulo 256
    assert not actual[:, :, 1:].any()


def test_unavailable_gpu_warns_once_and_strict_helpers_raise(monkeypatch, caplog):
    monkeypatch.setattr(gpu, 'CUPY_AVAILABLE', False)
    image = np.full((5, 7, 3), 121, dtype=np.uint8)
    for _ in range(3):
        np.testing.assert_array_equal(gpu.gpu_window_preprocessing(image), reference(image))
    assert len([r for r in caplog.records if 'using exact CPU' in r.message]) == 1
    for helper in (gpu.gpu_window_preprocessing, gpu.gpu_sobel_preprocessing, gpu.gpu_image_inversion):
        with pytest.raises(RuntimeError, match='CuPy'):
            helper(image, require_gpu=True)


def test_device_selection_and_failure_disables_retries(monkeypatch, caplog):
    devices = []

    @contextmanager
    def device(device_id):
        devices.append(device_id)
        yield

    def broken(*args):
        raise RuntimeError('simulated CUDA allocation failure')

    monkeypatch.setattr(gpu, 'CUPY_AVAILABLE', True)
    monkeypatch.setattr(gpu, 'cp', SimpleNamespace(cuda=SimpleNamespace(Device=device)), raising=False)
    monkeypatch.setattr(gpu, '_gpu_window_filters', broken)
    image = np.full((3, 5, 3), 70, dtype=np.uint8)
    for _ in range(3):
        np.testing.assert_array_equal(gpu.gpu_window_preprocessing(image, device_id=2), reference(image))
    assert devices == [2]
    assert 'simulated CUDA allocation failure' in caplog.text
    with pytest.raises(RuntimeError, match='allocation failure'):
        gpu.gpu_window_preprocessing(image, device_id=2, require_gpu=True)
    assert devices == [2, 2]


@pytest.mark.cuda
def test_cuda_helpers_and_workers(cuda_device):
    rng = np.random.default_rng(341)
    images = [rng.integers(0, 256, (64, 67, 3), dtype=np.uint8) for _ in range(16)]
    options = dict(device_id=cuda_device, require_gpu=True)
    np.testing.assert_array_equal(gpu.gpu_image_inversion(images[0], **options), 255 - images[0])
    np.testing.assert_array_equal(gpu.gpu_sobel_preprocessing(images[0], **options),
                                  reference(images[0], inversion=False))
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda img: gpu.gpu_window_preprocessing(img, **options), images))
    for image, result in zip(images, results):
        np.testing.assert_array_equal(result, reference(image))


@pytest.mark.parametrize('use_gpu', [False, True])
def test_window_pipeline_preserves_raw_rgb_and_combines_filters(monkeypatch, use_gpu):
    import core_processing
    from PIL import Image

    image = np.random.default_rng(31).integers(0, 256, (17, 19, 4), dtype=np.uint8)
    calls = []

    def gpu_stub(array, **options):
        calls.append(options.pop('device_id'))
        return gpu.cpu_window_preprocessing(array, **options)

    monkeypatch.setattr(core_processing, 'is_window_predominantly_black', lambda _: False)
    monkeypatch.setattr(core_processing.config, 'USE_GPU_PREPROCESSING', use_gpu)
    monkeypatch.setattr(core_processing.config, 'GPU_ID', 2)
    monkeypatch.setattr(core_processing.config, 'APPLY_IMAGE_INVERSION', True)
    monkeypatch.setattr(core_processing.config, 'APPLY_SOBEL_FILTER', True)
    monkeypatch.setattr(core_processing.config, 'APPLY_BILATERAL_FILTER', False)
    monkeypatch.setattr(gpu, 'gpu_window_preprocessing', gpu_stub)
    result, raw = core_processing._prepare_window_arrays(Image.fromarray(image))
    np.testing.assert_array_equal(raw, image[:, :, :3])
    np.testing.assert_array_equal(result, reference(raw))
    assert calls == ([2] if use_gpu else [])


@pytest.mark.parametrize('bad_result', [False, True])
def test_startup_probe_rejects_fallback_and_mismatches(monkeypatch, bad_result):
    import main

    def unavailable(image, **options):
        assert options == dict(device_id=2, require_gpu=True)
        if bad_result:
            return image  # Same dimensions, wrong pixels.
        raise RuntimeError('GPU unavailable')

    monkeypatch.setattr(main, 'get_gpu_probe_stage_plan', lambda: ['gpu_preprocessing'])
    monkeypatch.setattr(gpu, 'gpu_image_inversion', unavailable)
    monkeypatch.setattr(gpu, 'gpu_sobel_preprocessing', unavailable)
    monkeypatch.setattr(gpu, 'gpu_window_preprocessing', unavailable)
    assert main._run_gpu_probe(SimpleNamespace(gpu_id=2, verbose=False)) == 2


@pytest.mark.cuda
def test_startup_preprocessing_probe_on_cuda(monkeypatch, cuda_device):
    import main

    monkeypatch.setattr(main, 'get_gpu_probe_stage_plan', lambda: ['gpu_preprocessing'])
    assert main._run_gpu_probe(SimpleNamespace(gpu_id=cuda_device, verbose=False)) == 0
