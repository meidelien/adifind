"""Build configuration for wheels containing the AdiFind checkpoints."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py


class BuildWithModels(build_py):
    def run(self):
        super().run()
        if getattr(self, "editable_mode", False):
            return

        sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
        from model_downloader import ensure_model
        from model_registry import MODEL_FILENAMES

        bundle_dir = Path(self.build_lib) / "adifind_models"
        self.mkpath(str(bundle_dir))
        with TemporaryDirectory(prefix="adifind-model-cache-") as temporary_cache:
            use_temporary_cache = "ADIFIND_CACHE_DIR" not in os.environ
            if use_temporary_cache:
                os.environ["ADIFIND_CACHE_DIR"] = temporary_cache
            try:
                for model_name, filename in MODEL_FILENAMES.items():
                    model_path = ensure_model(model_name)
                    if not model_path.is_file() or model_path.stat().st_size == 0:
                        raise RuntimeError(f"Model checkpoint is missing or empty: {model_path}")
                    self.copy_file(str(model_path), str(bundle_dir / filename))
            finally:
                if use_temporary_cache:
                    del os.environ["ADIFIND_CACHE_DIR"]


class BundledWheel(bdist_wheel):
    def run(self):
        if self.skip_build:
            raise RuntimeError("Building a bundled wheel requires the build step")
        with TemporaryDirectory(prefix="adifind-wheel-build-") as temporary_build:
            build = self.reinitialize_command("build", reinit_subcommands=True)
            build.build_base = temporary_build
            build.ensure_finalized()
            self.bdist_dir = str(Path(temporary_build) / "wheel")
            super().run()


setup(cmdclass={"build_py": BuildWithModels, "bdist_wheel": BundledWheel})
