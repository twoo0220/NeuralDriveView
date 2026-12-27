"""Pass resized RGB and calibration to the selected C++ inference module."""
import ctypes as ct
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from neuraldrive.small import DepthMaps, DepthPredictor, prepare


class NativeDepth(DepthPredictor):
    def __init__(self, backend, directory, pool):
        dll, suffix = {"tensorrt": ("trt", "engine"), "torchscript": ("torch", "pt")}[backend]
        library = Path(directory) / f"ndv_depth_{dll}.dll"
        model = Path("build/depth") / f"da3-small.{suffix}"
        if not library.is_file() or not model.is_file():
            raise FileNotFoundError(f"{backend} requires {library.name} and {model}. "
                                    "Build the selected backend and model first.")
        self.pool = pool
        self.stream = torch.cuda.Stream()
        with ExitStack() as search:
            if backend == "tensorrt":
                root = Path(os.environ.get("TENSORRT_ROOT", "build/TensorRT")).resolve()
                for subdir in (root/"bin", root/"lib"):
                    if subdir.is_dir():
                        search.enter_context(os.add_dll_directory(str(subdir)))
            self.lib = ct.CDLL(str(library.resolve()))
        self.handle = ct.c_void_p()
        self.lib.ndv_depth_open.argtypes = [ct.c_wchar_p, ct.c_int, ct.POINTER(ct.c_void_p),
                                            ct.c_char_p, ct.c_uint]
        self.lib.ndv_depth_run.argtypes = [ct.c_void_p]*6 + [ct.POINTER(ct.c_float),
                                                            ct.c_char_p, ct.c_uint]
        self.lib.ndv_depth_close.argtypes = [ct.c_void_p]
        self.lib.ndv_depth_close.restype = None
        self._call(self.lib.ndv_depth_open, str(model.resolve()), torch.cuda.current_device(),
                   ct.byref(self.handle))

    @staticmethod
    def _call(fn, *args):
        error = ct.create_string_buffer(2048)
        if fn(*args, error, len(error)):
            raise RuntimeError(error.value.decode(errors="replace"))

    def close(self):
        if self.handle.value:
            self.lib.ndv_depth_close(self.handle)
            self.handle.value = None

    @torch.inference_mode()
    def __call__(self, images, cameras):
        rgb, ext, k = prepare(images, cameras, self.pool)
        ext = np.ascontiguousarray(ext, dtype=np.float32)
        k = np.ascontiguousarray(k, dtype=np.float32)
        if ext.shape != (6, 4, 4) or k.shape != (6, 3, 3) or not self.handle.value:
            raise ValueError("Unexpected camera layout or closed inference module")
        with torch.cuda.stream(self.stream):
            colors = torch.from_numpy(rgb).to(self.stream.device)
            depth = torch.empty((6, 196, 336), device=self.stream.device, dtype=torch.float32)
            scale = ct.c_float()
            self._call(self.lib.ndv_depth_run, self.handle, colors.data_ptr(), ext.ctypes.data,
                       k.ctypes.data, depth.data_ptr(), self.stream.cuda_stream, ct.byref(scale))
            return DepthMaps(depth, k, None, None, scale.value, colors)
