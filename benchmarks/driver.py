"""Minimal CUDA Driver API bindings. Importing this module does not initialize CUDA."""

import ctypes as ct
from contextlib import ExitStack
import sys

PTR = ct.c_void_p
U64 = ct.c_uint64
NON_BLOCKING = 1  # CU_STREAM_NON_BLOCKING
CAPTURE_THREAD_LOCAL = 1  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
MAJOR, MINOR = 75, 76  # CUDA device attribute IDs for compute capability.
US_PER_MS = 1000


class Driver(ExitStack):
    def __init__(self):
        super().__init__()
        self.lib = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        device = ct.c_int()
        self.call("cuDeviceGet", ct.byref(device), 0)
        self.device = device
        self.arch = f"sm_{self.attribute(MAJOR)}{self.attribute(MINOR)}"
        name = ct.create_string_buffer(256)
        self.call("cuDeviceGetName", name, len(name), device)
        self.name = name.value.decode()
        version = ct.c_int()
        self.call("cuDriverGetVersion", ct.byref(version))
        self.version = version.value

    def __enter__(self):
        try:
            context = PTR()
            self.call("cuDevicePrimaryCtxRetain", ct.byref(context), self.device)
            self.callback(self.call, "cuDevicePrimaryCtxRelease_v2", self.device)
            self.call("cuCtxPushCurrent_v2", context)
            self.callback(self.call, "cuCtxPopCurrent_v2", ct.byref(context))
            self.stream = self.handle(self, "cuStreamCreate", "cuStreamDestroy_v2", NON_BLOCKING)
            self.start, self.end = [self.handle(self, "cuEventCreate", "cuEventDestroy_v2", 0)
                                    for _ in range(2)]
            return self
        except BaseException:
            self.close()
            raise

    def attribute(self, key):
        value = ct.c_int()
        self.call("cuDeviceGetAttribute", ct.byref(value), key, self.device)
        return value.value

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            message = ct.c_char_p()
            self.lib.cuGetErrorString(status, ct.byref(message))
            raise RuntimeError(f"{name} failed with {status}: {message.value!r}")

    def handle(self, stack, create, destroy, *args):
        handle = PTR()
        self.call(create, ct.byref(handle), *args)
        stack.callback(self.call, destroy, handle)
        return handle

    def function(self, stack, image, name):
        module = self.handle(stack, "cuModuleLoadData", "cuModuleUnload", ct.c_char_p(image))
        func = PTR()
        self.call("cuModuleGetFunction", ct.byref(func), module, name.encode("ascii"))
        return func

    def malloc(self, stack, size):
        ptr = U64()
        self.call("cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(size))
        stack.callback(self.call, "cuMemFree_v2", ptr)
        return ptr

    def upload(self, ptr, array):
        self.call("cuMemcpyHtoD_v2", ptr, PTR(array.ctypes.data), ct.c_size_t(array.nbytes))
        # A pageable copy can still be staged on the default stream.
        self.call("cuStreamSynchronize", None)

    def download(self, ptr, array):
        self.call("cuMemcpyDtoH_v2", PTR(array.ctypes.data), ptr, ct.c_size_t(array.nbytes))

    def launch(self, kernel, case, params):
        self.call("cuLaunchKernel", kernel, *case.grid, *case.block, 0, self.stream, params, None)

    def graph(self, stack, kernel, case, params, count):
        return self.sequence_graph(stack, [(kernel, case, params)], count)

    def sequence_graph(self, stack, launches, count):
        # Capture a fixed batch so Python dispatch latency cannot starve small kernels.
        graph = PTR()
        self.call("cuStreamBeginCapture_v2", self.stream, CAPTURE_THREAD_LOCAL)
        try:
            for _ in range(count):
                for kernel, case, params in launches:
                    self.launch(kernel, case, params)
        finally:
            self.call("cuStreamEndCapture", self.stream, ct.byref(graph))
        stack.callback(self.call, "cuGraphDestroy", graph)
        return self.handle(stack, "cuGraphInstantiateWithFlags", "cuGraphExecDestroy", graph, U64(0))

    def measure(self, graph, count):
        self.call("cuEventRecord", self.start, self.stream)
        self.call("cuGraphLaunch", graph, self.stream)
        self.call("cuEventRecord", self.end, self.stream)
        self.call("cuEventSynchronize", self.end)
        elapsed = ct.c_float()
        self.call("cuEventElapsedTime", ct.byref(elapsed), self.start, self.end)
        return elapsed.value * US_PER_MS / count
