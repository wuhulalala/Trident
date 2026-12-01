// Part of the Trident project, under the MIT License.
// SPDX-License-Identifier: MIT

#define PY_SSIZE_T_CLEAN
#include <ATen/Tensor.h>
#include <Python.h>
#include <dlfcn.h>
#include <torch/csrc/autograd/python_variable.h>

namespace {

using ExtractFn = const at::Tensor *(*)(const void *);

ExtractFn gExtractFn = nullptr;
PyObject *gFallbackFromDlpack = nullptr;
Py_ssize_t gChandleOffset = 16;

inline ExtractFn resolveExtractFn() {
  if (__builtin_expect(gExtractFn == nullptr, 0)) {
    gExtractFn = reinterpret_cast<ExtractFn>(
        dlsym(RTLD_DEFAULT, "trident_try_extract_aten_tensor"));
  }
  return gExtractFn;
}

PyObject *unwrapTensor(PyObject * /*self*/, PyObject *arg) {
  ExtractFn fn = resolveExtractFn();
  if (__builtin_expect(fn != nullptr, 1)) {
    const void *chandle = *reinterpret_cast<void *const *>(
        reinterpret_cast<const char *>(arg) + gChandleOffset);
    if (__builtin_expect(chandle != nullptr, 1)) {
      const at::Tensor *tensor = fn(chandle);
      if (__builtin_expect(tensor != nullptr, 1))
        return THPVariable_Wrap(*tensor);
    }
  }
  if (gFallbackFromDlpack != nullptr)
    return PyObject_CallOneArg(gFallbackFromDlpack, arg);
  PyErr_SetString(PyExc_RuntimeError,
                  "trident._fast_unwrap fallback is not initialized");
  return nullptr;
}

PyObject *initUnwrapper(PyObject * /*self*/, PyObject *args) {
  PyObject *fallback = nullptr;
  Py_ssize_t offset = 16;
  if (!PyArg_ParseTuple(args, "O|n", &fallback, &offset))
    return nullptr;
  if (offset < static_cast<Py_ssize_t>(sizeof(PyObject))) {
    PyErr_SetString(PyExc_ValueError, "invalid chandle offset");
    return nullptr;
  }
  Py_XDECREF(gFallbackFromDlpack);
  Py_INCREF(fallback);
  gFallbackFromDlpack = fallback;
  gChandleOffset = offset;
  gExtractFn = reinterpret_cast<ExtractFn>(
      dlsym(RTLD_DEFAULT, "trident_try_extract_aten_tensor"));
  Py_RETURN_NONE;
}

PyMethodDef kMethods[] = {
    {"unwrap_tensor", unwrapTensor, METH_O,
     "Zero-DLPack ATenTensorObj -> torch.Tensor unwrapper"},
    {"init", initUnwrapper, METH_VARARGS,
     "Configure fallback torch.from_dlpack and tvm_ffi.Tensor chandle offset"},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_fast_unwrap",
    "Zero-DLPack ATenTensorObj -> torch.Tensor unwrapper",
    -1,
    kMethods,
};

} // namespace

PyMODINIT_FUNC PyInit__fast_unwrap(void) { return PyModule_Create(&kModule); }
