#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <windows.h>
#include "demo.h"
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>

namespace ndv {
namespace {
struct Interpreter {
    Interpreter() {
        auto exe = std::filesystem::absolute(L".venv-da3/Scripts/python.exe");
        if (!std::filesystem::exists(exe))
            throw std::runtime_error("Run from the project root with .venv-da3 installed");
#ifdef NDV_PYTHON_DLL
        if (!LoadLibraryExW(NDV_PYTHON_DLL,nullptr,LOAD_WITH_ALTERED_SEARCH_PATH))
            throw std::runtime_error("Cannot load the Python 3.12 runtime used by CMake");
#endif
        PyConfig config;
        PyConfig_InitIsolatedConfig(&config);
        config.write_bytecode=0;
        auto status=PyConfig_SetString(&config,&config.program_name,exe.c_str());
        if (!PyStatus_Exception(status)) status=PyConfig_SetString(&config,&config.executable,exe.c_str());
        if (!PyStatus_Exception(status)) status=Py_InitializeFromConfig(&config);
        PyConfig_Clear(&config);
        if (PyStatus_Exception(status)) throw std::runtime_error("Python initialization failed");
    }
    ~Interpreter() { Py_FinalizeEx(); }
};

struct Release {
    PyThreadState* state = PyEval_SaveThread();
    ~Release() { PyEval_RestoreThread(state); }
};
struct Lock {
    PyGILState_STATE state = PyGILState_Ensure();
    ~Lock() { PyGILState_Release(state); }
};
using Object = std::unique_ptr<PyObject,decltype(&Py_DecRef)>;
[[noreturn]] void pythonError() {
    Object error(PyErr_GetRaisedException(),Py_DecRef);
    if (error) PyErr_DisplayException(error.get());
    throw std::runtime_error("DA3 input failed");
}
Object take(PyObject* value) {
    if (!value) pythonError();
    return Object(value,Py_DecRef);
}

Object catalogFor(Settings& s, std::vector<std::string>& available) {
    auto root = take(PyUnicode_FromWideChar(std::filesystem::current_path().c_str(),-1));
    if (PyList_Insert(PySys_GetObject("path"),0,root.get())<0) pythonError();
    auto dataset=take(PyImport_ImportModule("neuraldrive.dataset"));
    auto catalog=take(PyObject_CallMethod(dataset.get(),"CameraCatalog","s",s.root.c_str()));
    auto names=take(PyObject_CallMethod(catalog.get(),"names",nullptr));
    for (Py_ssize_t i=0; i<PyList_Size(names.get()); ++i) {
        auto name=PyUnicode_AsUTF8(PyList_GetItem(names.get(),i));
        if (!name) pythonError();
        available.emplace_back(name);
    }
    return catalog;
}

class PythonReplay final : public Replay {
    Object backend, none;
public:
    PythonReplay(const Settings& s, PyObject* catalog)
        : backend(take(PyObject_CallMethod(
              take(PyImport_ImportModule("neuraldrive.live_source")).get(),
              "DepthSource","Oiiss",catalog,static_cast<int>(s.history),static_cast<int>(s.temporal),
              s.depth.c_str(),s.directory.c_str()))),
          none(take(Py_BuildValue(""))) {
        auto ordinal=take(PyObject_GetAttrString(backend.get(),"device"));
        device=static_cast<int>(PyLong_AsLong(ordinal.get()));
        if (PyErr_Occurred()) pythonError();
    }
    // Construct and destroy with the interpreter lock held. Always join the
    // inference and replay workers, including on Esc or Vulkan exceptions.
    ~PythonReplay() override {
        Object closed(PyObject_CallMethod(backend.get(),"close",nullptr),Py_DecRef);
        if (!closed) PyErr_Print();
    }
    void start(const std::string& scene) override {
        Lock lock;
        take(PyObject_CallMethod(backend.get(),"start","s",scene.c_str()));
    }
    void pause(bool paused) override {
        Lock lock;
        take(PyObject_CallMethod(backend.get(),"pause","i",static_cast<int>(paused)));
    }
    PollResult poll(LiveInput& frame) override {
        Lock lock;
        auto data=take(PyObject_CallMethod(backend.get(),"poll",nullptr));
        if (data!=none) {
            char* ptr=nullptr;
            Py_ssize_t size=0;
            if (PyBytes_AsStringAndSize(data.get(),&ptr,&size)<0) pythonError();
            if (!size) return PollResult::Idle;
            if (size!=sizeof(frame)) throw std::runtime_error("Unexpected live input size");
            std::memcpy(&frame,ptr,sizeof(frame));
            return PollResult::Frame;
        }
        return PollResult::End;
    }
};
}

void runDemo(Settings& settings) {
    Interpreter python;
    std::vector<std::string> names;
    auto catalog=catalogFor(settings,names);
    if (!selectScenes(settings,names)) return;
    PythonReplay source(settings,catalog.get());
    Release unlocked;
    play(settings,source);
}
} // namespace ndv
