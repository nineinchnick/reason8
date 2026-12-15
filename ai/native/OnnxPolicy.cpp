/* Process-wide ONNX Runtime dynamic loader (ADR 0008). GPL-2.0-or-later.
 *
 * Kept in its own translation unit so platform headers (<windows.h>, <dlfcn.h>)
 * never leak macros into Policy.h, NextOrder.cpp, or BARb/Recoil headers. */

#include "OnnxPolicy.h"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace reason8::onnx_runtime {

OrtRuntime* OrtRuntime::Instance(std::string& error)
{
	static std::mutex mutex;
	// Intentionally leaked process-wide singleton: libonnxruntime.so's own
	// static destructors run before this module's at exit (dlopen order),
	// so calling ReleaseEnv from a static destructor would dereference
	// already-destroyed ORT globals.
	static OrtRuntime* runtime = nullptr;
	std::lock_guard<std::mutex> lock(mutex);
	if (runtime == nullptr) {
		auto created = std::unique_ptr<OrtRuntime>(new OrtRuntime());
		if (!created->Init(error)) {
			return nullptr;
		}
		runtime = created.release();
	}
	return runtime;
}

bool OrtRuntime::Init(std::string& error)
{
	using GetApiBaseFunction = const OrtApiBase*(ORT_API_CALL*)(void);
	GetApiBaseFunction getApiBase = nullptr;
#ifdef _WIN32
	std::vector<std::wstring> candidates;
	if (const wchar_t* overridePath = _wgetenv(L"REASON8_ONNXRUNTIME_LIB");
		overridePath != nullptr && *overridePath != L'\0') {
		candidates.emplace_back(overridePath);
	}
	HMODULE selfModule = nullptr;
	if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(&OrtRuntime::Instance), &selfModule)) {
		wchar_t modulePath[MAX_PATH] = {};
		const DWORD length = GetModuleFileNameW(selfModule, modulePath, MAX_PATH);
		if (length > 0 && length < MAX_PATH) {
			std::wstring folder(modulePath, length);
			const std::size_t slash = folder.find_last_of(L"\\/");
			if (slash != std::wstring::npos) {
				candidates.push_back(folder.substr(0, slash + 1) + L"onnxruntime.dll");
			}
		}
	}
	candidates.emplace_back(L"onnxruntime.dll");
	HMODULE library = nullptr;
	for (const std::wstring& path : candidates) {
		library = LoadLibraryW(path.c_str());
		if (library != nullptr) {
			break;
		}
	}
	if (library == nullptr) {
		error = "cannot load onnxruntime.dll (error " + std::to_string(GetLastError()) + ")";
		return false;
	}
	auto closeLibrary = [&]() {
		if (library != nullptr) {
			FreeLibrary(library);
			library = nullptr;
		}
	};
	getApiBase = reinterpret_cast<GetApiBaseFunction>(
		reinterpret_cast<void (*)()>(GetProcAddress(library, "OrtGetApiBase")));
	if (getApiBase == nullptr) {
		error = "onnxruntime.dll has no OrtGetApiBase symbol";
		closeLibrary();
		return false;
	}
#else
	std::vector<std::string> candidates;
	if (const char* overridePath = std::getenv("REASON8_ONNXRUNTIME_LIB");
		overridePath != nullptr && *overridePath != '\0') {
		candidates.emplace_back(overridePath);
	}
	Dl_info info{};
	if (dladdr(reinterpret_cast<const void*>(&OrtRuntime::Instance), &info) != 0 && info.dli_fname != nullptr) {
		std::string folder(info.dli_fname);
		const std::size_t slash = folder.find_last_of('/');
		if (slash != std::string::npos) {
			const std::string libraryDirectory = folder.substr(0, slash + 1);
			candidates.push_back(libraryDirectory + "libonnxruntime.so.1");
			candidates.push_back(libraryDirectory + "libonnxruntime.so");
		}
	}
	candidates.emplace_back("libonnxruntime.so.1");
	candidates.emplace_back("libonnxruntime.so");
	void* library = nullptr;
	std::string lastError;
	for (const std::string& path : candidates) {
		library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (library != nullptr) {
			break;
		}
		const char* loaderError = dlerror();
		if (loaderError != nullptr) {
			lastError = loaderError;
		}
	}
	if (library == nullptr) {
		error = "cannot load libonnxruntime.so.1: " + lastError;
		return false;
	}
	auto closeLibrary = [&]() {
		if (library != nullptr) {
			dlclose(library);
			library = nullptr;
		}
	};
	getApiBase = reinterpret_cast<GetApiBaseFunction>(dlsym(library, "OrtGetApiBase"));
	if (getApiBase == nullptr) {
		error = "libonnxruntime.so.1 has no OrtGetApiBase symbol";
		closeLibrary();
		return false;
	}
#endif
	const OrtApiBase* base = getApiBase();
	if (base == nullptr) {
		error = "OrtGetApiBase returned null";
		closeLibrary();
		return false;
	}
	api = base->GetApi(ORT_API_VERSION);
	if (api == nullptr) {
		const char* version = base->GetVersionString();
		error = std::string("ONNX Runtime ") + (version != nullptr ? version : "unknown")
			+ " does not support API version " + std::to_string(ORT_API_VERSION);
		closeLibrary();
		return false;
	}
	if (!CheckStatus(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "reason8", &env), "CreateEnv", error)) {
		closeLibrary();
		return false;
	}
	if (!CheckStatus(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memoryInfo),
			"CreateCpuMemoryInfo", error)) {
		if (env != nullptr) {
			api->ReleaseEnv(env);
			env = nullptr;
		}
		closeLibrary();
		return false;
	}
	return true;
}

}  // namespace reason8::onnx_runtime
