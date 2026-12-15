// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "python/pynve/torch_bindings/nve_loader.hpp"
#include "triton_pytorch_aoti_loader_hooks.h"

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using TorchModelLoader = torch::inductor::AOTIModelPackageLoader;

// NVE 26.11 opens PS file paths relative to the process working directory.
// Prepare a private copy of the metadata so movable Triton repositories work
// without modifying the source package or changing the server working directory.
struct TemporaryDirectory {
  fs::path path;
  TemporaryDirectory() {
    std::string pattern = (fs::temp_directory_path() / "triton-nve-XXXXXX").string();
    if (!::mkdtemp(pattern.data())) {
      throw std::system_error(errno, std::generic_category(), "mkdtemp");
    }
    path = pattern;
  }
  ~TemporaryDirectory() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

void ResolveStoragePaths(Json& document, const fs::path& source) {
  for (auto& resource : document.at("resources").at("remote_ps")) {
    auto data = resource.find("remote_ps_data");
    if (data == resource.end()) continue;
    for (const char* field : {"keys", "values"}) {
      auto& name = data->at(field);
      fs::path path = source / name.get<std::string>();
      if (!fs::is_regular_file(path)) {
        throw std::runtime_error("Cannot open embedding checkpoint file " + path.string());
      }
      name = path.string();
    }
  }
}

nve::LayerConfigOverrides Overrides(const Json& layers) {
  nve::LayerConfigOverrides overrides;
  const char* raw = std::getenv("NVE_INIT_HOOK_GPU_CACHE_SIZE_BYTES");
  if (!raw || !*raw) return overrides;
  std::string_view input(raw);
  size_t size = 0;
  const char* end = input.data() + input.size();
  const auto result = std::from_chars(input.data(), end, size);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw std::runtime_error("Invalid NVE_INIT_HOOK_GPU_CACHE_SIZE_BYTES");
  }
  if (size != 0) {
    for (const auto& layer : layers) {
      const auto type = layer.at("layer_type").get<std::string>();
      if (type == "Hierarchical" || type == "LinearUVM") {
        overrides.per_layer[layer.at("module_path").get<std::string>()] = {{"gpu_cache_size", size}};
      }
    }
  }
  return overrides;
}

struct ModelResources {
  std::mutex load_mutex;
  std::shared_ptr<nve::ResourceDirectory> resources = std::make_shared<nve::ResourceDirectory>();
};

// Triton supplies a distinct identity for each live model generation, even
// when a replacement uses the same version directory. Share storage only with
// sibling instances on the same device. Each loader still owns its marker.
std::shared_ptr<ModelResources> ResourcesFor(const void* model_identity, int device_index) {
  static std::mutex mutex;
  static std::map<std::pair<std::uintptr_t, int>, std::weak_ptr<ModelResources>> models;
  std::lock_guard<std::mutex> guard(mutex);
  for (auto it = models.begin(); it != models.end();) {
    if (it->second.expired()) it = models.erase(it);
    else ++it;
  }
  auto& slot = models[{reinterpret_cast<std::uintptr_t>(model_identity), device_index}];
  auto resources = slot.lock();
  if (!resources) {
    resources = std::make_shared<ModelResources>();
    slot = resources;
  }
  return resources;
}

struct LoaderState {
  std::shared_ptr<ModelResources> model;
  std::unique_ptr<nve::LayerDirectory> layers;
};

int Fail(const char** error, const char* message) noexcept {
  static thread_local char detail[4096];
  std::snprintf(detail, sizeof(detail), "%s", message);
  if (error) *error = detail;
  return 1;
}

int PostLoad(const TRITONPYTORCH_AOTILoaderContext* context, void** state,
             const char** error) noexcept {
  if (error) *error = nullptr;
  if (state) *state = nullptr;
  if (!state || !context || !context->model_dir || !context->model_identity || !context->aoti_loader) {
    return Fail(error, "Missing NVE hook argument");
  }
  try {
    const fs::path source = fs::canonical(context->model_dir);
    std::ifstream metadata(source / "metadata.json");
    if (!metadata) throw std::runtime_error("Missing NVE metadata.json in " + source.string());
    Json document = Json::parse(metadata);
    if (document.is_array()) {
      throw std::runtime_error("Legacy NVE package: re-export model.pt2 and metadata using NVE 26.11");
    }
    ResolveStoragePaths(document, source);
    const auto overrides = Overrides(document.at("layers"));
    TemporaryDirectory prepared;
    {
      std::ofstream out(prepared.path / "metadata.json");
      out.exceptions(std::ios::failbit | std::ios::badbit);
      out << document;
      out.close();
    }
    if (fs::exists(source / "weights")) {
      fs::create_directory_symlink(source / "weights", prepared.path / "weights");
    }

    auto loader_state = std::make_unique<LoaderState>();
    loader_state->model = ResourcesFor(context->model_identity, context->device_index);
    // ResourceDirectory is not thread-safe during construction. LoaderState
    // keeps the marker and its directory alive through package destruction.
    {
      std::lock_guard<std::mutex> guard(loader_state->model->load_mutex);
      loader_state->layers = std::make_unique<nve::LayerDirectory>(
          prepared.path.string(), *static_cast<TorchModelLoader*>(context->aoti_loader),
          context->device_index, loader_state->model->resources, overrides);
    }
    *state = loader_state.release();
    return 0;
  } catch (const std::exception& ex) {
    return Fail(error, ex.what());
  } catch (...) {
    return Fail(error, "Unknown NVE initialization error");
  }
}

void PostUnload(const TRITONPYTORCH_AOTILoaderContext*, void* state) noexcept {
  delete static_cast<LoaderState*>(state);
}
}  // namespace

extern "C" const TRITONPYTORCH_AOTILoaderHooks*
triton_pytorch_get_aoti_loader_hooks(uint32_t abi_version) {
  static const TRITONPYTORCH_AOTILoaderHooks hooks{
      TRITON_PYTORCH_AOTI_LOADER_HOOKS_ABI_VERSION, sizeof(TRITONPYTORCH_AOTILoaderHooks),
      nullptr, PostLoad, nullptr, PostUnload};
  return abi_version == hooks.abi_version ? &hooks : nullptr;
}
