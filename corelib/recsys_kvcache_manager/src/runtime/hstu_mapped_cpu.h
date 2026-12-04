#pragma once
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <memory>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace kvcache_manager {
class MappedHostPool {
    struct Descriptor {
        int fd = -1;
        ~Descriptor() { if (fd >= 0) close(fd); }
    };
    Descriptor session_;
    int64_t cookie_ = 0;
    bool retained_ = false;
    void* mapping_ = MAP_FAILED;
    size_t bytes_ = 0;
    int64_t layers_ = 0, pages_ = 0, layer_stride_ = 0, block_stride_ = 0;
public:
    MappedHostPool(const char* path, int layers) {
        Descriptor socket_fd{socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0)};
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        TORCH_CHECK(socket_fd.fd >= 0 && std::strlen(path) < sizeof(addr.sun_path),
                    "Invalid local FlexKV socket");
        std::strcpy(addr.sun_path, path);
        TORCH_CHECK(connect(socket_fd.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
                    "Connect local FlexKV CPU pool: ", std::strerror(errno));
        ucred peer{};
        socklen_t npeer = sizeof(peer);
        TORCH_CHECK(getsockopt(socket_fd.fd, SOL_SOCKET, SO_PEERCRED, &peer, &npeer) == 0 &&
                    peer.uid == geteuid(), "Unrecognized local CPU pool owner");
        timeval timeout{5, 0};
        TORCH_CHECK(setsockopt(socket_fd.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0,
                    "Unable to time-bound FlexKV pool registration");
        std::array<int32_t, 2> hello{0x524b5632, 0};
        TORCH_CHECK(send(socket_fd.fd, hello.data(), sizeof(hello), MSG_NOSIGNAL) == sizeof(hello),
                    "Unable to register the local FlexKV client");
        std::array<int64_t, 9> desc{};
        iovec iov{desc.data(), sizeof(desc)};
        alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int))]{};
        msghdr msg{};
        msg.msg_iov = &iov; msg.msg_iovlen = 1; msg.msg_control = ctrl; msg.msg_controllen = sizeof(ctrl);
        const auto received = recvmsg(socket_fd.fd, &msg, MSG_CMSG_CLOEXEC);
        cmsghdr* cm = CMSG_FIRSTHDR(&msg);
        TORCH_CHECK(received == sizeof(desc) && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) &&
                    cm && cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
                    cm->cmsg_len == CMSG_LEN(sizeof(int)), "Invalid FlexKV shared host pool registration");
        Descriptor backing;
        std::memcpy(&backing.fd, CMSG_DATA(cm), sizeof(int));
        struct stat st{};
        TORCH_CHECK(fstat(backing.fd, &st) == 0 && S_ISREG(st.st_mode) &&
                    desc[0] == 0x524b5632 && desc[8] > 0 && desc[1] == st.st_size && desc[1] > 0 &&
                    desc[2] == layers && desc[3] > 0 && desc[3] <= INT32_MAX &&
                    desc[6] == 32768 && desc[7] == 32768, "Incompatible BF16 host pool");
        bytes_ = desc[1]; layers_ = desc[2]; pages_ = desc[3];
        layer_stride_ = desc[4]; block_stride_ = desc[5];
        TORCH_CHECK((layer_stride_ == 65536 && block_stride_ == 65536 * layers_) ||
                    (block_stride_ == 65536 && layer_stride_ == 65536 * pages_),
                    "Unsupported CPU KV strides");
        TORCH_CHECK(bytes_ == pages_ * layers_ * 65536, "CPU pool size mismatch");
        mapping_ = mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, backing.fd, 0);
        TORCH_CHECK(mapping_ != MAP_FAILED, "Unable to map the shared CPU KV pool");
        const auto status = cudaHostRegister(mapping_, bytes_, cudaHostRegisterReadOnly);
        if (status != cudaSuccess) {
            munmap(mapping_, bytes_); mapping_ = MAP_FAILED;
            C10_CUDA_CHECK(status);
        }
        cookie_ = desc[8];
        session_.fd = socket_fd.fd;
        socket_fd.fd = -1;
    }
    int64_t cookie() const { return cookie_; }

    void retain_on_device_error() noexcept { retained_ = true; }

    // Declaring quiescence permits the server to recycle outstanding leases even
    // when a separate RPC channel failed. Closing a socket alone is insufficient.
    void finish(c10::cuda::CUDAStream stream) noexcept {
        if (session_.fd < 0 || retained_) return;
        if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) {
            retained_ = true;
            return;
        }
        const char drained = 'D';
        while (send(session_.fd, &drained, 1, MSG_NOSIGNAL) < 0 && errno == EINTR) {}
        close(session_.fd);
        session_.fd = -1;
    }
    MappedHostPool(const MappedHostPool&) = delete;
    ~MappedHostPool() {
        if (mapping_ != MAP_FAILED && !retained_) {
            cudaHostUnregister(mapping_);
            munmap(mapping_, bytes_);
        }
    }

    void copy(const std::vector<int64_t>& src, const at::Tensor& dst_pages,
              const at::Tensor& gpu, c10::cuda::CUDAStream stream, int begin, int end) const {
        const auto* dst = dst_pages.data_ptr<int64_t>();
        const auto gpu_pages = gpu.size(1);
        TORCH_CHECK(src.size() == dst_pages.numel() && gpu.size(0) == layers_ &&
                    gpu.element_size() * gpu.stride(1) == 65536 && gpu.is_contiguous(),
                    "Mismatched leased page table");
        const char* host = static_cast<const char*>(mapping_);
        char* device = static_cast<char*>(gpu.data_ptr());
        for (size_t i = 0; i < src.size();) {
            size_t count = 1;
            while (i + count < src.size() && src[i] >= 0 && src[i] < pages_ && dst[i] >= 0 && dst[i] < gpu_pages &&
                   src[i + count] == src[i] + static_cast<int64_t>(count) &&
                   dst[i + count] == dst[i] + static_cast<int64_t>(count)) ++count;
            TORCH_CHECK(src[i] >= 0 && dst[i] >= 0 && src[i] <= pages_ - static_cast<int64_t>(count)
                        && dst[i] <= gpu_pages - static_cast<int64_t>(count), "Invalid leased KV pages");
            for (int layer = begin; layer < end; ++layer) {
                auto* d = device + (layer * gpu_pages + dst[i]) * 65536;
                const auto* h = host + layer * layer_stride_ + src[i] * block_stride_;
                C10_CUDA_CHECK(cudaMemcpy2DAsync(d, 65536, h, block_stride_, 65536, count,
                                                 cudaMemcpyHostToDevice, stream.stream()));
            }
            i += count;
        }
    }
};
}  // namespace kvcache_manager
