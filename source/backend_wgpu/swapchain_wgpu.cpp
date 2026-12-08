// swapchain_wgpu.cpp - WebGPU presentation. Surface is created from a native
// VriWindowHandle (Win32 for now). WebGPU returns the current frame texture on
// acquire (no fixed image array), so the VRI swapchain exposes one stable
// texture handle refreshed each AcquireNextTexture.

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include "events_wgpu.h"

#include <cstdio>

#include "conversions_wgpu.h"
#include "device_wgpu.h"
#include "swapchain_wgpu.h"

#include <vector>

namespace vri::wgpu
{
    namespace
    {
        inline SwapChainWGPU* SC(VriSwapChain* h) { return reinterpret_cast<SwapChainWGPU*>(h); }
        inline DeviceWGPU*    Dev(VriDevice* h) { return reinterpret_cast<DeviceWGPU*>(h); }
        inline QueueWGPU*     Q(VriQueue* h) { return reinterpret_cast<QueueWGPU*>(h); }

        WGPUSurface CreateSurface(DeviceWGPU* d, const VriWindowHandle& window)
        {
#if defined(__EMSCRIPTEN__)
            // Browser: surface from the HTML canvas selector (emdawnwebgpu).
            if (window.type != VriWindowSystem_Web || window.handle.web.selector == nullptr)
                return nullptr;
            WGPUEmscriptenSurfaceSourceCanvasHTMLSelector src = {};
            src.chain.sType                                   = WGPUSType_EmscriptenSurfaceSourceCanvasHTMLSelector;
            src.selector             = WGPUStringView {window.handle.web.selector, WGPU_STRLEN};
            WGPUSurfaceDescriptor sd = {};
            sd.nextInChain           = &src.chain;
            return wgpuInstanceCreateSurface(d->Instance(), &sd);
#elif defined(_WIN32)
            if (window.type != VriWindowSystem_Win32)
                return nullptr;
            WGPUSurfaceSourceWindowsHWND src = {};
            src.chain.sType                  = WGPUSType_SurfaceSourceWindowsHWND;
            src.hinstance =
                window.handle.win32.hinstance ? window.handle.win32.hinstance : (void*)GetModuleHandleW(nullptr);
            src.hwnd                 = window.handle.win32.hwnd;
            WGPUSurfaceDescriptor sd = {};
            sd.nextInChain           = &src.chain;
            return wgpuInstanceCreateSurface(d->Instance(), &sd);
#else
            (void)d;
            (void)window;
            return nullptr;
#endif
        }

        void Configure(SwapChainWGPU* sc)
        {
            WGPUSurfaceConfiguration cfg = {};
            cfg.device                   = sc->device->Device();
            cfg.format                   = sc->format;
            // Readback uses CopySrc; copying an owned render target to the canvas uses CopyDst.
            cfg.usage     = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
            cfg.width     = sc->width;
            cfg.height    = sc->height;
            cfg.alphaMode = WGPUCompositeAlphaMode_Auto;
            const WGPUTextureFormat view = ToWgpuFormat(sc->requestedFormat);
            if (view != sc->format)
            {
                cfg.viewFormatCount = 1;
                cfg.viewFormats     = &view;
            }
            // map VriPresentMode -> WGPUPresentMode; Fifo is always supported, fall back to it (+warn) otherwise.
            WGPUPresentMode want = WGPUPresentMode_Fifo;
            const char*     name = "Fifo";
            switch (sc->presentMode)
            {
                case VriPresentMode_FifoRelaxed:
                    want = WGPUPresentMode_FifoRelaxed;
                    name = "FifoRelaxed";
                    break;
                case VriPresentMode_Mailbox:
                    want = WGPUPresentMode_Mailbox;
                    name = "Mailbox";
                    break;
                case VriPresentMode_Immediate:
                    want = WGPUPresentMode_Immediate;
                    name = "Immediate";
                    break;
                default:
                    break;
            }
            if (want != WGPUPresentMode_Fifo)
            {
                WGPUSurfaceCapabilities pcaps = {};
                wgpuSurfaceGetCapabilities(sc->surface, sc->device->Adapter(), &pcaps);
                bool ok = false;
                for (size_t i = 0; i < pcaps.presentModeCount; ++i)
                    if (pcaps.presentModes[i] == want)
                    {
                        ok = true;
                        break;
                    }
                wgpuSurfaceCapabilitiesFreeMembers(pcaps);
                if (!ok)
                {
                    char msg[160];
                    std::snprintf(msg,
                                  sizeof(msg),
                                  "present mode '%s' is unsupported by this surface; falling back to Fifo (vsync)",
                                  name);
                    sc->device->ReportWarning(msg);
                    want = WGPUPresentMode_Fifo;
                }
            }
            cfg.presentMode = want;
            wgpuSurfaceConfigure(sc->surface, &cfg);
        }

        VriResult VRI_CALL CreateSwapChain(VriDevice* device, const VriSwapChainDesc* desc, VriSwapChain** out)
        {
            DeviceWGPU*    d  = Dev(device);
            SwapChainWGPU* sc = new SwapChainWGPU {};
            sc->device        = d;
            sc->surface       = CreateSurface(d, desc->window);
            if (!sc->surface)
            {
                delete sc;
                return VriResult_Unsupported;
            }

            // choose a format: prefer the requested one if the surface supports it
            WGPUSurfaceCapabilities caps = {};
            wgpuSurfaceGetCapabilities(sc->surface, d->Adapter(), &caps);
            const WGPUTextureFormat wanted = ToWgpuFormat(desc->format);
            WGPUTextureFormat       base   = wanted;
            if (wanted == WGPUTextureFormat_BGRA8UnormSrgb)
            {
                base = WGPUTextureFormat_BGRA8Unorm;
            }
            else if (wanted == WGPUTextureFormat_RGBA8UnormSrgb)
            {
                base = WGPUTextureFormat_RGBA8Unorm;
            }
            WGPUTextureFormat chosen = caps.formatCount ? caps.formats[0] : WGPUTextureFormat_BGRA8Unorm;
            for (size_t i = 0; i < caps.formatCount; ++i)
                if (caps.formats[i] == base)
                {
                    chosen = base;
                    break;
                }
            wgpuSurfaceCapabilitiesFreeMembers(caps);
            // Not a diagnostic: trying formats in turn until one is accepted is the expected use.
            if (chosen != base)
            {
                wgpuSurfaceRelease(sc->surface);
                delete sc;
                return VriResult_Unsupported;
            }

            sc->format          = chosen;
            sc->width           = desc->width;
            sc->height          = desc->height;
            sc->presentMode     = desc->presentMode;
            sc->requestedFormat = desc->format;
            Configure(sc);

            sc->current           = {};
            sc->current.device    = d;
            sc->current.format    = chosen;
            sc->current.width     = sc->width;
            sc->current.height    = sc->height;
            sc->current.depth     = 1;
            sc->current.mipNum    = 1;
            sc->current.layerNum  = 1;
            sc->current.texelSize = 4;     // swapchain formats are 8-bit RGBA/BGRA (needed for readback bytesPerRow)
            sc->current.owned     = false; // swapchain-managed
            *out                  = ToHandle(sc);
            return VriResult_Success;
        }

        void VRI_CALL DestroySwapChain(VriSwapChain* swapChain)
        {
            if (!swapChain)
                return;
            SwapChainWGPU* sc = SC(swapChain);
            if (CanWait())
                WaitQueueIdle(sc->device->Instance(), sc->device->Queue());
            if (sc->acquired)
                wgpuTextureRelease(sc->acquired);
            if (sc->surface)
            {
                wgpuSurfaceUnconfigure(sc->surface);
                wgpuSurfaceRelease(sc->surface);
            }
            delete sc;
        }

        VriResult VRI_CALL GetSwapChainTextures(VriSwapChain* swapChain, VriTexture** outTextures, uint32_t* ioCount)
        {
            SwapChainWGPU* sc = SC(swapChain);
            if (!outTextures)
            {
                *ioCount = 1;
                return VriResult_Success;
            }
            if (*ioCount >= 1)
            {
                outTextures[0] = ToHandle(&sc->current);
                *ioCount       = 1;
            }
            return VriResult_Success;
        }

        VriResult VRI_CALL AcquireNextTexture(VriSwapChain* swapChain,
                                              VriFence* /*acquireFence*/,
                                              uint64_t /*signalValue*/,
                                              uint32_t* outIndex)
        {
            SwapChainWGPU* sc = SC(swapChain);
            if (sc->acquired)
            {
                wgpuTextureRelease(sc->acquired);
                sc->acquired = nullptr;
            }

            WGPUSurfaceTexture st = {};
            wgpuSurfaceGetCurrentTexture(sc->surface, &st);
            if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
                st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal)
            {
                if (st.texture)
                    wgpuTextureRelease(st.texture);
                return VriResult_OutOfDate;
            }
            sc->acquired        = st.texture;
            sc->current.texture = st.texture; // refresh the stable handle's underlying texture
            *outIndex           = 0;
            return VriResult_Success;
        }

        VriResult VRI_CALL Present(VriSwapChain* swapChain, VriFence* /*waitFence*/, uint64_t /*waitValue*/)
        {
            SwapChainWGPU* sc = SC(swapChain);
#if defined(__EMSCRIPTEN__)
            // The browser presents the canvas automatically when the requestAnimationFrame
            // callback returns (the app drives it via emscripten_set_main_loop), and
            // wgpuSurfacePresent aborts on the web ("unsupported"). So just drop the frame's
            // acquired texture; presentation happens implicitly when control returns to JS.
            if (sc->acquired)
            {
                wgpuTextureRelease(sc->acquired);
                sc->acquired = nullptr;
            }
            sc->current.texture = nullptr;
            return VriResult_Success;
#else
            const WGPUStatus s = wgpuSurfacePresent(sc->surface);
            if (sc->acquired)
            {
                wgpuTextureRelease(sc->acquired);
                sc->acquired = nullptr;
            }
            sc->current.texture = nullptr;
            return s == WGPUStatus_Success ? VriResult_Success : VriResult_OutOfDate;
#endif
        }

        VriResult VRI_CALL Resize(VriSwapChain* swapChain, uint32_t width, uint32_t height)
        {
            SwapChainWGPU* sc = SC(swapChain);
            if (CanWait())
                WaitQueueIdle(sc->device->Instance(), sc->device->Queue());
            sc->width          = width;
            sc->height         = height;
            sc->current.width  = width;
            sc->current.height = height;
            Configure(sc);
            return VriResult_Success;
        }

        VriResult VRI_CALL GetSwapChainExtent(VriSwapChain* swapChain, uint32_t* outWidth, uint32_t* outHeight)
        {
            const SwapChainWGPU* sc = SC(swapChain);
            if (!outWidth || !outHeight)
                return VriResult_InvalidArgument;
            // wgpuSurfaceConfigure takes the size verbatim, so the created extent matches the
            // last Create/Resize request.
            *outWidth  = sc->width;
            *outHeight = sc->height;
            return VriResult_Success;
        }

        VriSwapChainTextureModel VRI_CALL GetSwapChainTextureModel(VriSwapChain*)
        {
            // One handle; AcquireNextTexture puts the surface's new texture behind it and Present clears it.
            return VriSwapChainTextureModel_Replaced;
        }

        const VriSwapChainInterface g_swapChainWGPU = {
            CreateSwapChain,
            DestroySwapChain,
            GetSwapChainTextures,
            AcquireNextTexture,
            Present,
            Resize,
            GetSwapChainExtent,
            GetSwapChainTextureModel,
        };
    } // namespace

    const VriSwapChainInterface* GetSwapChainInterfaceWGPU() { return &g_swapChainWGPU; }
} // namespace vri::wgpu
