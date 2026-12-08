// events_wgpu.h - how the WebGPU backend runs WebGPU's callbacks and waits for its asynchronous work.
//
// Natively (Dawn, from webgpu-sdk) callbacks use AllowProcessEvents: they run from wgpuInstanceProcessEvents, which
// also ticks the instance's devices, or from a wgpuInstanceWaitAny that waits on their future. A blocking wait needs
// the instance's TimedWaitAny feature, which DeviceWGPU requests.
// In the browser (emdawnwebgpu) callbacks run from the event loop, so a wait yields to it with emscripten_sleep,
// which only a program linked with -sASYNCIFY can do.
#pragma once

#include <webgpu/webgpu.h>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

namespace vri::wgpu
{
#if defined(__EMSCRIPTEN__)
    constexpr WGPUCallbackMode kCallbackMode = WGPUCallbackMode_AllowSpontaneous;
#else
    constexpr WGPUCallbackMode kCallbackMode = WGPUCallbackMode_AllowProcessEvents;
#endif

    // Whether this program can block until WebGPU work completes. The browser runs WebGPU's
    // callbacks from its event loop, so a wait there must yield, and only Asyncify can yield.
    inline bool CanWait()
    {
#if defined(__EMSCRIPTEN__)
        return emscripten_has_asyncify() != 0;
#else
        return true;
#endif
    }

    // Runs the callbacks of work that has completed, without waiting.
    inline void ProcessEvents(WGPUInstance instance)
    {
#if defined(__EMSCRIPTEN__)
        (void)instance;
#else
        wgpuInstanceProcessEvents(instance);
#endif
    }

    // Lets pending callbacks run while waiting on them: natively runs those of completed work, in the browser yields
    // to the event loop once. Requires CanWait().
    inline void PumpInstance(WGPUInstance instance)
    {
#if defined(__EMSCRIPTEN__)
        (void)instance;
        emscripten_sleep(1);
#else
        wgpuInstanceProcessEvents(instance);
#endif
    }

    // Waits until the operation that returned `future` has run its callback: natively on the future itself, in the
    // browser by yielding until `done()`, which the callback makes true. Requires CanWait().
    template<typename Done>
    void WaitFor(WGPUInstance instance, WGPUFuture future, const Done& done)
    {
#if defined(__EMSCRIPTEN__)
        (void)instance;
        (void)future;
        while (!done())
            emscripten_sleep(1);
#else
        WGPUFutureWaitInfo wait = {};
        wait.future             = future;
        while (!done() && wgpuInstanceWaitAny(instance, 1, &wait, UINT64_MAX) == WGPUWaitStatus_TimedOut)
        {
        }
#endif
    }

    // Waits until every submission to `queue` so far has completed. Requires CanWait().
    inline WGPUQueueWorkDoneStatus WaitQueueIdle(WGPUInstance instance, WGPUQueue queue)
    {
        struct Completion
        {
            bool                    done   = false;
            WGPUQueueWorkDoneStatus status = WGPUQueueWorkDoneStatus_Error;
        } completion;
        WGPUQueueWorkDoneCallbackInfo callback {};
        callback.mode      = kCallbackMode;
        callback.userdata1 = &completion;
        callback.callback  = [](WGPUQueueWorkDoneStatus status, WGPUStringView, void* user, void*) {
            auto* result   = static_cast<Completion*>(user);
            result->status = status;
            result->done   = true;
        };
        const WGPUFuture future = wgpuQueueOnSubmittedWorkDone(queue, callback);
        WaitFor(instance, future, [&] { return completion.done; });
        return completion.status;
    }
} // namespace vri::wgpu
