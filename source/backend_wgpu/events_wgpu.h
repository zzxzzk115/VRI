// events_wgpu.h - how the WebGPU backend runs WebGPU's callbacks and waits for its asynchronous work.
//
// Natively (Dawn, from webgpu-sdk) callbacks use AllowProcessEvents: they run from wgpuInstanceProcessEvents, which
// also ticks the instance's devices, or from a wgpuInstanceWaitAny that waits on their future. A blocking wait needs
// the instance's TimedWaitAny feature, which DeviceWGPU requests.
// In the browser (emdawnwebgpu) callbacks run from the event loop, so a wait yields to it with emscripten_sleep,
// which only a program linked with -sASYNCIFY can do.
#pragma once

#include <webgpu/webgpu.h>

#include <atomic>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#else
#include <cstdio>
#include <cstdlib>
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
        while (!done())
        {
            // Dawn's WaitAny fails only for a timed wait without TimedWaitAny, more futures than timedWaitAnyMaxCount
            // or a wait across several queues (Instance.cpp APIWaitAny, EventManager.cpp WaitAny), none of which a
            // wait on one future can meet. Returning would leave the callback registered with the caller's state,
            // which is about to go out of scope.
            if (wgpuInstanceWaitAny(instance, 1, &wait, UINT64_MAX) == WGPUWaitStatus_Error)
            {
                std::fputs("VRI WebGPU: wgpuInstanceWaitAny failed on a single future\n", stderr);
                std::abort();
            }
        }
#endif
    }

    // Waits until every submission to `queue` so far has completed. Requires CanWait().
    inline WGPUQueueWorkDoneStatus WaitQueueIdle(WGPUInstance instance, WGPUQueue queue)
    {
        // Another thread's ProcessEvents can run the callback, so done publishes status to this one.
        struct Completion
        {
            std::atomic<bool>       done {false};
            WGPUQueueWorkDoneStatus status = WGPUQueueWorkDoneStatus_Error;
        } completion;
        WGPUQueueWorkDoneCallbackInfo callback {};
        callback.mode      = kCallbackMode;
        callback.userdata1 = &completion;
        callback.callback  = [](WGPUQueueWorkDoneStatus status, WGPUStringView, void* user, void*) {
            auto* result   = static_cast<Completion*>(user);
            result->status = status;
            result->done.store(true, std::memory_order_release);
        };
        const WGPUFuture future = wgpuQueueOnSubmittedWorkDone(queue, callback);
        WaitFor(instance, future, [&] { return completion.done.load(std::memory_order_acquire); });
        return completion.status;
    }

    // Before a swap chain is resized or destroyed, or a device is destroyed: natively waits until the queue is idle;
    // in the browser yields to the event loop once, as it did before the move to Dawn, when it can yield at all.
    inline void SettleQueue(WGPUInstance instance, WGPUQueue queue)
    {
#if defined(__EMSCRIPTEN__)
        (void)queue;
        if (CanWait())
            PumpInstance(instance);
#else
        WaitQueueIdle(instance, queue);
#endif
    }
} // namespace vri::wgpu
