// no_webgpu.cpp - device creation in a browser whose WebGPU is missing or fails, built with both the
// WebGPU and the GL backend. Every request must answer: a WebGPU request reports its result to the
// caller, and VriGraphicsAPI_Auto moves on to WebGL (OpenGL ES).
//
// Build: xmake f -p wasm --vri_backend_wgpu=y --vri_backend_gl=y; xmake build vri-web-no-webgpu
// Run:   emrun (headless Chrome with --enable-unsafe-webgpu) over the .html
//
// Each case changes the page's WebGPU objects before its requests and restores them afterwards. VRI
// and emdawnwebgpu read navigator.gpu only when a device is requested, so this is what a browser
// that never had them looks like.

#include <vri/vri.h>

#include <emscripten/emscripten.h>

#include <cstdio>

namespace
{
    // An answer that has not come by then counts as a hang.
    constexpr double kAnswerTimeoutMs = 20000.0;

    struct Messages
    {
        int errors   = 0;
        int warnings = 0;
    };

    void VRI_CALL OnMessage(void* userArg, VriMessageSeverity severity, const char* message)
    {
        auto* messages = static_cast<Messages*>(userArg);
        if (severity == VriMessageSeverity_Error)
            ++messages->errors;
        else if (severity == VriMessageSeverity_Warning)
            ++messages->warnings;
        std::printf("  [VRI %d] %s\n", static_cast<int>(severity), message);
    }

    struct Outcome
    {
        bool       called = false;
        VriResult  result = VriResult_Success;
        VriDevice* device = nullptr;
    };

    void VRI_CALL Record(void* userData, VriResult result, VriDevice* device)
    {
        auto* outcome   = static_cast<Outcome*>(userData);
        outcome->called = true;
        outcome->result = result;
        outcome->device = device;
    }

    // The API of a created device; None when there is none.
    VriGraphicsAPI DeviceAPI(VriDevice* device)
    {
        if (!device)
            return VriGraphicsAPI_None;
        VriCoreInterface core {};
        if (vriGetInterface(device, VRI_INTERFACE_CORE, sizeof(core), &core) != VriResult_Success)
            return VriGraphicsAPI_None;
        return core.GetDeviceDesc(device)->graphicsAPI;
    }

    // Request a device and check what comes back: a device of `expectedAPI`, or none with `expectedResult`.
    bool Request(const char*    scenario,
                 bool           async,
                 VriGraphicsAPI requested,
                 VriResult      expectedResult,
                 VriGraphicsAPI expectedAPI,
                 bool           errorsAllowed)
    {
        const char* how  = async ? "async" : "sync";
        const char* what = requested == VriGraphicsAPI_Auto ? "Auto" : "WebGPU";
        std::printf("VRI_NOWEBGPU_STEP: %s %s %s requested\n", scenario, how, what);

        Messages              messages;
        VriCallbackInterface  callbacks {};
        VriDeviceCreationDesc desc = vriDefaultDeviceCreationDesc();
        callbacks.MessageCallback  = OnMessage;
        callbacks.userArg          = &messages;
        desc.graphicsAPI           = requested;
        desc.bestEffort            = VRI_TRUE;
        desc.callbackInterface     = &callbacks;

        Outcome outcome;
        if (async)
        {
            if (vriCreateDeviceAsync(&desc, Record, &outcome) != VriResult_Success)
            {
                std::printf("VRI_NOWEBGPU_STEP: %s %s %s FAILED: vriCreateDeviceAsync refused\n", scenario, how, what);
                return false;
            }
            const double start = emscripten_get_now();
            while (!outcome.called && emscripten_get_now() - start < kAnswerTimeoutMs)
                emscripten_sleep(1);
            if (!outcome.called)
            {
                // `outcome` and `messages` stay referenced by a request that may still answer: end here.
                std::printf("VRI_NOWEBGPU_STEP: %s %s %s FAILED: no callback within %.0f ms\n",
                            scenario,
                            how,
                            what,
                            kAnswerTimeoutMs);
                std::printf("VRI_NOWEBGPU_RESULT: FAIL (hang)\n");
                emscripten_force_exit(1);
            }
        }
        else
        {
            outcome.called = true;
            outcome.result = vriCreateDevice(&desc, &outcome.device);
        }

        const VriGraphicsAPI api = DeviceAPI(outcome.device);
        const bool           ok =
            outcome.result == expectedResult && api == expectedAPI && (errorsAllowed || messages.errors == 0);
        std::printf("VRI_NOWEBGPU_STEP: %s %s %s result=%d api=%d errors=%d warnings=%d %s\n",
                    scenario,
                    how,
                    what,
                    static_cast<int>(outcome.result),
                    static_cast<int>(api),
                    messages.errors,
                    messages.warnings,
                    ok ? "ok" : "FAILED");
        if (outcome.device)
            vriDestroyDevice(outcome.device);
        return ok;
    }

    // A WebGPU request fails with `webgpuResult`; Auto then creates a WebGL device.
    bool Scenario(const char* name, VriResult webgpuResult, bool errorsAllowed, bool checkSync)
    {
        bool ok = Request(name, true, VriGraphicsAPI_WebGPU, webgpuResult, VriGraphicsAPI_None, errorsAllowed);
        ok = Request(name, true, VriGraphicsAPI_Auto, VriResult_Success, VriGraphicsAPI_OpenGLES, errorsAllowed) && ok;
        if (checkSync)
        {
            ok = Request(name, false, VriGraphicsAPI_WebGPU, webgpuResult, VriGraphicsAPI_None, errorsAllowed) && ok;
            ok = Request(name, false, VriGraphicsAPI_Auto, VriResult_Success, VriGraphicsAPI_OpenGLES, errorsAllowed) &&
                 ok;
        }
        return ok;
    }
} // namespace

int main()
{
    std::printf("VRI_NOWEBGPU_STEP: main\n");
    if (!EM_ASM_INT({ return !!navigator.gpu; }))
    {
        std::printf("VRI_NOWEBGPU_RESULT: FAIL (the browser must start with WebGPU)\n");
        emscripten_force_exit(1);
    }

    // The browser has WebGPU but no adapter for the page.
    EM_ASM({
        navigator.gpu.requestAdapter = function() { return Promise.resolve(null); };
    });
    const bool noAdapter = Scenario("no-adapter", VriResult_Failure, true, false);
    EM_ASM({ delete navigator.gpu.requestAdapter; });

    // The adapter refuses the device.
    EM_ASM({
        globalThis.vriRequestDevice        = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = function() { return Promise.reject(new Error('rejected by the test')); };
    });
    const bool noDevice = Scenario("no-device", VriResult_Failure, true, false);
    EM_ASM({ GPUAdapter.prototype.requestDevice = globalThis.vriRequestDevice; });

    // navigator.gpu is present but undefined.
    EM_ASM({ Object.defineProperty(navigator, 'gpu', {value : undefined, configurable : true}); });
    const bool undefinedGpu = Scenario("gpu-undefined", VriResult_Unsupported, false, true);
    EM_ASM({ delete navigator.gpu; });

    // navigator has no gpu property at all, as in a browser without WebGPU.
    EM_ASM({
        globalThis.vriGpu = Object.getOwnPropertyDescriptor(Navigator.prototype, 'gpu');
        delete Navigator.prototype.gpu;
    });
    const bool absentGpu = Scenario("gpu-absent", VriResult_Unsupported, false, true);
    EM_ASM({ Object.defineProperty(Navigator.prototype, 'gpu', globalThis.vriGpu); });

    const bool pass = noAdapter && noDevice && undefinedGpu && absentGpu;
    std::printf("VRI_NOWEBGPU_RESULT: %s (no-adapter=%d no-device=%d gpu-undefined=%d gpu-absent=%d)\n",
                pass ? "PASS" : "FAIL",
                noAdapter,
                noDevice,
                undefinedGpu,
                absentGpu);
    emscripten_force_exit(pass ? 0 : 1);
    return 0;
}
