#include "device_vk.h"
#include "cooperative_vector_vk.h"
#include "core_vk.h"
#include "external_vk.h"
#include "interop_vk.h"
#include "meshshader_vk.h"
#include "omm_vk.h"
#include "pipeline_cache_vk.h"
#include "query_vk.h"
#include "rt_vk.h"
#include "software_icd_vk.h"
#include "swapchain_vk.h"
#include "vrs_vk.h"

#include "core/imgui_vri.h" // backend-agnostic built-in ImGui renderer

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace vri::vk
{
    namespace
    {
        // Opens the Vulkan loader and gives volk its vkGetInstanceProcAddr.
        bool OpenVulkanLoader()
        {
            if (volkInitialize() == VK_SUCCESS)
                return true;
#if defined(__APPLE__)
            // volk looks only in the system library paths; a Vulkan SDK elsewhere is found through
            // the rpath the build records (rule vulkansdk.rpath). The loader stays open for the
            // process's lifetime, as volkInitialize keeps its own.
            void* loader = dlopen("@rpath/libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
            if (loader)
            {
                auto getInstanceProcAddr =
                    reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(loader, "vkGetInstanceProcAddr"));
                if (getInstanceProcAddr)
                {
                    volkInitializeCustom(getInstanceProcAddr);
                    return true;
                }
                dlclose(loader);
            }
#endif
            return false;
        }

        // volk opens the loader once per process; every device and EnumerateAdapters share it.
        bool LoadVulkanLoader()
        {
            static const bool loaded = OpenVulkanLoader();
            return loaded;
        }

        // volkLoadInstanceTable stores the instance's vkGetDeviceProcAddr in volk's global pointer and
        // volkLoadDeviceTable loads through that global (volk.c), so a device table is loaded right
        // after its own instance's table, under one lock: devices may be created on several threads.
        std::mutex& VolkTableMutex()
        {
            static std::mutex mutex;
            return mutex;
        }

        VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                     VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                                     const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                     void*                                       userData)
        {
            if (severity < VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
                return VK_FALSE;

            const VriCallbackInterface* cb  = static_cast<const VriCallbackInterface*>(userData);
            const char*                 msg = data && data->pMessage ? data->pMessage : "<null>";
            if (cb && cb->MessageCallback)
            {
                VriMessageSeverity s = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ?
                                           VriMessageSeverity_Error :
                                           VriMessageSeverity_Warning;
                cb->MessageCallback(cb->userArg, s, msg);
            }
            else
            {
                std::fprintf(stderr, "[VRI/VK] %s\n", msg);
            }
            return VK_FALSE;
        }

        bool HasLayer(const char* name)
        {
            uint32_t count = 0;
            vkEnumerateInstanceLayerProperties(&count, nullptr);
            std::vector<VkLayerProperties> layers(count);
            vkEnumerateInstanceLayerProperties(&count, layers.data());
            for (const VkLayerProperties& l : layers)
                if (std::strcmp(l.layerName, name) == 0)
                    return true;
            return false;
        }

        bool HasInstanceExtension(const char* name)
        {
            uint32_t count = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> exts(count);
            vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data());
            for (const VkExtensionProperties& e : exts)
                if (std::strcmp(e.extensionName, name) == 0)
                    return true;
            return false;
        }
    } // namespace

    DeviceVK::~DeviceVK()
    {
        DebugObjectsVK::Untrack(this);
        if (m_device)
            m_vkd.vkDeviceWaitIdle(m_device);
        if (m_allocator)
            vmaDestroyAllocator(m_allocator);
        if (m_device)
            m_vkd.vkDestroyDevice(m_device, nullptr);
        if (m_debugMessenger)
        {
            auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(m_instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy)
                destroy(m_instance, m_debugMessenger, nullptr);
        }
        if (m_instance)
            m_vki.vkDestroyInstance(m_instance, nullptr);
    }

    void DeviceVK::ReportError(const char* message) const
    {
        if (m_callback.MessageCallback)
            m_callback.MessageCallback(m_callback.userArg, VriMessageSeverity_Error, message);
        else
            std::fprintf(stderr, "[VRI/VK] %s\n", message);
    }

    void DeviceVK::ReportWarning(const char* message) const
    {
        if (m_callback.MessageCallback)
            m_callback.MessageCallback(m_callback.userArg, VriMessageSeverity_Warning, message);
        else
            std::fprintf(stderr, "[VRI/VK] %s\n", message);
    }

    VriResult DeviceVK::Init(const VriDeviceCreationDesc& desc)
    {
        if (desc.callbackInterface)
            m_callback = *desc.callbackInterface;
        m_validation = desc.enableValidation != VRI_FALSE;
        m_software   = desc.graphicsAPI == VriGraphicsAPI_Software;

        // Software mode: opt a bundled SwiftShader ICD into the loader (if present and the app
        // didn't already choose one) BEFORE the first Vulkan call, so it is scanned at init.
        if (m_software)
            TrySelectSoftwareICD();
        if (!LoadVulkanLoader())
        {
            ReportWarning("the Vulkan loader (vulkan-1 / libvulkan) could not be opened");
            return VriResult_Unsupported;
        }

        // OpenXR XR_KHR_vulkan_enable2: adopt the instance/device creation hooks (Vulkan only).
        const auto* hooks = static_cast<const VriVulkanCreateHooks*>(desc.nativeCreateInfo);
        if (hooks && hooks->api == VriGraphicsAPI_Vulkan)
            m_vkHooks = hooks;

        VriResult r = CreateInstance(desc);
        if (r != VriResult_Success)
            return r;
        r = PickPhysicalDevice(desc.adapterIndex);
        if (r != VriResult_Success)
            return r;
        r = CreateLogicalDevice(desc);
        if (r != VriResult_Success)
            return r;
        r = CreateAllocator();
        if (r != VriResult_Success)
            return r;

        LoadExtensionFunctions();
        if (m_enabledFeatures & VriFeature_ClusterAccelerationStructure)
        {
            if (!m_vkd.vkGetClusterAccelerationStructureBuildSizesNV ||
                !m_vkd.vkCmdBuildClusterAccelerationStructureIndirectNV)
            {
                if (!desc.bestEffort)
                    return VriResult_Unsupported;
                m_enabledFeatures &= ~uint64_t(VriFeature_ClusterAccelerationStructure);
            }
            else
            {
                VkPhysicalDeviceClusterAccelerationStructurePropertiesNV p = {
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV};
                VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                props.pNext                       = &p;
                m_vki.vkGetPhysicalDeviceProperties2(m_physicalDevice, &props);
                m_clusterProperties = {p.maxVerticesPerCluster,
                                       p.maxTrianglesPerCluster,
                                       p.maxClusterGeometryIndex,
                                       p.clusterScratchByteAlignment,
                                       p.clusterByteAlignment,
                                       p.clusterBottomLevelByteAlignment,
                                       p.clusterTemplateByteAlignment,
                                       p.clusterTemplateBoundsByteAlignment};
            }
        }
        if (m_enabledFeatures & VriFeature_CooperativeVector)
        {
            r = InitializeCooperativeVectors();
            if (r != VriResult_Success)
                return r;
        }
        FillDeviceDesc();
        m_desc.coordinates = desc.coordinates;
        FillRegistry();
        DebugObjectsVK::Track(this, this, VK_OBJECT_TYPE_DEVICE, m_device);
        return VriResult_Success;
    }

    VriResult DeviceVK::CreateInstance(const VriDeviceCreationDesc& desc)
    {
        VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName  = "VRI";
        app.apiVersion        = VK_API_VERSION_1_3;

        std::vector<const char*> extensions;
        extensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
#if defined(_WIN32)
        extensions.push_back("VK_KHR_win32_surface");
#elif defined(__ANDROID__)
        // __ANDROID__ implies __linux__, so this must come first: Android has neither an
        // Xlib nor a Wayland surface extension, and asking for one fails instance creation.
        extensions.push_back("VK_KHR_android_surface");
#elif defined(__linux__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
        // Only ask for the ones the loader actually has: a Wayland-only session (no libX11 in
        // the container/image) reports no VK_KHR_xlib_surface, and requesting a missing
        // instance extension is a hard VK_ERROR_EXTENSION_NOT_PRESENT, not a downgrade.
        if (HasInstanceExtension("VK_KHR_xlib_surface"))
            extensions.push_back("VK_KHR_xlib_surface");
        if (HasInstanceExtension("VK_KHR_wayland_surface"))
            extensions.push_back("VK_KHR_wayland_surface");
#elif defined(__APPLE__)
        // MoltenVK: the loader only enumerates the portability (Metal) device when the
        // instance opts in, and VK_EXT_layer_settings lets us turn on Metal argument buffers
        // (required for descriptor indexing). See the pNext chain below. [UNVERIFIED on macOS]
        extensions.push_back("VK_EXT_metal_surface");
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        extensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
#endif
        for (uint32_t i = 0; i < desc.requiredInstanceExtensionNum; ++i)
            extensions.push_back(desc.requiredInstanceExtensions[i]);

        // Tool annotations are useful in optimized Release builds without validation.
        m_debugUtils = HasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        if (m_debugUtils)
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

        std::vector<const char*> layers;
        if (m_validation && HasLayer("VK_LAYER_KHRONOS_validation"))
        {
            layers.push_back("VK_LAYER_KHRONOS_validation");
        }
        else if (m_validation)
        {
            ReportWarning("validation was requested, but the Vulkan validation layer VK_LAYER_KHRONOS_validation is "
                          "not installed; the device runs without it");
            m_validation = false;
        }

        VkInstanceCreateInfo ci    = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo        = &app;
        ci.enabledExtensionCount   = static_cast<uint32_t>(extensions.size());
        ci.ppEnabledExtensionNames = extensions.data();
        ci.enabledLayerCount       = static_cast<uint32_t>(layers.size());
        ci.ppEnabledLayerNames     = layers.data();

#if defined(__APPLE__)
        // MoltenVK: enumerate the portability device, and pass MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS
        // so descriptor indexing works (Metal argument buffers). [UNVERIFIED on macOS]
        ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        const VkBool32    mvkArgBuffers = VK_TRUE;
        VkLayerSettingEXT mvkSetting {};
        mvkSetting.pLayerName   = "MoltenVK";
        mvkSetting.pSettingName = "MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS";
        mvkSetting.type         = VK_LAYER_SETTING_TYPE_BOOL32_EXT;
        mvkSetting.valueCount   = 1;
        mvkSetting.pValues      = &mvkArgBuffers;
        VkLayerSettingsCreateInfoEXT mvkLayerSettings {VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT};
        mvkLayerSettings.settingCount = 1;
        mvkLayerSettings.pSettings    = &mvkSetting;
        ci.pNext                      = &mvkLayerSettings;
#endif

        // With OpenXR enable2 hooks, route creation through xrCreateVulkanInstanceKHR; else create
        // directly. VRI owns the resulting instance either way (destroyed with vkDestroyInstance).
        const VkResult instRes =
            m_vkHooks ? static_cast<VkResult>(m_vkHooks->createInstance(m_vkHooks->userData, &ci, &m_instance)) :
                        vkCreateInstance(&ci, nullptr, &m_instance);
        if (instRes == VK_ERROR_INCOMPATIBLE_DRIVER)
        {
            ReportWarning("vkCreateInstance: no compatible Vulkan driver is available");
            return VriResult_Unsupported;
        }
        if (instRes != VK_SUCCESS || m_instance == VK_NULL_HANDLE)
        {
            ReportError("vkCreateInstance failed");
            return VriResult_Failure;
        }
        {
            std::lock_guard lock(VolkTableMutex());
            volkLoadInstanceTable(&m_vki, m_instance);
        }

        if (m_validation && m_debugUtils)
        {
            auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(m_instance, "vkCreateDebugUtilsMessengerEXT"));
            if (create)
            {
                VkDebugUtilsMessengerCreateInfoEXT dci = {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
                dci.messageSeverity =
                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
                dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
                dci.pfnUserCallback = DebugCallback;
                dci.pUserData       = &m_callback;
                create(m_instance, &dci, nullptr, &m_debugMessenger);
            }
        }

        return VriResult_Success;
    }

    VriResult DeviceVK::PickPhysicalDevice(uint32_t adapterIndex)
    {
        // OpenXR (enable2) dictates the physical device via xrGetVulkanGraphicsDevice2KHR; the hook
        // fills it during instance creation. Honor it instead of picking by adapter index.
        if (m_vkHooks && m_vkHooks->physicalDevice)
        {
            m_physicalDevice = static_cast<VkPhysicalDevice>(m_vkHooks->physicalDevice);
            return VriResult_Success;
        }

        uint32_t count = 0;
        m_vki.vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
        if (count == 0)
        {
            ReportError("no Vulkan physical devices found");
            return VriResult_Failure;
        }
        std::vector<VkPhysicalDevice> devices(count);
        m_vki.vkEnumeratePhysicalDevices(m_instance, &count, devices.data());

        // Software rendering: require a CPU-type device (SwiftShader / lavapipe) and never fall
        // back to a GPU - "software" means the CPU path specifically, so a missing software ICD is
        // an honest Unsupported rather than a silent hardware substitute. Takes precedence over
        // adapterIndex (the software device is picked by type, not position).
        if (m_software)
        {
            for (VkPhysicalDevice d : devices)
            {
                VkPhysicalDeviceProperties props;
                m_vki.vkGetPhysicalDeviceProperties(d, &props);
                if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
                {
                    m_physicalDevice = d;
                    return VriResult_Success;
                }
            }
            ReportError("software rendering requested but no software Vulkan device found "
                        "(install SwiftShader or Mesa lavapipe, or point VK_ICD_FILENAMES at one)");
            return VriResult_Unsupported;
        }

        if (adapterIndex < count)
        {
            m_physicalDevice = devices[adapterIndex];
            return VriResult_Success;
        }

        // adapterIndex out of range: prefer a discrete GPU, else the first.
        m_physicalDevice = devices[0];
        for (VkPhysicalDevice d : devices)
        {
            VkPhysicalDeviceProperties props;
            m_vki.vkGetPhysicalDeviceProperties(d, &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            {
                m_physicalDevice = d;
                break;
            }
        }
        return VriResult_Success;
    }

    VriResult DeviceVK::CreateLogicalDevice(const VriDeviceCreationDesc& desc)
    {
        uint32_t familyCount = 0;
        m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &familyCount, families.data());

        uint32_t graphicsFamily = UINT32_MAX;
        for (uint32_t i = 0; i < familyCount; ++i)
        {
            if (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
            {
                graphicsFamily = i;
                break;
            }
        }
        if (graphicsFamily == UINT32_MAX)
        {
            ReportError("no graphics-capable queue family");
            return VriResult_Failure;
        }

        // Give each VRI queue type its own VkQueue from the graphics family when the family exposes
        // enough queues, so async-compute / async-transfer work can overlap graphics. Staying in one
        // family avoids queue-family ownership transfers on shared resources (a dedicated compute-only
        // family would need those). If the family has fewer queues than types, the extras alias queue 0.
        for (int t = 0; t < VriQueueType_Count; ++t)
            m_queueFamilies[t] = graphicsFamily;

        const uint32_t familyQueueCount = families[graphicsFamily].queueCount;
        const uint32_t queueCount =
            familyQueueCount < (uint32_t)VriQueueType_Count ? familyQueueCount : (uint32_t)VriQueueType_Count;
        const float             priorities[VriQueueType_Count] = {1.0f, 1.0f, 1.0f};
        VkDeviceQueueCreateInfo queueCi                        = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueCi.queueFamilyIndex                               = graphicsFamily;
        queueCi.queueCount                                     = queueCount;
        queueCi.pQueuePriorities                               = priorities;

        // ---- available device extensions ----
        uint32_t extCount = 0;
        m_vki.vkEnumerateDeviceExtensionProperties(m_physicalDevice, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> extProps(extCount);
        m_vki.vkEnumerateDeviceExtensionProperties(m_physicalDevice, nullptr, &extCount, extProps.data());
        std::unordered_set<std::string> avail;
        for (const VkExtensionProperties& e : extProps)
            avail.insert(e.extensionName);
        auto hasExt = [&](const char* n) { return avail.find(n) != avail.end(); };

        // dynamicRendering + synchronization2 are core in Vulkan 1.3, but MoltenVK (and
        // other 1.2 drivers) report apiVersion 1.2 and expose them only via the KHR
        // extensions. Calling the core vkCmd*2 entry points then dereferences a null
        // dispatch slot, so on a <1.3 device we enable the extensions + KHR feature structs
        // (the loader aliases the core entry points to the extension implementations).
        VkPhysicalDeviceProperties physProps = {};
        m_vki.vkGetPhysicalDeviceProperties(m_physicalDevice, &physProps);
        const bool useVk13Core = physProps.apiVersion >= VK_API_VERSION_1_3;
        // Timeline semaphores, buffer device address and the Vulkan 1.1/1.2 feature structs below
        // are core 1.2; an older device (common on Android 8-10) cannot run this backend.
        if (physProps.apiVersion < VK_API_VERSION_1_2)
        {
            char message[384];
            std::snprintf(message,
                          sizeof(message),
                          "%s supports Vulkan %u.%u; the Vulkan backend needs 1.2",
                          physProps.deviceName,
                          VK_API_VERSION_MAJOR(physProps.apiVersion),
                          VK_API_VERSION_MINOR(physProps.apiVersion));
            ReportWarning(message);
            return VriResult_Unsupported;
        }

        // ---- query supported optional features ----
        VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clusterSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR   rqSup   = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceMeshShaderFeaturesEXT meshSup = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
        VkPhysicalDeviceFragmentShadingRateFeaturesKHR vrsSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
        VkPhysicalDeviceOpacityMicromapFeaturesEXT ommSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barySup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
        VkPhysicalDeviceCustomBorderColorFeaturesEXT cbcSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
        VkPhysicalDeviceMemoryPriorityFeaturesEXT memPrioSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
        VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageableSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
        VkPhysicalDeviceCooperativeVectorFeaturesNV cvSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicateSup = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT};
        VkPhysicalDeviceVulkan12Features v12Sup  = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures         baseSup = {}; // core features: geometry/tessellation/fillModeNonSolid
        {
            VkPhysicalDeviceFeatures2 sup = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            void**                    q   = &sup.pNext;
            if (hasExt(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME))
            {
                *q = &asSup;
                q  = &asSup.pNext;
            }
            if (hasExt(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME))
            {
                *q = &clusterSup;
                q  = &clusterSup.pNext;
            }
            if (hasExt(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME))
            {
                *q = &rtSup;
                q  = &rtSup.pNext;
            }
            if (hasExt(VK_KHR_RAY_QUERY_EXTENSION_NAME))
            {
                *q = &rqSup;
                q  = &rqSup.pNext;
            }
            if (hasExt(VK_EXT_MESH_SHADER_EXTENSION_NAME))
            {
                *q = &meshSup;
                q  = &meshSup.pNext;
            }
            if (hasExt(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME))
            {
                *q = &vrsSup;
                q  = &vrsSup.pNext;
            }
            if (hasExt(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME))
            {
                *q = &ommSup;
                q  = &ommSup.pNext;
            }
            if (hasExt(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME))
            {
                *q = &barySup;
                q  = &barySup.pNext;
            }
            if (hasExt(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME))
            {
                *q = &cbcSup;
                q  = &cbcSup.pNext;
            }
            if (hasExt(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME))
            {
                *q = &memPrioSup;
                q  = &memPrioSup.pNext;
            }
            if (hasExt(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME))
            {
                *q = &pageableSup;
                q  = &pageableSup.pNext;
            }
            if (hasExt(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME))
            {
                *q = &cvSup;
                q  = &cvSup.pNext;
            }
            if (hasExt(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME))
            {
                *q = &replicateSup;
                q  = &replicateSup.pNext;
            }
            *q = &v12Sup; // Vulkan 1.2 features are core, always safe to query
            m_vki.vkGetPhysicalDeviceFeatures2(m_physicalDevice, &sup);
            baseSup = sup.features;
        }

        // ---- base enabled features (always on) ----
        // dynamicRendering + synchronization2: core 1.3 struct on a 1.3 device, otherwise
        // the equivalent KHR feature structs (chained below in place of f13).
        VkPhysicalDeviceVulkan13Features            f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceDynamicRenderingFeaturesKHR dynRenderKhr = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
        VkPhysicalDeviceSynchronization2FeaturesKHR sync2Khr = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
        if (useVk13Core)
        {
            f13.dynamicRendering = VK_TRUE;
            f13.synchronization2 = VK_TRUE;
            if (m_vkHooks)
            {
                // XR runtimes may create externally synchronized caches on the bound device.
                VkPhysicalDeviceVulkan13Features supported = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
                VkPhysicalDeviceFeatures2        query     = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                query.pNext                                = &supported;
                m_vki.vkGetPhysicalDeviceFeatures2(m_physicalDevice, &query);
                f13.pipelineCreationCacheControl = supported.pipelineCreationCacheControl;
            }
        }
        else
        {
            dynRenderKhr.dynamicRendering = VK_TRUE;
            sync2Khr.synchronization2     = VK_TRUE;
        }

        VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.timelineSemaphore                = VK_TRUE;
        f12.bufferDeviceAddress              = VK_TRUE;
        // GPU-driven draw count (CmdDraw[Indexed]IndirectCount). Gated by a feature in 1.2+.
        f12.drawIndirectCount  = v12Sup.drawIndirectCount;
        m_hasDrawIndirectCount = v12Sup.drawIndirectCount == VK_TRUE;
        // Chain f12 -> (f13) or (dynRenderKhr -> sync2Khr); record where optional features append.
        void** baseTail = nullptr;
        if (useVk13Core)
        {
            f12.pNext = &f13;
            baseTail  = &f13.pNext;
        }
        else
        {
            f12.pNext          = &dynRenderKhr;
            dynRenderKhr.pNext = &sync2Khr;
            baseTail           = &sync2Khr.pNext;
        }

        // shaderDrawParameters: Slang emits the DrawParameters capability for
        // SV_VertexID/SV_InstanceID (base-vertex aware), so enable it by default.
        VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.shaderDrawParameters             = VK_TRUE;
        // Multiview (single-pass layered rendering for VR stereo): enable when supported, expose the
        // view-count limit. Core 1.1 -- queried/enabled via VkPhysicalDeviceVulkan11Features::multiview.
        {
            VkPhysicalDeviceVulkan11Features mv11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
            VkPhysicalDeviceFeatures2        mvq  = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            mvq.pNext                             = &mv11;
            m_vki.vkGetPhysicalDeviceFeatures2(m_physicalDevice, &mvq);
            if (mv11.multiview)
            {
                f11.multiview                               = VK_TRUE;
                m_hasMultiview                              = true;
                VkPhysicalDeviceMultiviewProperties mvProps = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES};
                VkPhysicalDeviceProperties2         p2      = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                p2.pNext                                    = &mvProps;
                m_vki.vkGetPhysicalDeviceProperties2(m_physicalDevice, &p2);
                m_maxViewCount = mvProps.maxMultiviewViewCount;
            }
        }
        f11.pNext = &f12;

        VkPhysicalDeviceFeatures2 features2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext                     = &f11;
        // Legacy graphics stages + non-solid fill: enable when the GPU supports them.
        features2.features.geometryShader          = baseSup.geometryShader;
        features2.features.tessellationShader      = baseSup.tessellationShader;
        features2.features.fillModeNonSolid        = baseSup.fillModeNonSolid;        // polygonMode Line/Point
        features2.features.pipelineStatisticsQuery = baseSup.pipelineStatisticsQuery; // pipeline-statistics queries
        // VriSamplerDesc has always exposed anisotropyEnable/maxAnisotropy and the backend forwards
        // both into VkSamplerCreateInfo - but Vulkan requires this feature to be enabled first, so
        // without it an anisotropic sampler was a validation error rather than a request. Universally
        // supported on desktop GPUs; gated on the queried bit anyway (some GLES-class drivers lack it).
        features2.features.samplerAnisotropy = baseSup.samplerAnisotropy;
        features2.features.imageCubeArray    = baseSup.imageCubeArray;
        // The compressed families a GPU has; GetFormatSupport reports their formats from the driver.
        features2.features.textureCompressionBC       = baseSup.textureCompressionBC;
        features2.features.textureCompressionETC2     = baseSup.textureCompressionETC2;
        features2.features.textureCompressionASTC_LDR = baseSup.textureCompressionASTC_LDR;
        // Implied by VK_KHR_format_feature_flags2 on 1.3, but a 1.2 driver (MoltenVK) must enable it
        // before shaders may read or write storage images declared without a format.
        features2.features.shaderStorageImageReadWithoutFormat  = baseSup.shaderStorageImageReadWithoutFormat;
        features2.features.shaderStorageImageWriteWithoutFormat = baseSup.shaderStorageImageWriteWithoutFormat;

        m_hasSamplerAnisotropy = baseSup.samplerAnisotropy == VK_TRUE;
        m_maxSamplerAnisotropy = physProps.limits.maxSamplerAnisotropy;
        m_hasPipelineStats     = baseSup.pipelineStatisticsQuery;

        std::vector<const char*> extensions;
        extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        // NonSemantic shader metadata is core in Vulkan 1.3; enable the extension
        // when a pre-1.3 device exposes it so profiling bytecode is also accepted.
        if (!useVk13Core && hasExt(VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME))
            extensions.push_back(VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME);
        for (uint32_t i = 0; i < desc.requiredDeviceExtensionNum; ++i)
            extensions.push_back(desc.requiredDeviceExtensions[i]);

        // Slang's WaveMatch / WaveMulti* emit SPV_NV_shader_subgroup_partitioned.
        // This extension has no feature struct: enabling its name is sufficient.
        // Like core subgroup operations, make it available to shaders when supported.
        if (hasExt(VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME) &&
            std::none_of(extensions.begin(), extensions.end(), [](const char* enabled) {
                return std::strcmp(enabled, VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME) == 0;
            }))
            extensions.push_back(VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME);

        // MoltenVK: a portability device (e.g. Metal via VK_KHR_portability_enumeration) that
        // advertises VK_KHR_portability_subset MUST enable it in vkCreateDevice, or device
        // creation fails with VUID-VkDeviceCreateInfo-pProperties-04451.
        // (literal name: the macro lives in vulkan_beta.h behind VK_ENABLE_BETA_EXTENSIONS)
        if (hasExt("VK_KHR_portability_subset"))
            extensions.push_back("VK_KHR_portability_subset");

        // Pre-1.3 device: pull in the extensions that back the core 1.3 features we use.
        if (!useVk13Core)
        {
            if (!hasExt(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME) || !hasExt(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME))
            {
                ReportError("device is pre-1.3 and lacks VK_KHR_dynamic_rendering / VK_KHR_synchronization2");
                return VriResult_Unsupported;
            }
            extensions.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
            extensions.push_back(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
        }

        // Always-on-if-available pipeline-state capability extensions (no opt-in feature;
        // exposed via VriDeviceDesc::hasXxx, used by per-pipeline state when supported).
        if (hasExt(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME))
        {
            extensions.push_back(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
            m_hasConservativeRaster = true; // no VkPhysicalDevice feature to enable
        }
        // Fragment-shader barycentrics: extension + a feature struct chained below.
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR baryEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
        if (hasExt(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME) && barySup.fragmentShaderBarycentric)
        {
            extensions.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
            baryEn.fragmentShaderBarycentric = VK_TRUE;
            baryEn.pNext                     = features2.pNext;
            features2.pNext                  = &baryEn; // chain into device create
            m_hasBarycentric                 = true;
        }
        // Custom (arbitrary) sampler border color.
        VkPhysicalDeviceCustomBorderColorFeaturesEXT cbcEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
        if (hasExt(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) && cbcSup.customBorderColors)
        {
            extensions.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
            cbcEn.customBorderColors             = VK_TRUE;
            cbcEn.customBorderColorWithoutFormat = cbcSup.customBorderColorWithoutFormat;
            cbcEn.pNext                          = features2.pNext;
            features2.pNext                      = &cbcEn;
            m_hasCustomBorderColor               = true;
        }
        // Calibrated timestamps (correlated GPU+CPU clocks). No feature struct; just the
        // extension. Confirmed in LoadExtensionFunctions, which also picks the host time domain.
        if (hasExt("VK_KHR_calibrated_timestamps"))
        {
            extensions.push_back("VK_KHR_calibrated_timestamps");
            m_hasKhrCalibratedTimestamps = true;
        }
        else if (hasExt("VK_EXT_calibrated_timestamps"))
            extensions.push_back("VK_EXT_calibrated_timestamps");

        // Live VRAM budget/usage: VK_EXT_memory_budget adds VkPhysicalDeviceMemoryBudgetPropertiesEXT
        // to the memory-properties query. No feature struct, just the extension.
        if (hasExt(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
        {
            extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            m_hasMemoryBudget = true;
        }

        // Residency control. Without these the driver decides alone what to demote when a process
        // goes over its VRAM budget, and on Windows nothing brings the demoted allocation back when
        // the pressure lifts - measured as a renderer that drops to half its frame rate after one
        // excursion to a higher render resolution and stays there until the process restarts.
        //
        // VK_EXT_memory_priority lets each allocation say how much it wants to stay resident, so
        // the victim is a render target the frame is about to overwrite rather than the geometry
        // every draw reads. VK_EXT_pageable_device_local_memory (which requires it) hands the whole
        // residency decision to the driver's pager, which is also what MIGRATES MEMORY BACK - the
        // half of the problem priorities alone cannot fix.
        VkPhysicalDeviceMemoryPriorityFeaturesEXT memPrioEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
        VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageableEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
        if (hasExt(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME) && memPrioSup.memoryPriority)
        {
            extensions.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
            memPrioEn.memoryPriority = VK_TRUE;
            memPrioEn.pNext          = features2.pNext;
            features2.pNext          = &memPrioEn;
            m_hasMemoryPriority      = true;

            // Pageable REQUIRES memory priority, so it is nested rather than a sibling.
            if (hasExt(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME) && pageableSup.pageableDeviceLocalMemory)
            {
                extensions.push_back(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
                pageableEn.pageableDeviceLocalMemory = VK_TRUE;
                pageableEn.pNext                     = features2.pNext;
                features2.pNext                      = &pageableEn;
                m_hasPageableDeviceLocalMemory       = true;
            }
        }

        // ---- optional features: query -> enable -> report (bestEffort aware) ----
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        VkPhysicalDeviceMeshShaderFeaturesEXT meshEn = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
        VkPhysicalDeviceFragmentShadingRateFeaturesKHR vrsEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
        VkPhysicalDeviceOpacityMicromapFeaturesEXT ommEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
        VkPhysicalDeviceRayQueryFeaturesKHR         rqEn = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceCooperativeVectorFeaturesNV cvEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicateEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT};

        void**         chainTail   = baseTail; // append optional feature structs here
        const uint64_t requested   = desc.enabledFeatures;
        uint64_t       granted     = 0;
        auto           unsupported = [&](const char* what) -> bool {
            // returns true if creation must abort (i.e. not best-effort)
            if (desc.bestEffort == VRI_FALSE)
            {
                ReportError(what);
                return true;
            }
            return false;
        };

        auto enableBindless = [&]() -> bool {
            if (f12.descriptorIndexing)
                return true;
            if (!v12Sup.descriptorIndexing || !v12Sup.runtimeDescriptorArray ||
                !v12Sup.descriptorBindingPartiallyBound || !v12Sup.shaderSampledImageArrayNonUniformIndexing)
                return false;
            f12.descriptorIndexing              = VK_TRUE;
            f12.runtimeDescriptorArray          = VK_TRUE;
            f12.descriptorBindingPartiallyBound = VK_TRUE;
            // Variable-count (runtime-sized) bindless arrays + update-after-bind.
            // MoltenVK can't do VARIABLE_DESCRIPTOR_COUNT with image arrays, so on macOS
            // bindless is granted but limited to fixed-size arrays (see core_vk.cpp). [UNVERIFIED]
#if !defined(__APPLE__)
            f12.descriptorBindingVariableDescriptorCount = v12Sup.descriptorBindingVariableDescriptorCount;
#endif
            f12.descriptorBindingSampledImageUpdateAfterBind = v12Sup.descriptorBindingSampledImageUpdateAfterBind;
            f12.descriptorBindingUpdateUnusedWhilePending    = v12Sup.descriptorBindingUpdateUnusedWhilePending;
            f12.shaderSampledImageArrayNonUniformIndexing    = VK_TRUE;
            return true;
        };

        if (requested & VriFeature_Bindless)
        {
            if (enableBindless())
                granted |= VriFeature_Bindless;
            else if (unsupported("bindless (descriptor indexing) not supported"))
                return VriResult_Unsupported;
        }

        // The glTF ray-tracing shaders sample material textures through NonUniformResourceIndex.
        // Enable the matching Vulkan 1.2 descriptor-indexing feature whenever available, even if
        // the public bindless feature was not explicitly requested by the app.
        if (requested & (VriFeature_RayTracing | VriFeature_RayQuery))
            enableBindless();
        // Acceleration structures back BOTH ray-tracing pipelines and ray query, so the
        // AS extension/feature is enabled once and shared. enableAS() is idempotent.
        bool asEnabled = false;
        auto enableAS  = [&]() -> bool {
            if (asEnabled)
                return true;
            if (!hasExt(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) ||
                !hasExt(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) || !asSup.accelerationStructure)
                return false;
            extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
            asEn.accelerationStructure = VK_TRUE;
            *chainTail                 = &asEn;
            chainTail                  = &asEn.pNext;
            asEnabled                  = true;
            return true;
        };

        if (requested & VriFeature_RayTracing)
        {
            const bool ok =
                enableAS() && hasExt(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) && rtSup.rayTracingPipeline;
            if (ok)
            {
                extensions.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
                rtEn.rayTracingPipeline = VK_TRUE;
                *chainTail              = &rtEn;
                chainTail               = &rtEn.pNext;
                granted |= VriFeature_RayTracing;
            }
            else if (unsupported("ray tracing not supported"))
                return VriResult_Unsupported;
        }

        if (requested & VriFeature_RayQuery)
        {
            const bool ok = enableAS() && hasExt(VK_KHR_RAY_QUERY_EXTENSION_NAME) && rqSup.rayQuery;
            if (ok)
            {
                extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
                rqEn.rayQuery = VK_TRUE;
                *chainTail    = &rqEn;
                chainTail     = &rqEn.pNext;
                granted |= VriFeature_RayQuery;
            }
            else if (unsupported("ray query not supported"))
                return VriResult_Unsupported;
        }

        VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clusterEn = {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
        if (requested & VriFeature_ClusterAccelerationStructure)
        {
            if ((granted & (VriFeature_RayQuery | VriFeature_RayTracing)) && clusterSup.clusterAccelerationStructure)
            {
                extensions.push_back(VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME);
                clusterEn.clusterAccelerationStructure = VK_TRUE;
                *chainTail                             = &clusterEn;
                chainTail                              = &clusterEn.pNext;
                granted |= VriFeature_ClusterAccelerationStructure;
            }
            else if (unsupported("cluster acceleration structures require ray query or ray tracing and "
                                 "VK_NV_cluster_acceleration_structure"))
                return VriResult_Unsupported;
        }

        if (requested & VriFeature_MeshShader)
        {
            const bool ok = hasExt(VK_EXT_MESH_SHADER_EXTENSION_NAME) && meshSup.meshShader && meshSup.taskShader;
            if (ok)
            {
                extensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
                meshEn.meshShader = VK_TRUE;
                meshEn.taskShader = VK_TRUE;
                *chainTail        = &meshEn;
                chainTail         = &meshEn.pNext;
                granted |= VriFeature_MeshShader;
            }
            else if (unsupported("mesh shader not supported"))
                return VriResult_Unsupported;
        }

        if (requested & VriFeature_VariableShadingRate)
        {
            const bool ok = hasExt(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME) && vrsSup.pipelineFragmentShadingRate;
            if (ok)
            {
                extensions.push_back(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
                vrsEn.pipelineFragmentShadingRate   = VK_TRUE;
                vrsEn.primitiveFragmentShadingRate  = vrsSup.primitiveFragmentShadingRate;
                vrsEn.attachmentFragmentShadingRate = vrsSup.attachmentFragmentShadingRate;
                *chainTail                          = &vrsEn;
                chainTail                           = &vrsEn.pNext;
                granted |= VriFeature_VariableShadingRate;
            }
            else if (unsupported("variable rate shading not supported"))
                return VriResult_Unsupported;
        }

        if (requested & VriFeature_OpacityMicromap)
        {
            // OMM extends acceleration-structure geometry, so it needs ray tracing too.
            const bool ok =
                (granted & VriFeature_RayTracing) && hasExt(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME) && ommSup.micromap;
            if (ok)
            {
                extensions.push_back(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
                ommEn.micromap = VK_TRUE;
                *chainTail     = &ommEn;
                chainTail      = &ommEn.pNext;
                granted |= VriFeature_OpacityMicromap;
            }
            else if (unsupported("opacity micromap not supported (needs ray tracing + VK_EXT_opacity_micromap)"))
                return VriResult_Unsupported;
        }

        // External memory/semaphore export (CUDA/OptiX/cross-API/-process interop). No
        // VkPhysicalDevice feature struct to chain -- just enable the platform extensions.
        // The win32/fd extensions are never core, so hasExt() is reliable for them; the base
        // VK_KHR_external_memory/semaphore are core since 1.1, enabled here only if still
        // advertised (some 1.3 drivers stop listing promoted extensions).
        if (requested & VriFeature_ExternalMemory)
        {
#if defined(_WIN32)
            const char* memExt = "VK_KHR_external_memory_win32";
            const char* semExt = "VK_KHR_external_semaphore_win32";
#else
            const char* memExt = "VK_KHR_external_memory_fd";
            const char* semExt = "VK_KHR_external_semaphore_fd";
#endif
            // The extensions alone do not mean the device exports anything (see ExportsMemoryAndFences).
            const bool ok = hasExt(memExt) && hasExt(semExt) && ExportsMemoryAndFences(m_vki, m_physicalDevice);
            if (ok)
            {
                if (hasExt("VK_KHR_external_memory"))
                    extensions.push_back("VK_KHR_external_memory");
                if (hasExt("VK_KHR_external_semaphore"))
                    extensions.push_back("VK_KHR_external_semaphore");
                extensions.push_back(memExt);
                extensions.push_back(semExt);
                granted |= VriFeature_ExternalMemory;
            }
            else if (unsupported("external memory/semaphore export not supported"))
                return VriResult_Unsupported;
        }

        if (requested & VriFeature_CooperativeVector)
        {
            if (hasExt(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME) && cvSup.cooperativeVector &&
                hasExt(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME) && replicateSup.shaderReplicatedComposites &&
                v12Sup.vulkanMemoryModel)
            {
                extensions.push_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
                // Component enum values used by matrix conversion belong to these extensions.
                if (hasExt(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME))
                    extensions.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
                if (hasExt(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME))
                    extensions.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
                cvEn.cooperativeVector = VK_TRUE;
                *chainTail             = &cvEn;
                chainTail              = &cvEn.pNext;
                // Slang CoopVec lowering requires replicated composites and the Vulkan memory model.
                extensions.push_back(VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
                replicateEn.shaderReplicatedComposites = VK_TRUE;
                *chainTail                             = &replicateEn;
                chainTail                              = &replicateEn.pNext;
                // Half/int8 arithmetic needs the corresponding scalar features.
                f12.vulkanMemoryModel = v12Sup.vulkanMemoryModel;
                f12.shaderFloat16     = v12Sup.shaderFloat16;
                f12.shaderInt8        = v12Sup.shaderInt8;
                granted |= VriFeature_CooperativeVector;
            }
            else if (unsupported("cooperative vector inference needs VK_NV_cooperative_vector, replicated composites "
                                 "and Vulkan memory model"))
                return VriResult_Unsupported;
        }

        // 64-bit atomics on storage buffers: core Vulkan 1.2 (shaderBufferInt64Atomics) together with the
        // 64-bit integer type itself (shaderInt64), which every such shader declares.
        if (requested & VriFeature_ShaderAtomicInt64)
        {
            if (baseSup.shaderInt64 && v12Sup.shaderBufferInt64Atomics)
            {
                features2.features.shaderInt64 = VK_TRUE;
                f12.shaderBufferInt64Atomics   = VK_TRUE;
                granted |= VriFeature_ShaderAtomicInt64;
            }
            else if (unsupported("64-bit buffer atomics not supported"))
                return VriResult_Unsupported;
        }

        if ((requested & VriFeature_LowLatency) && unsupported("low-latency not implemented"))
            return VriResult_Unsupported;

        m_enabledFeatures = granted;

        VkDeviceCreateInfo ci      = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        ci.pNext                   = &features2;
        ci.queueCreateInfoCount    = 1;
        ci.pQueueCreateInfos       = &queueCi;
        ci.enabledExtensionCount   = static_cast<uint32_t>(extensions.size());
        ci.ppEnabledExtensionNames = extensions.data();

        // Route device creation through xrCreateVulkanDeviceKHR when OpenXR enable2 hooks are set.
        const VkResult devRes =
            m_vkHooks ?
                static_cast<VkResult>(m_vkHooks->createDevice(m_vkHooks->userData, m_physicalDevice, &ci, &m_device)) :
                m_vki.vkCreateDevice(m_physicalDevice, &ci, nullptr, &m_device);
        if (devRes != VK_SUCCESS || m_device == VK_NULL_HANDLE)
        {
            ReportError("vkCreateDevice failed");
            return VriResult_Failure;
        }
        {
            std::lock_guard lock(VolkTableMutex());
            vkGetDeviceProcAddr = m_vki.vkGetDeviceProcAddr; // this device's instance, see VolkTableMutex
            volkLoadDeviceTable(&m_vkd, m_device);
        }

        for (int t = 0; t < VriQueueType_Count; ++t)
        {
            const uint32_t idx = (uint32_t)t < queueCount ? (uint32_t)t : 0; // distinct queue per type if available
            VkQueue        q   = VK_NULL_HANDLE;
            m_vkd.vkGetDeviceQueue(m_device, graphicsFamily, idx, &q);
            m_queues[t].device        = this;
            m_queues[t].queue         = q;
            m_queues[t].familyIndex   = graphicsFamily;
            m_queues[t].indexInFamily = idx;
        }

        return VriResult_Success;
    }

    VriResult DeviceVK::CreateAllocator()
    {
        VmaAllocatorCreateInfo ci = {};
        ci.instance               = m_instance;
        ci.physicalDevice         = m_physicalDevice;
        ci.device                 = m_device;
        // VMA calls core entry points of the version it is given; a 1.2 device (MoltenVK) has none
        // of the 1.3 ones, so pass the device's own version capped at the instance's 1.3.
        VkPhysicalDeviceProperties props = {};
        m_vki.vkGetPhysicalDeviceProperties(m_physicalDevice, &props);
        const uint32_t minor = props.apiVersion >= VK_API_VERSION_1_3 ? 3 : VK_API_VERSION_MINOR(props.apiVersion);
        ci.vulkanApiVersion  = VK_MAKE_API_VERSION(0, 1, minor, 0);
        ci.flags             = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        // VMA loads the rest of its entry points from these two (VMA_DYNAMIC_VULKAN_FUNCTIONS): the
        // loader's vkGetInstanceProcAddr, and this instance's vkGetDeviceProcAddr rather than volk's
        // global one, which the next device's creation repoints.
        VmaVulkanFunctions functions    = {};
        functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
        functions.vkGetDeviceProcAddr   = m_vki.vkGetDeviceProcAddr;
        ci.pVulkanFunctions             = &functions;
        // Makes VMA chain VkMemoryPriorityAllocateInfoEXT from VmaAllocationCreateInfo::priority;
        // without it every allocation's priority field is silently ignored.
        if (m_hasMemoryPriority)
            ci.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT;
        // Lets VMA report the real budget rather than heap sizes, which is what its own
        // heuristics and our GetVideoMemoryInfo both want.
        if (m_hasMemoryBudget)
            ci.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;

        if (vmaCreateAllocator(&ci, &m_allocator) != VK_SUCCESS)
        {
            ReportError("vmaCreateAllocator failed");
            return VriResult_Failure;
        }
        return VriResult_Success;
    }

    void DeviceVK::FillDeviceDesc()
    {
        VkPhysicalDeviceProperties props;
        m_vki.vkGetPhysicalDeviceProperties(m_physicalDevice, &props);

        // Subgroup (wave) size + whether arithmetic wave ops are available; props12 carries the
        // descriptor-indexing (bindless) limits reported through VriDeviceDesc::bindless*MaxNum.
        VkPhysicalDeviceVulkan11Properties props11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
        VkPhysicalDeviceVulkan12Properties props12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        VkPhysicalDeviceProperties2        props2  = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props11.pNext                              = &props12;
        props2.pNext                               = &props11;
        m_vki.vkGetPhysicalDeviceProperties2(m_physicalDevice, &props2);

        m_desc = {};
        std::strncpy(m_desc.adapter.name, props.deviceName, sizeof(m_desc.adapter.name) - 1);
        m_desc.adapter.deviceId = props.deviceID;
        m_desc.adapter.vendorId = props.vendorID;
        switch (props.deviceType)
        {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                m_desc.adapter.type = VriAdapterType_Discrete;
                break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                m_desc.adapter.type = VriAdapterType_Integrated;
                break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU:
                m_desc.adapter.type = VriAdapterType_Software;
                break;
            default:
                m_desc.adapter.type = VriAdapterType_Unknown;
                break;
        }

        VkPhysicalDeviceMemoryProperties mem;
        m_vki.vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &mem);
        for (uint32_t i = 0; i < mem.memoryHeapCount; ++i)
        {
            if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                m_desc.adapter.videoMemorySize += mem.memoryHeaps[i].size;
            else
                m_desc.adapter.sharedMemorySize += mem.memoryHeaps[i].size;
        }

        // Report Software when driven on a software Vulkan ICD, so callers see the CPU path they
        // asked for (the adapter also reports VriAdapterType_Software from the CPU device type).
        m_desc.graphicsAPI                     = m_software ? VriGraphicsAPI_Software : VriGraphicsAPI_Vulkan;
        m_desc.nativeAPI                       = VriGraphicsAPI_Vulkan;
        m_desc.nativeValidation                = m_validation ? VRI_TRUE : VRI_FALSE;
        m_desc.apiVersionMajor                 = VK_API_VERSION_MAJOR(props.apiVersion);
        m_desc.apiVersionMinor                 = VK_API_VERSION_MINOR(props.apiVersion);
        m_desc.viewportMaxNum                  = props.limits.maxViewports;
        m_desc.attachmentColorMaxNum           = props.limits.maxColorAttachments;
        m_desc.attachmentMaxDim                = props.limits.maxFramebufferWidth;
        m_desc.texture1DMaxDim                 = props.limits.maxImageDimension1D;
        m_desc.texture2DMaxDim                 = props.limits.maxImageDimension2D;
        m_desc.texture3DMaxDim                 = props.limits.maxImageDimension3D;
        m_desc.textureArrayLayerMaxNum         = props.limits.maxImageArrayLayers;
        m_desc.bufferMaxSize                   = props.limits.maxStorageBufferRange;
        m_desc.uploadBufferTextureRowAlignment = static_cast<uint32_t>(props.limits.optimalBufferCopyRowPitchAlignment);
        m_desc.constantBufferOffsetAlignment   = static_cast<uint32_t>(props.limits.minUniformBufferOffsetAlignment);
        m_desc.storageBufferOffsetAlignment    = static_cast<uint32_t>(props.limits.minStorageBufferOffsetAlignment);
        for (int t = 0; t < VriQueueType_Count; ++t)
            m_desc.queueCount[t] = 1;
        // Compute has a VkQueue of its own only when the graphics family has two or more queues; otherwise it
        // shares the graphics queue (CreateLogicalDevice).
        m_desc.hasAsyncComputeQueue =
            m_queues[VriQueueType_Compute].queue != m_queues[VriQueueType_Graphics].queue ? VRI_TRUE : VRI_FALSE;
        m_desc.hasComputeShader = VRI_TRUE;
        VkPhysicalDeviceFeatures baseFeatures;
        m_vki.vkGetPhysicalDeviceFeatures(m_physicalDevice, &baseFeatures);
        m_desc.hasGeometryShader = baseFeatures.geometryShader ? VRI_TRUE : VRI_FALSE;
        m_desc.hasTessellation   = baseFeatures.tessellationShader ? VRI_TRUE : VRI_FALSE;

        m_desc.enabledFeatures = m_enabledFeatures;
        m_desc.hasRayTracing   = (m_enabledFeatures & VriFeature_RayTracing) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasMeshShader   = (m_enabledFeatures & VriFeature_MeshShader) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasBindless     = (m_enabledFeatures & VriFeature_Bindless) ? VRI_TRUE : VRI_FALSE;
        // Bindless capacity. Update-after-bind is the mode bindless ranges are created in
        // (core_vk.cpp), so its per-stage limits are the ones that actually bound a range.
        if (m_desc.hasBindless)
        {
            m_desc.bindlessTextureMaxNum = props12.maxPerStageDescriptorUpdateAfterBindSampledImages;
            m_desc.bindlessSamplerMaxNum = props12.maxPerStageDescriptorUpdateAfterBindSamplers;
        }
        m_desc.hasVariableShadingRate = (m_enabledFeatures & VriFeature_VariableShadingRate) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasOpacityMicromap     = (m_enabledFeatures & VriFeature_OpacityMicromap) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasRayQuery            = (m_enabledFeatures & VriFeature_RayQuery) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasExternalMemory      = (m_enabledFeatures & VriFeature_ExternalMemory) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasCooperativeVector   = (m_enabledFeatures & VriFeature_CooperativeVector) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasClusterAccelerationStructure =
            (m_enabledFeatures & VriFeature_ClusterAccelerationStructure) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasShaderAtomicInt64         = (m_enabledFeatures & VriFeature_ShaderAtomicInt64) ? VRI_TRUE : VRI_FALSE;
        m_desc.hasPipelineStatistics        = m_hasPipelineStats ? VRI_TRUE : VRI_FALSE;
        m_desc.hasCalibratedTimestamps      = m_hasCalibratedTimestamps ? VRI_TRUE : VRI_FALSE;
        m_desc.hasDrawIndirectCount         = m_hasDrawIndirectCount ? VRI_TRUE : VRI_FALSE;
        m_desc.hasClearStorageBuffer        = VRI_TRUE; // vkCmdFillBuffer is core Vulkan
        m_desc.hasClearStorageTexture       = VRI_TRUE; // vkCmdClearColorImage is core Vulkan
        m_desc.hasMultiview                 = m_hasMultiview ? VRI_TRUE : VRI_FALSE;
        m_desc.maxViewCount                 = m_hasMultiview ? m_maxViewCount : 0u;
        m_desc.hasConservativeRaster        = m_hasConservativeRaster ? VRI_TRUE : VRI_FALSE;
        m_desc.hasFragmentShaderBarycentric = m_hasBarycentric ? VRI_TRUE : VRI_FALSE;
        m_desc.hasCustomBorderColor         = m_hasCustomBorderColor ? VRI_TRUE : VRI_FALSE;
        m_desc.subgroupSize                 = props11.subgroupSize;
        m_desc.hasShaderWaveOps =
            (props11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ? VRI_TRUE : VRI_FALSE;

        // Timestamp queries: tick scale + whether the graphics queue family records timestamps.
        m_desc.timestampPeriodNanoseconds = props.limits.timestampPeriod;
        uint32_t qfCount                  = 0;
        m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfProps(qfCount);
        m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &qfCount, qfProps.data());
        const uint32_t gfxFamily = m_queues[VriQueueType_Graphics].familyIndex;
        m_desc.hasTimestampQueries =
            (gfxFamily < qfCount && qfProps[gfxFamily].timestampValidBits > 0 && props.limits.timestampPeriod > 0.0f) ?
                VRI_TRUE :
                VRI_FALSE;

        if (m_enabledFeatures & VriFeature_RayTracing)
        {
            VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtProps = {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 props2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext                       = &rtProps;
            m_vki.vkGetPhysicalDeviceProperties2(m_physicalDevice, &props2);
            m_desc.rtShaderGroupHandleSize      = rtProps.shaderGroupHandleSize;
            m_desc.rtShaderGroupBaseAlignment   = rtProps.shaderGroupBaseAlignment;
            m_desc.rtShaderGroupHandleAlignment = rtProps.shaderGroupHandleAlignment;
        }
    }

    // Resolve extension entry points for the feature set granted at creation.
    void DeviceVK::LoadExtensionFunctions()
    {
        if (m_debugUtils)
        {
            m_ext.CmdBeginDebugUtilsLabel = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
                m_vki.vkGetDeviceProcAddr(m_device, "vkCmdBeginDebugUtilsLabelEXT"));
            m_ext.CmdEndDebugUtilsLabel = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
                m_vki.vkGetDeviceProcAddr(m_device, "vkCmdEndDebugUtilsLabelEXT"));
            m_ext.SetDebugUtilsObjectName = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
                m_vki.vkGetDeviceProcAddr(m_device, "vkSetDebugUtilsObjectNameEXT"));
        }
        // Core 1.3 entry points, loaded core-name-first with a KHR-alias fallback for
        // pre-1.3 drivers (MoltenVK reports 1.2 and only exposes the KHR variants).
        auto LoadCoreOrKhr = [&](const char* core, const char* khr) {
            PFN_vkVoidFunction p = m_vki.vkGetDeviceProcAddr(m_device, core);
            return p ? p : m_vki.vkGetDeviceProcAddr(m_device, khr);
        };
        m_ext.CmdPipelineBarrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(
            LoadCoreOrKhr("vkCmdPipelineBarrier2", "vkCmdPipelineBarrier2KHR"));
        m_ext.CmdBeginRendering =
            reinterpret_cast<PFN_vkCmdBeginRendering>(LoadCoreOrKhr("vkCmdBeginRendering", "vkCmdBeginRenderingKHR"));
        m_ext.CmdEndRendering =
            reinterpret_cast<PFN_vkCmdEndRendering>(LoadCoreOrKhr("vkCmdEndRendering", "vkCmdEndRenderingKHR"));
        m_ext.CmdWriteTimestamp2 = reinterpret_cast<PFN_vkCmdWriteTimestamp2>(
            LoadCoreOrKhr("vkCmdWriteTimestamp2", "vkCmdWriteTimestamp2KHR"));
        m_ext.QueueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(LoadCoreOrKhr("vkQueueSubmit2", "vkQueueSubmit2KHR"));

        if (m_enabledFeatures & VriFeature_CooperativeVector)
        {
            m_ext.getCooperativeVectorProperties =
                reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV>(
                    vkGetInstanceProcAddr(m_instance, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV"));
            m_ext.convertCooperativeVectorMatrix = reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(
                m_vki.vkGetDeviceProcAddr(m_device, "vkConvertCooperativeVectorMatrixNV"));
        }

        if (m_enabledFeatures & VriFeature_VariableShadingRate)
            m_ext.CmdSetFragmentShadingRate = reinterpret_cast<PFN_vkCmdSetFragmentShadingRateKHR>(
                m_vki.vkGetDeviceProcAddr(m_device, "vkCmdSetFragmentShadingRateKHR"));
        if (m_enabledFeatures & VriFeature_MeshShader)
        {
            m_ext.CmdDrawMeshTasks = reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(
                m_vki.vkGetDeviceProcAddr(m_device, "vkCmdDrawMeshTasksEXT"));
            m_ext.CmdDrawMeshTasksIndirect = reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
                m_vki.vkGetDeviceProcAddr(m_device, "vkCmdDrawMeshTasksIndirectEXT"));
        }
        // Acceleration-structure entry points serve BOTH the SBT pipeline (RayTracing) and
        // inline ray query - a ray-query-only device still creates/builds AS through the
        // ray-tracing interface, so load them for either feature. The SBT-pipeline entry
        // points below resolve to null when only ray query was granted (extension not
        // enabled), matching the interface's gating on hasRayTracing.
        if (m_enabledFeatures & (VriFeature_RayTracing | VriFeature_RayQuery))
        {
            auto L = [&](const char* n) { return m_vki.vkGetDeviceProcAddr(m_device, n); };
            m_ext.CreateAccelerationStructure =
                reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(L("vkCreateAccelerationStructureKHR"));
            m_ext.DestroyAccelerationStructure =
                reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(L("vkDestroyAccelerationStructureKHR"));
            m_ext.GetAccelerationStructureBuildSizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
                L("vkGetAccelerationStructureBuildSizesKHR"));
            m_ext.CmdBuildAccelerationStructures =
                reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(L("vkCmdBuildAccelerationStructuresKHR"));
            m_ext.GetAccelerationStructureDeviceAddress =
                reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
                    L("vkGetAccelerationStructureDeviceAddressKHR"));
            m_ext.CreateRayTracingPipelines =
                reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(L("vkCreateRayTracingPipelinesKHR"));
            m_ext.GetRayTracingShaderGroupHandles =
                reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(L("vkGetRayTracingShaderGroupHandlesKHR"));
            m_ext.CmdTraceRays = reinterpret_cast<PFN_vkCmdTraceRaysKHR>(L("vkCmdTraceRaysKHR"));
            m_ext.CmdWriteAccelerationStructuresProperties =
                reinterpret_cast<PFN_vkCmdWriteAccelerationStructuresPropertiesKHR>(
                    L("vkCmdWriteAccelerationStructuresPropertiesKHR"));
            m_ext.CmdCopyAccelerationStructure =
                reinterpret_cast<PFN_vkCmdCopyAccelerationStructureKHR>(L("vkCmdCopyAccelerationStructureKHR"));
        }
        if (m_enabledFeatures & VriFeature_OpacityMicromap)
        {
            auto L                = [&](const char* n) { return m_vki.vkGetDeviceProcAddr(m_device, n); };
            m_ext.CreateMicromap  = reinterpret_cast<PFN_vkCreateMicromapEXT>(L("vkCreateMicromapEXT"));
            m_ext.DestroyMicromap = reinterpret_cast<PFN_vkDestroyMicromapEXT>(L("vkDestroyMicromapEXT"));
            m_ext.GetMicromapBuildSizes =
                reinterpret_cast<PFN_vkGetMicromapBuildSizesEXT>(L("vkGetMicromapBuildSizesEXT"));
            m_ext.CmdBuildMicromaps = reinterpret_cast<PFN_vkCmdBuildMicromapsEXT>(L("vkCmdBuildMicromapsEXT"));
        }

        // Calibrated timestamps: load the entry point + confirm the GPU clock can be paired with
        // the platform host clock (QPC on Windows, CLOCK_MONOTONIC on Linux).
        m_ext.GetCalibratedTimestamps = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
            LoadCoreOrKhr("vkGetCalibratedTimestampsKHR", "vkGetCalibratedTimestampsEXT"));
        if (m_ext.GetCalibratedTimestamps)
        {
            // Instance lookup can return another ICD's KHR trampoline even when this GPU only
            // enabled EXT. Use the alias belonging to this physical device's enabled extension.
            auto getDomains = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
                vkGetInstanceProcAddr(m_instance,
                                      m_hasKhrCalibratedTimestamps ? "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR" :
                                                                     "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"));
            if (getDomains)
            {
                uint32_t n = 0;
                getDomains(m_physicalDevice, &n, nullptr);
                std::vector<VkTimeDomainKHR> domains(n);
                getDomains(m_physicalDevice, &n, domains.data());
#if defined(_WIN32)
                const VkTimeDomainKHR host = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;
#else
                const VkTimeDomainKHR host = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
#endif
                bool hasDevice = false, hasHost = false;
                for (VkTimeDomainKHR dmn : domains)
                {
                    hasDevice = hasDevice || dmn == VK_TIME_DOMAIN_DEVICE_KHR;
                    hasHost   = hasHost || dmn == host;
                }
                if (hasDevice && hasHost)
                {
                    m_hostTimeDomain          = host;
                    m_hasCalibratedTimestamps = true;
                }
            }
        }
    }

    void DeviceVK::FillRegistry()
    {
        m_registry.Register(VRI_INTERFACE_CORE, GetCoreInterfaceVK(), sizeof(VriCoreInterface));
        m_registry.Register(VRI_INTERFACE_SWAPCHAIN, GetSwapChainInterfaceVK(), sizeof(VriSwapChainInterface));
        m_registry.Register(VRI_INTERFACE_INTEROP, GetInteropInterfaceVK(), sizeof(VriInteropInterface));
        m_registry.Register(VRI_INTERFACE_QUERY, GetQueryInterfaceVK(), sizeof(VriQueryInterface));
        m_registry.Register(VRI_INTERFACE_IMGUI, core::GetImguiInterface(), sizeof(VriImguiInterface));
        m_registry.Register(
            VRI_INTERFACE_PIPELINE_CACHE, GetPipelineCacheInterfaceVK(), sizeof(VriPipelineCacheInterface));
        // Optional interfaces: registered only when the backing feature was granted,
        // so vriGetInterface returns Unsupported on adapters/runs that lack it.
        if (m_enabledFeatures & VriFeature_VariableShadingRate)
            m_registry.Register(VRI_INTERFACE_VRS, GetShadingRateInterfaceVK(), sizeof(VriShadingRateInterface));
        if (m_enabledFeatures & VriFeature_MeshShader)
            m_registry.Register(VRI_INTERFACE_MESHSHADER, GetMeshShaderInterfaceVK(), sizeof(VriMeshShaderInterface));
        // The ray-tracing interface also provides acceleration-structure creation, which
        // ray query needs (inline tracing has no RT pipeline of its own).
        if (m_enabledFeatures & (VriFeature_RayTracing | VriFeature_RayQuery))
            m_registry.Register(VRI_INTERFACE_RAYTRACING, GetRayTracingInterfaceVK(), sizeof(VriRayTracingInterface));
        if (m_enabledFeatures & VriFeature_ClusterAccelerationStructure)
            m_registry.Register(VRI_INTERFACE_CLUSTER_ACCELERATION_STRUCTURE,
                                GetClusterAccelerationStructureInterfaceVK(),
                                sizeof(VriClusterAccelerationStructureInterface));
        if (m_enabledFeatures & VriFeature_OpacityMicromap)
            m_registry.Register(
                VRI_INTERFACE_OMM, GetOpacityMicromapInterfaceVK(), sizeof(VriOpacityMicromapInterface));
        if (m_enabledFeatures & VriFeature_ExternalMemory)
            m_registry.Register(VRI_INTERFACE_EXTERNAL, GetExternalInterfaceVK(), sizeof(VriExternalInterface));
        if (m_enabledFeatures & VriFeature_CooperativeVector)
            m_registry.Register(VRI_INTERFACE_COOPERATIVE_VECTOR,
                                GetCooperativeVectorInterfaceVK(),
                                sizeof(VriCooperativeVectorInterface));
    }

    core::DeviceBase* CreateDevice(const VriDeviceCreationDesc& desc, VriResult& outResult)
    {
        DeviceVK* device = new DeviceVK();
        outResult        = device->Init(desc);
        if (outResult != VriResult_Success)
        {
            delete device;
            return nullptr;
        }
        return device;
    }

    uint32_t EnumerateAdapters(VriAdapterDesc* outAdapters, uint32_t capacity)
    {
        if (!LoadVulkanLoader())
            return 0;
        VkApplicationInfo app    = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion           = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo     = &app;
#if defined(__APPLE__)
        // MoltenVK is a portability device: without the opt-in the loader enumerates no adapters.
        // Device creation sets the same extension and flag.
        const char* portability     = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
        ici.enabledExtensionCount   = 1;
        ici.ppEnabledExtensionNames = &portability;
        ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif

        VkInstance instance = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
            return 0;
        VolkInstanceTable vk = {};
        {
            std::lock_guard lock(VolkTableMutex());
            volkLoadInstanceTable(&vk, instance);
        }

        uint32_t count = 0;
        vk.vkEnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vk.vkEnumeratePhysicalDevices(instance, &count, devices.data());

        const uint32_t fill = outAdapters ? (count < capacity ? count : capacity) : 0;
        for (uint32_t i = 0; i < fill; ++i)
        {
            VkPhysicalDeviceProperties props;
            vk.vkGetPhysicalDeviceProperties(devices[i], &props);
            VriAdapterDesc& a = outAdapters[i];
            a                 = VriAdapterDesc {};
            std::strncpy(a.name, props.deviceName, sizeof(a.name) - 1);
            a.deviceId = props.deviceID;
            a.vendorId = props.vendorID;
            switch (props.deviceType)
            {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                    a.type = VriAdapterType_Discrete;
                    break;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                    a.type = VriAdapterType_Integrated;
                    break;
                case VK_PHYSICAL_DEVICE_TYPE_CPU:
                    a.type = VriAdapterType_Software;
                    break;
                default:
                    a.type = VriAdapterType_Unknown;
                    break;
            }

            VkPhysicalDeviceMemoryProperties mem;
            vk.vkGetPhysicalDeviceMemoryProperties(devices[i], &mem);
            for (uint32_t h = 0; h < mem.memoryHeapCount; ++h)
            {
                if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                    a.videoMemorySize += mem.memoryHeaps[h].size;
                else
                    a.sharedMemorySize += mem.memoryHeaps[h].size;
            }
        }

        vk.vkDestroyInstance(instance, nullptr);
        return count;
    }
} // namespace vri::vk
