// core_mtl.h - accessor for the native Metal VriCoreInterface function table.
#pragma once

#include <vri/vri.h>
#include <vri/ext/vri_ext_interop.h>

namespace vri::mtl
{
    const VriCoreInterface* GetCoreInterfaceMTL();
    const VriInteropInterface* GetInteropInterfaceMTL();
} // namespace vri::mtl
