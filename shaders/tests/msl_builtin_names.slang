// Slang emits core-library helpers such as isfinite as SPIR-V functions that keep their names.
// Compiled without optimization, the SPIR-V carries functions named isfinite; translated to MSL
// they would overload the Metal built-ins with the same signatures and make every call ambiguous.
[[vk::binding(0, 0)]] StructuredBuffer<float4> inputBuffer;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> outputBuffer;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain()
{
    const float4 values = inputBuffer[0];
    const bool4  finite = isfinite(values);
    for (uint i = 0; i < 4; ++i)
    {
        outputBuffer[i]     = finite[i] ? 1u : 0u;
        outputBuffer[4 + i] = isfinite(values[i]) ? 1u : 0u;
    }
}
