// out[i] = i * baseScale.y + baseScale.x + bias, all from push constants. Tests update only the
// first 4 bytes (baseScale.x) after a full update; baseScale.y and bias must keep their values.
struct Parameters
{
    uint2 baseScale;
    uint  bias;
};
[[vk::push_constant]] ConstantBuffer<Parameters> uParameters;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> uOut;

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uOut[tid.x] = tid.x * uParameters.baseScale.y + uParameters.baseScale.x + uParameters.bias;
}
