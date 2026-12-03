// Fills a storage buffer from a push constant: out[i] = i + base. A backend that drops
// compute push constants leaves base at 0.
struct Parameters
{
    uint base;
};
[[vk::push_constant]] ConstantBuffer<Parameters> uParameters;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> uOut;

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uOut[tid.x] = tid.x + uParameters.base;
}
