// Writes indirect dispatch arguments {groupCountX, 1, 1} from a push constant, for a
// following CmdDispatchIndirect to read.
struct Parameters
{
    uint groupCountX;
};
[[vk::push_constant]] ConstantBuffer<Parameters> uParameters;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> uArgs;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uArgs[0] = uParameters.groupCountX;
    uArgs[1] = 1u;
    uArgs[2] = 1u;
}
