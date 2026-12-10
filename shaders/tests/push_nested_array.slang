// A push-constant block whose nested structure holds an array. WebGPU immediate data holds only scalars,
// vectors and structures of them, so the WebGPU backend must refuse a pipeline with this shader.
struct Offsets
{
    float4 offsets[2];
};
struct Push
{
    float4 color;
    Offsets inner;
};

[[vk::push_constant]]
Push pc;

struct VSOutput
{
    float4 position : SV_Position;
};

static const float2 kPositions[3] = { float2(0.0, -0.5), float2(0.5, 0.5), float2(-0.5, 0.5) };

[shader("vertex")]
VSOutput vertexMain(uint vid : SV_VertexID)
{
    VSOutput o;
    o.position = float4(kPositions[vid] + pc.inner.offsets[vid & 1u].xy, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    return pc.color;
}
