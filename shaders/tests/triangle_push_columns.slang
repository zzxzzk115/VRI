// The triangle of triangle_push.slang, with its transform pushed as four float4 columns instead of a
// float4x4: WebGPU immediate data (push constants) holds no matrices or arrays, so this is the form that
// runs on every backend. The bytes are the column-major matrix triangle_push.slang reads.
struct Push
{
    float4 mvpColumn0;
    float4 mvpColumn1;
    float4 mvpColumn2;
    float4 mvpColumn3;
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
    // float4x4(a, b, c, d) takes rows, so the columns are transposed into place.
    const float4x4 mvp = transpose(float4x4(pc.mvpColumn0, pc.mvpColumn1, pc.mvpColumn2, pc.mvpColumn3));
    VSOutput o;
    o.position = mul(mvp, float4(kPositions[vid], 0.0, 1.0));
    return o;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    return float4(0.0, 1.0, 0.0, 1.0); // green
}
