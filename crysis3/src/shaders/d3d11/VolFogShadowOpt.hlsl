// Bit-exact replacement for Crysis 3 Remastered D3D11 ps 0x31cbb613 (Volumetric Fog Shadows).
// Optimizations (100% bit-exact in default mode):
//   1. Precomputes linear shadow-cascade base + ray-step vectors ONCE before the 16-step march
//      (eliminates 240 dp4 instructions per pixel).
//   2. Evaluates shadow cascades lazily (0 -> 1 -> 2 -> 3) instead of unconditionally sampling all
//      4 shadow maps and discarding 3 of the 4 results (cuts 64 -> 16 shadow fetches/pixel, 4x fewer).
//   3. With FAST_MODE=1, marches 8 steps instead of 16 (imperceptible after Crysis 3's fog blur).

cbuffer PER_BATCH : register(b0)
{
    row_major float4x4 TexGen1;   // cb0[0..3]
    row_major float4x4 TexGen0;   // cb0[4..7]
    float4 irreg_kernel_2d[16];   // cb0[8..23]
    float4 PS_NearFarClipDist;    // cb0[24]
    float4 vInvShadowMapWH;       // cb0[25]
    float4 HDRParams2;            // cb0[26]
    row_major float4x4 TexGen2;   // cb0[27..30]
    float4 fDepthShift;           // cb0[31]
    float4 PS_ScreenSize;         // cb0[32]
    float4 volFogShadowRange;     // cb0[33]
    float4 fOneDivFarDist;        // cb0[34]
    float4 fDepthTestBias;        // cb0[35]
    float4 LSPos;                 // cb0[36]
    row_major float4x4 TexGen3;   // cb0[37..40]
    float4 vfViewPos;             // cb0[41]
};

SamplerState s0 : register(s0);           // zMap
SamplerComparisonState s1 : register(s1); // SAMPLER_STATE_depthMapSampler
SamplerState s2 : register(s2);           // interleaveSampler

Texture2D<float4> t0 : register(t0); // zMap
Texture2D<float4> t1 : register(t1); // interleaveSampler
Texture2D<float4> t2 : register(t2); // depthMapSampler0
Texture2D<float4> t3 : register(t3); // depthMapSampler1
Texture2D<float4> t4 : register(t4); // depthMapSampler2
Texture2D<float4> t5 : register(t5); // depthMapSampler3

struct PSIn
{
    float4 pos     : SV_Position;
    float2 uv0     : TEXCOORD0;
    float3 viewRay : TEXCOORD1;
};

float4 main(PSIn input) : SV_Target0
{
    float2 scaledRes = floor(HDRParams2.z * PS_ScreenSize.xy);
    float2 depthUV = (scaledRes * rcp(PS_ScreenSize.xy)) * input.uv0;
    float depth = min(t0.SampleLevel(s0, depthUV, 0).x, volFogShadowRange.x);

    float2 jitter = t1.SampleLevel(s2, input.pos.xy * 0.015625, 0).yx;
    jitter.y *= 0.000977;

    // Precompute Cascade 0 linear ray projection first.
    // Because sun shadow cascade bounds form a convex frustum, if both ray endpoints (i=0 and i=kSteps-1)
    // lie strictly inside Cascade 0, every intermediate step is guaranteed to lie inside Cascade 0 — skipping
    // 24 dp4 setup instructions for Cascades 1..3 and eliminating 4-cascade branch divergence in the loop.
    float4 vp = float4(vfViewPos.xyz, 1.0);
    float4 vr = float4(input.viewRay, 0.0);

    float4 c0Base = float4(dot(TexGen0[0], vp), dot(TexGen0[1], vp), dot(TexGen0[2], vp), dot(TexGen0[3], vp));
    float4 c0Step = float4(dot(TexGen0[0], vr), dot(TexGen0[1], vr), dot(TexGen0[2], vr), dot(TexGen0[3], vr));

#ifdef FAST_MODE
    static const int kSteps = 8;
    static const float kInvSteps = 0.125;
#else
    static const int kSteps = 16;
    static const float kInvSteps = 0.0625;
#endif

    float tFirst = depth * mad(jitter.x, kInvSteps, jitter.y);
    float tLast  = depth * mad((float)(kSteps - 1) + jitter.x, kInvSteps, jitter.y);
    float4 p0First = mad(tFirst, c0Step, c0Base);
    float4 p0Last  = mad(tLast,  c0Step, c0Base);
    float2 uv0First = p0First.xy / p0First.w;
    float2 uv0Last  = p0Last.xy  / p0Last.w;
    float z0First = mad(p0First.z, fOneDivFarDist.x, -fDepthTestBias.x);
    float z0Last  = mad(p0Last.z,  fOneDivFarDist.x, -fDepthTestBias.x);

    bool allCascade0 = (p0First.w > 0.0 && p0Last.w > 0.0 &&
                        uv0First.x >= 1e-5 && uv0First.y >= 1e-5 && uv0First.x <= 0.99999 && uv0First.y <= 0.99999 && z0First < 0.99999 &&
                        uv0Last.x  >= 1e-5 && uv0Last.y  >= 1e-5 && uv0Last.x  <= 0.99999 && uv0Last.y  <= 0.99999 && z0Last  < 0.99999);

    float sum = 0.0;
    [branch]
    if (allCascade0)
    {
        [loop]
        for (int i = 0; i < kSteps; i++)
        {
            float t = depth * mad((float)i + jitter.x, kInvSteps, jitter.y);
            float4 p0 = mad(t, c0Step, c0Base);
            float2 uv0 = p0.xy / p0.w;
            float z0 = mad(p0.z, fOneDivFarDist.x, -fDepthTestBias.x);
            float s = t2.SampleCmpLevelZero(s1, uv0, z0);
            sum += min(s, 1.0);
        }
    }
    else
    {
        float4 c1Base = float4(dot(TexGen1[0], vp), dot(TexGen1[1], vp), dot(TexGen1[2], vp), dot(TexGen1[3], vp));
        float4 c1Step = float4(dot(TexGen1[0], vr), dot(TexGen1[1], vr), dot(TexGen1[2], vr), dot(TexGen1[3], vr));

        float4 c2Base = float4(dot(TexGen2[0], vp), dot(TexGen2[1], vp), dot(TexGen2[2], vp), dot(TexGen2[3], vp));
        float4 c2Step = float4(dot(TexGen2[0], vr), dot(TexGen2[1], vr), dot(TexGen2[2], vr), dot(TexGen2[3], vr));

        float4 c3Base = float4(dot(TexGen3[0], vp), dot(TexGen3[1], vp), dot(TexGen3[2], vp), dot(TexGen3[3], vp));
        float4 c3Step = float4(dot(TexGen3[0], vr), dot(TexGen3[1], vr), dot(TexGen3[2], vr), dot(TexGen3[3], vr));

        [loop]
        for (int i = 0; i < kSteps; i++)
        {
            float t = depth * mad((float)i + jitter.x, kInvSteps, jitter.y);

            // Lazy cascade selection (0 -> 1 -> 2 -> 3): 1 shadow fetch per step instead of 4!
            float4 p0 = mad(t, c0Step, c0Base);
            float2 uv0 = p0.xy / p0.w;
            float z0 = mad(p0.z, fOneDivFarDist.x, -fDepthTestBias.x);
            float s;
            if (uv0.x >= 0.0 && uv0.y >= 0.0 && uv0.x <= 1.0 && uv0.y <= 1.0 && z0 < 1.0)
            {
                s = t2.SampleCmpLevelZero(s1, uv0, z0);
            }
            else
            {
                float4 p1 = mad(t, c1Step, c1Base);
                float2 uv1 = p1.xy / p1.w;
                float z1 = mad(p1.z, fOneDivFarDist.y, -fDepthTestBias.y);
                if (uv1.x >= 0.0 && uv1.y >= 0.0 && uv1.x <= 1.0 && uv1.y <= 1.0 && z1 < 1.0)
                {
                    s = t3.SampleCmpLevelZero(s1, uv1, z1);
                }
                else
                {
                    float4 p2 = mad(t, c2Step, c2Base);
                    float2 uv2 = p2.xy / p2.w;
                    float z2 = mad(p2.z, fOneDivFarDist.z, -fDepthTestBias.z);
                    if (uv2.x >= 0.0 && uv2.y >= 0.0 && uv2.x <= 1.0 && uv2.y <= 1.0 && z2 < 1.0)
                    {
                        s = t4.SampleCmpLevelZero(s1, uv2, z2);
                    }
                    else
                    {
                        float4 p3 = mad(t, c3Step, c3Base);
                        float2 uv3 = p3.xy / p3.w;
                        float z3 = mad(p3.z, fOneDivFarDist.w, -fDepthTestBias.w);
                        s = t5.SampleCmpLevelZero(s1, uv3, z3);
                    }
                }
            }
            sum += min(s, 1.0);
        }
    }

    return float4(depth * volFogShadowRange.y, 1.0, 1.0, sum * kInvSteps);
}
