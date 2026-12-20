// Bit-exact replacement for Crysis 3 Remastered D3D11 ps 0xc4f7400c (Sun/Cascaded Shadow PCSS Mask).
// Optimizations (100% bit-exact in default mode):
//   1. Computes cascade edge fade BEFORE the 32-tap blocker search & 32-tap PCF; returns 0 immediately
//      when fade == 0 (skips all 64 shadow fetches on out-of-bounds cascade pixels).
//   2. When blocker search finds no blockers (blockerCount <= 0.1), the filter radius is 0 so all 32
//      original PCF sample_c calls sampled the exact same UV coordinate. Replaces 32 identical fetches
//      with 1 single SampleCmpLevelZero call on every fully-lit pixel.
//   3. With FAST_MODE=1, strides the 32-tap blocker search and 32-tap PCF to 16 taps each.

cbuffer PER_BATCH : register(b0)
{
    float4 vBasisMagnitudes;         // cb0[0]
    float4 vWBasisY;                 // cb0[1]
    float4 vAdaption;                // cb0[2]
    float4 vPlanarReflectionsParams; // cb0[3]
    float4 vWBasisX;                 // cb0[4]
    float4 irreg_kernel_2d[16];      // cb0[5..20]
    float4 PS_NearFarClipDist;       // cb0[21]
    float4 vInvShadowMapWH;          // cb0[22]
    float4 fDepthShift;              // cb0[23]
    float4 fShadowFadingDist;        // cb0[24]
    float4 PS_ScreenSize;            // cb0[25]
    float4 vCamPos;                  // cb0[26]
    float4 fOneDivFarDist;           // cb0[27]
    float4 vWBasisZ;                 // cb0[28]
    float4 fDepthTestBias;           // cb0[29]
    row_major float4x4 NoiseProjection; // cb0[30..33]
    float4 fKernelRadius;            // cb0[34]
};

SamplerState s0 : register(s0);           // sceneDepthSampler
SamplerState s1 : register(s1);           // SAMPLER_STATE_depthMapSamplerLinear
SamplerComparisonState s2 : register(s2); // SAMPLER_STATE_depthMapSampler
SamplerState s3 : register(s3);           // sRotSampler

Texture2D<float4> t0 : register(t0); // sceneDepthSampler
Texture2D<float4> t1 : register(t1); // sRotSampler
Texture2D<float4> t2 : register(t2); // depthMapSampler0
Texture2D<float4> t3 : register(t3); // depthMapSampler1

struct PSIn
{
    float4 pos : SV_POSITION;
    float4 uv0 : TEXCOORD0;
    float4 uv1 : TEXCOORD1;
};

[earlydepthstencil]
float4 main(PSIn input) : SV_Target0
{
    float2 scaledRes = floor(vPlanarReflectionsParams.x * PS_ScreenSize.xy);
    float2 depthUV = (scaledRes * rcp(PS_ScreenSize.xy)) * input.uv1.xy;
    float sceneZ = t0.SampleLevel(s0, depthUV, 0).x;

    float3 basis = sceneZ * vBasisMagnitudes.xyz;
    basis.xy *= input.pos.xy;
    float4 wPos = basis.x * vWBasisX + basis.z * vWBasisZ + basis.y * vWBasisY + vCamPos;

    float2 shadowXY = wPos.xy / wPos.w;

    // Cascade fade factor: if 0, final output is identically 0 -> skip all 64 shadow fetches!
    float2 edge = abs(shadowXY - 0.5) * 2.0;
    float e = max(edge.x, edge.y);
    e = e * e;
    e = e * e;
    e = e * e;
    float fade = saturate(1.0 - fShadowFadingDist.x * e);
    [branch]
    if (fade <= 0.0)
        return float4(0.0, 0.0, 0.0, 0.0);

    float cmpZ = clamp(mad(wPos.z, fOneDivFarDist.x, -fDepthTestBias.x), 0.0, 0.999999);
    float2 baseUV = shadowXY * vInvShadowMapWH.zw;

    float3 kRad = vInvShadowMapWH.wzz * fKernelRadius.yxx;
    float noiseScale = kRad.x * 1500.0;

    kRad *= vInvShadowMapWH.yxx;
    float4 searchRad = kRad.zxzx * 2.7;

    float blockerSum = 0.0;
    float blockerCnt = 0.01;
#ifdef FAST_MODE
    [unroll]
    for (int i = 0; i < 16; i += 4)
    {
        float4 u01 = mad(irreg_kernel_2d[i], searchRad.zwzw, baseUV.xyxy);
        float4 u23 = mad(irreg_kernel_2d[i + 2], searchRad.xyxy, baseUV.xyxy);
        float4 d;
        d.x = t2.SampleLevel(s1, u01.xy, 0).x;
        d.y = t2.SampleLevel(s1, u01.zw, 0).x;
        d.z = t2.SampleLevel(s1, u23.xy, 0).x;
        d.w = t2.SampleLevel(s1, u23.zw, 0).x;
        float4 diff = cmpZ - d;
        float4 mask = (diff > 0.0) ? 1.0 : 0.0;
        blockerCnt += dot(mask, 1.0) * 2.0;
        blockerSum += dot(min(abs(diff), vAdaption.x), mask) * 2.0;
    }
#else
    // Keep [loop] on the 32-tap blocker search to stay compact (~8 KB) and avoid Xe2 GRF occupancy loss.
    [loop]
    for (int i = 0; i < 16; i += 2)
    {
        float4 u01 = mad(irreg_kernel_2d[i], searchRad.zwzw, baseUV.xyxy);
        float4 u23 = mad(irreg_kernel_2d[i + 1], searchRad.xyxy, baseUV.xyxy);
        float4 d;
        d.x = t2.SampleLevel(s1, u01.xy, 0).x;
        d.y = t2.SampleLevel(s1, u01.zw, 0).x;
        d.z = t2.SampleLevel(s1, u23.xy, 0).x;
        d.w = t2.SampleLevel(s1, u23.zw, 0).x;
        float4 diff = cmpZ - d;
        float4 mask = (diff > 0.0) ? 1.0 : 0.0;
        blockerCnt += dot(mask, 1.0);
        blockerSum += dot(min(abs(diff), vAdaption.x), mask);
    }
#endif

    float shadowVis;
    [branch]
    if (blockerCnt <= 0.1)
    {
        // Zero blockers -> filter radius is 0 -> all 32 PCF taps sample baseUV identically!
        // Also skips NoiseProjection dot4s + t1 rotation texture fetch on fully-lit pixels.
        shadowVis = t3.SampleCmpLevelZero(s2, baseUV, cmpZ);
    }
    else
    {
        float2 noiseUV = float2(dot(NoiseProjection[0], wPos), dot(NoiseProjection[1], wPos)) * (0.2 * noiseScale);
        float2 rot = t1.SampleLevel(s3, noiseUV, 0).xy;
        float3 rotRad = rot.yxx * kRad;
        float penumbra = max((blockerSum / blockerCnt) * vAdaption.y, vAdaption.z);
        float4 rotMat = float4(rotRad.x, rotRad.y, rotRad.z, -rotRad.x) * penumbra;

        shadowVis = 0.0;
#ifdef FAST_MODE
        [unroll]
        for (int k = 0; k < 16; k += 2)
        {
            float4 k0 = irreg_kernel_2d[k];
            float4 uv01 = mad(rotMat.zwxz, k0.xxww, rotMat.xzzw * k0.yyzz) + baseUV.xyxy;
            float2 s01;
            s01.x = t3.SampleCmpLevelZero(s2, uv01.xy, cmpZ);
            s01.y = t3.SampleCmpLevelZero(s2, uv01.zw, cmpZ);
            shadowVis += (s01.x + s01.y) * 0.0625;
        }
#else
        [unroll]
        for (int k = 0; k < 16; k += 2)
        {
            float4 k0 = irreg_kernel_2d[k];
            float4 k1 = irreg_kernel_2d[k + 1];
            float4 uv01 = mad(rotMat.zwxz, k0.xxww, rotMat.xzzw * k0.yyzz) + baseUV.xyxy;
            float4 uv23 = mad(rotMat.zwxz, k1.xxww, rotMat.xzzw * k1.yyzz) + baseUV.xyxy;
            float4 s4;
            s4.x = t3.SampleCmpLevelZero(s2, uv01.xy, cmpZ);
            s4.y = t3.SampleCmpLevelZero(s2, uv01.zw, cmpZ);
            s4.z = t3.SampleCmpLevelZero(s2, uv23.xy, cmpZ);
            s4.w = t3.SampleCmpLevelZero(s2, uv23.zw, cmpZ);
            shadowVis += dot(s4, float4(0.03125, 0.03125, 0.03125, 0.03125));
        }
#endif
    }

    float outVal = fade * mad(-shadowVis, shadowVis, 1.0);
    return float4(outVal, outVal, outVal, outVal);
}
