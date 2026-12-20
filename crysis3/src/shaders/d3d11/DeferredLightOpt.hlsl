// Bit-exact replacement for Crysis 3 Remastered D3D11 ps 0x80371a52 (Deferred Projected Shadowed Light, 8828 B).
// Optimizations (100% bit-exact in default mode):
//   1. Checks light radius attenuation (atten <= 0) BEFORE all 32 shadow fetches, noise fetch, projector, and G-buffer loads.
//   2. Checks projector cookie (t2 == 0) BEFORE all 32 shadow fetches and noise fetch.
//   3. Checks normal NdotL + translucency (back-facing opaque early-out) BEFORE all 32 shadow fetches.
//   4. Skips SSDO (t8) and Blinn-Phong BRDF when shadowVis == 0.
//   5. With FAST_MODE=1, strides the 32-tap shadow PCF to 16 taps.

cbuffer PER_BATCH : register(b0)
{
    float4 g_LightPos;                 // cb0[0]
    float4 g_LightDiffuse;             // cb0[1]
    row_major float4x4 g_mLightProj;   // cb0[2..5]
    float4 g_GeneralParams;            // cb0[6]
    float4 vWBasisX;                   // cb0[7]
    float4 vWBasisY;                   // cb0[8]
    float4 vWBasisZ;                   // cb0[9]
    row_major float4x4 g_mLightShadowProj; // cb0[10..13]
    float4 vFadeParams[6];             // cb0[14..19]
    float4 vPlanarReflectionsParams;   // cb0[20]
    float4 irreg_kernel_2d[16];        // cb0[21..36]
    float4 PS_NearFarClipDist;         // cb0[37]
    float4 pFadeOrigin;                // cb0[38]
    float4 PS_ScreenSize;              // cb0[39]
    float4 SSDOParams;                 // cb0[40]
};

SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
SamplerState s2 : register(s2);
SamplerState s3 : register(s3);
SamplerState s7 : register(s7);
SamplerState s8 : register(s8);

Texture2D<float4> t0 : register(t0); // depth
Texture2D<float4> t1 : register(t1); // normals
Texture2D<float4> t2 : register(t2); // light projector cookie
Texture2D<float4> t3 : register(t3); // shadow map
Texture2D<float4> t7 : register(t7); // rotation noise
Texture2D<float4> t8 : register(t8); // SSDO bent normal

struct PSIn
{
    float4 pos : SV_POSITION;
    float4 uv0 : TEXCOORD0;
    float4 uv1 : TEXCOORD1;
};

struct PSOut
{
    float4 o0 : SV_Target0;
    float4 o1 : SV_Target1;
};

[earlydepthstencil]
PSOut main(PSIn input)
{
    PSOut zeroOut;
    zeroOut.o0 = float4(0.0, 0.0, 0.0, 0.0);
    zeroOut.o1 = float4(0.0, 0.0, 0.0, 0.0);

    float2 scaledRes = floor(vPlanarReflectionsParams.x * PS_ScreenSize.xy);
    float2 uv = (scaledRes * rcp(PS_ScreenSize.xy)) * input.uv0.xy;

    float depth = t0.SampleLevel(s0, uv, 0).x;
    float3 worldOff = depth * input.uv1.xyz;
    float3 toLight = g_LightPos.xyz - worldOff;

    // 1. Radius attenuation early-out BEFORE all 32 shadow fetches!
    float3 scaledToLight = toLight * g_LightPos.w;
    float atten = saturate(1.0 - dot(scaledToLight, scaledToLight));
    [branch]
    if (atten <= 0.0)
        return zeroOut;

    float4 wPos4 = float4(worldOff, 1.0);

    // 2. Projector cookie early-out BEFORE all 32 shadow fetches!
    float2 projUV = float2(dot(g_mLightProj[0], wPos4), dot(g_mLightProj[1], wPos4)) / dot(g_mLightProj[3], wPos4);
    float3 projCol = t2.SampleLevel(s2, projUV, 0).xyz;
    [branch]
    if (projCol.x == 0.0 && projCol.y == 0.0 && projCol.z == 0.0)
        return zeroOut;

    // 3. Normal / back-face early-out BEFORE all 32 shadow fetches!
    float4 nRaw = t1.SampleLevel(s1, uv, 0);
    float translucency = nRaw.w * 4.0;
    float3 nDec = nRaw.xyz * 2.0 - 1.0;
    float denom = 2.0 / (min(dot(nDec.xy, nDec.xy), 1.0) + 1.0);
    bool posZ = (nDec.z > 0.0);
    float3 N = float3(nDec.xy * denom, posZ ? (denom - 1.0) : (1.0 - denom));
    float smoothness = posZ ? nDec.z : -nDec.z;

    float3 L = toLight * rsqrt(dot(toLight, toLight));
    float ndotl = saturate(dot(L, N));
    float backWrap = saturate(dot(-N, L) * 0.6 + 0.4);
    float diffFactor = mad(backWrap, translucency, ndotl);
    [branch]
    if (diffFactor <= 0.0)
        return zeroOut;

    // 4. Shadow map 32-tap PCF (16-tap in FAST_MODE).
    float shZ = dot(g_mLightShadowProj[2], wPos4) - g_GeneralParams.w;
    float2 shUV = float2(dot(g_mLightShadowProj[0], wPos4), dot(g_mLightShadowProj[1], wPos4)) / dot(g_mLightShadowProj[3], wPos4);

    float2 rotUV = (shUV / (shZ + 0.01)) * (g_GeneralParams.x * 1000.0);
    float2 rot = t7.SampleLevel(s7, rotUV, 0).xy;
    float radScale = g_GeneralParams.x * 0.001953125;
    float4 rotMat = float4(rot.y * radScale, rot.x * radScale, rot.x * radScale, -rot.y * radScale);

    float shadowSum = 0.0;
#ifdef FAST_MODE
    [loop]
    for (int i = 0; i < 16; i += 4)
    {
        float4 k0 = irreg_kernel_2d[i];
        float4 k1 = irreg_kernel_2d[i + 2];
        float4 uv01 = mad(rotMat.zwxz, k0.xxww, rotMat.xzzw * k0.yyzz) + shUV.xyxy;
        float4 uv23 = mad(rotMat.zwxz, k1.xxww, rotMat.xzzw * k1.yyzz) + shUV.xyxy;
        float4 sd;
        sd.x = t3.SampleLevel(s3, uv01.xy, 0).x;
        sd.y = t3.SampleLevel(s3, uv01.zw, 0).x;
        sd.z = t3.SampleLevel(s3, uv23.xy, 0).x;
        sd.w = t3.SampleLevel(s3, uv23.zw, 0).x;
        float4 lit = (shZ < sd) ? 1.0 : 0.0;
        shadowSum += dot(lit, 1.0);
    }
    float shadowVis = shadowSum * 0.0625;
#else
    [loop]
    for (int i = 0; i < 16; i += 2)
    {
        float4 k0 = irreg_kernel_2d[i];
        float4 k1 = irreg_kernel_2d[i + 1];
        float4 uv01 = mad(rotMat.zwxz, k0.xxww, rotMat.xzzw * k0.yyzz) + shUV.xyxy;
        float4 uv23 = mad(rotMat.zwxz, k1.xxww, rotMat.xzzw * k1.yyzz) + shUV.xyxy;
        float4 sd;
        sd.x = t3.SampleLevel(s3, uv01.xy, 0).x;
        sd.y = t3.SampleLevel(s3, uv01.zw, 0).x;
        sd.z = t3.SampleLevel(s3, uv23.xy, 0).x;
        sd.w = t3.SampleLevel(s3, uv23.zw, 0).x;
        float4 lit = (shZ < sd) ? 1.0 : 0.0;
        shadowSum += dot(lit, 1.0);
    }
    float shadowVis = shadowSum * 0.03125;
#endif

    [branch]
    if (shadowVis <= 0.0)
        return zeroOut;

    float3 lightCol = (shadowVis * atten) * (projCol * g_LightDiffuse.xyz);

    float4 ssdo = t8.SampleLevel(s8, uv, 0);
    ssdo = mad(ssdo, float4(0.9772, 0.9772, 0.9772, 1.0), float4(-0.4886, -0.4886, -0.4886, 0.0));
    float ssdoVis = 1.0 - saturate(dot(float4(L, 0.28209), ssdo) * SSDOParams.x);

    float3 diffOut = (ssdoVis * diffFactor) * lightCol;

    float3 V = -worldOff * rsqrt(dot(worldOff, worldOff));
    float3 H = normalize(V + L);
    float ndoth = saturate(dot(N, H));
    float specExp = exp2(mad(smoothness, 10.0, 1.0));
    float specBrdf = exp2(log2(ndoth) * specExp) * mad(specExp, 0.125, 0.25);
    float3 specOut = (specBrdf * ndotl * g_LightDiffuse.w) * lightCol;

    PSOut res;
    res.o0 = float4(diffOut, 0.0);
    res.o1 = float4(specOut, 0.0);
    return res;
}
