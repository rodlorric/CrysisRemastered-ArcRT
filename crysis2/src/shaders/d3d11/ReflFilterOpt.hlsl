// Bit-exact replacement for Crysis 2 Remastered D3D11 ps 0x1d575ac7 (2560x1440 RT reflection spatial+temporal filter).
// Optimizations (0 raw bit diffs in default mode):
//   1. Eliminates x0[195] per-thread scratch array (3,120 B/thread) by storing the 109 pre-scaled offsets in a static ICB.
//   2. Eliminates dead 3x3 normalTex loop (9 fetches + 9 pow() -> 1 fetch).
//   3. Two-tap batching overlaps texture fetch latency with the previous tap's weight math in exact accumulation order.
//   4. With FAST_MODE=1 (perceptual), keeps taps 0..15 dense and strides 16..108 by 2 (63 vs 109 taps).

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[19];
};

SamplerState s4 : register(s4); // SVO_POINT_SS
SamplerState s7 : register(s7); // SVO_LINEAR_SS

Texture2D<float4> t0  : register(t0);  // sceneAld
Texture2D<float4> t1  : register(t1);  // sceneRgb
Texture2D<float4> t2  : register(t2);  // sceneAldMinPrev
Texture2D<float4> t3  : register(t3);  // sceneRgbMinPrev
Texture2D<float4> t14 : register(t14); // depthTex
Texture2D<float4> t15 : register(t15); // normalTex
Texture2D<float4> t17 : register(t17); // SVO_SceneVelocity
Texture2D<float4> t19 : register(t19); // depthTexSST

// Exact IEEE-754 constants from the original shader (preserved bit-for-bit for parity).
static const float kNormalWUnpack = asfloat(0x3fff8000u); // 511/256: frac = smoothness, floor = subsurface bit
static const float kVelocityBias  = asfloat(0xbefefeffu); // -127/255: CryEngine screen-space velocity decode bias
static const float kRawWeightRamp = asfloat(0x40555555u); // 10/3: remaps avgRawW from [0.7, 1.0] to [0, 1]
static const float kBlendARamp    = asfloat(0x42055556u); // 100/3: remaps blendA from [0, 0.03] to [0, 1]

// Pre-scaled spiral offsets: kSpiral[i] * (i * 0.0125 + 1.0) for i = 0..108.
// Exact match of C2R ps 0x1d575ac7 lines 85-193 + 380-382.
static const float2 kSpiralScaled[109] = {
    float2( 0.0,  0.0) * (  0.0 * 0.0125 + 1.0),
    float2(-1.0,  0.0) * (  1.0 * 0.0125 + 1.0),
    float2( 1.0,  0.0) * (  2.0 * 0.0125 + 1.0),
    float2( 0.0,  1.0) * (  3.0 * 0.0125 + 1.0),
    float2( 0.0, -1.0) * (  4.0 * 0.0125 + 1.0),
    float2( 1.0,  1.0) * (  5.0 * 0.0125 + 1.0),
    float2(-1.0, -1.0) * (  6.0 * 0.0125 + 1.0),
    float2(-1.0,  1.0) * (  7.0 * 0.0125 + 1.0),
    float2( 1.0, -1.0) * (  8.0 * 0.0125 + 1.0),
    float2( 0.0,  2.0) * (  9.0 * 0.0125 + 1.0),
    float2( 0.0, -2.0) * ( 10.0 * 0.0125 + 1.0),
    float2(-2.0,  0.0) * ( 11.0 * 0.0125 + 1.0),
    float2( 2.0,  0.0) * ( 12.0 * 0.0125 + 1.0),
    float2(-1.0,  2.0) * ( 13.0 * 0.0125 + 1.0),
    float2(-1.0, -2.0) * ( 14.0 * 0.0125 + 1.0),
    float2(-2.0,  1.0) * ( 15.0 * 0.0125 + 1.0),
    float2(-2.0, -1.0) * ( 16.0 * 0.0125 + 1.0),
    float2( 1.0, -2.0) * ( 17.0 * 0.0125 + 1.0),
    float2( 1.0,  2.0) * ( 18.0 * 0.0125 + 1.0),
    float2( 2.0,  1.0) * ( 19.0 * 0.0125 + 1.0),
    float2( 2.0, -1.0) * ( 20.0 * 0.0125 + 1.0),
    float2(-2.0, -2.0) * ( 21.0 * 0.0125 + 1.0),
    float2(-2.0,  2.0) * ( 22.0 * 0.0125 + 1.0),
    float2( 2.0,  2.0) * ( 23.0 * 0.0125 + 1.0),
    float2( 2.0, -2.0) * ( 24.0 * 0.0125 + 1.0),
    float2( 0.0, -3.0) * ( 25.0 * 0.0125 + 1.0),
    float2( 0.0,  3.0) * ( 26.0 * 0.0125 + 1.0),
    float2( 3.0,  0.0) * ( 27.0 * 0.0125 + 1.0),
    float2(-3.0,  0.0) * ( 28.0 * 0.0125 + 1.0),
    float2(-1.0,  3.0) * ( 29.0 * 0.0125 + 1.0),
    float2(-1.0, -3.0) * ( 30.0 * 0.0125 + 1.0),
    float2( 1.0, -3.0) * ( 31.0 * 0.0125 + 1.0),
    float2( 1.0,  3.0) * ( 32.0 * 0.0125 + 1.0),
    float2( 3.0,  1.0) * ( 33.0 * 0.0125 + 1.0),
    float2( 3.0, -1.0) * ( 34.0 * 0.0125 + 1.0),
    float2(-3.0,  1.0) * ( 35.0 * 0.0125 + 1.0),
    float2(-3.0, -1.0) * ( 36.0 * 0.0125 + 1.0),
    float2( 3.0,  2.0) * ( 37.0 * 0.0125 + 1.0),
    float2( 3.0, -2.0) * ( 38.0 * 0.0125 + 1.0),
    float2( 2.0,  3.0) * ( 39.0 * 0.0125 + 1.0),
    float2(-3.0, -2.0) * ( 40.0 * 0.0125 + 1.0),
    float2( 2.0, -3.0) * ( 41.0 * 0.0125 + 1.0),
    float2(-3.0,  2.0) * ( 42.0 * 0.0125 + 1.0),
    float2(-2.0, -3.0) * ( 43.0 * 0.0125 + 1.0),
    float2(-2.0,  3.0) * ( 44.0 * 0.0125 + 1.0),
    float2( 0.0,  4.0) * ( 45.0 * 0.0125 + 1.0),
    float2(-4.0,  0.0) * ( 46.0 * 0.0125 + 1.0),
    float2( 0.0, -4.0) * ( 47.0 * 0.0125 + 1.0),
    float2( 4.0,  0.0) * ( 48.0 * 0.0125 + 1.0),
    float2(-4.0, -1.0) * ( 49.0 * 0.0125 + 1.0),
    float2(-1.0, -4.0) * ( 50.0 * 0.0125 + 1.0),
    float2( 4.0, -1.0) * ( 51.0 * 0.0125 + 1.0),
    float2( 1.0, -4.0) * ( 52.0 * 0.0125 + 1.0),
    float2(-4.0,  1.0) * ( 53.0 * 0.0125 + 1.0),
    float2( 4.0,  1.0) * ( 54.0 * 0.0125 + 1.0),
    float2( 1.0,  4.0) * ( 55.0 * 0.0125 + 1.0),
    float2(-1.0,  4.0) * ( 56.0 * 0.0125 + 1.0),
    float2(-3.0, -3.0) * ( 57.0 * 0.0125 + 1.0),
    float2( 3.0,  3.0) * ( 58.0 * 0.0125 + 1.0),
    float2( 3.0, -3.0) * ( 59.0 * 0.0125 + 1.0),
    float2(-3.0,  3.0) * ( 60.0 * 0.0125 + 1.0),
    float2(-4.0,  2.0) * ( 61.0 * 0.0125 + 1.0),
    float2( 2.0,  4.0) * ( 62.0 * 0.0125 + 1.0),
    float2(-4.0, -2.0) * ( 63.0 * 0.0125 + 1.0),
    float2( 4.0, -2.0) * ( 64.0 * 0.0125 + 1.0),
    float2(-2.0,  4.0) * ( 65.0 * 0.0125 + 1.0),
    float2( 4.0,  2.0) * ( 66.0 * 0.0125 + 1.0),
    float2( 2.0, -4.0) * ( 67.0 * 0.0125 + 1.0),
    float2(-2.0, -4.0) * ( 68.0 * 0.0125 + 1.0),
    float2(-3.0,  4.0) * ( 69.0 * 0.0125 + 1.0),
    float2(-3.0, -4.0) * ( 70.0 * 0.0125 + 1.0),
    float2( 4.0, -3.0) * ( 71.0 * 0.0125 + 1.0),
    float2( 3.0,  4.0) * ( 72.0 * 0.0125 + 1.0),
    float2( 4.0,  3.0) * ( 73.0 * 0.0125 + 1.0),
    float2( 0.0, -5.0) * ( 74.0 * 0.0125 + 1.0),
    float2( 3.0, -4.0) * ( 75.0 * 0.0125 + 1.0),
    float2( 0.0,  5.0) * ( 76.0 * 0.0125 + 1.0),
    float2(-4.0,  3.0) * ( 77.0 * 0.0125 + 1.0),
    float2(-4.0, -3.0) * ( 78.0 * 0.0125 + 1.0),
    float2( 5.0,  0.0) * ( 79.0 * 0.0125 + 1.0),
    float2(-5.0,  0.0) * ( 80.0 * 0.0125 + 1.0),
    float2(-5.0, -1.0) * ( 81.0 * 0.0125 + 1.0),
    float2( 1.0, -5.0) * ( 82.0 * 0.0125 + 1.0),
    float2( 1.0,  5.0) * ( 83.0 * 0.0125 + 1.0),
    float2( 5.0, -1.0) * ( 84.0 * 0.0125 + 1.0),
    float2( 5.0,  1.0) * ( 85.0 * 0.0125 + 1.0),
    float2(-5.0,  1.0) * ( 86.0 * 0.0125 + 1.0),
    float2(-1.0, -5.0) * ( 87.0 * 0.0125 + 1.0),
    float2(-1.0,  5.0) * ( 88.0 * 0.0125 + 1.0),
    float2(-5.0,  2.0) * ( 89.0 * 0.0125 + 1.0),
    float2( 2.0,  5.0) * ( 90.0 * 0.0125 + 1.0),
    float2(-5.0, -2.0) * ( 91.0 * 0.0125 + 1.0),
    float2(-2.0,  5.0) * ( 92.0 * 0.0125 + 1.0),
    float2(-2.0, -5.0) * ( 93.0 * 0.0125 + 1.0),
    float2( 5.0,  2.0) * ( 94.0 * 0.0125 + 1.0),
    float2( 5.0, -2.0) * ( 95.0 * 0.0125 + 1.0),
    float2( 2.0, -5.0) * ( 96.0 * 0.0125 + 1.0),
    float2(-4.0,  4.0) * ( 97.0 * 0.0125 + 1.0),
    float2(-4.0, -4.0) * ( 98.0 * 0.0125 + 1.0),
    float2( 4.0, -4.0) * ( 99.0 * 0.0125 + 1.0),
    float2( 4.0,  4.0) * (100.0 * 0.0125 + 1.0),
    float2(-5.0,  3.0) * (101.0 * 0.0125 + 1.0),
    float2( 3.0,  5.0) * (102.0 * 0.0125 + 1.0),
    float2(-5.0, -3.0) * (103.0 * 0.0125 + 1.0),
    float2( 3.0, -5.0) * (104.0 * 0.0125 + 1.0),
    float2( 5.0,  3.0) * (105.0 * 0.0125 + 1.0),
    float2(-3.0,  5.0) * (106.0 * 0.0125 + 1.0),
    float2( 5.0, -3.0) * (107.0 * 0.0125 + 1.0),
    float2(-3.0, -5.0) * (108.0 * 0.0125 + 1.0)
};

struct PSIn
{
    float4 pos : SV_Position;
    float4 uv0 : TEXCOORD0;
    float4 uv1 : TEXCOORD1;
};

struct PSOut
{
    float4 o0 : SV_Target0;
    float4 o1 : SV_Target1;
    float4 o2 : SV_Target2;
    float4 o3 : SV_Target3;
};

PSOut main(PSIn input)
{
    float2 uv = input.uv0.xy;
    float3 viewRay = input.uv1.xyz;
    float2 invRes = cb0[11].zw;
    float2 halfInvRes = invRes * 0.5;

// One spiral tap: both source textures are point sampled at the same place.
#define TAP_FETCH(i, ald, rgb)                                       \
    {                                                                \
        float2 tapUV = saturate(invRes * kSpiralScaled[i] + uv);     \
        ald = t0.SampleLevel(s4, tapUV, 0);                          \
        rgb = t1.SampleLevel(s4, tapUV, 0).xyz;                      \
    }

// One tap's contribution, in the original's order and with the original's rounding.
#define TAP_ACCUM(ald, rgb)                                                      \
    {                                                                            \
        float3 dir = (ald).xyz * rsqrt(dot((ald).xyz, (ald).xyz));               \
        float rw = saturate(mad(abs(dot(dir, reflDir)), sharpness, -sharpBias)); \
        sumRawW += rw;                                                           \
        tapCount += 1.0;                                                         \
        float w = rw + 0.0001;                                                   \
        sumAld += (ald) * w;                                                     \
        sumRgb += (rgb) * w;                                                     \
        sumW += w;                                                               \
    }

// Two-tap batching fetches two spiral taps before accumulating either, overlapping each fetch's latency
// with the previous tap's weight math. Accumulation order and sumW < maxWeight exits are unchanged,
// keeping the result bit-identical to a one-tap loop.
#define TAP_PAIR(i0, i1, last)                              \
    {                                                       \
        float4 ald0, ald1;                                  \
        float3 rgb0, rgb1;                                  \
        TAP_FETCH(i0, ald0, rgb0);                          \
        TAP_FETCH(min(i1, last), ald1, rgb1);               \
        TAP_ACCUM(ald0, rgb0);                              \
        if ((i1) <= (last) && sumW < maxWeight)             \
            TAP_ACCUM(ald1, rgb1);                          \
    }

    float centerDepth = t14.SampleLevel(s7, uv, 0).x;
    float camDist = length(viewRay * centerDepth);

    // Original shader loops 3x3 over normalTex+depthTex, but normal and smoothness only accumulate at (0,0).
    float4 nCenter = t15.SampleLevel(s7, uv, 0);
    float3 nDec = nCenter.xyz * 2.0 - 1.0;
    float3 normal = nDec * rsqrt(dot(nDec, nDec));
    float smooth = pow(saturate(frac(nCenter.w * kNormalWUnpack) * cb0[5].w), cb0[17].w);

    float minDepth = centerDepth;
    [unroll]
    for (int dx = -1; dx <= 1; dx++)
    {
        [unroll]
        for (int dy = -1; dy <= 1; dy++)
        {
            if (dx == 0 && dy == 0)
                continue;
            float d = t14.SampleLevel(s7, halfInvRes * float2((float)dx, (float)dy) + uv, 0).x;
            minDepth = min(minDepth, d);
        }
    }

    float3 viewDir = viewRay * rsqrt(dot(viewRay, viewRay));
    float3 reflDir = viewDir - 2.0 * dot(viewDir, normal) * normal;
    reflDir *= rsqrt(dot(reflDir, reflDir));

    // 3x3 hit-distance minimum from t1.w
    float minHitRatio = cb0[7].y;
    [unroll]
    for (int hx = -1; hx <= 1; hx++)
    {
        [unroll]
        for (int hy = -1; hy <= 1; hy++)
        {
            float2 huv = saturate(invRes * float2((float)hx, (float)hy) + uv);
            float hw = t1.SampleLevel(s7, huv, 0).w;
            float hr = saturate(minDepth / hw - minDepth) * cb0[7].y;
            minHitRatio = min(minHitRatio, hr);
        }
    }

    float distFactor = saturate(minHitRatio / camDist + 0.001);
    float smoothMinus1 = smooth - 1.0;
    float effSmooth = mad(distFactor, smoothMinus1, 1.0);
    float blendA    = mad(distFactor, smoothMinus1, 0.03);
    float blendB    = mad(distFactor, smoothMinus1, 0.20);

    float maxWeight = (1.0 - effSmooth) * 400.0 + 10.0;
    float sharpness = max(effSmooth * effSmooth * effSmooth * 1500.0, 1.0);
    float sharpBias = sharpness - 1.0;

    float4 sumAld = float4(0.0, 0.0, 0.0, 0.0);
    float3 sumRgb = float3(0.0, 0.0, 0.0);
    float sumW = 0.0;
    float sumRawW = 0.0;
    float tapCount = 0.0;

#ifdef FAST_MODE
    // Glossy/mirror surfaces (effSmooth >= 0.65) keep dense inner 5x5 (taps 0..24) to preserve sharp reflection detail,
    // while outer rings and rougher surfaces stride by 2.
    int denseEnd = (effSmooth >= 0.65) ? 24 : 16;
    [loop]
    for (int i = 0; i < denseEnd && sumW < maxWeight; i += 2)
        TAP_PAIR(i, i + 1, denseEnd - 1);
    [loop]
    for (int j = denseEnd; j < 109 && sumW < maxWeight; j += 4)
        TAP_PAIR(j, j + 2, 108);
#else
    // Unified single loop (zero x0[195] scratch, minimum register pressure, no wave divergence across roughness edges).
    [loop]
    for (int i = 0; i < 109 && sumW < maxWeight; i += 2)
        TAP_PAIR(i, i + 1, 108);
#endif

    float4 filtAld = (sumW != 0.0) ? (sumAld / sumW) : sumAld;
    float3 filtRgb = (sumW != 0.0) ? (sumRgb / sumW) : sumRgb;

    float centerHitW = t1.SampleLevel(s4, uv, 0).w;
    float avgRawW = sumRawW / tapCount;
    float rawFactor1 = saturate((avgRawW - 0.7) * kRawWeightRamp);
    float rawFactor2 = saturate((avgRawW - 0.6) * 2.5);
    float effHitW = (centerHitW > 0.001) ? mad(rawFactor1, centerHitW - 1.0, 1.0) : centerHitW;
    float virtDepth = minDepth / effHitW;

    float4 reprojPos = float4(uv.x, uv.y, 1.0, 1.0 / virtDepth);
    float2 prevUV = float2(dot(cb0[12], reprojPos), dot(cb0[13], reprojPos)) / dot(cb0[14], reprojPos);

    float2 vel = t17.SampleLevel(s7, uv, 0).xy;
    bool hasVel = (vel.x != 0.0);
    float2 vOff = vel + kVelocityBias;
    float2 vDbl = vOff + vOff;
    float2 vSign = float2((vOff.x > 0.0 ? 1.0 : 0.0) - (vOff.x < 0.0 ? 1.0 : 0.0),
                          (vOff.y > 0.0 ? 1.0 : 0.0) - (vOff.y < 0.0 ? 1.0 : 0.0));
    float2 velUV = mad(vDbl * vDbl, vSign, uv);
    prevUV = hasVel ? velUV : prevUV;

    float4 prevAld = t2.SampleLevel(s4, prevUV, 0);

    float invRawPow = pow(saturate(1.0 - avgRawW), 0.35);
    float baseAlpha = cb0[18].z * 0.15 + cb0[18].w;
    float a0 = invRawPow * baseAlpha;
    float motionAlpha = min(length(prevUV - uv) * 32.0, 1.0);
    float blendA0 = saturate(blendA * kBlendARamp) * 0.5;
    float blendB0 = saturate(blendB * 5.0);

    float a1 = min(max(blendA0, mad(motionAlpha, mad(-baseAlpha, invRawPow, 1.0), a0)), 1.0);
    float camDist8 = camDist * 0.125;
    float distMix1 = saturate(camDist8 - 0.5);
    float distMix2 = saturate(camDist8 - 1.0);
    float alpha = mad(distMix1, a0 - a1, a1);

    float smoothPow = pow(effSmooth, 0.85);
    float3 nPt = t15.SampleLevel(s4, uv, 0).xyz * 2.0 - 1.0;
    nPt *= rsqrt(dot(nPt, nPt));
    float3 curDir = normalize(mad(nPt, 0.1, filtAld.xyz));
    float3 prvDir = normalize(mad(nPt, 0.1, prevAld.xyz));
    float dirDiff = saturate(1.0 - dot(curDir, prvDir)) * 2.0;
    alpha = mad(alpha, smoothPow, distMix2 * dirDiff);

    float prevVelX = t17.SampleLevel(s4, prevUV, 0).x;
    float curVelX  = t17.SampleLevel(s4, uv, 0).x;
    if ((prevVelX != 0.0) != (curVelX != 0.0))
        alpha += 1.0;

    alpha += cb0[18].z * 0.1;
    bool oob = (prevUV.x < 0.0 || prevUV.y < 0.0 || prevUV.x > 1.0 || prevUV.y > 1.0);
    alpha = saturate(alpha + (oob ? 0.5 : 0.0));

    float nearBoost = max(1.0 - camDist * 0.03125, 0.0) * blendB0 * rawFactor2;
    alpha = mad(nearBoost, 1.0 - alpha, alpha);
    alpha = saturate(alpha + cb0[16].w / max(camDist8, 1.0));

    if (cb0[8].y != 0.0 && curVelX == 0.0)
        alpha *= 0.5;

    float prevDepth = t19.SampleLevel(s7, prevUV, 0).x;
    if (abs(centerDepth / prevDepth - 1.0) > 0.1)
        alpha = 1.0;

    float4 curRgb4 = float4(filtRgb, virtDepth);
    float4 outAld, outRgb;
    [branch]
    if (alpha >= 1.0)
    {
        outAld = clamp(filtAld, -100.0, 100.0);
        outRgb = clamp(curRgb4, -100.0, 100.0);
    }
    else
    {
        outAld = clamp(mad(alpha, filtAld - prevAld, prevAld), -100.0, 100.0);
        float4 prevRgb = t3.SampleLevel(s4, prevUV, 0);
        outRgb = clamp(mad(alpha, curRgb4 - prevRgb, prevRgb), -100.0, 100.0);
    }

    PSOut res;
    res.o0 = outAld;
    res.o1 = outRgb;
    res.o2 = outAld;
    res.o3 = outRgb;
    return res;
}
