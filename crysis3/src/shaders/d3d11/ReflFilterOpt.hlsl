// Bit-exact replacement for Crysis 3 Remastered D3D11 ps 0xc0fc68dd (RT reflection spatial+temporal filter).
// Optimizations (bit-identical in default mode):
//   1. Eliminates x0[195] per-thread scratch array (3,120 B/thread) by storing the 109 spiral offsets in a static ICB.
//   2. Eliminates dead 3x3 normalTex loop (9 fetches + 9 pow() -> 1 fetch).
//   3. Two-tap batching overlaps texture fetch latency with the previous tap's weight math in exact accumulation order.
//   4. With FAST_MODE=1 (perceptual), keeps taps 0..15 dense and strides 16..108 by 2 (63 vs 109 taps).

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[18];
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
Texture2D<float4> t31 : register(t31); // normalTexPrev

static const float kVelocityBias = asfloat(0xbefefeffu); // -127/255
static const float kBlendARamp   = asfloat(0x42055556u); // 100/3: remaps (smooth - 0.97) to [0, 1]

#ifndef TAP_COUNT
#define TAP_COUNT 109
#endif

static const float2 kSpiral[109] = {
    float2( 0.0,  0.0), float2(-1.0,  0.0), float2( 1.0,  0.0), float2( 0.0,  1.0),
    float2( 0.0, -1.0), float2( 1.0,  1.0), float2(-1.0, -1.0), float2(-1.0,  1.0),
    float2( 1.0, -1.0), float2( 0.0,  2.0), float2( 0.0, -2.0), float2(-2.0,  0.0),
    float2( 2.0,  0.0), float2(-1.0,  2.0), float2(-1.0, -2.0), float2(-2.0,  1.0),
    float2(-2.0, -1.0), float2( 1.0, -2.0), float2( 1.0,  2.0), float2( 2.0,  1.0),
    float2( 2.0, -1.0), float2(-2.0, -2.0), float2(-2.0,  2.0), float2( 2.0,  2.0),
    float2( 2.0, -2.0), float2( 0.0, -3.0), float2( 0.0,  3.0), float2( 3.0,  0.0),
    float2(-3.0,  0.0), float2(-1.0,  3.0), float2(-1.0, -3.0), float2( 1.0, -3.0),
    float2( 1.0,  3.0), float2( 3.0,  1.0), float2( 3.0, -1.0), float2(-3.0,  1.0),
    float2(-3.0, -1.0), float2( 3.0,  2.0), float2( 3.0, -2.0), float2( 2.0,  3.0),
    float2(-3.0, -2.0), float2( 2.0, -3.0), float2(-3.0,  2.0), float2(-2.0, -3.0),
    float2(-2.0,  3.0), float2( 0.0,  4.0), float2(-4.0,  0.0), float2( 0.0, -4.0),
    float2( 4.0,  0.0), float2(-4.0, -1.0), float2(-1.0, -4.0), float2( 4.0, -1.0),
    float2( 1.0, -4.0), float2(-4.0,  1.0), float2( 4.0,  1.0), float2( 1.0,  4.0),
    float2(-1.0,  4.0), float2(-3.0, -3.0), float2( 3.0,  3.0), float2( 3.0, -3.0),
    float2(-3.0,  3.0), float2(-4.0,  2.0), float2( 2.0,  4.0), float2(-4.0, -2.0),
    float2( 4.0, -2.0), float2(-2.0,  4.0), float2( 4.0,  2.0), float2( 2.0, -4.0),
    float2(-2.0, -4.0), float2(-3.0,  4.0), float2(-3.0, -4.0), float2( 4.0, -3.0),
    float2( 3.0,  4.0), float2( 4.0,  3.0), float2( 0.0, -5.0), float2( 3.0, -4.0),
    float2( 0.0,  5.0), float2(-4.0,  3.0), float2(-4.0, -3.0), float2( 5.0,  0.0),
    float2(-5.0,  0.0), float2(-5.0, -1.0), float2( 1.0, -5.0), float2( 1.0,  5.0),
    float2( 5.0, -1.0), float2( 5.0,  1.0), float2(-5.0,  1.0), float2(-1.0, -5.0),
    float2(-1.0,  5.0), float2(-5.0,  2.0), float2( 2.0,  5.0), float2(-5.0, -2.0),
    float2(-2.0,  5.0), float2(-2.0, -5.0), float2( 5.0,  2.0), float2( 5.0, -2.0),
    float2( 2.0, -5.0), float2(-4.0,  4.0), float2(-4.0, -4.0), float2( 4.0, -4.0),
    float2( 4.0,  4.0), float2(-5.0,  3.0), float2( 3.0,  5.0), float2(-5.0, -3.0),
    float2( 3.0, -5.0), float2( 5.0,  3.0), float2(-3.0,  5.0), float2( 5.0, -3.0),
    float2(-3.0, -5.0)
};

// Crysis 3 stereographic normal + smoothness decode.
float4 DecodeStereoNormal(float3 raw)
{
    float3 nDec = raw * 2.0 - 1.0;
    float denom = 2.0 / (min(dot(nDec.xy, nDec.xy), 1.0) + 1.0);
    float2 xy = nDec.xy * denom;
    float2 zw = float2(denom - 1.0, nDec.z);
    zw = (nDec.z > 0.0) ? zw : -zw;
    return float4(xy, zw.x, zw.y);
}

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
    float2 invRes = cb0[10].zw;
    float2 halfInvRes = invRes * 0.5;

#define TAP_FETCH(i, ald, rgb)                                \
    {                                                         \
        float2 tapUV = saturate(invRes * kSpiral[i] + uv);    \
        ald = t0.SampleLevel(s4, tapUV, 0);                   \
        rgb = t1.SampleLevel(s4, tapUV, 0).xyz;               \
    }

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

#define TAP_QUAD(i0, i1, i2, i3)              \
    {                                         \
        float4 ald0, ald1, ald2, ald3;        \
        float3 rgb0, rgb1, rgb2, rgb3;        \
        TAP_FETCH(i0, ald0, rgb0);            \
        TAP_FETCH(i1, ald1, rgb1);            \
        TAP_FETCH(i2, ald2, rgb2);            \
        TAP_FETCH(i3, ald3, rgb3);            \
        TAP_ACCUM(ald0, rgb0);                \
        if (sumW < maxWeight)                 \
        {                                     \
            TAP_ACCUM(ald1, rgb1);            \
            if (sumW < maxWeight)             \
            {                                 \
                TAP_ACCUM(ald2, rgb2);        \
                if (sumW < maxWeight)         \
                    TAP_ACCUM(ald3, rgb3);    \
            }                                 \
        }                                     \
    }

    float centerDepth = t14.SampleLevel(s7, uv, 0).x;

    // Original shader loops 3x3 over normalTex+depthTex, but normal and smoothness only accumulate at (0,0).
    float4 nCenter = DecodeStereoNormal(t15.SampleLevel(s7, uv, 0).xyz);
    float smooth = pow(saturate(nCenter.w * cb0[5].w), cb0[16].w);

    float minDepth = centerDepth;
#ifdef FAST_MODE
    // 5-tap cross (4 fewer linear depth fetches per pixel at 1440p).
    minDepth = min(minDepth, t14.SampleLevel(s7, halfInvRes * float2(-1.0,  0.0) + uv, 0).x);
    minDepth = min(minDepth, t14.SampleLevel(s7, halfInvRes * float2( 1.0,  0.0) + uv, 0).x);
    minDepth = min(minDepth, t14.SampleLevel(s7, halfInvRes * float2( 0.0, -1.0) + uv, 0).x);
    minDepth = min(minDepth, t14.SampleLevel(s7, halfInvRes * float2( 0.0,  1.0) + uv, 0).x);
#else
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
#endif

    if (!(minDepth < 1.0))
    {
        PSOut zeroOut;
        zeroOut.o0 = float4(0.0, 0.0, 0.0, 0.0);
        zeroOut.o1 = float4(0.0, 0.0, 0.0, 0.0);
        zeroOut.o2 = float4(0.0, 0.0, 0.0, 0.0);
        zeroOut.o3 = float4(0.0, 0.0, 0.0, 0.0);
        return zeroOut;
    }

    float3 worldOff = viewRay * centerDepth;
    float3 viewDir = viewRay * rsqrt(dot(viewRay, viewRay));
    float3 normal = nCenter.xyz - viewDir * saturate(dot(viewDir, nCenter.xyz));
    normal *= rsqrt(dot(normal, normal));
    float vDotN = dot(viewDir, normal);
    float3 reflDir = viewDir - (vDotN + vDotN) * normal;
    reflDir *= rsqrt(dot(reflDir, reflDir));

    float maxWeight = (1.0 - smooth) * 400.0 + 10.0;
    float sharpness = max(smooth * smooth * smooth * 500.0, 1.0);
    float sharpBias = sharpness - 1.0;

    float4 sumAld = float4(0.0, 0.0, 0.0, 0.0);
    float3 sumRgb = float3(0.0, 0.0, 0.0);
    float sumW = 0.0;
    float sumRawW = 0.0;
    float tapCount = 0.0;

    // Tap 0 (center pixel) always executes; save rgb0Full.w to avoid re-sampling t1(uv) later.
    float4 aldCenter = t0.SampleLevel(s4, uv, 0);
    float4 rgbCenterFull = t1.SampleLevel(s4, uv, 0);
    float centerHitW = rgbCenterFull.w;
    TAP_ACCUM(aldCenter, rgbCenterFull.xyz);

#ifdef FAST_MODE
    // ti_SpecularGlossPow=0.5 (sqrt) puts ti_SpecularMinGloss=0.25 right at smooth=0.25!
    // Below 0.24 RayGenerationNV did not trace rays, so avoid burning taps and temporal fetches on matte surfaces.
    [branch]
    if (smooth < 0.20)
    {
        if (smooth < 0.18 && all(aldCenter == 0.0) && all(rgbCenterFull.xyz == 0.0))
        {
            PSOut matteOut;
            matteOut.o0 = float4(0.0, 0.0, 0.0, 0.0);
            matteOut.o1 = float4(0.0, 0.0, 0.0, minDepth);
            matteOut.o2 = float4(0.0, 0.0, 0.0, 0.0);
            matteOut.o3 = float4(0.0, 0.0, 0.0, minDepth);
            return matteOut;
        }
    }
    else if (smooth < 0.24)
    {
        if (sumW < maxWeight)
            TAP_QUAD(1, 2, 3, 4);
    }
#if TAP_COUNT == 45
    else if (smooth >= 0.65)
    {
        [loop]
        for (int i = 1; i < 25 && sumW < maxWeight; i += 4)
            TAP_QUAD(i, i + 1, i + 2, i + 3);
        [loop]
        for (int j = 25; j < 41 && sumW < maxWeight; j += 8)
            TAP_QUAD(j, j + 2, j + 4, j + 6);
        if (sumW < maxWeight)
        {
            float4 aldA, aldB;
            float3 rgbA, rgbB;
            TAP_FETCH(41, aldA, rgbA);
            TAP_FETCH(43, aldB, rgbB);
            TAP_ACCUM(aldA, rgbA);
            if (sumW < maxWeight)
                TAP_ACCUM(aldB, rgbB);
        }
    }
    else
    {
        if (sumW < maxWeight)
        {
            TAP_QUAD(1, 2, 3, 4);
            if (sumW < maxWeight)
                TAP_QUAD(5, 6, 7, 8);
        }
        [loop]
        for (int j = 9; j < 41 && sumW < maxWeight; j += 8)
            TAP_QUAD(j, j + 2, j + 4, j + 6);
        if (sumW < maxWeight)
        {
            float4 aldA;
            float3 rgbA;
            TAP_FETCH(41, aldA, rgbA);
            TAP_ACCUM(aldA, rgbA);
        }
    }
#else
    else if (smooth >= 0.65)
    {
        // Sharp / glossy reflections: keep entire inner 5x5 (taps 0..24) 100% dense and stride outer rings (25..108) by 2.
        [loop]
        for (int i = 1; i < 25 && sumW < maxWeight; i += 4)
            TAP_QUAD(i, i + 1, i + 2, i + 3);
        [loop]
        for (int j = 25; j < 105 && sumW < maxWeight; j += 8)
            TAP_QUAD(j, j + 2, j + 4, j + 6);
        if (sumW < maxWeight)
        {
            float4 aldA, aldB;
            float3 rgbA, rgbB;
            TAP_FETCH(105, aldA, rgbA);
            TAP_FETCH(107, aldB, rgbB);
            TAP_ACCUM(aldA, rgbA);
            if (sumW < maxWeight)
                TAP_ACCUM(aldB, rgbB);
        }
    }
    else
    {
        // Rough reflections (0.24..0.65): keep inner 3x3 (0..8) dense, stride mid-ring (9..36) by 2, outer ring (37..108) by 4 (41 vs 109 taps).
        if (sumW < maxWeight)
        {
            TAP_QUAD(1, 2, 3, 4);
            if (sumW < maxWeight)
                TAP_QUAD(5, 6, 7, 8);
        }
        [loop]
        for (int j = 9; j < 33 && sumW < maxWeight; j += 8)
            TAP_QUAD(j, j + 2, j + 4, j + 6);
        if (sumW < maxWeight)
        {
            float4 aldA, aldB;
            float3 rgbA, rgbB;
            TAP_FETCH(33, aldA, rgbA);
            TAP_FETCH(35, aldB, rgbB);
            TAP_ACCUM(aldA, rgbA);
            if (sumW < maxWeight)
                TAP_ACCUM(aldB, rgbB);
        }
        [loop]
        for (int k = 37; k < 101 && sumW < maxWeight; k += 16)
            TAP_QUAD(k, k + 4, k + 8, k + 12);
        if (sumW < maxWeight)
        {
            float4 aldA, aldB;
            float3 rgbA, rgbB;
            TAP_FETCH(101, aldA, rgbA);
            TAP_FETCH(105, aldB, rgbB);
            TAP_ACCUM(aldA, rgbA);
            if (sumW < maxWeight)
                TAP_ACCUM(aldB, rgbB);
        }
    }
#endif
#else
    // Taps 1..(TAP_COUNT-1) = exact multiple of 4 quads (8 texture fetches in flight per iteration, exact accumulation order).
    [loop]
    for (int i = 1; i < TAP_COUNT && sumW < maxWeight; i += 4)
        TAP_QUAD(i, i + 1, i + 2, i + 3);
#endif

    float4 filtAld = (sumW != 0.0) ? (sumAld / sumW) : sumAld;
    float3 filtRgb = (sumW != 0.0) ? (sumRgb / sumW) : sumRgb;
    float avgRawW = sumRawW / tapCount;

    float3 smoothRamps = saturate((smooth + float3(-0.8, -0.97, -0.9)) * float3(5.0, kBlendARamp, 10.0));
    float wFactor = pow(saturate(avgRawW), 0.25) * (1.0 / rsqrt(smoothRamps.x)) * saturate((avgRawW - 0.6) * 2.5);
    float effHitW = mad(wFactor, centerHitW - 1.0, 1.0);
    float virtDepth = minDepth / effHitW;

    float4 reprojPos = float4(uv.x, uv.y, 1.0, 1.0 / virtDepth);
    float2 prevUV = float2(dot(cb0[11], reprojPos), dot(cb0[12], reprojPos)) / dot(cb0[13], reprojPos);

    float4 velSample = t17.SampleLevel(s4, uv, 0);
    bool hasVel = (velSample.w != 0.0);
    float2 vOff = velSample.xy + kVelocityBias;
    float2 vDbl = vOff + vOff;
    float2 vSign = float2((vOff.x > 0.0 ? 1.0 : 0.0) - (vOff.x < 0.0 ? 1.0 : 0.0),
                          (vOff.y > 0.0 ? 1.0 : 0.0) - (vOff.y < 0.0 ? 1.0 : 0.0));
    float2 velUV = mad(vDbl * vDbl, vSign, uv);
    prevUV = hasVel ? velUV : prevUV;

    float camDist = sqrt(dot(worldOff, worldOff));
    float invRawPow = pow(saturate(1.0 - avgRawW), 0.35);
    float baseAlpha = cb0[17].z * 0.15 + cb0[17].w;
    float a0 = invRawPow * baseAlpha;
    float motionAlpha = min(length(prevUV - uv) * 32.0, 1.0);
    float blendA0 = smoothRamps.y * 0.5;

    float a1 = min(max(blendA0, mad(motionAlpha, mad(-baseAlpha, invRawPow, 1.0), a0)), 1.0);
    float distMix1 = saturate(camDist * 0.125 - 0.5);
    float alpha = mad(distMix1, a0 - a1, a1);

    float smoothPow = pow(smooth, 0.85);
    float prevVelW = t17.SampleLevel(s4, prevUV, 0).w;
    bool velMismatch = ((prevVelW != 0.0) != hasVel);
    alpha = velMismatch ? mad(alpha, smoothPow, 1.0) : (alpha * smoothPow);
    alpha += cb0[17].z * 0.1;

    // Check cheap depth rejection + OOB BEFORE normal-discontinuity and prevAld/prevRgb fetches.
    float prevDepth = t19.SampleLevel(s7, prevUV, 0).x;
    if (abs(centerDepth / prevDepth - 1.0) > 0.1)
        alpha = 1.0;

    bool oob = (prevUV.x < 0.0 || prevUV.y < 0.0 || prevUV.x > 1.0 || prevUV.y > 1.0);
    alpha = saturate(alpha + (oob ? 0.5 : 0.0));

    [branch]
    if (alpha < 1.0)
    {
        [unroll]
        for (int ny = 0; ny <= 1; ny++)
        {
            float2 off = float2(0.0, invRes.y * (float)ny);
            float3 nPrev = DecodeStereoNormal(t31.SampleLevel(s4, prevUV + off, 0).xyz).xyz;
            float3 nCur  = DecodeStereoNormal(t15.SampleLevel(s4, uv + off, 0).xyz).xyz;
            if (dot(nPrev, nCur) < 0.98)
                alpha = 1.0;
        }
    }

    float nearBoost = abs(vDotN) * smoothRamps.z;
    alpha = mad(nearBoost, 1.0 - alpha, alpha);

    float4 curRgb4 = float4(filtRgb, virtDepth);
    float4 outAld;
    float4 outRgb;
    [branch]
    if (alpha >= 1.0)
    {
        outAld = clamp(filtAld, -100.0, 100.0);
        outRgb = clamp(curRgb4, -100.0, 100.0);
    }
    else
    {
        float4 prevRgb = t3.SampleLevel(s4, prevUV, 0);
        float4 prevAld = t2.SampleLevel(s4, prevUV, 0);
        outAld = clamp(mad(alpha, filtAld - prevAld, prevAld), -100.0, 100.0);
        outRgb = clamp(mad(alpha, curRgb4 - prevRgb, prevRgb), -100.0, 100.0);
    }

    PSOut res;
    res.o0 = outAld;
    res.o1 = outRgb;
    res.o2 = outAld;
    res.o3 = outRgb;
    return res;
}
