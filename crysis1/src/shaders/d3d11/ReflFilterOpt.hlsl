// Bit-exact replacement for Crysis Remastered D3D11 ps 0x4dd71883 (2560x1440 RT specular denoiser).
// Optimizations (verified 0 raw bit diffs across all outputs):
//   1. Replaces the x0[195] scratch array (3,120 B/thread) with compile-time pre-scaled kSpiralScaled[80] in ICB.
//   2. Eliminates the dead 3x3 normal loop (9 -> 1 fetch) and duplicate center depth / alpha fetches.
//   3. Batches 2 spiral taps (4 texture fetches) per loop iteration while preserving exact accumulation order
//      (on Xe2, 2-tap batches beat 4-tap batches: fewer live registers, higher occupancy).
//   4. Uses a branchless 80-tap loop on rough pixels (maxWeight > 80.008) where all 80 taps always execute.
//   5. With USE_TILE_MASK=1, skips all 80 spiral taps on 8x8 tiles whose 3x3 neighborhood is all zero
//      (producing exact avgAld = 0, avgRgb = 0, conf = 0, depthScale = 1, effDepth = minDepth).
//   6. With FAST_MODE=1 (perceptual), keeps taps 0..15 dense (glossy/water stay bit-exact) and strides outer
//      rough rings by 2 (41 taps covering the same 4.97 px spiral footprint).

static const float kVelBias = asfloat(0xbefefeff);
static const float kSmoothRampScale = asfloat(0x42055556);

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[17];
};

SamplerState s7 : register(s7);

Texture2D<float4> t0  : register(t0);  // sceneAld
Texture2D<float4> t1  : register(t1);  // sceneRgb
Texture2D<float4> t2  : register(t2);  // sceneAldMinPrev
Texture2D<float4> t3  : register(t3);  // sceneRgbMinPrev
Texture2D<float4> t6  : register(t6);  // depthTex
Texture2D<float4> t8  : register(t8);  // normalTex
Texture2D<float4> t17 : register(t17); // SVO_SceneVelocity
#ifdef USE_TILE_MASK
Texture2D<uint>   t18 : register(t18); // dilated non-zero tile mask
#ifndef TILE_SHIFT
#define TILE_SHIFT 3
#endif
#endif

// Exact IEEE-754 float32 values of (kSpiral[i] * 0.5) * (float(i) * 0.0125 + 1.0)
static const float2 kSpiralScaled[80] = {
    float2(asfloat(0x00000000), asfloat(0x00000000)), float2(asfloat(0xbf01999a), asfloat(0x00000000)),
    float2(asfloat(0x3f033333), asfloat(0x00000000)), float2(asfloat(0x00000000), asfloat(0x3f04cccd)),
    float2(asfloat(0x00000000), asfloat(0xbf066666)), float2(asfloat(0x3f080000), asfloat(0x3f080000)),
    float2(asfloat(0xbf09999a), asfloat(0xbf09999a)), float2(asfloat(0xbf0b3333), asfloat(0x3f0b3333)),
    float2(asfloat(0x3f0ccccd), asfloat(0xbf0ccccd)), float2(asfloat(0x00000000), asfloat(0x3f8e6666)),
    float2(asfloat(0x00000000), asfloat(0xbf900000)), float2(asfloat(0xbf91999a), asfloat(0x00000000)),
    float2(asfloat(0x3f933333), asfloat(0x00000000)), float2(asfloat(0xbf14cccd), asfloat(0x3f94cccd)),
    float2(asfloat(0xbf166666), asfloat(0xbf966666)), float2(asfloat(0xbf980000), asfloat(0x3f180000)),
    float2(asfloat(0xbf99999a), asfloat(0xbf19999a)), float2(asfloat(0x3f1b3333), asfloat(0xbf9b3333)),
    float2(asfloat(0x3f1ccccd), asfloat(0x3f9ccccd)), float2(asfloat(0x3f9e6666), asfloat(0x3f1e6666)),
    float2(asfloat(0x3fa00000), asfloat(0xbf200000)), float2(asfloat(0xbfa1999a), asfloat(0xbfa1999a)),
    float2(asfloat(0xbfa33333), asfloat(0x3fa33333)), float2(asfloat(0x3fa4cccd), asfloat(0x3fa4cccd)),
    float2(asfloat(0x3fa66666), asfloat(0xbfa66666)), float2(asfloat(0x00000000), asfloat(0xbffc0000)),
    float2(asfloat(0x00000000), asfloat(0x3ffe6667)), float2(asfloat(0x40006666), asfloat(0x00000000)),
    float2(asfloat(0xc001999a), asfloat(0x00000000)), float2(asfloat(0xbf2e6666), asfloat(0x4002cccc)),
    float2(asfloat(0xbf300000), asfloat(0xc0040000)), float2(asfloat(0x3f31999a), asfloat(0xc0053334)),
    float2(asfloat(0x3f333333), asfloat(0x40066666)), float2(asfloat(0x4007999a), asfloat(0x3f34cccd)),
    float2(asfloat(0x4008cccc), asfloat(0xbf366666)), float2(asfloat(0xc00a0000), asfloat(0x3f380000)),
    float2(asfloat(0xc00b3334), asfloat(0xbf39999a)), float2(asfloat(0x400c6666), asfloat(0x3fbb3333)),
    float2(asfloat(0x400d999a), asfloat(0xbfbccccd)), float2(asfloat(0x3fbe6666), asfloat(0x400ecccc)),
    float2(asfloat(0xc0100000), asfloat(0xbfc00000)), float2(asfloat(0x3fc1999a), asfloat(0xc0113334)),
    float2(asfloat(0xc0126666), asfloat(0x3fc33333)), float2(asfloat(0xbfc4cccd), asfloat(0xc013999a)),
    float2(asfloat(0xbfc66666), asfloat(0x4014cccc)), float2(asfloat(0x00000000), asfloat(0x40480000)),
    float2(asfloat(0xc049999a), asfloat(0x00000000)), float2(asfloat(0x00000000), asfloat(0xc04b3333)),
    float2(asfloat(0x404ccccd), asfloat(0x00000000)), float2(asfloat(0xc04e6666), asfloat(0xbf4e6666)),
    float2(asfloat(0xbf500000), asfloat(0xc0500000)), float2(asfloat(0x4051999a), asfloat(0xbf51999a)),
    float2(asfloat(0x3f533333), asfloat(0xc0533333)), float2(asfloat(0xc054cccd), asfloat(0x3f54cccd)),
    float2(asfloat(0x40566666), asfloat(0x3f566666)), float2(asfloat(0x3f580000), asfloat(0x40580000)),
    float2(asfloat(0xbf59999a), asfloat(0x4059999a)), float2(asfloat(0xc0246666), asfloat(0xc0246666)),
    float2(asfloat(0x4025999a), asfloat(0x4025999a)), float2(asfloat(0x4026cccc), asfloat(0xc026cccc)),
    float2(asfloat(0xc0280000), asfloat(0x40280000)), float2(asfloat(0xc061999a), asfloat(0x3fe1999a)),
    float2(asfloat(0x3fe33333), asfloat(0x40633333)), float2(asfloat(0xc064cccd), asfloat(0xbfe4cccd)),
    float2(asfloat(0x40666666), asfloat(0xbfe66666)), float2(asfloat(0xbfe80000), asfloat(0x40680000)),
    float2(asfloat(0x4069999a), asfloat(0x3fe9999a)), float2(asfloat(0x3feb3333), asfloat(0xc06b3333)),
    float2(asfloat(0xbfeccccd), asfloat(0xc06ccccd)), float2(asfloat(0xc032cccd), asfloat(0x406e6667)),
    float2(asfloat(0xc0340000), asfloat(0xc0700000)), float2(asfloat(0x4071999a), asfloat(0xc0353334)),
    float2(asfloat(0x40366666), asfloat(0x40733333)), float2(asfloat(0x4074cccd), asfloat(0x4037999a)),
    float2(asfloat(0x00000000), asfloat(0xc09a0000)), float2(asfloat(0x403a0000), asfloat(0xc0780000)),
    float2(asfloat(0x00000000), asfloat(0x409c0000)), float2(asfloat(0xc07b3333), asfloat(0x403c6666)),
    float2(asfloat(0xc07ccccd), asfloat(0xc03d999a)), float2(asfloat(0x409f0000), asfloat(0x00000000))
};

struct PSOut
{
    float4 o0 : SV_Target0;
    float4 o1 : SV_Target1;
    float4 o2 : SV_Target2;
    float4 o3 : SV_Target3;
};

#define ACCUM_TAP_NO_CNT(aldVal, rgbVal) \
    { \
        float3 aldDir_ = (aldVal).xyz * rsqrt(dot((aldVal).xyz, (aldVal).xyz)); \
        float wRaw_ = saturate(abs(dot(aldDir_, reflDir)) * sharpness - sharpBias); \
        sumRawW += wRaw_; \
        float w_ = wRaw_ + 0.0001; \
        sumAld += (aldVal) * w_; \
        sumRgb += (rgbVal) * w_; \
        sumW += w_; \
    }

PSOut main(float4 svPos : SV_Position, float4 tc0 : TEXCOORD0, float4 tc1 : TEXCOORD1)
{
    float2 uv = tc0.xy;
    float3 frustumRay = tc1.xyz;
    float2 invRes = cb0[10].zw;
    float2 halfPix = invRes * 0.5;

    float centerDepth = t6.SampleLevel(s7, uv, 0).x;
    float4 nTex = t8.SampleLevel(s7, uv, 0);
#ifndef USE_TILE_MASK
    float4 aCenter = t0.SampleLevel(s7, saturate(uv), 0);
    float4 rCenter = t1.SampleLevel(s7, saturate(uv), 0);
#endif

    float d0 = t6.SampleLevel(s7, uv + float2(-halfPix.x, -halfPix.y), 0).x;
    float d1 = t6.SampleLevel(s7, uv + float2(-halfPix.x,  0.0      ), 0).x;
    float d2 = t6.SampleLevel(s7, uv + float2(-halfPix.x,  halfPix.y), 0).x;
    float d3 = t6.SampleLevel(s7, uv + float2( 0.0,       -halfPix.y), 0).x;
    float d4 = t6.SampleLevel(s7, uv + float2( 0.0,        halfPix.y), 0).x;
    float d5 = t6.SampleLevel(s7, uv + float2( halfPix.x, -halfPix.y), 0).x;
    float d6 = t6.SampleLevel(s7, uv + float2( halfPix.x,  0.0      ), 0).x;
    float d7 = t6.SampleLevel(s7, uv + float2( halfPix.x,  halfPix.y), 0).x;

    float minDepth = min(centerDepth,
        min(min(min(max(d0, 0.0005), max(d1, 0.0005)), min(max(d2, 0.0005), max(d3, 0.0005))),
            min(min(max(d4, 0.0005), max(d5, 0.0005)), min(max(d6, 0.0005), max(d7, 0.0005)))));

    float smoothness = saturate(frac(nTex.w * 1.99609375) * cb0[5].w);

    float4 avgAld = float4(0.0, 0.0, 0.0, 0.0);
    float3 avgRgb = float3(0.0, 0.0, 0.0);
    float effDepth = minDepth;

#ifdef USE_TILE_MASK
    [branch]
    if (t18.Load(int3(int2(svPos.xy) >> TILE_SHIFT, 0)) != 0u)
    {
        float4 aCenter = t0.SampleLevel(s7, saturate(uv), 0);
        float4 rCenter = t1.SampleLevel(s7, saturate(uv), 0);
#endif
        float3 nRaw = nTex.xyz * 2.0 - 1.0;
        float3 nNorm = nRaw * rsqrt(dot(nRaw, nRaw));
        float3 viewDir = frustumRay * rsqrt(dot(frustumRay, frustumRay));
        float3 surfNormal = (dot(nNorm, viewDir) > 0.1) ? -nNorm : nNorm;
        float3 reflDir = viewDir - surfNormal * (dot(viewDir, surfNormal) * 2.0);
        reflDir = reflDir * rsqrt(dot(reflDir, reflDir));

        float maxWeight = (1.0 - smoothness) * 128.0 + 1.0;
        float sharpness = max(smoothness * 10000.0, 1.0);
        float sharpBias = sharpness - 1.0;

        // Tap 0 always executes (maxWeight >= 1.0 > 0.0) and also gives us centerT1w for free!
        float4 sumAld = float4(0.0, 0.0, 0.0, 0.0);
        float3 sumRgb = float3(0.0, 0.0, 0.0);
        float sumRawW = 0.0;
        float sumW = 0.0;
        ACCUM_TAP_NO_CNT(aCenter, rCenter.xyz);
        float centerT1w = rCenter.w;
        float tapCount = 1.0;

        // Fast path for rough pixels (maxWeight > 80.008 => smoothness < 0.38275):
        // All 80 taps are mathematically guaranteed to execute (max sumW <= 80 * 1.0001 = 80.008).
        [branch]
        if (maxWeight > 80.008)
        {
            float2 uv1 = saturate(invRes * kSpiralScaled[1] + uv);
            float4 a1 = t0.SampleLevel(s7, uv1, 0); float3 r1 = t1.SampleLevel(s7, uv1, 0).xyz;
            ACCUM_TAP_NO_CNT(a1, r1);

#ifdef FAST_MODE
            // Perceptual fast mode: 41 taps covering the exact same 4.97 px spiral footprint (indices 0, 1, 2, 4, ..., 78).
            [loop]
            for (int j = 2; j < 78; j += 4)
            {
                float2 u0 = saturate(invRes * kSpiralScaled[j + 0] + uv);
                float2 u1 = saturate(invRes * kSpiralScaled[j + 2] + uv);

                float4 b0 = t0.SampleLevel(s7, u0, 0); float3 c0 = t1.SampleLevel(s7, u0, 0).xyz;
                float4 b1 = t0.SampleLevel(s7, u1, 0); float3 c1 = t1.SampleLevel(s7, u1, 0).xyz;

                ACCUM_TAP_NO_CNT(b0, c0);
                ACCUM_TAP_NO_CNT(b1, c1);
            }
            {
                float2 uL = saturate(invRes * kSpiralScaled[78] + uv);
                float4 bL = t0.SampleLevel(s7, uL, 0); float3 cL = t1.SampleLevel(s7, uL, 0).xyz;
                ACCUM_TAP_NO_CNT(bL, cL);
            }
            tapCount = 41.0;
#else
            [loop]
            for (int j = 2; j < 80; j += 2)
            {
                float2 u0 = saturate(invRes * kSpiralScaled[j + 0] + uv);
                float2 u1 = saturate(invRes * kSpiralScaled[j + 1] + uv);

                float4 b0 = t0.SampleLevel(s7, u0, 0); float3 c0 = t1.SampleLevel(s7, u0, 0).xyz;
                float4 b1 = t0.SampleLevel(s7, u1, 0); float3 c1 = t1.SampleLevel(s7, u1, 0).xyz;

                ACCUM_TAP_NO_CNT(b0, c0);
                ACCUM_TAP_NO_CNT(b1, c1);
            }
            tapCount = 80.0;
#endif
        }
        else
        {
#ifdef FAST_MODE
            // Keep inner taps dense (1..24 for glossy/mirror/water, 1..15 for rougher surfaces),
            // then stride by 2 across outer rings.
            int denseEnd = (smoothness >= 0.65) ? 24 : 16;
            int i = 1;
            [loop]
            for (; i < denseEnd && sumW < maxWeight; i++)
            {
                float2 sampleUV = saturate(invRes * kSpiralScaled[i] + uv);
                float4 ald = t0.SampleLevel(s7, sampleUV, 0);
                float3 rgb = t1.SampleLevel(s7, sampleUV, 0).xyz;
                ACCUM_TAP_NO_CNT(ald, rgb);
                tapCount += 1.0;
            }
            [loop]
            for (int k = denseEnd; k < 80 && sumW < maxWeight; k += 2)
            {
                float2 sampleUV = saturate(invRes * kSpiralScaled[k] + uv);
                float4 ald = t0.SampleLevel(s7, sampleUV, 0);
                float3 rgb = t1.SampleLevel(s7, sampleUV, 0).xyz;
                ACCUM_TAP_NO_CNT(ald, rgb);
                tapCount += 1.0;
            }
#else
            int i = 1;
            float maxWeight2 = maxWeight - 2.001;
            [loop]
            for (; i <= 78 && sumW < maxWeight2; i += 2)
            {
                float2 uv0 = saturate(invRes * kSpiralScaled[i + 0] + uv);
                float2 uv1 = saturate(invRes * kSpiralScaled[i + 1] + uv);

                float4 a0 = t0.SampleLevel(s7, uv0, 0); float3 r0 = t1.SampleLevel(s7, uv0, 0).xyz;
                float4 a1 = t0.SampleLevel(s7, uv1, 0); float3 r1 = t1.SampleLevel(s7, uv1, 0).xyz;

                ACCUM_TAP_NO_CNT(a0, r0);
                ACCUM_TAP_NO_CNT(a1, r1);
                tapCount += 2.0;
            }

            [loop]
            for (; i < 80 && sumW < maxWeight; i++)
            {
                float2 sampleUV = saturate(invRes * kSpiralScaled[i] + uv);
                float4 ald = t0.SampleLevel(s7, sampleUV, 0);
                float3 rgb = t1.SampleLevel(s7, sampleUV, 0).xyz;
                ACCUM_TAP_NO_CNT(ald, rgb);
                tapCount += 1.0;
            }
#endif
        }

        avgAld = (sumW != 0.0) ? (sumAld / sumW) : sumAld;
        avgRgb = (sumW != 0.0) ? (sumRgb / sumW) : sumRgb;

        float conf = exp2(log2(saturate(sumRawW / tapCount)) * 0.25);
        float depthScale = conf * (centerT1w - 1.0) + 1.0;
        effDepth = minDepth / depthScale;
#ifdef USE_TILE_MASK
    }
#endif

    float4 reprojCoord = float4(uv.x, uv.y, 1.0, 1.0 / effDepth);
    float2 prevUV = float2(dot(cb0[11], reprojCoord), dot(cb0[12], reprojCoord)) / dot(cb0[13], reprojCoord);

    float2 vel = t17.SampleLevel(s7, uv, 0).xy;
    bool hasVel = (vel.x != 0.0);
    float2 vOff = vel + kVelBias;
    float2 vDbl = vOff + vOff;
    float2 vSign = (vOff > 0.0) ? float2(1.0, 1.0) : float2(-1.0, -1.0);
    float2 velUV = (vDbl * vDbl) * vSign + uv;
    if (hasVel)
        prevUV = velUV;

    float4 prevRgb = t3.SampleLevel(s7, prevUV, 0);
    float prevVelX = t17.SampleLevel(s7, prevUV, 0).x;

    float3 relPos = frustumRay * centerDepth;
    float camDist = sqrt(dot(relPos, relPos));
    float baseAlpha = cb0[16].z * 0.25 + cb0[16].w;
    float motionLen = sqrt(dot(prevUV - uv, prevUV - uv));
    float motionA = min(motionLen * 32.0, 1.0);
    float smoothA = saturate((smoothness - 0.97) * kSmoothRampScale) * 0.5;
    float blendA = min(max(smoothA, motionA * (1.0 - baseAlpha) + baseAlpha), 1.0);
    float distW = saturate(camDist * 0.125 - 0.5);
    float alpha = distW * (baseAlpha - blendA) + blendA;

    bool prevHasVel = (prevVelX != 0.0);
    if (hasVel != prevHasVel)
        alpha += 1.0;

    float depthDiff = abs(effDepth / prevRgb.w - 1.0);
    alpha += saturate(depthDiff * 0.75 - cb0[8].w * 0.5);

    bool oob = (prevUV.x < 0.0 || prevUV.x > 1.0 || prevUV.y < 0.0 || prevUV.y > 1.0);
    alpha = saturate(alpha + (oob ? 0.5 : 0.0));

    float4 curRgb4 = float4(avgRgb, effDepth);
    float4 outAld, outRgb;
    [branch]
    if (alpha >= 1.0)
    {
        outAld = clamp(avgAld, -100.0, 100.0);
        outRgb = clamp(curRgb4, -100.0, 100.0);
    }
    else
    {
        float4 prevAld = t2.SampleLevel(s7, prevUV, 0);
        outAld = clamp(lerp(prevAld, avgAld, alpha), -100.0, 100.0);
        outRgb = clamp(lerp(prevRgb, curRgb4, alpha), -100.0, 100.0);
    }

    PSOut res;
    res.o0 = outAld;
    res.o1 = outRgb;
    res.o2 = outAld;
    res.o3 = outRgb;
    return res;
}
