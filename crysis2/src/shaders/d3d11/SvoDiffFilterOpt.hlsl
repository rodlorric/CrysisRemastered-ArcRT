// Bit-exact (and optional FAST_MODE) SLM compute replacement for Crysis 2 Remastered D3D11 ps 0x494f0675
// (848x480 SVO diffuse 17x17 bilateral + temporal filter).
// Optimizations:
//   1. PrepPS eliminates the dead 3x3 normal loop (9 -> 1 t8 fetch) while preserving exact VS interpolants.
//   2. FilterCS caches the 32x32 input neighborhood in 32 KB unpacked float4 SLM (zero unpack ALU, ~72x fewer
//      sampler ops than the original pixel shader), using 16x8 threads x 2 vertical pixels = 16x16 output tile.
//   3. Flat-depth fast path (a0.w == dMax0 && a1.w == dMax1) skips the duplicate Max filter pass on flat/sky pixels.
//   4. With FAST_MODE=1, runs a 16x16 workgroup (1 pixel/thread) with a 9x9 stride-2 kernel (81 vs 289 taps) over
//      the same 17x17 radius.

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[9]; // [2]=SVO_ScreenSize, [3..5]=SVO_ReprojectionMatrix, [8]=SVO_TargetResScale
};

SamplerState s7 : register(s7); // SVO_LINEAR_SS
SamplerState s8 : register(s8); // SVO_POINT_SS

Texture2D<float4> t0  : register(t0);  // sceneAld
Texture2D<float4> t1  : register(t1);  // sceneRgb (w = depth)
Texture2D<float4> t2  : register(t2);  // sceneAldMinPrev
Texture2D<float4> t3  : register(t3);  // sceneRgbMinPrev
Texture2D<float4> t4  : register(t4);  // sceneAldMaxPrev
Texture2D<float4> t5  : register(t5);  // sceneRgbMaxPrev
Texture2D<float4> t6  : register(t6);  // depthTex
Texture2D<float4> t8  : register(t8);  // normalTex
Texture2D<float4> t10 : register(t10); // SVO_SceneVelocity
Texture2D<float4> t20 : register(t20); // prepA (uv.xy, kWidth, depthMin)
Texture2D<float>  t21 : register(t21); // prepB (depthMax)

// Exact IEEE-754 constants from the original shader (preserved bit-for-bit for parity).
static const float kVelocityBias   = asfloat(0xbefefeffu); // -127/255: CryEngine screen-space velocity decode bias
static const float kNearDepthRamp  = asfloat(0x42ca052cu); // 101.01 (1/0.0099): remaps depth [0.0001, 0.01] to [0, 1]
static const float kMotionResetEps = asfloat(0x38000000u); // 1/32768: motion threshold for near-plane history reset

struct PrepOut
{
    float4 a : SV_Target0;
    float  b : SV_Target1;
};

PrepOut PrepPS(float4 svPos : SV_Position, float4 tc0 : TEXCOORD0, float4 tc1 : TEXCOORD1)
{
    float2 uv = tc0.xy;
    float2 halfTexel = cb0[2].zw * 0.5;
    float centerDepth = t6.SampleLevel(s7, uv, 0).x;

    float3 nRaw = t8.SampleLevel(s7, uv, 0).xyz * 2.0 - 1.0;
    float3 normal = nRaw * rsqrt(dot(nRaw, nRaw));

    float d00 = t6.SampleLevel(s7, uv + halfTexel * float2(-1.0, -1.0), 0).x;
    float d01 = t6.SampleLevel(s7, uv + halfTexel * float2(-1.0,  0.0), 0).x;
    float d02 = t6.SampleLevel(s7, uv + halfTexel * float2(-1.0,  1.0), 0).x;
    float d10 = t6.SampleLevel(s7, uv + halfTexel * float2( 0.0, -1.0), 0).x;
    float d12 = t6.SampleLevel(s7, uv + halfTexel * float2( 0.0,  1.0), 0).x;
    float d20 = t6.SampleLevel(s7, uv + halfTexel * float2( 1.0, -1.0), 0).x;
    float d21 = t6.SampleLevel(s7, uv + halfTexel * float2( 1.0,  0.0), 0).x;
    float d22 = t6.SampleLevel(s7, uv + halfTexel * float2( 1.0,  1.0), 0).x;

    float depthMin = min(centerDepth, min(min(min(d00, d01), min(d02, d10)), min(d12, min(d20, min(d21, d22)))));
    float depthMax = max(centerDepth, max(max(max(d00, d01), max(d02, d10)), max(d12, max(d20, max(d21, d22)))));

    float3 viewDir = tc1.xyz * rsqrt(dot(tc1.xyz, tc1.xyz));
    float kWidth = saturate(1.0 - dot(viewDir, -normal)) * 0.03 + 0.12;

    PrepOut o;
    o.a = float4(uv, kWidth, depthMin);
    o.b = depthMax;
    return o;
}

#ifdef COMPILE_CS
RWTexture2D<float4> u0 : register(u0);
RWTexture2D<float4> u1 : register(u1);
RWTexture2D<float4> u2 : register(u2);
RWTexture2D<float4> u3 : register(u3);

#define RADIUS 8
#define TAPS 17
#define GROUP_X 16
#ifdef FAST_MODE
#define GROUP_Y 16
#else
#define GROUP_Y 8
#endif
#define TILE_X 16
#define TILE_Y 16
#define CELLS_X 32
#define CELLS_Y 32

groupshared float4 gAld[CELLS_X * CELLS_Y]; // 16 KB
groupshared float4 gRgb[CELLS_X * CELLS_Y]; // 16 KB (32 KB total, 0 unpack ALU)

void FinishPixel(int2 pixel, float2 uv, float depthMin, float depthMax,
                 float4 sumAldMin, float3 sumRgbMin, float sumWMin,
                 float4 sumAldMax, float3 sumRgbMax, float sumWMax)
{
    float4 aldMin = (sumWMin != 0.0) ? (sumAldMin / sumWMin) : sumAldMin;
    float3 rgbMin = (sumWMin != 0.0) ? (sumRgbMin / sumWMin) : sumRgbMin;
    float4 aldMax = (sumWMax != 0.0) ? (sumAldMax / sumWMax) : sumAldMax;
    float3 rgbMax = (sumWMax != 0.0) ? (sumRgbMax / sumWMax) : sumRgbMax;

    float2 invDepths = 1.0 / float2(depthMin, depthMax);
    float4 pMin = float4(uv.x, uv.y, 1.0, invDepths.x);
    float2 reprojMin = float2(dot(cb0[3], pMin), dot(cb0[4], pMin)) / dot(cb0[5], pMin);

    float2 vel = t10.SampleLevel(s7, uv, 0).xy;
    bool hasVel = (vel.x != 0.0);
    float2 vOff = vel + kVelocityBias;
    float2 vDbl = vOff + vOff;
    float2 vSign = float2((vOff.x > 0.0 ? 1.0 : 0.0) - (vOff.x < 0.0 ? 1.0 : 0.0),
                          (vOff.y > 0.0 ? 1.0 : 0.0) - (vOff.y < 0.0 ? 1.0 : 0.0));
    float2 velUV = mad(vDbl * vDbl, vSign, uv);

    float2 prevUvMin = hasVel ? velUV : reprojMin;
    float4 pMax = float4(uv.x, uv.y, 1.0, invDepths.y);
    float2 reprojMax = float2(dot(cb0[3], pMax), dot(cb0[4], pMax)) / dot(cb0[5], pMax);
    float2 prevUvMax = hasVel ? velUV : reprojMax;

    float4 prevRgbMin = t3.SampleLevel(s7, prevUvMin, 0);
    float4 prevRgbMax = t5.SampleLevel(s7, prevUvMax, 0);
    float baseAlpha = cb0[8].z * 0.25 + cb0[8].w;

    bool prevHasVelMin = (t10.SampleLevel(s7, prevUvMin, 0).x != 0.0);
    float alphaMin = (hasVel != prevHasVelMin) ? (baseAlpha + 1.0) : baseAlpha;
    float relDiffMin = depthMin / prevRgbMin.w - 1.0;
    alphaMin += min(abs(relDiffMin) * 0.75, 1.0);
    bool oobMin = (prevUvMin.x < 0.0 || prevUvMin.y < 0.0 || prevUvMin.x > 1.0 || prevUvMin.y > 1.0);
    alphaMin = saturate(alphaMin + (oobMin ? 0.5 : 0.0));

    bool prevHasVelMax = (t10.SampleLevel(s7, prevUvMax, 0).x != 0.0);
    float alphaMax = (hasVel != prevHasVelMax) ? (baseAlpha + 1.0) : baseAlpha;
    float relDiffMax = depthMax / prevRgbMax.w - 1.0;
    alphaMax += min(abs(relDiffMax) * 0.75, 1.0);
    bool oobMax = (prevUvMax.x < 0.0 || prevUvMax.y < 0.0 || prevUvMax.x > 1.0 || prevUvMax.y > 1.0);
    alphaMax = saturate(alphaMax + (oobMax ? 0.5 : 0.0));

    // C2R near-depth temporal boost (lines 233-272 of ps 0x494f0675)
    float centerScale = 1.0 - length(uv - 0.5);
    centerScale = centerScale * centerScale * 10.0;
    float2 motionMin = (prevUvMin - uv) * centerScale;
    float2 motionMax = (prevUvMax - uv) * centerScale;

    float2 nearS = saturate((float2(depthMin, depthMax) - 0.0001) * kNearDepthRamp);
    float2 nearSmooth = 1.0 - (nearS * nearS) * (3.0 - 2.0 * nearS);

    if (depthMin < 0.01 && length(motionMin) > kMotionResetEps)
    {
        float w = nearSmooth.x * min(sqrt(abs(relDiffMin)) * 3.75, 1.0);
        float target = min(alphaMin * 6.5, 1.0);
        alphaMin = mad(w, target - alphaMin, alphaMin);
    }
    if (depthMax < 0.01 && length(motionMax) > kMotionResetEps)
    {
        float w = nearSmooth.y * min(sqrt(abs(relDiffMax)) * 3.75, 1.0);
        float target = min(alphaMax * 6.5, 1.0);
        alphaMax = mad(w, target - alphaMax, alphaMax);
    }

    float4 prevAldMin = t2.SampleLevel(s7, prevUvMin, 0);
    float4 prevAldMax = t4.SampleLevel(s7, prevUvMax, 0);

    u0[pixel] = clamp(mad(alphaMin, aldMin - prevAldMin, prevAldMin), -100.0, 100.0);
    u1[pixel] = clamp(mad(alphaMin, float4(rgbMin, depthMin) - prevRgbMin, prevRgbMin), -100.0, 100.0);
    u2[pixel] = clamp(mad(alphaMax, aldMax - prevAldMax, prevAldMax), -100.0, 100.0);
    u3[pixel] = clamp(mad(alphaMax, float4(rgbMax, depthMax) - prevRgbMax, prevRgbMax), -100.0, 100.0);
}

[numthreads(GROUP_X, GROUP_Y, 1)]
void FilterCS(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    uint width, height;
    t21.GetDimensions(width, height);
    int2 size = int2(width, height);
    int2 tileOrigin = int2(group.xy) * int2(TILE_X, TILE_Y);

    int2 refPixel = min(tileOrigin, size - 1);
    float2 refUv = t20.Load(int3(refPixel, 0)).xy;

#ifdef FAST_MODE
    // Perceptual fast mode: 256 threads load 1024 cells (4 cells/thread), then run a 9x9 stride-2 bilateral
    // kernel (81 taps vs 289) over the exact same 17x17 ([-8..+8]) radius.
    [unroll]
    for (uint k = 0; k < 4; k++)
    {
        uint c = gidx + k * 256u;
        int2 offset = tileOrigin - RADIUS + int2(c & 31u, c >> 5) - refPixel;
        float2 tapUv = saturate(cb0[2].zw * float2(offset) + refUv);
        gAld[c] = t0.SampleLevel(s8, tapUv, 0);
        gRgb[c] = t1.SampleLevel(s8, tapUv, 0);
    }

    GroupMemoryBarrierWithGroupSync();

    int2 pix = tileOrigin + int2(thread.xy);
    if (pix.x >= size.x || pix.y >= size.y)
        return;

    float4 a = t20.Load(int3(pix, 0));
    float dMax = t21.Load(int3(pix, 0));
    float kw4 = a.z * 4.0;

    float4 sAldMin = 0;
    float3 sRgbMin = 0;
    float  sWMin   = 0;

    [branch]
    if (a.w == dMax)
    {
        float inv4 = 4.0 / a.w;
        [loop]
        for (uint x = 0; x < TAPS; x += 2)
        {
            uint cell = thread.y * CELLS_X + thread.x + x;
            [unroll]
            for (uint r = 0; r < 9; r++, cell += CELLS_X * 2)
            {
                float4 ald = gAld[cell];
                float4 rgb = gRgb[cell];
                float w = max(kw4 - abs(4.0 - rgb.w * inv4), 0.0) + 0.0001;
                sAldMin += ald * w;
                sRgbMin += rgb.xyz * w;
                sWMin   += w;
            }
        }
        FinishPixel(pix, a.xy, a.w, dMax, sAldMin, sRgbMin, sWMin, sAldMin, sRgbMin, sWMin);
    }
    else
    {
        float2 inv4 = 4.0 / float2(a.w, dMax);
        float4 sAldMax = 0;
        float3 sRgbMax = 0;
        float  sWMax   = 0;

        [loop]
        for (uint x = 0; x < TAPS; x += 2)
        {
            uint cell = thread.y * CELLS_X + thread.x + x;
            [unroll]
            for (uint r = 0; r < 9; r++, cell += CELLS_X * 2)
            {
                float4 ald = gAld[cell];
                float4 rgb = gRgb[cell];
                float2 w = max(kw4 - abs(4.0 - rgb.w * inv4), 0.0) + 0.0001;
                sAldMin += ald * w.x; sRgbMin += rgb.xyz * w.x; sWMin += w.x;
                sAldMax += ald * w.y; sRgbMax += rgb.xyz * w.y; sWMax += w.y;
            }
        }
        FinishPixel(pix, a.xy, a.w, dMax, sAldMin, sRgbMin, sWMin, sAldMax, sRgbMax, sWMax);
    }
#else
    // 128 threads (16x8 = 2 vertical pixels/thread) load 1024 cells (8 cells/thread), halving SLM reads per pixel.
    [unroll]
    for (uint k = 0; k < 8; k++)
    {
        uint c = gidx + k * 128u;
        int2 offset = tileOrigin - RADIUS + int2(c & 31u, c >> 5) - refPixel;
        float2 tapUv = saturate(cb0[2].zw * float2(offset) + refUv);
        gAld[c] = t0.SampleLevel(s8, tapUv, 0);
        gRgb[c] = t1.SampleLevel(s8, tapUv, 0);
    }

    int2 p0 = tileOrigin + int2(thread.x, thread.y * 2);
    int2 p1 = p0 + int2(0, 1);
    float4 a0 = t20.Load(int3(min(p0, size - 1), 0));
    float4 a1 = t20.Load(int3(min(p1, size - 1), 0));
    float dMax0 = t21.Load(int3(min(p0, size - 1), 0));
    float dMax1 = t21.Load(int3(min(p1, size - 1), 0));

    GroupMemoryBarrierWithGroupSync();

    if (p0.x >= size.x || p0.y >= size.y)
        return;

    float kw4_0 = a0.z * 4.0;
    float kw4_1 = a1.z * 4.0;

    float4 sAldMin0 = 0, sAldMin1 = 0;
    float3 sRgbMin0 = 0, sRgbMin1 = 0;
    float  sWMin0   = 0, sWMin1   = 0;

    [branch]
    if (a0.w == dMax0 && a1.w == dMax1)
    {
        float inv4_0 = 4.0 / a0.w;
        float inv4_1 = 4.0 / a1.w;

        [loop]
        for (uint x = 0; x < TAPS; x++)
        {
            uint cell = thread.y * 2 * CELLS_X + thread.x + x;

            // r = 0: only pixel 0
            {
                float4 ald = gAld[cell]; float4 rgb = gRgb[cell]; cell += CELLS_X;
                float w0 = max(kw4_0 - abs(4.0 - rgb.w * inv4_0), 0.0) + 0.0001;
                sAldMin0 += ald * w0; sRgbMin0 += rgb.xyz * w0; sWMin0 += w0;
            }
            // r = 1..16: both pixel 0 and pixel 1
            [unroll]
            for (uint r = 1; r < 17; r++, cell += CELLS_X)
            {
                float4 ald = gAld[cell]; float4 rgb = gRgb[cell];
                float w0 = max(kw4_0 - abs(4.0 - rgb.w * inv4_0), 0.0) + 0.0001;
                float w1 = max(kw4_1 - abs(4.0 - rgb.w * inv4_1), 0.0) + 0.0001;
                sAldMin0 += ald * w0; sRgbMin0 += rgb.xyz * w0; sWMin0 += w0;
                sAldMin1 += ald * w1; sRgbMin1 += rgb.xyz * w1; sWMin1 += w1;
            }
            // r = 17: only pixel 1
            {
                float4 ald = gAld[cell]; float4 rgb = gRgb[cell];
                float w1 = max(kw4_1 - abs(4.0 - rgb.w * inv4_1), 0.0) + 0.0001;
                sAldMin1 += ald * w1; sRgbMin1 += rgb.xyz * w1; sWMin1 += w1;
            }
        }

        FinishPixel(p0, a0.xy, a0.w, dMax0, sAldMin0, sRgbMin0, sWMin0, sAldMin0, sRgbMin0, sWMin0);
        if (p1.y < size.y)
            FinishPixel(p1, a1.xy, a1.w, dMax1, sAldMin1, sRgbMin1, sWMin1, sAldMin1, sRgbMin1, sWMin1);
    }
    else
    {
        float2 inv4_0 = 4.0 / float2(a0.w, dMax0);
        float2 inv4_1 = 4.0 / float2(a1.w, dMax1);

        float4 sAldMax0 = 0, sAldMax1 = 0;
        float3 sRgbMax0 = 0, sRgbMax1 = 0;
        float  sWMax0   = 0, sWMax1   = 0;

        [loop]
        for (uint x = 0; x < TAPS; x++)
        {
            uint cell = thread.y * 2 * CELLS_X + thread.x + x;

            // r = 0: only pixel 0
            {
                float4 ald = gAld[cell]; float4 rgb = gRgb[cell]; cell += CELLS_X;
                float2 w0 = max(kw4_0 - abs(4.0 - rgb.w * inv4_0), 0.0) + 0.0001;
                sAldMin0 += ald * w0.x; sRgbMin0 += rgb.xyz * w0.x; sWMin0 += w0.x;
                sAldMax0 += ald * w0.y; sRgbMax0 += rgb.xyz * w0.y; sWMax0 += w0.y;
            }
            // r = 1..16: both pixel 0 and pixel 1
            [unroll]
            for (uint r = 1; r < 17; r++, cell += CELLS_X)
            {
                float4 ald = gAld[cell]; float4 rgb = gRgb[cell];
                float2 w0 = max(kw4_0 - abs(4.0 - rgb.w * inv4_0), 0.0) + 0.0001;
                float2 w1 = max(kw4_1 - abs(4.0 - rgb.w * inv4_1), 0.0) + 0.0001;
                sAldMin0 += ald * w0.x; sRgbMin0 += rgb.xyz * w0.x; sWMin0 += w0.x;
                sAldMax0 += ald * w0.y; sRgbMax0 += rgb.xyz * w0.y; sWMax0 += w0.y;
                sAldMin1 += ald * w1.x; sRgbMin1 += rgb.xyz * w1.x; sWMin1 += w1.x;
                sAldMax1 += ald * w1.y; sRgbMax1 += rgb.xyz * w1.y; sWMax1 += w1.y;
            }
            // r = 17: only pixel 1
            {
                float4 ald = gAld[cell]; float4 rgb = gRgb[cell];
                float2 w1 = max(kw4_1 - abs(4.0 - rgb.w * inv4_1), 0.0) + 0.0001;
                sAldMin1 += ald * w1.x; sRgbMin1 += rgb.xyz * w1.x; sWMin1 += w1.x;
                sAldMax1 += ald * w1.y; sRgbMax1 += rgb.xyz * w1.y; sWMax1 += w1.y;
            }
        }

        FinishPixel(p0, a0.xy, a0.w, dMax0, sAldMin0, sRgbMin0, sWMin0, sAldMax0, sRgbMax0, sWMax0);
        if (p1.y < size.y)
            FinishPixel(p1, a1.xy, a1.w, dMax1, sAldMin1, sRgbMin1, sWMin1, sAldMax1, sRgbMax1, sWMax1);
    }
#endif
}
#endif
