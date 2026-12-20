// Bit-exact replacement for Crysis 2 Remastered D3D11 cs 0xdcad487d (848x480 SVO diffuse GI ray trace).
// Optimizations (target 0 raw bit diffs across all 5 UAVs in default mode):
//   1. Reduces 3x3 normalTex loop from 9 fetches + 9 rsq to 1-3 fetches (sampling t8 only at center, min-depth, max-depth).
//   2. Eliminates x0[13], x1[13], x2[13] scratch arrays and merges the two duplicate 32-VisArea loops into a single pass.
//   3. Replaces 32-bit integer division on frame index with branch/div-by-2.
//   4. Replaces per-octree-level software udiv with shift/mask when brick-pool width is power-of-two (with exact fallback).
//   5. Remaps SV_GroupIndex inside each 16x16 threadgroup so each 16-lane wave covers a 4x4 square tile.
//   6. With FAST_MODE=1 (perceptual), keeps fine brick stepping on the first brick (outerStep == 0) and uses 2x
//      steps (16 vs 32) with opacity compensation a*(2-a) on distant bricks, 14 outer octree steps, and 21 SST steps
//      (0..9 exact, 10..20 stride-2 with matching attenuation).

#include "SvoDiffuseTraceIcb.hlsl"

// Exact IEEE-754 constants from the original shader (preserved bit-for-bit for parity).
static const float  kNormalWUnpack   = asfloat(0x3fff8000u); // 511/256: floor = subsurface/translucency bit
static const float  kSstInitScale    = asfloat(0x3b800000u); // 1/256: initial screen-space step scale
static const float  kSstGrowScale    = asfloat(0x3b000000u); // 1/512: per-iteration screen-space step scale
static const float  kSstMinThickness = asfloat(0x3f3f0a3eu); // 0.74625: minimum depth ratio for valid SST hit
static const float  kNodeExitEps     = asfloat(0x3c000000u); // 1/128: octree node-exit nudge fraction
static const float2 kIgNoiseOffset   = float2(asfloat(0x4202a8f6u), asfloat(0x413d0a3du)); // (32.665, 11.815)
static const float2 kIgNoiseDot      = float2(asfloat(0x3d897143u), asfloat(0x3bbf4590u)); // (0.06711, 0.00584)
static const float  kIgNoiseMul      = asfloat(0x4253ee82u); // 52.982918 (interleaved gradient noise)

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[555];
};

SamplerState s0 : register(s0); // brickPool_Opac
SamplerState s1 : register(s1); // brickPool_Tree
SamplerState s7 : register(s7); // SVO_LINEAR_SS
SamplerState s8 : register(s8); // SVO_POINT_SS

Texture3D<float4> t0  : register(t0);  // brickPool_Opac
Texture3D<float4> t1  : register(t1);  // brickPool_Tree
Texture2D<float4> t6  : register(t6);  // depthTex
Texture2D<float4> t8  : register(t8);  // normalTex
Texture2D<float4> t9  : register(t9);  // sceneRgbSampler
Texture2D<float4> t10 : register(t10); // SVO_RsmSunNormalMap
Texture2D<float4> t11 : register(t11); // SVO_RsmSunColorsMap
Texture2D<float4> t12 : register(t12); // SVO_RsmSunShadowMap
Texture2D<float4> t25 : register(t25); // lumMapTex
Texture2D<float4> t26 : register(t26); // ambientTex

RWTexture2D<float4> u0 : register(u0); // RT_OUT_0
RWTexture2D<float4> u1 : register(u1); // RT_OUT_1
RWTexture2D<float4> u2 : register(u2); // RT_OUT_2
RWTexture2D<float4> u3 : register(u3); // RT_OUT_3
RWTexture2D<float>  u4 : register(u4); // RT_OUT_4

bool PointInVisAreaPoly(float2 pt, uint baseIdx, int nVerts)
{
    int prev = nVerts - 1;
    bool inside = false;
    [loop]
    for (int curr = 0; curr < nVerts; curr++)
    {
        float2 vCurr = cb0[40u + baseIdx + (uint)curr].xy;
        float2 vPrev = cb0[40u + baseIdx + (uint)prev].xy;
        if ((pt.y < vCurr.y) != (pt.y < vPrev.y))
        {
            float crossX = vCurr.x + ((pt.y - vCurr.y) * (vPrev.x - vCurr.x)) / (vPrev.y - vCurr.y);
            if (pt.x < crossX)
                inside = !inside;
        }
        prev = curr;
    }
    return inside;
}

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    uint sub = gidx >> 4u;
    uint lane = gidx & 15u;
    uint2 localCoord = uint2(((sub & 3u) << 2u) | (lane & 3u), ((sub >> 2u) << 2u) | (lane >> 2u));
    uint2 tid = gid.xy * uint2(16u, 16u) + localCoord;

    bool halfX = cb0[12].z > 1.0;
    bool halfY = cb0[12].w > 1.0;
    uint frameId = (uint)max(cb0[0].x, 0.0);

    uint2 cbOff;
    if (halfX && !halfY)
        cbOff = uint2(frameId & 1u, 0u);
    else if (!halfX && halfY)
        cbOff = uint2(0u, frameId & 1u);
    else if (halfX && halfY)
        cbOff = uint2(frameId & 1u, (frameId >> 1u) & 1u);
    else
        cbOff = uint2(0u, 0u);

    uint2 outPix = uint2(halfX ? (tid.x << 1u) : tid.x, halfY ? (tid.y << 1u) : tid.y) + cbOff;

    float2 pixCenter = (float2)outPix + 0.5;
    float2 uv = pixCenter * cb0[22].zw;
    float wTL = 1.0 - pixCenter.x * cb0[22].z - pixCenter.y * cb0[22].w;
    float3 frustumRay = wTL * cb0[29].xyz + (uv.x * cb0[15].xyz + uv.y * cb0[35].xyz);

    float depth = t6.SampleLevel(s7, uv, 0).x;
    float3 relCamPos = frustumRay * depth;
    float3 worldPos = relCamPos + cb0[34].xyz;

    // 3x3 depth extrema + normal at center, min-depth, and max-depth (1-3 t8 fetches instead of 9, bit-exact)
    float2 halfTexel = cb0[22].zw * 0.5;
    float minD = depth;
    float maxD = depth;
    float2 minUV = uv;
    float2 maxUV = uv;
    bool minSet = false;
    bool maxSet = false;

    [unroll]
    for (int dx = -1; dx <= 1; dx++)
    {
        [unroll]
        for (int dy = -1; dy <= 1; dy++)
        {
            float2 suv = mad(halfTexel, float2((float)dx, (float)dy), uv);
            float d = (dx == 0 && dy == 0) ? depth : t6.SampleLevel(s7, suv, 0).x;
            if (minD >= d)
            {
                minD = d;
                minUV = suv;
                minSet = true;
            }
            if (d >= maxD)
            {
                maxD = d;
                maxUV = suv;
                maxSet = true;
            }
        }
    }

    float4 nCenterTex = t8.SampleLevel(s7, uv, 0);
    float3 nCenterRaw = nCenterTex.xyz * 2.0 - 1.0;
    float3 surfNormal = nCenterRaw * rsqrt(dot(nCenterRaw, nCenterRaw));
    float translucency = floor(nCenterTex.w * kNormalWUnpack) * cb0[20].z;

    float3 minN = float3(0.0, 0.0, 0.0);
    if (minSet)
    {
        if (all(minUV == uv))
            minN = surfNormal;
        else
        {
            float3 nr = t8.SampleLevel(s7, minUV, 0).xyz * 2.0 - 1.0;
            minN = nr * rsqrt(dot(nr, nr));
        }
    }

    float3 maxN = float3(0.0, 0.0, 0.0);
    if (maxSet)
    {
        if (all(maxUV == uv))
            maxN = surfNormal;
        else if (minSet && all(maxUV == minUV))
            maxN = minN;
        else
        {
            float3 nr = t8.SampleLevel(s7, maxUV, 0).xyz * 2.0 - 1.0;
            maxN = nr * rsqrt(dot(nr, nr));
        }
    }

    float edgeFlag = (dot(minN, maxN) <= 0.9) ? 1.0 : 0.0;
    float camDist = length(relCamPos);

    uint frameDiv = (halfX || halfY) ? (frameId >> 1u) : frameId;
    float2 screenPixF = uv * cb0[22].xy;
    int2 screenPixI = (int2)screenPixF;
    uint sampleIdx = (((uint)screenPixI.x & 15u) << 4u) | ((uint)screenPixI.y & 15u) | ((frameDiv & 1u) << 8u);

    float3 hemiDir = kHemiDirs[sampleIdx];
    float3 dirSample = float3(hemiDir.xy, hemiDir.z - cb0[28].y);
    bool hasTrans = (translucency != 0.0);
    bool hasTransBoost = (cb0[554].w > 0.0);
    if (hasTrans && hasTransBoost)
        dirSample = lerp(dirSample, kSphereDirs[sampleIdx], saturate(translucency * 4.0));

    uint rot = (frameDiv >> 1u) & 3u;
    float2 dxy = dirSample.xy;
    if (rot == 1u)
        dirSample.xy = float2(-dxy.y, dxy.x);
    else if (rot == 2u)
        dirSample.xy = -dxy;
    else if (rot == 3u)
        dirSample.xy = float2(dxy.y, -dxy.x);

    float invDen = 1.0 / (surfNormal.z + 1.0);
    float rxy = surfNormal.x * (surfNormal.y * -invDen);
    float rxx = mad(surfNormal.y * invDen, surfNormal.y, surfNormal.z);
    float ryy = mad(surfNormal.x * invDen, surfNormal.x, surfNormal.z);

    float3 dNorm = dirSample * rsqrt(dot(dirSample, dirSample));
    float3 rotVec;
    rotVec.x = dot(dNorm, float3(rxx, rxy, surfNormal.x));
    rotVec.y = dot(dNorm, float3(rxy, ryy, surfNormal.y));
    rotVec.z = dot(dNorm, float3(-surfNormal.x, -surfNormal.y, surfNormal.z));
    rotVec = rotVec * rsqrt(dot(rotVec, rotVec));

    float3 flipVec = float3(dirSample.xy, -dirSample.z);
    flipVec = flipVec * rsqrt(dot(flipVec, flipVec));

    float3 rayDir = (surfNormal.z > -0.999) ? rotVec : flipVec;
    rayDir = rayDir * rsqrt(dot(rayDir, rayDir));

    // Diffuse Screen-Space Trace (lines 1308-1448)
    float3 sstColor = float3(0.0, 0.0, 0.0);
    float sstWeight = 0.0;

    [branch]
    if (cb0[27].z > 0.0)
    {
        float maxSstDist = camDist * 0.25 + 2.0;

        float4 backPos = float4(worldPos - rayDir * 0.05, 1.0);
        float2 uvBack = (float2(dot(cb0[5], backPos), dot(cb0[6], backPos)) / dot(cb0[8], backPos))
                        * float2(0.5, -0.5) + 0.5;

        float4 startPos = float4(worldPos, 1.0);
        float2 uvStart = (float2(dot(cb0[5], startPos), dot(cb0[6], startPos)) / dot(cb0[8], startPos))
                         * float2(0.5, -0.5) + 0.5;

        float2 dUV0 = 0.05 / abs(uvStart - uvBack);
        float sstStep = min(dUV0.x, dUV0.y) * kSstInitScale + 0.001;

        float2 jitPix = trunc(screenPixF) + kIgNoiseOffset;
        float jitter = frac(frac(dot(jitPix, kIgNoiseDot)) * kIgNoiseMul);
        float4 sstPos = float4(mad((jitter * rayDir) * sstStep, 1.5, worldPos), 1.0);

        float2 prevUv = uvBack;
        float2 sstHitUV = float2(0.0, 0.0);
        float sstHit = 0.0;

        [loop]
#ifdef FAST_MODE
        // Exact near-field steps (s=0..9) preserve contact AO in crevices/corners;
        // accelerate far-field steps (s=10..20, effS=10..30) with matching distance attenuation.
        for (int s = 0; s < 21; s++)
#else
        for (int s = 0; s < 32; s++)
#endif
        {
            sstPos.xyz += rayDir * sstStep;
            float distTraveled = length(sstPos.xyz - worldPos);
            float4 clipP;
            clipP.x = dot(cb0[5], sstPos);
            clipP.y = dot(cb0[6], sstPos);
            clipP.z = dot(cb0[7], sstPos);
            clipP.w = dot(cb0[8], sstPos);
            float3 ndc = clipP.xyz / clipP.w;
            float2 sUV = ndc.xy * 0.5 + 0.5;
            float invV = 1.0 - sUV.y;

            if (sUV.x < 0.0 || sUV.x > 1.0 || invV < 0.0 || invV > 1.0 || ndc.z < 0.0 || ndc.z > 1.0 ||
                distTraveled >= maxSstDist)
            {
                sstHitUV = float2(sUV.x, invV);
                break;
            }

            float2 sampleUV = float2(sUV.x, invV);
            float2 dUV = sstStep / abs(uvStart - prevUv);
#ifdef FAST_MODE
            int effS = (s < 10) ? s : (10 + (s - 10) * 2);
            float farMult = (s < 10) ? 1.0 : 2.0;
            float nextStep = (min(dUV.x, dUV.y) * kSstGrowScale) * ((float)(effS * 24) * 0.19 + 2.0) * farMult + 0.001;
#else
            float nextStep = (min(dUV.x, dUV.y) * kSstGrowScale) * ((float)(s * 24) * 0.19 + 2.0) + 0.001;
#endif
            float sceneD = t6.SampleLevel(s7, sampleUV, 0).x * cb0[21].y;
            float rayD = (cb0[37].y / (ndc.z - cb0[37].x)) * cb0[21].y - 0.025;
            sstStep = min(nextStep, sceneD * 0.2);

            float hit = ((sceneD < rayD * 0.995) ? 1.0 : 0.0) * ((sceneD > rayD * kSstMinThickness) ? 1.0 : 0.0);
#ifdef FAST_MODE
            hit *= saturate(1.0 - (float)effS * 0.03125);
#else
            hit *= saturate(1.0 - (float)s * 0.03125);
#endif
            if (hit != 0.0)
            {
                sstHitUV = sampleUV;
                sstHit = hit;
                break;
            }

            prevUv = sampleUV;
            sstHit = 0.0;
            sstHitUV = sampleUV;
        }

        if (sstHit != 0.0)
        {
            float4 hn = t8.SampleLevel(s7, sstHitUV, 0);
            float hnFlag = floor(hn.w * kNormalWUnpack);
            float w = ((hnFlag != 0.0) ? 0.6 : 1.0) * sstHit;
            float3 hitNormal = hn.xyz * 2.0 - 1.0;

            float lumCap = 10.0;
            if (cb0[14].x > 0.0)
                lumCap = min(t25.SampleLevel(s8, float2(0.5, 0.5), 0).x * cb0[14].x, 10.0);

            float3 sceneRgb = clamp(t9.SampleLevel(s7, sstHitUV, 0).xyz, 0.0, lumCap);
            sceneRgb *= cb0[20].w;
            sceneRgb *= cb0[554].x;
            float facing = saturate(dot(hitNormal, -rayDir) + 1.0);
            sstColor = sceneRgb * facing;
            sstWeight = (w != 0.0 || w >= 1.0) ? w : 0.0;
        }
    }

    // SVO Octree + Brick-Pool Traversal (lines 1449-1773)
    float3 offsetDir = mad(surfNormal, saturate(1.0 - translucency * 4.0), rayDir * 0.3);
    float baseOff = cb0[26].y * 0.0625;
    float3 startOff = offsetDir * (camDist * 0.025 + baseOff);
    startOff.z += (translucency * baseOff) * 0.75;
    float3 rayOrigin = worldPos + startOff;
    float maxTraceDist = cb0[1].y - length(startOff * 2.1);

    float3 invRayDir = rcp(rayDir);
    float3 treeMin = float3(cb0[3].y, cb0[3].w, cb0[17].z);
    float3 treeMax = treeMin + cb0[17].w;
    int maxDepth = (int)cb0[28].w;

    float3 poolDim = float3(min(cb0[26].w, 512.0), min(cb0[26].w, 512.0), min(max(cb0[26].w, 256.0), 1024.0));
    float3 poolScale = poolDim * 0.0625;
    float halfBrickStep = rcp(poolDim.y * 0.125);
    int2 poolGrid = (int2)(poolDim.yz * 0.0625 + 0.5);
    int maxBrickIdx = poolGrid.x * poolGrid.x * poolGrid.y;
    uint absGridX = (uint)abs(poolGrid.x);
    bool isPow2Grid = (poolGrid.x > 0) && ((absGridX & (absGridX - 1u)) == 0u);
    uint gridShift = firstbitlow(absGridX);
    uint gridMask = absGridX - 1u;

    float3 sunRsmCol = cb0[13].xyz * cb0[13].w;
    bool sunRsmEnabled = (dot(sunRsmCol, float3(0.2126, 0.7152, 0.0722)) > 0.5) && !(rayDir.z > 0.35);

    float4 accumColorOpac = float4(0.0, 0.0, 0.0, 0.0);
    float3 curPos = rayOrigin;
    float curDist = 0.0;
    float3 firstHitPos = float3(0.0, 0.0, 0.0);
    float firstHitFlag = 0.0;

    [loop]
#ifdef FAST_MODE
    for (int outerStep = 0; outerStep < 14; outerStep++)
#else
    for (int outerStep = 0; outerStep < 16; outerStep++)
#endif
    {
        float3 nodeMin = treeMin;
        float3 nodeMax = treeMax;
        int nodeVal = 0;
        float3 brickUVW = float3(0.0, 0.0, 0.0);

        [loop]
        for (int level = 0; level < maxDepth; level++)
        {
            float3 mid = (nodeMin + nodeMax) * 0.5;
            float3 cmpF = (curPos >= mid) ? 1.0 : 0.0;
            int octant = (int)dot(cmpF, float3(4.0, 2.0, 1.0));
            float3 parentSize = nodeMax - nodeMin;
            float3 halfSize = parentSize * 0.5;
            float3 childMin = nodeMin + halfSize * cmpF;
            float3 childMax = childMin + halfSize;

            float xOff = (octant < 4) ? 0.0 : halfBrickStep;
            float4 nodeTex = t1.SampleLevel(s1, brickUVW + float3(xOff, halfBrickStep, 0.0), 0);
            int childVal = (int)nodeTex[octant & 3];

            nodeMin = childMin;
            nodeMax = childMax;

            if (childVal == 0)
            {
                nodeVal = -1;
                break;
            }

            int absChild = abs(childVal);
            int clampedIdx = min(maxBrickIdx, absChild);
            int bx, by, bz;
            [branch]
            if (isPow2Grid)
            {
                uint uIdx = (uint)clampedIdx;
                bx = (int)(uIdx & gridMask);
                uint t = uIdx >> gridShift;
                by = (int)(t & gridMask);
                bz = (int)(t >> gridShift);
            }
            else
            {
                uint uIdx = (uint)clampedIdx;
                uint uGrid = absGridX;
                uint yz = uIdx / uGrid;
                bz = (int)(yz / uGrid);
                by = (int)(yz - (uint)bz * uGrid);
                bx = (int)(uIdx - (uint)bz * uGrid * uGrid - (uint)by * uGrid);
            }
            float3 childUVW = float3((float)bx, (float)by, (float)bz) / poolScale;

            nodeVal = absChild;
            brickUVW = childUVW;

            bool canDescend = (childVal > 0) && (level != (maxDepth - 1));
            if (!canDescend || ((cb0[39].x >= halfSize.x) && ((curDist / (parentSize.x * cb0[27].x)) >= 1.0)))
                break;
        }

        bool advanceToNodeExit = true;

        if (nodeVal >= 0)
        {
            float4 bMinW = t1.SampleLevel(s1, brickUVW, 0);
            float3 bMax = t1.SampleLevel(s1, brickUVW + float3(halfBrickStep, 0.0, 0.0), 0).xyz;

            float3 bMinEps = bMinW.xyz - 0.001;
            float3 bMaxEps = bMax + 0.001;
            float3 t0v = (bMinEps - curPos) * invRayDir;
            float3 t1v = (bMaxEps - curPos) * invRayDir;
            float3 tMinV = min(t0v, t1v);
            float3 tMaxV = max(t0v, t1v);
            float tEnter = max(max(tMinV.x, tMinV.y), tMinV.z);
            float tExit = min(min(tMaxV.x, tMaxV.y), tMaxV.z);

            if (tExit >= tEnter && tExit > 0.0)
            {
                float3 bSize = bMax - bMinW.xyz;
                float3 bUvScale = (bSize * rcp(bMinW.w)) / poolScale;
                float tCur = max(tEnter, 0.0);
                float3 marchPos = curPos + rayDir * tCur;
                curDist = length(marchPos - rayOrigin);

#ifdef FAST_MODE
                bool fineBrick = (outerStep == 0);
                float stepSize = bMinW.w * (fineBrick ? 0.0625 : 0.125);
                float halfStepT = bMinW.w * (fineBrick ? 0.03125 : 0.0625);
                int maxBs = fineBrick ? 32 : 16;
#else
                float stepSize = bMinW.w * 0.0625;
#endif
                float3 absRayNorm = abs(rayDir) * rsqrt(dot(abs(rayDir), abs(rayDir)));
                float3 stepVec = rayDir * stepSize;
                float3 clampMin = bMinW.xyz + bMinW.w * 0.03125;
                float3 clampMax = bMax - bMinW.w * 0.03125;
                float lodThresh = (bMinW.w * cb0[27].x) * 2.0;
                float rsmFadeScale = (8.0 / bMinW.w) * 450.0;
                bool canLodExit = (bMinW.w < cb0[39].x);

                float3 mColor = accumColorOpac.xyz;
                float mOpac = accumColorOpac.w;
                float4 hitRec = float4(firstHitPos, firstHitFlag);
                bool rsmActive = sunRsmEnabled;
                curPos = marchPos;

                [loop]
#ifdef FAST_MODE
                for (int bs = 0; bs < maxBs; bs++)
#else
                for (int bs = 0; bs < 32; bs++)
#endif
                {
                    float3 samplePos = curPos + stepVec * 0.5;
#ifdef FAST_MODE
                    float nextT = tCur + halfStepT;
#else
                    float nextT = tCur + bMinW.w * 0.03125;
#endif
                    float3 clampedPos = min(clampMax, max(clampMin, samplePos));
                    float3 sampleUVW = ((clampedPos - bMinW.xyz) / bSize) * bUvScale + brickUVW;
                    float4 opacSample = t0.SampleLevel(s0, sampleUVW, 0);
                    float dirOpac = saturate(dot(opacSample.zyx, absRayNorm));
                    float distFromOrigin = length(samplePos - rayOrigin);
#ifdef FAST_MODE
                    float voxelOpacRaw = saturate(dirOpac * cb0[553].x);
                    float voxelOpac = fineBrick ? voxelOpacRaw : (voxelOpacRaw * (2.0 - voxelOpacRaw));
#else
                    float voxelOpac = saturate(dirOpac * cb0[553].x);
#endif

                    if (distFromOrigin > 12.0)
                        rsmActive = false;

                    float3 nextColor = mColor;
                    if (rsmActive)
                    {
                        float4 rsmP = float4(samplePos - cb0[9].xyz, 1.0);
                        float4 rsmClip;
                        rsmClip.x = dot(cb0[30], rsmP);
                        rsmClip.y = dot(cb0[31], rsmP);
                        rsmClip.z = dot(cb0[32], rsmP);
                        rsmClip.w = dot(cb0[33], rsmP);
                        float2 rsmUV = rsmClip.xy / rsmClip.w;

                        if (rsmUV.x >= 0.0 && rsmUV.x <= 1.0 && rsmUV.y >= 0.0 && rsmUV.y <= 1.0 && rsmClip.z <= 1.0)
                        {
                            float rsmDepth = t12.SampleLevel(s7, rsmUV, 0).x;
                            if ((rsmClip.z + 0.0007) < rsmDepth)
                            {
                                float4 rsmCol = t11.SampleLevel(s7, rsmUV, 0);
                                float3 rsmN = t10.SampleLevel(s7, rsmUV, 0).xyz;
                                float lumBoost = saturate(0.05 - dot(rsmCol.xyz, float3(0.333, 0.333, 0.333)));
                                float3 lit = ((rsmCol.xyz + lumBoost) * cb0[13].xyz) * cb0[13].w;
                                float depthAtt = saturate(1.0 - rsmFadeScale * abs(rsmDepth - rsmClip.z));
                                voxelOpac = max(rsmCol.w * depthAtt, voxelOpac);

                                float3 decN = (dot(rsmN, float3(1.0, 1.0, 1.0)) < 0.01) ? float3(0.0, 0.0, 1.0)
                                                                                         : (rsmN * 2.0 - 1.0);
                                if (dot(decN, rayDir) < 0.7)
                                {
                                    float blendW = (opacSample.w == 0.0) ? voxelOpac : depthAtt;
                                    nextColor = mColor + (lit * blendW) * saturate(1.0 - mOpac);
                                }
                            }
                        }
                    }

                    float newOpac = mOpac + voxelOpac * saturate(1.0 - mOpac);
                    if (hitRec.w == 0.0 && newOpac >= 0.495)
                        hitRec = float4(samplePos, voxelOpac);

                    bool stopMarch = (nextT >= tExit) ||
                                     (canLodExit && ((distFromOrigin / lodThresh) > 2.0)) ||
                                     (distFromOrigin >= maxTraceDist) ||
                                     (newOpac >= 0.99);

                    curPos = samplePos;
                    mColor = nextColor;
                    curDist = distFromOrigin;
                    mOpac = newOpac;
                    tCur = nextT;

                    if (stopMarch)
                        break;
                }

                firstHitPos = hitRec.xyz;
                firstHitFlag = hitRec.w;
                accumColorOpac = float4(mColor, mOpac);
                advanceToNodeExit = (tCur >= tExit);
            }

            if (accumColorOpac.w >= 0.99)
            {
                accumColorOpac.w = 1.0;
                break;
            }
        }

        if (advanceToNodeExit)
        {
            float3 tMinN = (nodeMin - curPos) * invRayDir;
            float3 tMaxN = (nodeMax - curPos) * invRayDir;
            float3 tFarV = max(tMinN, tMaxN);
            float tNodeExit = min(min(tFarV.x, tFarV.y), tFarV.z) + (nodeMax.x - nodeMin.x) * kNodeExitEps;
            if (tNodeExit > 0.0)
            {
                curPos += rayDir * tNodeExit;
                curDist += tNodeExit;
            }
        }

        if (curDist >= maxTraceDist || curPos.z < 0.0)
            break;
    }

    // Final VisArea + ambient blend (lines 1774-2051): merged single VisArea pass (zero scratch arrays!)
    float hitDist = (firstHitPos.z != 0.0) ? length(rayOrigin - firstHitPos) : (cb0[1].y + 1.0);
    bool useTreeSky = (cb0[552].x != 0.0);
    float3 skyAmb = useTreeSky
        ? float3(1.0, 1.0, 1.0)
        : float3(cb0[2].w * cb0[552].z, cb0[2].w * cb0[552].w, cb0[2].w * cb0[16].y);

    float skyVis = 1.0 - max(sstWeight, accumColorOpac.w);
    float3 baseCol = max(sstColor, accumColorOpac.xyz);
    float oneMinusSst = 1.0 - sstWeight;

    bool inAnyVisArea = false;
    bool hasVisAmbCol = false;
    float3 visAmbCol = float3(0.0, 0.0, 0.0);
    float visAreaCountF = cb0[11].x;
    [branch]
    if (visAreaCountF > 0.0)
    {
        [loop]
        for (int v = 0; v < 32 && (float)v < visAreaCountF; v++)
        {
            uint base = (uint)v << 4u;
            float3 aabbMin = cb0[40u + base + 14u].xyz;
            float3 aabbMax = cb0[40u + base + 15u].xyz;
            if (all(rayOrigin > aabbMin) && all(rayOrigin < aabbMax))
            {
                int nVerts = (int)cb0[40u + base + 13u].w;
                if (PointInVisAreaPoly(rayOrigin.xy, base, nVerts))
                {
                    inAnyVisArea = true;
                    float3 c = cb0[40u + base + 13u].xyz;
                    if (c.x >= 0.0)
                    {
                        visAmbCol = c;
                        hasVisAmbCol = true;
                    }
                    break;
                }
            }
        }
    }

    float3 envTex = useTreeSky
        ? (inAnyVisArea ? float3(1.0, 1.0, 1.0) : cb0[2].xxx)
        : t26.SampleLevel(s7, uv, 0).xyz;

    float skyVisEff = inAnyVisArea ? 0.0 : skyVis;
    float3 col;
    if (inAnyVisArea)
    {
        col = mad(envTex, oneMinusSst, baseCol);
    }
    else
    {
        float envMix = mad(oneMinusSst, 1.0 - cb0[20].y, skyVisEff * cb0[20].y);
        col = baseCol + mad(skyAmb, skyVisEff, envTex * envMix);
    }

    float ambWeight = saturate(cb0[18].z - cb0[27].z + 1.0);
    float3 addAmb = useTreeSky
        ? float3(1.0, 1.0, 1.0)
        : (hasVisAmbCol ? visAmbCol : (cb0[2].x * cb0[36].xyz));
    float addAmbLum = dot(addAmb, float3(0.2126, 0.7152, 0.0722));
    col = mad(col, saturate(1.0 - addAmbLum * ambWeight), addAmb * ambWeight);

    float3 finalCol = col;
    if ((accumColorOpac.w != 0.0 || sstWeight != 0.0) && hasTrans && hasTransBoost)
        finalCol *= cb0[554].w;

    float3 outHitRelCam = (rayOrigin + rayDir * hitDist) - cb0[34].xyz;

    u0[outPix] = float4(0.0, 0.0, 0.0, 0.0);
    u1[outPix] = float4(finalCol, depth);
    u2[outPix] = float4(outHitRelCam, 1.0);
    u3[outPix] = float4(rayDir, hitDist);
    u4[outPix] = edgeFlag;
}
