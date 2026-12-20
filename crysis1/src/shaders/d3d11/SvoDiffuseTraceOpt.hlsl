// Bit-exact replacement for Crysis Remastered D3D11 cs 0xfa050718 (1280x720 SVO diffuse GI ray trace).
// Optimizations (verified 0 raw bit diffs across all 4 UAVs):
//   1. Eliminates the dead 3x3 normal sampling loop (9 fetches + 9 rsq -> 1 fetch).
//   2. Replaces 32-bit integer division by 1 or 2 on frame index with a branch/div-by-2.
//   3. Replaces per-octree-level 32-bit software udiv with shift/mask when brick-pool width is power-of-two
//      (with exact fallback otherwise).
//   4. Remaps SV_GroupIndex inside each 16x16 threadgroup so each 16-lane wave covers a 4x4 square tile.
//   5. With FAST_MODE=1 (perceptual), preserves exact near-field contact AO (s < 6 SST + fine outerStep == 0 brick),
//      accelerating far-field SST (12 steps) and outer octree/brick marching (14 outer steps, 16 coarse steps).

#include "SvoDiffuseTraceIcb.hlsl"

static const float kIgNoiseMul = asfloat(0x4253ee82);
static const float kSstMinThickness = asfloat(0x3f3f0a3e);

cbuffer PER_BATCH : register(b0)
{
    float4 cb0[41];
};

SamplerState s0 : register(s0); // brickPool_Opac
SamplerState s1 : register(s1); // brickPool_Tree
SamplerState s7 : register(s7); // SVO_LINEAR_SS

Texture3D<float4> t0  : register(t0);  // brickPool_Opac
Texture3D<float4> t1  : register(t1);  // brickPool_Tree
Texture2D<float4> t6  : register(t6);  // depthTex
Texture2D<float4> t8  : register(t8);  // normalTex
Texture2D<float4> t9  : register(t9);  // sceneRgbSampler
Texture2D<float4> t10 : register(t10); // SVO_RsmSunNormalMap
Texture2D<float4> t11 : register(t11); // SVO_RsmSunColorsMap
Texture2D<float4> t12 : register(t12); // SVO_RsmSunShadowMap
Texture2D<float4> t19 : register(t19); // depthTexSST

RWTexture2D<float4> u0 : register(u0); // RT_OUT_0
RWTexture2D<float4> u1 : register(u1); // RT_OUT_1
RWTexture2D<float4> u2 : register(u2); // RT_OUT_2
RWTexture2D<float4> u3 : register(u3); // RT_OUT_3

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    uint sub = gidx >> 4u;
    uint lane = gidx & 15u;
    uint2 localCoord = uint2(((sub & 3u) << 2u) | (lane & 3u), ((sub >> 2u) << 2u) | (lane >> 2u));
    uint2 tid = gid.xy * uint2(16u, 16u) + localCoord;

    bool halfX = cb0[11].z > 1.0;
    bool halfY = cb0[11].w > 1.0;
    int frameId = (int)cb0[0].x;

    int2 cbOff;
    if (halfX && !halfY)
        cbOff = int2(frameId & 1, 0);
    else if (!halfX && halfY)
        cbOff = int2(0, frameId & 1);
    else if (halfX && halfY)
        cbOff = int2(frameId & 1, (frameId / 2) & 1);
    else
        cbOff = int2(0, 0);

    uint2 outPix = uint2(halfX ? (tid.x << 1u) : tid.x, halfY ? (tid.y << 1u) : tid.y) + (uint2)cbOff;

    float2 pixCenter = (float2)outPix + 0.5;
    float2 uv = pixCenter * cb0[20].zw;
    float wTL = 1.0 - pixCenter.x * cb0[20].z - pixCenter.y * cb0[20].w;
    float3 frustumRay = wTL * cb0[27].xyz + (uv.x * cb0[13].xyz + uv.y * cb0[33].xyz);

    float depth = t6.SampleLevel(s7, uv, 0).x;
    float3 relCamPos = frustumRay * depth;
    float3 worldPos = relCamPos + cb0[32].xyz;

    // Bit-exact replacement of original 3x3 normal loop (which only ever added the (0,0) center tap).
    float4 nTex = t8.SampleLevel(s7, uv, 0);
    float3 nRaw = nTex.xyz * 2.0 - 1.0;
    float3 nNorm = nRaw * rsqrt(dot(nRaw, nRaw));
    float translucency = floor(nTex.w * 1.99609375) * cb0[18].z;

    float3 viewDir = frustumRay * rsqrt(dot(frustumRay, frustumRay));
    float3 surfNormal = (dot(nNorm, viewDir) > 0.1) ? -nNorm : nNorm;
    float camDist = length(relCamPos);

    // Replace udiv by max(halfX?2:1, halfY?2:1) with exact branch/div-by-2
    int frameDiv = (halfX || halfY) ? (frameId / 2) : frameId;
    float2 screenPixF = uv * cb0[20].xy;
    int2 screenPixI = (int2)screenPixF;
    uint sampleIdx = (((uint)screenPixI.x & 15u) << 4u) | ((uint)screenPixI.y & 15u) | (((uint)frameDiv & 1u) << 8u);

    float3 hemiDir = kHemiDirs[sampleIdx];
    float3 dirSample = float3(hemiDir.xy, hemiDir.z - cb0[26].y);
    bool hasTrans = (translucency != 0.0);
    if (hasTrans)
    {
        dirSample = lerp(dirSample, kSphereDirs[sampleIdx], saturate(translucency * 4.0));
    }

    int rot = (frameDiv / 2) & 3;
    float2 dxy = dirSample.xy;
    if (rot == 1)
        dirSample.xy = float2(-dxy.y, dxy.x);
    else if (rot == 2)
        dirSample.xy = -dxy;
    else if (rot == 3)
        dirSample.xy = float2(dxy.y, -dxy.x);

    float invDen = 1.0 / (surfNormal.z + 1.0);
    float rxy = surfNormal.x * (surfNormal.y * -invDen);
    float rxx = mad(surfNormal.y * invDen, surfNormal.y, surfNormal.z);
    float ryy = mad(surfNormal.x * invDen, surfNormal.x, surfNormal.z);

    float3 dNorm = dirSample * rsqrt(dot(dirSample, dirSample));
    float3 rotVec;
    rotVec.x = dot(dNorm.yxz, float3(rxy, rxx, surfNormal.x));
    rotVec.y = dot(dNorm, float3(rxy, ryy, surfNormal.y));
    rotVec.z = dot(dNorm, float3(-surfNormal.x, -surfNormal.y, surfNormal.z));
    rotVec = rotVec * rsqrt(dot(rotVec, rotVec));

    float3 flipVec = float3(dirSample.xy, -dirSample.z);
    flipVec = flipVec * rsqrt(dot(flipVec, flipVec));

    float3 rayDir = (surfNormal.z > -0.999) ? rotVec : flipVec;
    rayDir = rayDir * rsqrt(dot(rayDir, rayDir));

    // 16-step Diffuse Screen-Space Trace (exact 1-to-1)
    float3 sstColor = float3(0.0, 0.0, 0.0);
    float sstWeight = 0.0;

    [branch]
    if (cb0[25].z > 0.0)
    {
        float maxSstDist = camDist * 0.25 + cb0[1].y;
        float2 jitPix = trunc(screenPixF) + float2(32.665, 11.815);
        float jitter = frac(frac(dot(jitPix, float2(0.06711056, 0.00583715))) * kIgNoiseMul);
        float4 sstPos = float4(mad(jitter * rayDir, 0.15, worldPos), 1.0);
        float sstStep = 0.1;
        float2 sstHitUV = float2(0.0, 0.0);
        float sstHit = 0.0;

        [loop]
#ifdef FAST_MODE
        for (int s = 0; s < 12; s++)
#else
        for (int s = 0; s < 16; s++)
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
            float sceneD = t19.SampleLevel(s7, sampleUV, 0).x * cb0[19].y;
            float rayD = (cb0[35].y / (ndc.z - cb0[35].x)) * cb0[19].y - 0.025;
            bool hit = (sceneD < rayD * 0.995) && (sceneD > rayD * kSstMinThickness);
            if (hit)
            {
                sstHitUV = sampleUV;
                sstHit = 1.0;
                break;
            }
#ifdef FAST_MODE
            sstStep *= (s < 6) ? 1.25 : 1.50;
#else
            sstStep *= 1.25;
#endif
            sstHit = 0.0;
            sstHitUV = sampleUV;
        }

        if (sstHit != 0.0)
        {
            float4 hn = t8.SampleLevel(s7, sstHitUV, 0);
            float hnFlag = floor(hn.w * 1.99609375);
            float w = saturate(((hnFlag != 0.0) ? 0.6 : 1.0) * cb0[25].z);
            float3 hitNormal = hn.xyz * 2.0 - 1.0;
            float3 sceneRgb = clamp(t9.SampleLevel(s7, sstHitUV, 0).xyz, 0.0, 10.0);
            sceneRgb *= cb0[18].w;
            sceneRgb *= cb0[40].x;
            float facing = saturate(dot(hitNormal, -rayDir) + 1.0);
            sstColor = sceneRgb * facing;
            sstWeight = (w != 0.0 || w >= 1.0) ? w : 0.0;
        }
    }

    // SVO Octree + Brick-Pool Traversal
    float3 offsetDir = surfNormal * saturate(1.0 - translucency * 4.0) + rayDir * 0.3;
    float baseOff = cb0[24].y * 0.0625;
    float3 startOff = offsetDir * (camDist * 0.025 + baseOff);
    startOff.z += (translucency * baseOff) * 0.75;
    float3 rayOrigin = worldPos + startOff;
    float maxTraceDist = cb0[1].y - length(startOff * 2.1);

    float3 invRayDir = rcp(rayDir);
    float3 treeMin = float3(cb0[3].y, cb0[3].w, cb0[16].z);
    float3 treeMax = treeMin + cb0[16].w;
    int maxDepth = (int)cb0[26].w;

    float3 poolDim = float3(min(cb0[24].w, 512.0), min(cb0[24].w, 512.0), min(max(cb0[24].w, 256.0), 1024.0));
    float3 poolScale = poolDim * 0.0625;
    float halfBrickStep = rcp(poolDim.y * 0.125);
    int2 poolGrid = (int2)(poolDim.yz * 0.0625 + 0.5);
    int maxBrickIdx = poolGrid.x * poolGrid.x * poolGrid.y;
    uint absGridX = (uint)abs(poolGrid.x);
    bool isPow2Grid = (poolGrid.x > 0) && ((absGridX & (absGridX - 1u)) == 0u);
    uint gridShift = firstbitlow(absGridX);
    uint gridMask = absGridX - 1u;

    float3 sunRsmCol = cb0[12].xyz * cb0[12].w;
    bool sunRsmEnabled = dot(sunRsmCol, float3(0.2126, 0.7152, 0.0722)) > 0.5;

    float4 accumColorOpac = float4(0.0, 0.0, 0.0, 0.0); // r14
    float3 curPos = rayOrigin;                         // r15.xyz
    float curDist = 0.0;                               // r15.w
    float3 firstHitPos = float3(0.0, 0.0, 0.0);        // r18.xyz
    float firstHitFlag = 0.0;                          // r8.w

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
                int yz = clampedIdx / poolGrid.x;
                bz = yz / poolGrid.x;
                by = yz - bz * poolGrid.x;
                bx = clampedIdx - bz * poolGrid.x * poolGrid.x - by * poolGrid.x;
            }
            float3 childUVW = float3((float)bx, (float)by, (float)bz) / poolScale;

            nodeVal = absChild;
            brickUVW = childUVW;

            bool canDescend = (childVal > 0) && (level != (maxDepth - 1));
            if (!canDescend || ((cb0[36].x >= halfSize.x) && ((curDist / (parentSize.x * cb0[25].x)) >= 1.0)))
            {
                break;
            }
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
                float lodThresh = (bMinW.w * cb0[25].x) * 2.0; // exact match of dp2 r22.wwww, cb0[25].xxxx
                float rsmFadeScale = (8.0 / bMinW.w) * 450.0;
                bool canLodExit = (bMinW.w < cb0[36].x);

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
                    float voxelOpacRaw = saturate(dirOpac * cb0[39].x);
                    float voxelOpac = fineBrick ? voxelOpacRaw : (voxelOpacRaw * (2.0 - voxelOpacRaw));
#else
                    float voxelOpac = saturate(dirOpac * cb0[39].x);
#endif

                    if (distFromOrigin > 12.0)
                        rsmActive = false;

                    float3 nextColor = mColor;
                    if (rsmActive)
                    {
                        float4 rsmP = float4(samplePos - cb0[9].xyz, 1.0);
                        float4 rsmClip;
                        rsmClip.x = dot(cb0[28], rsmP);
                        rsmClip.y = dot(cb0[29], rsmP);
                        rsmClip.z = dot(cb0[30], rsmP);
                        rsmClip.w = dot(cb0[31], rsmP);
                        float2 rsmUV = rsmClip.xy / rsmClip.w;

                        if (rsmUV.x >= 0.0 && rsmUV.x <= 1.0 && rsmUV.y >= 0.0 && rsmUV.y <= 1.0 && rsmClip.z <= 1.0)
                        {
                            float rsmDepth = t12.SampleLevel(s7, rsmUV, 0).x;
                            if ((rsmClip.z + 0.0007) < rsmDepth)
                            {
                                float4 rsmCol = t11.SampleLevel(s7, rsmUV, 0);
                                float3 rsmN = t10.SampleLevel(s7, rsmUV, 0).xyz;
                                float lumBoost = saturate(0.05 - dot(rsmCol.xyz, float3(0.333, 0.333, 0.333)));
                                float3 lit = ((rsmCol.xyz + lumBoost) * cb0[12].xyz) * cb0[12].w;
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
            float tNodeExit = min(min(tFarV.x, tFarV.y), tFarV.z) + (nodeMax.x - nodeMin.x) * 0.0078125;
            if (tNodeExit > 0.0)
            {
                curPos += rayDir * tNodeExit;
                curDist += tNodeExit;
            }
        }

        if (curDist >= maxTraceDist || curPos.z < 0.0)
            break;
    }

    float hitDist = (firstHitPos.z != 0.0) ? length(rayOrigin - firstHitPos) : (cb0[1].y + 1.0);
    float3 skyAmb = (cb0[38].x != 0.0)
        ? float3(1.0, 1.0, 1.0)
        : float3(cb0[2].w * cb0[38].z, cb0[2].w * cb0[38].w, cb0[2].w * cb0[14].y);

    float totalOpac = max(sstWeight, accumColorOpac.w);
    float3 baseCol = max(sstColor, accumColorOpac.xyz);
    float3 envBase = cb0[2].x * cb0[34].xyz;
    [branch] if (cb0[20].z > 0.0)
        envBase = mad(skyAmb, cb0[37].z, envBase) * (1.0 - sstWeight);
    float3 skyFinal = envBase;
    [branch] if (cb0[20].w > 0.0)
        skyFinal = mad(skyAmb, 1.0 - totalOpac, skyFinal);
    float3 finalCol = baseCol + skyFinal;

    if (accumColorOpac.w != 0.0 && hasTrans)
        finalCol *= cb0[40].w;

    float3 outHitRelCam = (rayOrigin + rayDir * hitDist) - cb0[32].xyz;

    u0[outPix] = float4(0.0, 0.0, 0.0, 0.0);
    u1[outPix] = float4(finalCol, depth);
    u2[outPix] = float4(outHitRelCam, 1.0);
    u3[outPix] = float4(rayDir, hitDist);
}
