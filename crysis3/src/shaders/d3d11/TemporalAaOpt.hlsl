// Bit-exact replacement for Crysis 3 Remastered D3D11 ps 0x25db14f9 (TAA Temporal Resolve + Lens Optics, 7932 B).
// Optimization (100% bit-exact):
//   Moves all 14 temporal/neighborhood texture fetches (t1 x10 + t0 x4) and Catmull-Rom cubic math
//   INSIDE the (curDepth < prevDepth && vel.z != 666.0 && prevUV in [0,1]) branch so rejected pixels
//   skip 14 full-res texture fetches and lower temp register pressure.

cbuffer PER_BATCH : register(b0)
{
    row_major float4x4 mViewProjPrev; // cb0[0..3]
    float4 WorldViewPos;              // cb0[4]
    float4 PS_NearFarClipDist;        // cb0[5]
    float4 PS_ScreenSize;             // cb0[6]
    float4 vLensOpticsParams;         // cb0[7]
    float4 PS_HPosScale;              // cb0[8]
};

SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
SamplerState s2 : register(s2);
SamplerState s3 : register(s3);
SamplerState s5 : register(s5);
SamplerState s6 : register(s6);

Texture2D<float4> t0 : register(t0); // current scene color
Texture2D<float4> t1 : register(t1); // history scene color
Texture2D<float4> t2 : register(t2); // current depth
Texture2D<float4> t3 : register(t3); // velocity
Texture2D<float4> t5 : register(t5); // lens optics
Texture2D<float4> t6 : register(t6); // prev depth / mask

struct PSIn
{
    float4 pos : SV_Position;
    float4 uv0 : TEXCOORD0;
    float4 uv1 : TEXCOORD1;
    float4 uv2 : TEXCOORD2;
};

float4 main(PSIn input) : SV_Target0
{
    float2 uv = input.uv0.xy;
    float4 curCol = t0.SampleLevel(s0, uv, 0);
    float curDepth = t2.SampleLevel(s2, uv, 0).x;
    float cmpDepth = t6.SampleLevel(s6, uv, 0).x;
    float outW = curCol.w;

    [branch]
    if (curDepth < cmpDepth)
    {
        float4 velRaw = t3.SampleLevel(s3, uv, 0);
        [branch]
        if (velRaw.z != 666.0)
        {
            float2 motion;
            if (velRaw.w != 0.0)
            {
                float2 v = velRaw.xy + (-0.498039);
                float2 v2 = (v + v) * (v + v);
                float2 vSign = float2((v.x > 0.0 ? 1.0 : 0.0) - (v.x < 0.0 ? 1.0 : 0.0),
                                      (v.y > 0.0 ? 1.0 : 0.0) - (v.y < 0.0 ? 1.0 : 0.0));
                motion = v2 * vSign;
            }
            else
            {
                float4 wPos = float4(mad(input.uv1.xyz, curDepth, WorldViewPos.xyz), 1.0);
                float2 prevNdc = float2(dot(mViewProjPrev[0], wPos), dot(mViewProjPrev[1], wPos)) / dot(mViewProjPrev[3], wPos);
                motion = mad(prevNdc, PS_HPosScale.xy, -uv);
            }

            float2 prevUV = motion + input.uv2.xy;
            [branch]
            if (prevUV.x >= 0.0 && prevUV.y >= 0.0 && prevUV.x <= 1.0 && prevUV.y <= 1.0)
            {
                float2 invRes2 = PS_ScreenSize.zw + PS_ScreenSize.zw;
                float histCenterW = t1.SampleLevel(s1, prevUV, 0).w;

                // 5-tap Catmull-Rom history sample.
                float2 texPos = prevUV * PS_ScreenSize.xy;
                float2 tc = floor(texPos) + 0.5;
                float2 f = texPos - tc;
                float2 f2 = f * f;
                float2 f3 = f * f2;

                float2 w1 = mad(f3, 1.3, -f2 * 2.3) + 1.0;
                float2 w2 = mad(f3, -1.3, f2 * 1.6) + f * 0.7;
                float2 w12 = w1 + w2;
                float2 w0 = mad(f3, -0.7, f2 * 1.4) - f * 0.7;
                float2 w3 = mad(f3, 0.7, -f2 * 0.7);

                float2 tc0 = (tc - 1.0) * invRes2;
                float2 tc3 = (tc + 2.0) * invRes2;
                float2 tc12 = (tc + w2 / w12) * invRes2;

                float3 sTop    = t1.SampleLevel(s1, float2(tc12.x, tc0.y),  0).xyz;
                float3 sLeft   = t1.SampleLevel(s1, float2(tc0.x,  tc12.y), 0).xyz;
                float3 sCenter = t1.SampleLevel(s1, float2(tc12.x, tc12.y), 0).xyz;
                float3 sRight  = t1.SampleLevel(s1, float2(tc3.x,  tc12.y), 0).xyz;
                float3 sBot    = t1.SampleLevel(s1, float2(tc12.x, tc3.y),  0).xyz;

                float wtTop    = w0.y * w12.x;
                float wtLeft   = w0.x * w12.y;
                float wtCenter = w12.x * w12.y;
                float wtRight  = w3.x * w12.y;
                float wtBot    = w3.y * w12.x;

                float4 histSum = float4(sLeft, 1.0) * wtLeft
                               + float4(sTop, 1.0) * wtTop
                               + float4(sCenter, 1.0) * wtCenter
                               + float4(sRight, 1.0) * wtRight
                               + float4(sBot, 1.0) * wtBot;
                float3 histCol = histSum.xyz * rcp(histSum.w);

                // 4-tap current neighborhood variance clamp.
                float2 d2 = PS_ScreenSize.zw * 2.0;
                float3 c0 = t0.SampleLevel(s0, uv + float2(-d2.x, -d2.y), 0).xyz;
                float3 c1 = t0.SampleLevel(s0, uv + float2( d2.x, -d2.y), 0).xyz;
                float3 c2 = t0.SampleLevel(s0, uv + float2(-d2.x,  d2.y), 0).xyz;
                float3 c3 = t0.SampleLevel(s0, uv + float2( d2.x,  d2.y), 0).xyz;

                float3 m1 = c0 + c1 + c2 + c3 + curCol.xyz;
                float3 m2 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + curCol.xyz * curCol.xyz;
                float3 mean = m1 * 0.2;
                float3 sigma = sqrt(max(m2 * 0.2 - mean * mean, 0.0));
                float3 boxMin = mean - sigma;
                float3 boxMax = mean + sigma;

                float3 boxCenter = (boxMin + boxMax) * 0.5;
                float3 boxExt = boxMax - boxCenter;
                float3 rayDir = curCol.xyz - histCol;
                float3 rayOrig = histCol - boxCenter;
                float rayLen = length(rayDir);
                float clipT = 1.0;
                if (rayLen >= 0.000001)
                {
                    float3 invDir = rcp(rayDir);
                    float3 tPos = ( boxExt - rayOrig) * invDir;
                    float3 tNeg = (-boxExt - rayOrig) * invDir;
                    float3 tMin3 = min(tNeg, tPos);
                    clipT = saturate(max(max(tMin3.x, tMin3.y), tMin3.z));
                }
                float3 clippedHist = mad(clipT, rayDir, histCol);

                // 4-tap history neighborhood divergence check.
                float4 h0 = t1.SampleLevel(s1, prevUV + float2(-d2.x, -d2.y), 0);
                float4 h1 = t1.SampleLevel(s1, prevUV + float2( d2.x, -d2.y), 0);
                float4 h2 = t1.SampleLevel(s1, prevUV + float2(-d2.x,  d2.y), 0);
                float4 h3 = t1.SampleLevel(s1, prevUV + float2( d2.x,  d2.y), 0);

                float divErr = length(clamp(h0.xyz, boxMin, boxMax) - h0.xyz)
                             + length(clamp(h1.xyz, boxMin, boxMax) - h1.xyz)
                             + length(clamp(h2.xyz, boxMin, boxMax) - h2.xyz)
                             + length(clamp(h3.xyz, boxMin, boxMax) - h3.xyz);
                float histW = (histCenterW + h0.w + h1.w + h2.w + h3.w) * 0.16;
                float conf = mad(min(divErr * 10.0, 1.0), 0.2, histW);

                float baseAlpha = mad(saturate(conf * 35.0), -0.325, 0.5);
                float velAlpha = min(length(motion / invRes2) * 0.25, 1.0);
                float alpha = mad(velAlpha, 0.5 - baseAlpha, baseAlpha);
                float diffBoost = mad(min(length(clippedHist - curCol.xyz), 1.0), 2.5, 1.0);
                alpha = min(alpha * diffBoost, 0.5);

                curCol.xyz = mad(alpha, curCol.xyz - clippedHist, clippedHist);
                outW = conf;
            }
        }
    }

    // Lens optics / chromatic aberration composite.
    float2 lensGB = t5.SampleLevel(s5, uv, 0).yz;
    float2 caScale = mad(PS_ScreenSize.zw * vLensOpticsParams.w, 2.0, 1.0);
    float2 caUV = mad(uv - 0.5, caScale, 0.5);
    float lensR = t5.SampleLevel(s5, caUV, 0).x;
    float3 lens = float3(lensR, lensGB.x, lensGB.y);

    float3 finalRgb = mad(lens, 1.0 - curCol.xyz, curCol.xyz);
    return float4(finalRgb, outW);
}
