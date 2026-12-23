// Diagnostic body inserted into staged.comp by structure::probe only.
// A tile = 256x64, B tile = 128x64. Addresses are in 16-byte vectors.
// Each direct path reads FP16 unless B_RAW selects BF16 unpacking per lane.
    const uint AX=BM*BK/(8*THREADS), BW=BN*BK/(8*THREADS);
    uint ax=0, bx=col*(k/8);
#ifdef B_PIPE
    // Keep the first LEAD fragments. Replace each after its last use for this z.
#ifndef LEAD
#define LEAD RN
#endif
#ifdef B_RAW
    // Same conversion as the direct BF16 path, moved before consumption.
#define LOAD_NEXT(dst,base) { \
    dst=MAT(float16_t,B)(float16_t(0.)); \
    for(uint h=0;h<2;h++){ \
        uvec4 val=half_weights(w[(base)+(gl_SubgroupInvocationID%16)*2+h]); \
        for(uint l=0;l<4;l++){ \
            vec2 unpacked=unpackHalf2x16(val[l]); \
            dst[h*8+l*2]=float16_t(unpacked.x); \
            dst[h*8+l*2+1]=float16_t(unpacked.y); \
        } \
    } \
}
#else
#define LOAD_NEXT(dst,base) coopMatLoad(dst,w,base,2,gl_CooperativeMatrixLayoutColumnMajor)
#endif
    MAT(float16_t,B) ahead[LEAD];
    for(uint j=0;j<LEAD;j++){
#ifdef PAIR
        uint column=c/2+j%2*16+j/2*64;
#else
        uint column=c+j*16;
#endif
        LOAD_NEXT(ahead[j],bx+column*2);
    }
#endif
#ifndef A_DIRECT
    uvec4 xx[AX];
    for(uint j=0;j<AX;j++) xx[j]=x[t+j*THREADS];
    uint ai=t+(t/8)*(PAD/8);
#endif
#ifndef B_DIRECT
    uvec4 ww[BW];
    for(uint j=0;j<BW;j++) ww[j]=w[bx+t+j*THREADS];
    uint bi=t+(t/8)*(BPAD/8);
#endif
    for(uint s=0;s<k;s+=BK){
        uint nextA=ax+uint(s+BK<k)*BM*8;
        uint nextB=bx+uint(s+BK<k)*BN*8;
#ifndef A_DIRECT
        for(uint j=0;j<AX;j++)
#ifdef A_EIGHT
            a[t+j*THREADS]=xx[j];
#elif defined(A_ROTATE)
            a[(ai+j*(THREADS/8)*STRIDE - t%8)+((t%8)^(((t+j*THREADS)/128%4)*2))]=xx[j];
#elif defined(A_SPLIT)
            a[((t%8/4)*BM+(t+j*THREADS)/8)*5+t%4]=xx[j];
#else
            a[ai+j*(THREADS/8)*STRIDE]=xx[j];
#endif
#endif
#ifndef B_DIRECT
        for(uint j=0;j<BW;j++){
            uvec4 value=ww[j];
            ww[j]=w[nextB+t+j*THREADS];
#ifdef B_EIGHT
            b[t+j*THREADS]=half_weights(value);
#elif defined(B_ROTATE)
            b[(bi+j*(THREADS/8)*BSTRIDE - t%8)+((t%8)^(((t+j*THREADS)/128%4)*2))]=half_weights(value);
#elif defined(B_SPLIT)
            b[((t%8/4)*BN+(t+j*THREADS)/8)*5+t%4]=half_weights(value);
#else
            b[bi+j*(THREADS/8)*BSTRIDE]=half_weights(value);
#endif
        }
#endif
#if !defined(A_DIRECT) || !defined(B_DIRECT)
        barrier();
#endif
#if !defined(A_DIRECT) && !defined(A_DELAY)
        for(uint j=0;j<AX;j++) xx[j]=x[nextA+t+j*THREADS];
#endif
        for(uint z=0;z<BK;z+=16){
            MAT(float16_t,A) left[RM];
            MAT(float16_t,B) right[RN];
            for(uint i=0;i<RM;i++){
                uint line=r+i*16;
#ifdef A_EIGHT
                uint lane=gl_SubgroupInvocationID%16;
                left[i]=MAT(float16_t,A)(float16_t(0.));
                for(uint h=0;h<2;h++){
                    uint at=(z/8+h)*BM+line+lane;
#ifdef A_DIRECT
                    uvec4 v=x[ax+at];
#else
                    uvec4 v=a[at];
#endif
                    for(uint l=0;l<4;l++){
                        vec2 pair=unpackHalf2x16(v[l]);
                        left[i][h*8+l*2]=float16_t(pair.x);
                        left[i][h*8+l*2+1]=float16_t(pair.y);
                    }
                }
#elif defined(A_PACK)
                coopMatLoad(left[i],x,ax+(z/16*BM+line)*2,2,gl_CooperativeMatrixLayoutRowMajor);
#elif defined(A_DIRECT)
                coopMatLoad(left[i],x,ax+line*8+z/8,8,gl_CooperativeMatrixLayoutRowMajor);
#elif defined(A_ROTATE)
                coopMatLoad(left[i],a,line*STRIDE+((z/8)^((line/16%4)*2)),STRIDE,gl_CooperativeMatrixLayoutRowMajor);
#elif defined(A_SPLIT)
                coopMatLoad(left[i],a,(z/32*BM+line)*5+(z/8%4),5,gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(left[i],a,line*STRIDE+z/8,STRIDE,gl_CooperativeMatrixLayoutRowMajor);
#endif
            }
            for(uint j=0;j<RN;j++){
#ifdef PAIR
                uint column=c/2+j%2*16+j/2*64;
#else
                uint column=c+j*16;
#endif
#ifdef B_PIPE
                if(j<LEAD){
                    right[j]=ahead[j];
                    uint start=(z+16==BK?nextB:bx+(z/16+1)*BN*2);
                    LOAD_NEXT(ahead[j],start+column*2);
                }else{
                    LOAD_NEXT(right[j],bx+(z/16*BN+column)*2);
                }
#elif defined(B_ROTATE)
                coopMatLoad(right[j],b,column*BSTRIDE+((z/8)^((column/16%4)*2)),BSTRIDE,gl_CooperativeMatrixLayoutColumnMajor);
#elif defined(B_SPLIT)
                coopMatLoad(right[j],b,(z/32*BN+column)*5+(z/8%4),5,gl_CooperativeMatrixLayoutColumnMajor);
#elif defined(B_DIRECT) || defined(B_EIGHT)
#ifdef B_PACK
                uint offset=bx+(z/16*BN+column)*2;
                const uint pitch=2;
#else
                uint offset=bx+column*8+z/8;
                const uint pitch=8;
#endif
#if defined(B_RAW) || defined(B_EIGHT)
                // RDNA3 wave32 B has two copies of each column (16 lanes apart).
                // Check this target-specific mapping against every output byte.
                uint lane=gl_SubgroupInvocationID%16;
                right[j]=MAT(float16_t,B)(float16_t(0.));
                for(uint h=0;h<2;h++){
#ifdef B_EIGHT
                    uint at=(z/8+h)*BN+column+lane;
#ifdef B_DIRECT
                    uvec4 v=half_weights(w[bx+at]);
#else
                    uvec4 v=b[at];
#endif
#else
                    uvec4 v=half_weights(w[offset+lane*pitch+h]);
#endif
                    for(uint l=0;l<4;l++){
                        vec2 pair=unpackHalf2x16(v[l]);
                        right[j][h*8+l*2]=float16_t(pair.x);
                        right[j][h*8+l*2+1]=float16_t(pair.y);
                    }
                }
#else
                coopMatLoad(right[j],w,offset,pitch,gl_CooperativeMatrixLayoutColumnMajor);
#endif
#else
                coopMatLoad(right[j],b,column*BSTRIDE+z/8,BSTRIDE,gl_CooperativeMatrixLayoutColumnMajor);
#endif
#ifdef STREAM_B
                for(uint i=0;i<RM;i++)
                    acc[i][j]=coopMatMulAdd(left[i],right[j],acc[i][j]);
#endif
            }
#ifndef STREAM_B
            for(uint i=0;i<RM;i++) for(uint j=0;j<RN;j++)
                acc[i][j]=coopMatMulAdd(left[i],right[j],acc[i][j]);
#endif
        }
#if !defined(A_DIRECT) || !defined(B_DIRECT)
        barrier();
#endif
#ifdef A_DELAY
        for(uint j=0;j<AX;j++) xx[j]=x[nextA+t+j*THREADS];
#endif
        ax=nextA;
        bx=nextB;
    }
