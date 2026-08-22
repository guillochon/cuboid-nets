// sp_gpu.cu - CUDA port of the simple-phase net search.
//
// Architecture (as validated host-side by sp_host_test.c, which runs the
// identical e_search/e_replay engine from sp_engine.h):
//   phase 1 (host): DFS rows 1..D -> prefix buffer
//   phase 2 (GPU) : persistent threads steal prefixes via a global atomic
//                   counter and complete rows D+1..N with the iterative DFS.
// Solutions are compact Rec records; the host replays them to print cells in
// the same "r c r c ..." format consumed by sp_dedupe.py.
//
// Build:  nvcc -O3 -arch=native -o sp_gpu sp_gpu.cu
// Run:    ./sp_gpu tables.txt N [W] [D] [lo] [hi]
//         D=6..8 recommended: aim for >=10^5 prefixes so work-stealing can
//         balance the (heavily skewed) subtree sizes.
//
// NOTE: written against the tested engine but compiled without a GPU in this
// environment - expect at most minor compile fixes, not logic changes.
#include <cstdio>
#include <cstdlib>
#include "sp_engine.h"

#define CUDA_CHECK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); exit(1);} }while(0)

__global__ void phase2_kernel(const int*STEP, const int*CELL,
                              const int8_t*FPc, const int8_t*FPspan,
                              int FPn, int W, int N, Mask FULLM,
                              const int*starts,
                              const Rec*pfx, unsigned long long npfx, int D,
                              Rec*sols, unsigned long long*nsol, unsigned long long solcap,
                              unsigned long long*next, unsigned long long*gnodes)
{
    ECtx c;
    c.STEP=STEP; c.CELL=CELL; c.FPc=FPc; c.FPspan=FPspan;
    c.FPn=FPn; c.W=W; c.N=N; c.FULLM=FULLM;
    long long nodes=0;
    for(;;){
        unsigned long long k = atomicAdd(next, 1ULL);
        if(k >= npfx) break;
        e_init(&c, starts[pfx[k].si]);
        if(e_replay(&c, &pfx[k], D))
            e_search(&c, D+1, N+1, pfx[k].si, sols, nsol, solcap);
        nodes += c.nodes;
    }
    atomicAdd(gnodes, (unsigned long long)nodes);
}

static int *STEP,*CELL,*starts, nstates,ncells,nstarts, N, W=7, D=6;
static int8_t FPc[512], FPspan[128];
static int FPn;

static void print_sol(const Rec*p){
    ECtx c;
    c.STEP=STEP; c.CELL=CELL; c.FPc=FPc; c.FPspan=FPspan;
    c.FPn=FPn; c.W=W; c.N=N;
    e_init(&c, starts[p->si]);
    if(!e_replay(&c, p, N)){ fprintf(stderr,"replay fail\n"); exit(1); }
    printf("0 0");
    for(int r=1;r<=N;r++) for(int i=0;i<4;i++) printf(" %d %d", r, c.cols[r][i]);
    printf(" %d %d\n", N+1, c.cols[N][p->bj]);
}

int main(int argc,char**argv){
    FILE*f=fopen(argv[1],"r");
    N=atoi(argv[2]);
    if(argc>3) W=atoi(argv[3]);
    if(argc>4) D=atoi(argv[4]);
    if(fscanf(f,"%d %d %d",&nstates,&ncells,&nstarts)!=3) return 1;
    STEP=(int*)malloc(4*nstates*sizeof(int)); CELL=(int*)malloc(nstates*sizeof(int));
    starts=(int*)malloc(nstarts*sizeof(int));
    for(int i=0;i<4*nstates;i++) if(fscanf(f,"%d",&STEP[i])!=1) return 1;
    for(int i=0;i<nstates;i++)   if(fscanf(f,"%d",&CELL[i])!=1) return 1;
    for(int i=0;i<nstarts;i++)   if(fscanf(f,"%d",&starts[i])!=1) return 1;
    fclose(f);
    if(4*N+2!=ncells){ fprintf(stderr,"area mismatch\n"); return 1; }
    if(N+2>MAXR){ fprintf(stderr,"N too large for MAXR\n"); return 1; }
    Mask FULLM={0,0};
    for(int b=0;b<ncells;b++) mset(&FULLM,b);
    FPn = eng_gen_footprints(W, FPc, FPspan, 128);
    int lo=(argc>5)?atoi(argv[5]):0, hi=(argc>6)?atoi(argv[6]):nstarts;
    fprintf(stderr,"footprints(W=%d)=%d, starts=%d, D=%d\n",W,FPn,nstarts,D);

    // ---- phase 1 on host (tested engine) ----
    unsigned long long pcap=1ULL<<26, pn=0;
    Rec *pfx=(Rec*)malloc(pcap*sizeof(Rec));
    long long hnodes=0;
    for(int si=lo; si<hi && si<nstarts; si++){
        ECtx c;
        c.STEP=STEP; c.CELL=CELL; c.FPc=FPc; c.FPspan=FPspan;
        c.FPn=FPn; c.W=W; c.N=N; c.FULLM=FULLM;
        e_init(&c, starts[si]);
        e_search(&c, 1, D+1, si, pfx, &pn, pcap);
        hnodes += c.nodes;
    }
    if(pn>pcap){ fprintf(stderr,"prefix overflow; lower D\n"); return 1; }
    fprintf(stderr,"phase1: %llu prefixes (%lld nodes)\n",pn,hnodes);

    // ---- upload ----
    int *dSTEP,*dCELL,*dstarts; int8_t *dFPc,*dFPspan; Rec *dpfx,*dsols;
    unsigned long long *dnsol,*dnext,*dgnodes;
    unsigned long long solcap = 1ULL<<22;
    CUDA_CHECK(cudaMalloc(&dSTEP,4*nstates*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dCELL,nstates*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dstarts,nstarts*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dFPc,512)); CUDA_CHECK(cudaMalloc(&dFPspan,128));
    CUDA_CHECK(cudaMalloc(&dpfx,pn*sizeof(Rec)));
    CUDA_CHECK(cudaMalloc(&dsols,solcap*sizeof(Rec)));
    CUDA_CHECK(cudaMalloc(&dnsol,8)); CUDA_CHECK(cudaMalloc(&dnext,8)); CUDA_CHECK(cudaMalloc(&dgnodes,8));
    CUDA_CHECK(cudaMemcpy(dSTEP,STEP,4*nstates*sizeof(int),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dCELL,CELL,nstates*sizeof(int),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dstarts,starts,nstarts*sizeof(int),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dFPc,FPc,512,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dFPspan,FPspan,128,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpfx,pfx,pn*sizeof(Rec),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dnsol,0,8)); CUDA_CHECK(cudaMemset(dnext,0,8)); CUDA_CHECK(cudaMemset(dgnodes,0,8));

    // ---- launch: persistent threads, work-stealing ----
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    int threads=128, blocks=prop.multiProcessorCount*8;
    fprintf(stderr,"launching %d blocks x %d threads on %s\n",blocks,threads,prop.name);
    phase2_kernel<<<blocks,threads>>>(dSTEP,dCELL,dFPc,dFPspan,FPn,W,N,FULLM,
                                      dstarts,dpfx,pn,D,dsols,dnsol,solcap,dnext,dgnodes);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- download & print ----
    unsigned long long sn=0, gnodes=0;
    CUDA_CHECK(cudaMemcpy(&sn,dnsol,8,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gnodes,dgnodes,8,cudaMemcpyDeviceToHost));
    if(sn>solcap){ fprintf(stderr,"solution buffer overflow (%llu found)\n",sn); sn=solcap; }
    Rec *sols=(Rec*)malloc(sn*sizeof(Rec));
    CUDA_CHECK(cudaMemcpy(sols,dsols,sn*sizeof(Rec),cudaMemcpyDeviceToHost));
    for(unsigned long long k=0;k<sn;k++) print_sol(&sols[k]);
    fprintf(stderr,"nodes=%llu rawsols=%llu\n",(unsigned long long)hnodes+gnodes,sn);
    return 0;
}
