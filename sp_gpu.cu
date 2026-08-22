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
#include <ctime>
#include <unistd.h>
#include "sp_engine.h"

#define CUDA_CHECK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); exit(1);} }while(0)

static double wall_now(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void print_gpu_progress(double elapsed, unsigned long long done, unsigned long long total,
                               unsigned long long sn, unsigned long long gnodes,
                               unsigned long long *prev_done, unsigned long long *prev_nodes, double *prev_t)
{
    double dt = elapsed - *prev_t;
    double pfx_s = (dt > 0.0) ? (double)(done - *prev_done) / dt : 0.0;
    double node_s = (dt > 0.0) ? (double)(gnodes - *prev_nodes) / dt : 0.0;
    double pct = total ? 100.0 * (double)done / (double)total : 0.0;
    if(dt > 0.0 && pfx_s > 0.0 && done < total){
        double eta = (double)(total - done) / pfx_s;
        fprintf(stderr,
            "gpu %.0fs  pfx %llu/%llu (%.2f%%)  rawsols=%llu  gnodes=%llu  %.1f pfx/s  %.2f Mnodes/s  ETA %.0fs\n",
            elapsed, done, total, pct, sn, gnodes, pfx_s, node_s/1e6, eta);
    } else {
        fprintf(stderr,
            "gpu %.0fs  pfx %llu/%llu (%.2f%%)  rawsols=%llu  gnodes=%llu\n",
            elapsed, done, total, pct, sn, gnodes);
    }
    fflush(stderr);
    *prev_done = done;
    *prev_nodes = gnodes;
    *prev_t = elapsed;
}

__global__ void phase2_kernel(const int* __restrict__ STEP, const int* __restrict__ CELL,
                              const int8_t* __restrict__ FPc, const int8_t* __restrict__ FPspan,
                              int FPn, int W, int N, Mask FULLM,
                              const int*starts,
                              const Rec*pfx, unsigned long long npfx, int D,
                              Rec*sols, unsigned long long*nsol, unsigned long long solcap,
                              unsigned long long*next, unsigned long long*gnodes, int rstop)
{
    ECtx c;
    e_bind_single(&c, STEP, CELL, FULLM, 0);
    c.FPc=FPc; c.FPspan=FPspan;
    c.FPn=FPn; c.W=W; c.N=N;
    for(;;){
        unsigned long long k = atomicAdd(next, 1ULL);
        if(k >= npfx) break;
        int ss = starts[pfx[k].si];
        e_init(&c, &ss);
        if(e_replay(&c, &pfx[k], D))
            e_search(&c, D+1, rstop, pfx[k].si, sols, nsol, solcap);
        atomicAdd(gnodes, (unsigned long long)c.nodes);
    }
}

static int *STEP,*CELL,*starts, nstates,ncells,nstarts, N, W=7, D=6;
static int8_t FPc[512], FPspan[128];
static int FPn;

static void print_sol(const Rec*p){
    ECtx c;
    Mask FULLM={0,0};
    for(int b=0;b<ncells;b++) mset(&FULLM,b);
    e_bind_single(&c, STEP, CELL, FULLM, ncells);
    c.FPc=FPc; c.FPspan=FPspan;
    c.FPn=FPn; c.W=W; c.N=N;
    int ss[2]={starts[p->si],0};
    e_init(&c, ss);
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
        e_bind_single(&c, STEP, CELL, FULLM, ncells);
        c.FPc=FPc; c.FPspan=FPspan;
        c.FPn=FPn; c.W=W; c.N=N;
        int ss[2]={starts[si],0};
        e_init(&c, ss);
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
    CUDA_CHECK(cudaFuncSetCacheConfig(phase2_kernel, cudaFuncCachePreferL1));
    CUDA_CHECK(cudaFuncSetAttribute(phase2_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, 0));
    int threads=128, blocks=prop.multiProcessorCount*8;
    fprintf(stderr,"launching %d blocks x %d threads on %s\n",blocks,threads,prop.name);
    cudaStream_t exec, poll;
    CUDA_CHECK(cudaStreamCreate(&exec));
    CUDA_CHECK(cudaStreamCreate(&poll));
    unsigned long long *hclaimed, *hsn, *hgnodes;
    CUDA_CHECK(cudaHostAlloc(&hclaimed, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hsn, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hgnodes, 8, cudaHostAllocDefault));
    cudaEvent_t done;
    CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    phase2_kernel<<<blocks,threads,0,exec>>>(dSTEP,dCELL,dFPc,dFPspan,FPn,W,N,FULLM,
                      dstarts,dpfx,pn,D,dsols,dnsol,solcap,dnext,dgnodes,N+1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(done, exec));

    unsigned long long prev_done=0, prev_nodes=0;
    double t0 = wall_now(), prev_t = t0, last_print = -1e9;
    cudaError_t qst;
    while((qst = cudaEventQuery(done)) == cudaErrorNotReady){
        double now = wall_now();
        if(now - last_print >= 60.0){
            CUDA_CHECK(cudaMemcpyAsync(hclaimed,dnext,8,cudaMemcpyDeviceToHost,poll));
            CUDA_CHECK(cudaMemcpyAsync(hsn,dnsol,8,cudaMemcpyDeviceToHost,poll));
            CUDA_CHECK(cudaMemcpyAsync(hgnodes,dgnodes,8,cudaMemcpyDeviceToHost,poll));
            CUDA_CHECK(cudaStreamSynchronize(poll));
            unsigned long long inflight = (unsigned long long)blocks * threads;
            unsigned long long done_pfx = *hclaimed >= pn + inflight ? pn :
                (*hclaimed > inflight ? *hclaimed - inflight : 0);
            if(done_pfx > pn) done_pfx = pn;
            print_gpu_progress(now - t0, done_pfx, pn, *hsn, *hgnodes, &prev_done, &prev_nodes, &prev_t);
            last_print = now;
        }
        sleep(1);
    }
    if(qst != cudaSuccess) CUDA_CHECK(qst);
    CUDA_CHECK(cudaStreamSynchronize(exec));
    CUDA_CHECK(cudaEventDestroy(done));
    CUDA_CHECK(cudaStreamDestroy(exec));
    CUDA_CHECK(cudaStreamDestroy(poll));
    CUDA_CHECK(cudaFreeHost(hclaimed));
    CUDA_CHECK(cudaFreeHost(hsn));
    CUDA_CHECK(cudaFreeHost(hgnodes));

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
