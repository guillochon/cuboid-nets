// Host driver for sp_engine.h - runs the SAME iterative two-phase search the
// CUDA kernel uses, entirely on CPU, so the kernel logic is testable here.
// Usage: ./sp_host_test tables.txt N [W] [D] [lo] [hi]
// Output format identical to sp_search.c (one "r c r c ..." line per raw solution).
#include <stdio.h>
#include <stdlib.h>
#include "sp_engine.h"

static int *STEP,*CELL,*starts, nstates,ncells,nstarts, N, W=7, D=3;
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
    STEP=malloc(4*nstates*sizeof(int)); CELL=malloc(nstates*sizeof(int));
    starts=malloc(nstarts*sizeof(int));
    for(int i=0;i<4*nstates;i++) if(fscanf(f,"%d",&STEP[i])!=1) return 1;
    for(int i=0;i<nstates;i++)   if(fscanf(f,"%d",&CELL[i])!=1) return 1;
    for(int i=0;i<nstarts;i++)   if(fscanf(f,"%d",&starts[i])!=1) return 1;
    fclose(f);
    if(4*N+2!=ncells){ fprintf(stderr,"area mismatch\n"); return 1; }
    Mask FULLM={0,0};
    for(int b=0;b<ncells;b++) mset(&FULLM,b);
    FPn = eng_gen_footprints(W, FPc, FPspan, 128);
    int lo=(argc>5)?atoi(argv[5]):0, hi=(argc>6)?atoi(argv[6]):nstarts;

    // phase 1: prefixes to depth D
    unsigned long long pcap = 1ULL<<24, pn=0;
    Rec *pfx = malloc(pcap*sizeof(Rec));
    long long tnodes=0;
    for(int si=lo; si<hi && si<nstarts; si++){
        ECtx c;
        c.STEP=STEP; c.CELL=CELL; c.FPc=FPc; c.FPspan=FPspan;
        c.FPn=FPn; c.W=W; c.N=N; c.FULLM=FULLM;
        e_init(&c, starts[si]);
        e_search(&c, 1, D+1, si, pfx, &pn, pcap);
        tnodes += c.nodes;
    }
    if(pn>pcap){ fprintf(stderr,"prefix overflow\n"); return 1; }
    fprintf(stderr,"phase1: %llu prefixes\n",(unsigned long long)pn);

    // phase 2: complete each prefix (this is exactly the kernel body)
    unsigned long long scap = 1ULL<<22, sn=0;
    Rec *sols = malloc(scap*sizeof(Rec));
    for(unsigned long long k=0;k<pn;k++){
        ECtx c;
        c.STEP=STEP; c.CELL=CELL; c.FPc=FPc; c.FPspan=FPspan;
        c.FPn=FPn; c.W=W; c.N=N; c.FULLM=FULLM;
        e_init(&c, starts[pfx[k].si]);
        if(e_replay(&c, &pfx[k], D))
            e_search(&c, D+1, N+1, pfx[k].si, sols, &sn, scap);
        tnodes += c.nodes;
    }
    if(sn>scap){ fprintf(stderr,"solution overflow\n"); return 1; }
    for(unsigned long long k=0;k<sn;k++) print_sol(&sols[k]);
    fprintf(stderr,"nodes=%lld rawsols=%llu\n", tnodes, (unsigned long long)sn);
    return 0;
}
