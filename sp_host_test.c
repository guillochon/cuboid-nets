// Host driver for sp_engine.h - runs the SAME iterative two-phase search the
// CUDA kernel uses, entirely on CPU, so the kernel logic is testable here.
// Usage: ./sp_host_test tablesA.txt N [W] [D] [lo] [hi] [tablesB.txt] [--holes]
// Output format identical to sp_search.c (one "r c r c ..." line per raw solution).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "sp_engine.h"

static int *STEP[2], *CELL[2], *starts[2];
static int nstates[2], ncells[2], nstarts[2], N, W=7, D=3, NB=1, g_holes=0;
static int8_t FPc[512], FPspan[128];
static int FPn;
static int8_t nbrflat[2][MAXCELLS*4];

static int is_int_token(const char *s){
    if(!s || !*s) return 0;
    if(*s=='-' || *s=='+') s++;
    if(!*s) return 0;
    for(; *s; s++) if(!isdigit((unsigned char)*s)) return 0;
    return 1;
}

static int load_tables(const char *path, int b){
    FILE*f=fopen(path,"r");
    if(!f) return 0;
    if(fscanf(f,"%d %d %d",&nstates[b],&ncells[b],&nstarts[b])!=3) return 0;
    STEP[b]=malloc(4*nstates[b]*sizeof(int));
    CELL[b]=malloc(nstates[b]*sizeof(int));
    starts[b]=malloc(nstarts[b]*sizeof(int));
    for(int i=0;i<4*nstates[b];i++) if(fscanf(f,"%d",&STEP[b][i])!=1) return 0;
    for(int i=0;i<nstates[b];i++)   if(fscanf(f,"%d",&CELL[b][i])!=1) return 0;
    for(int i=0;i<nstarts[b];i++)   if(fscanf(f,"%d",&starts[b][i])!=1) return 0;
    fclose(f);
    int seen[MAXCELLS];
    for(int i=0;i<ncells[b];i++) seen[i]=0;
    for(int s=0;s<nstates[b];s++){
        int cell=CELL[b][s];
        if(seen[cell]) continue;
        seen[cell]=1;
        for(int d=0;d<4;d++) nbrflat[b][cell*4+d]=(int8_t)CELL[b][STEP[b][4*s+d]];
    }
    return 1;
}

static void bind(ECtx *c){
    c->NB=NB; c->holes=g_holes;
    c->STEP[0]=STEP[0]; c->CELL[0]=CELL[0];
    c->STEP[1]=NB>1?STEP[1]:0; c->CELL[1]=NB>1?CELL[1]:0;
    c->FPc=FPc; c->FPspan=FPspan;
    c->FPn=FPn; c->W=W; c->N=N;
    for(int b=0;b<NB;b++){
        Mask m={0,0};
        for(int i=0;i<ncells[b];i++) mset(&m,i);
        c->FULLM[b]=m;
        c->ncells[b]=ncells[b];
        c->nbr[b]=nbrflat[b];
    }
}

static void print_sol(const Rec*p){
    ECtx c;
    bind(&c);
    c.NB=1; c.holes=0;
    int ss[2]={starts[0][p->si],0};
    e_init(&c, ss);
    if(!e_replay(&c, p, N)){ fprintf(stderr,"replay fail\n"); exit(1); }
    printf("0 0");
    for(int r=1;r<=N;r++) for(int i=0;i<4;i++) printf(" %d %d", r, c.cols[r][i]);
    printf(" %d %d\n", N+1, c.cols[N][p->bj]);
}

int main(int argc,char**argv){
    char *pos[16]; int np=0;
    for(int i=1;i<argc;i++){
        if(strcmp(argv[i],"--holes")==0) g_holes=1;
        else if(np<16) pos[np++]=argv[i];
    }
    if(np<2) return 2;
    const char *tablesB=NULL;
    if(np>=3 && !is_int_token(pos[np-1])){
        tablesB=pos[--np]; NB=2;
    }
    N=atoi(pos[1]);
    if(np>2) W=atoi(pos[2]);
    if(np>3) D=atoi(pos[3]);
    if(!load_tables(pos[0],0)) return 1;
    if(tablesB){
        if(!load_tables(tablesB,1)) return 1;
        if(ncells[0]!=ncells[1] || 4*N+2!=ncells[0]){ fprintf(stderr,"area mismatch\n"); return 1; }
    } else if(4*N+2!=ncells[0]){ fprintf(stderr,"area mismatch\n"); return 1; }
    Mask FULLM={0,0};
    for(int b=0;b<ncells[0];b++) mset(&FULLM,b);
    FPn = eng_gen_footprints(W, FPc, FPspan, 128);
    int lo=(np>4)?atoi(pos[4]):0, hi=(np>5)?atoi(pos[5]):nstarts[0];

    unsigned long long scap = 1ULL<<22, sn=0;
    Rec *sols = malloc(scap*sizeof(Rec));
    long long tnodes=0;

    if(NB==2){
        for(int si=lo; si<hi && si<nstarts[0]; si++){
            for(int sB=0; sB<nstates[1]; sB++){
                ECtx c; bind(&c);
                int ss[2]={starts[0][si], sB};
                e_init(&c, ss);
                e_search(&c, 1, N+1, si, sols, &sn, scap);
                tnodes += c.nodes;
            }
        }
    } else {
        unsigned long long pcap = 1ULL<<24, pn=0;
        Rec *pfx = malloc(pcap*sizeof(Rec));
        for(int si=lo; si<hi && si<nstarts[0]; si++){
            ECtx c; bind(&c);
            int ss[2]={starts[0][si],0};
            e_init(&c, ss);
            e_search(&c, 1, D+1, si, pfx, &pn, pcap);
            tnodes += c.nodes;
        }
        if(pn>pcap){ fprintf(stderr,"prefix overflow\n"); return 1; }
        fprintf(stderr,"phase1: %llu prefixes\n",(unsigned long long)pn);
        for(unsigned long long k=0;k<pn;k++){
            ECtx c; bind(&c);
            int ss[2]={starts[0][pfx[k].si],0};
            e_init(&c, ss);
            if(e_replay(&c, &pfx[k], D))
                e_search(&c, D+1, N+1, pfx[k].si, sols, &sn, scap);
            tnodes += c.nodes;
        }
        free(pfx);
    }
    if(sn>scap){ fprintf(stderr,"solution overflow\n"); return 1; }
    for(unsigned long long k=0;k<sn;k++) print_sol(&sols[k]);
    fprintf(stderr,"nodes=%lld rawsols=%llu\n", tnodes, (unsigned long long)sn);
    return 0;
}
