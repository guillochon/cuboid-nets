// sp_engine.h - shared simple-phase search engine, compiled both as plain C
// (host testing) and CUDA device code. Logic mirrors the validated sp_search.c.
#ifndef SP_ENGINE_H
#define SP_ENGINE_H
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#ifdef __CUDA_ARCH__
#define REC_IDX(ctr) atomicAdd(ctr, 1ULL)
#else
#define REC_IDX(ctr) ((*(ctr))++)
#endif

#define RIGHT 0
#define LEFT  1
#define DOWN  2
#define UP    3
#define MAXR   32
#define TRCAP  128
#define ENG_UNRES -1

#ifdef __CUDA_ARCH__
#define TBL(p,i) __ldg(&(p)[i])
#else
#define TBL(p,i) ((p)[i])
#endif

typedef struct { uint64_t lo, hi; } Mask;
static HD int  mtest(Mask m, int b){ return b<64 ? (int)((m.lo>>b)&1) : (int)((m.hi>>(b-64))&1); }
static HD void mset (Mask*m, int b){ if(b<64) m->lo|=1ULL<<b; else m->hi|=1ULL<<(b-64); }
static HD void mclr (Mask*m, int b){ if(b<64) m->lo&=~(1ULL<<b); else m->hi&=~(1ULL<<(b-64)); }
static HD int  meqfull(Mask m, int b, Mask full){
    Mask t=m; mset(&t,b); return t.lo==full.lo && t.hi==full.hi; }

// One record type for both prefixes (rows 1..D) and solutions (rows 1..N + bj)
typedef struct { int16_t si; int8_t bj; int8_t f[MAXR]; int8_t s[MAXR]; } Rec;

typedef struct {
    const int *STEP, *CELL;
    const int8_t *FPc;      // flattened [f*4+j]
    const int8_t *FPspan;
    int FPn, W, N;
    Mask FULLM;
    int nc[MAXR];
    int16_t cols[MAXR][4];
    int16_t st[MAXR][4];
    int8_t comp[MAXR][4];
    int8_t ncmp[MAXR];
    int8_t fs_f[MAXR], fs_s[MAXR];   // fs_s stored relative to prev-row min col
    Mask mask;
    uint16_t tr[TRCAP];
    int trn;
    long long nodes;
} ECtx;

static HD int e_idxof(ECtx*c, int r, int col){
    if((unsigned)r > (unsigned)(c->N+1)) return -1;
    int n=c->nc[r];
    if(n==4){
        if(c->cols[r][0]==col) return 0;
        if(c->cols[r][1]==col) return 1;
        if(c->cols[r][2]==col) return 2;
        if(c->cols[r][3]==col) return 3;
        return -1;
    }
    for(int i=0;i<n;i++) if(c->cols[r][i]==col) return i;
    return -1;
}

static HD int e_flood(ECtx*c, int r0){
    uint16_t q[TRCAP]; int qn=0;
    for(int i=0;i<c->nc[r0];i++) q[qn++] = (uint16_t)((r0<<2)|i);
    while(qn){
        uint16_t v=q[--qn]; int r=v>>2, i=v&3;
        if(c->st[r][i]!=ENG_UNRES) continue;
        int col=c->cols[r][i], s=-1, j;
        if((j=e_idxof(c,r-1,col))>=0 && c->st[r-1][j]>=0)      s=TBL(c->STEP,4*c->st[r-1][j]+DOWN);
        else if((j=e_idxof(c,r+1,col))>=0 && c->st[r+1][j]>=0) s=TBL(c->STEP,4*c->st[r+1][j]+UP);
        else if((j=e_idxof(c,r,col-1))>=0 && c->st[r][j]>=0)   s=TBL(c->STEP,4*c->st[r][j]+RIGHT);
        else if((j=e_idxof(c,r,col+1))>=0 && c->st[r][j]>=0)   s=TBL(c->STEP,4*c->st[r][j]+LEFT);
        if(s<0) continue;
        if((j=e_idxof(c,r-1,col))>=0 && c->st[r-1][j]>=0 && TBL(c->STEP,4*s+UP)   !=c->st[r-1][j]) return 0;
        if((j=e_idxof(c,r+1,col))>=0 && c->st[r+1][j]>=0 && TBL(c->STEP,4*s+DOWN) !=c->st[r+1][j]) return 0;
        if((j=e_idxof(c,r,col-1))>=0 && c->st[r][j]>=0   && TBL(c->STEP,4*s+LEFT) !=c->st[r][j])   return 0;
        if((j=e_idxof(c,r,col+1))>=0 && c->st[r][j]>=0   && TBL(c->STEP,4*s+RIGHT)!=c->st[r][j])   return 0;
        int b = TBL(c->CELL,s);
        if(mtest(c->mask,b)) return 0;
        if(c->trn>=TRCAP) return 0;
        c->st[r][i]=(int16_t)s; mset(&c->mask,b); c->tr[c->trn++]=v;
        if(qn>=TRCAP-4) return 0;
        if((j=e_idxof(c,r-1,col))>=0 && c->st[r-1][j]==ENG_UNRES) q[qn++]=(uint16_t)(((r-1)<<2)|j);
        if((j=e_idxof(c,r+1,col))>=0 && c->st[r+1][j]==ENG_UNRES) q[qn++]=(uint16_t)(((r+1)<<2)|j);
        if((j=e_idxof(c,r,col-1))>=0 && c->st[r][j]==ENG_UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
        if((j=e_idxof(c,r,col+1))>=0 && c->st[r][j]==ENG_UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
    }
    return 1;
}

static HD void e_unwind(ECtx*c, int mark){
    while(c->trn > mark){
        uint16_t v=c->tr[--c->trn];
        int r=v>>2, i=v&3;
        mclr(&c->mask, TBL(c->CELL,c->st[r][i]));
        c->st[r][i]=ENG_UNRES;
    }
}

static HD int e_uffind(int*p,int x){ while(p[x]!=x){p[x]=p[p[x]];x=p[x];} return x; }
static HD void e_ufunion(int*p,int a,int b){ a=e_uffind(p,a);b=e_uffind(p,b); if(a!=b)p[a]=b; }

static HD int e_place_row(ECtx*c, int r, int f, int s){
    int pr=r-1, ncand[4];
    for(int j=0;j<4;j++) ncand[j]=s+c->FPc[4*f+j];
    int touched=0, par[8];
    for(int k=0;k<8;k++) par[k]=k;
    for(int j=0;j<3;j++) if(ncand[j+1]==ncand[j]+1) e_ufunion(par,4+j,4+j+1);
    for(int i=0;i<c->nc[pr];i++){
        for(int j=0;j<4;j++) if(c->cols[pr][i]==ncand[j]){
            e_ufunion(par, c->comp[pr][i], 4+j);
            touched |= 1 << c->comp[pr][i];
        }
    }
    for(int k=0;k<c->ncmp[pr];k++) if(!((touched>>k)&1)) return 0;
    c->nc[r]=4;
    for(int j=0;j<4;j++){ c->cols[r][j]=(int16_t)ncand[j]; c->st[r][j]=ENG_UNRES; }
    int lab[8], nl=0;
    for(int k=0;k<8;k++) lab[k]=-1;
    for(int j=0;j<4;j++){
        int root=e_uffind(par,4+j);
        if(lab[root]<0) lab[root]=nl++;
        c->comp[r][j]=(int8_t)lab[root];
    }
    c->ncmp[r]=(int8_t)nl;
    return 1;
}

static HD void e_init(ECtx*c, int start_state){
    for(int r=0;r<MAXR;r++) c->nc[r]=0;
    c->mask.lo=0; c->mask.hi=0; c->trn=0; c->nodes=0;
    c->nc[0]=1; c->cols[0][0]=0; c->st[0][0]=(int16_t)start_state;
    c->comp[0][0]=0; c->ncmp[0]=1;
    mset(&c->mask, TBL(c->CELL,start_state));
}

static HD int e_replay(ECtx*c, const Rec*p, int Dp){
    for(int r=1;r<=Dp;r++){
        int pmin=c->cols[r-1][0];
        if(!e_place_row(c, r, p->f[r], pmin+p->s[r])) return 0;
        if(!e_flood(c, r)) return 0;
        c->fs_f[r]=p->f[r]; c->fs_s[r]=p->s[r];
    }
    return 1;
}

// Iterative DFS from row rstart. At r==rstop, records a Rec:
//   rstop == N+1 : solutions (rows complete; one Rec per valid bottom cap)
//   rstop <= N   : prefixes (rows 1..rstop-1 chosen; bj = -1)
// Records to out[] via atomic counter; on overflow keeps counting only.
static HD void e_search(ECtx*c, int rstart, int rstop, int si,
                        Rec*out, unsigned long long *outn, unsigned long long outcap){
    int cand[MAXR], mark[MAXR];
    int SR = 2*c->W+2;
    int r = rstart;
    cand[r]=0;
    for(;;){
        if(r == rstop){
            if(rstop == c->N+1){
                if(c->ncmp[c->N]==1){
                    for(int j=0;j<4;j++){
                        int s2=TBL(c->STEP,4*c->st[c->N][j]+DOWN);
                        int b=TBL(c->CELL,s2);
                        if(mtest(c->mask,b)) continue;
                        if(!meqfull(c->mask,b,c->FULLM)) continue;
                        unsigned long long idx = REC_IDX(outn);
                        if(idx < outcap){
                            Rec *o=&out[idx];
                            o->si=(int16_t)si; o->bj=(int8_t)j;
                            for(int k=1;k<=c->N;k++){ o->f[k]=c->fs_f[k]; o->s[k]=c->fs_s[k]; }
                        }
                    }
                }
            } else {
                unsigned long long idx = REC_IDX(outn);
                if(idx < outcap){
                    Rec *o=&out[idx];
                    o->si=(int16_t)si; o->bj=-1;
                    for(int k=1;k<rstop;k++){ o->f[k]=c->fs_f[k]; o->s[k]=c->fs_s[k]; }
                }
            }
            r--;
            if(r < rstart) break;
            e_unwind(c, mark[r]); c->nc[r]=0;
            continue;
        }
        int pmin=c->cols[r-1][0], pmax=c->cols[r-1][c->nc[r-1]-1];
        int descended=0;
        while(cand[r] < c->FPn*SR){
            int cd = cand[r]++;
            int f = cd/SR, t = cd%SR;
            int s = pmin - c->FPspan[f] + t;
            if(s > pmax){ cand[r] += SR-1-t; continue; }
            if(!e_place_row(c,r,f,s)) continue;
            c->nodes++;
            mark[r]=c->trn;
            if(e_flood(c,r)){
                c->fs_f[r]=(int8_t)f; c->fs_s[r]=(int8_t)(s-pmin);
                r++; cand[r]=0; descended=1; break;
            }
            e_unwind(c,mark[r]); c->nc[r]=0;
        }
        if(descended) continue;
        r--;
        if(r < rstart) break;
        e_unwind(c, mark[r]); c->nc[r]=0;
    }
}

// Host helper (also compiled by nvcc host pass). Keep it HD so the CUDA
// preprocessor does not drop the definition under __CUDA_ARCH__.
static HD int eng_gen_footprints(int W, int8_t*FPc, int8_t*FPspan, int maxfp){
    int n=0;
    for(int c1=1;c1<=W;c1++)for(int c2=c1+1;c2<=W;c2++)for(int c3=c2+1;c3<=W;c3++){
        int m=(1<<0)|(1<<(c1&3))|(1<<(c2&3))|(1<<(c3&3));
        if(m!=0xF) continue;
        if(n>=maxfp) return -1;
        FPc[4*n+0]=0; FPc[4*n+1]=(int8_t)c1; FPc[4*n+2]=(int8_t)c2; FPc[4*n+3]=(int8_t)c3;
        FPspan[n]=(int8_t)c3;
        n++;
    }
    return n;
}
#endif // SP_ENGINE_H
