// Prints the time of the preparation and the milliseconds per step.
// Arguments: cells per side, threads, seconds, streaming stores (0, 1 or 2 for
// automatic), columns per block (0 for automatic).
#include "base.cpp"
#include "cut_cells.cpp"
#include "memory_arena.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"
static double seconds(){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
#define A(n) simulationArenaSize(n,16)
#define N 16,
int main(int,char** v){ int n=atoi(v[1]),t=atoi(v[2]); size_t ss=simulationScratchSize(n); MemoryArena a=memoryArenaCreateFromSystem(A(n)+ss+(80<<20)); MemoryArena sc=memoryArenaSplit(&a,ss);
 static ThreadPool p; threadPoolInitialize(&p,&a,16); static Scene s; static Simulation m; double init_s=-seconds(); char e[256]; if(!sceneFileLoad(&s,"scenes/basics/obstacles.scene",&sc,e,256)||!simulationInitialize(&m,&a,&sc,&p,t,&s,n,N e,256)) fatalError("%s",e); init_s+=seconds();
 p.pins_threads=true; if(atoi(v[5])) m.columns_per_block=atoi(v[5]); if(atoi(v[4])<2) m.min_streaming_cells=atoi(v[4])?0:1<<30; else fprintf(stderr,"from %d ",m.min_streaming_cells); fprintf(stderr,"init %.2f s\n",init_s);
 simulationAdvance(&m,&p,t,m.time_step,n>1024?2:10,INFINITY); double x=seconds(); int k=simulationAdvance(&m,&p,t,m.time_step,1<<30,atof(v[3])); printf("%.6f\n",(seconds()-x)/k*1e3); }
