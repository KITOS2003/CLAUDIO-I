// Prints a hash of the state of every scene, to compare versions bit by bit.
// Arguments: cells per side, steps. TC is the number of threads of the preparation.
#ifndef NT
#define NT 64,
#define AT ,64
#endif
#include <glob.h> // any version can be compiled, with the current scenes
#include "base.cpp"
#include "cut_cells.cpp"
#include "memory_arena.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"
#ifndef TC
#define TC 8
#endif
// Older versions don't have the layers of the absorbing edges
template <typename S> static int cellIndex(const S& m, int column, int row) {
    if constexpr (requires { m.first_row; }) return (row + m.first_row) * m.stride + column + m.first_column;
    else return row * m.stride + column;
}
int main(int, char** v){ int n=atoi(v[1]), steps=atoi(v[2]); size_t ss=simulationScratchSize(n); MemoryArena a=memoryArenaCreateFromSystem(simulationArenaSize(n AT)+ss+(64<<20)); MemoryArena sc=memoryArenaSplit(&a,ss);
 static Scene s; static Simulation m; char e[256]; const char* names[]={"obstacles","heart","ellipse","parabola","periodic","lens"};
 static ThreadPool p; threadPoolInitialize(&p,&a,16);
 size_t st=a.used; for(const char* name: names){ a.used=st; char f[99]; snprintf(f,99,"scenes/*/%s.scene",name); glob_t found; if(glob(f,0,nullptr,&found)) fatalError("%s is missing",f); if(!sceneFileLoad(&s,found.gl_pathv[0],&sc,e,256)||!simulationInitialize(&m,&a,&sc,&p,TC,&s,n,NT e,256)) fatalError("%s",e);
 for(int i=0;i<steps;) i+=simulationAdvance(&m,&p,8,m.time_step,steps-i<9?steps-i:9,INFINITY);
 unsigned long h=1469598103934665603ul; for(int r=1;r<=n;r++)for(int c=1;c<=n;c++){Real* qs[2]={&m.fields.displacement[cellIndex(m,c,r)],&m.fields.velocity[cellIndex(m,c,r)]}; for(Real* q:qs){unsigned long b;b=0;memcpy(&b,q,sizeof(*q));h=(h^b)*1099511628211ul;}} printf("%s %016lx\n",name,h);} }
