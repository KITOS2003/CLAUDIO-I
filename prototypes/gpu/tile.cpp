// Prototype of the time steps in the graphics card, only for an empty box. Compares them with the processor.
// See run.sh for the arguments
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <algorithm>
#define CK(x) do{ VkResult r_=(x); if(r_){ printf("%s = %d\n",#x,r_); exit(1);} }while(0)
#include <glob.h>
#include <math.h>
#include "base.cpp"
#include "cut_cells.cpp"
#include "memory_arena.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"
static ThreadPool pool_; static Scene s_; static Simulation m_;
int main(int c,char**v){ int n_=atoi(v[1]),checks=atoi(v[2]); const char*only=c>3?v[3]:0;
 { size_t ss=simulationScratchSize(n_); MemoryArena a=memoryArenaCreateFromSystem(simulationArenaSize(n_,16)+ss+(80<<20)),sc=memoryArenaSplit(&a,ss); threadPoolInitialize(&pool_,&a,16); char e[256]; if(!sceneFileLoad(&s_,"prototypes/gpu/box.scene",&sc,e,256)||!simulationInitialize(&m_,&a,&sc,&pool_,8,&s_,n_,16,e,256)) fatalError("%s",e); pool_.pins_threads=true; }

 VkInstance in; VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_3; VkInstanceCreateInfo ii={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ii.pApplicationInfo=&ai; CK(vkCreateInstance(&ii,0,&in));
 uint32_t dc=8; VkPhysicalDevice ds[8],pd=0; vkEnumeratePhysicalDevices(in,&dc,ds); VkPhysicalDeviceProperties pp; for(uint32_t i=0;i<dc;i++){ vkGetPhysicalDeviceProperties(ds[i],&pp); if(pp.deviceType!=VK_PHYSICAL_DEVICE_TYPE_CPU){pd=ds[i];break;} } if(!pd) return puts("no gpu"),1;
 VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
 if(0){ printf("%s, shared memory %u, storage range %u MB\n",pp.deviceName,pp.limits.maxComputeSharedMemorySize,pp.limits.maxStorageBufferRange>>20); for(uint32_t i=0;i<mp.memoryTypeCount;i++) printf("type %u: heap %u (%lu MB) flags %x\n",i,mp.memoryTypes[i].heapIndex,(unsigned long)mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size>>20,mp.memoryTypes[i].propertyFlags); }
 float pr=1; VkDeviceQueueCreateInfo qi={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueCount=1; qi.pQueuePriorities=&pr; VkDeviceCreateInfo di={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi; VkDevice d; CK(vkCreateDevice(pd,&di,0,&d)); VkQueue q; vkGetDeviceQueue(d,0,0,&q);
 VkDescriptorSetLayoutBinding lb[2]={}; for(int i=0;i<2;i++){lb[i].binding=i;lb[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;lb[i].descriptorCount=1;lb[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;} VkDescriptorSetLayoutCreateInfo li={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; li.bindingCount=2; li.pBindings=lb; VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(d,&li,0,&dl));
 VkPushConstantRange pc={VK_SHADER_STAGE_COMPUTE_BIT,0,16}; VkPipelineLayoutCreateInfo pl={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount=1; pl.pSetLayouts=&dl; pl.pushConstantRangeCount=1; pl.pPushConstantRanges=&pc; VkPipelineLayout lay; CK(vkCreatePipelineLayout(d,&pl,0,&lay));
 VkDescriptorPoolSize ps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4}; VkDescriptorPoolCreateInfo dp={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dp.maxSets=2; dp.poolSizeCount=1; dp.pPoolSizes=&ps; VkDescriptorPool pool; CK(vkCreateDescriptorPool(d,&dp,0,&pool)); VkDescriptorSetAllocateInfo da={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; da.descriptorPool=pool; da.descriptorSetCount=2; VkDescriptorSetLayout dls[2]={dl,dl}; da.pSetLayouts=dls; VkDescriptorSet set[2]; CK(vkAllocateDescriptorSets(d,&da,set));
 VkCommandPoolCreateInfo cp={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; VkCommandPool cpool; CK(vkCreateCommandPool(d,&cp,0,&cpool)); VkCommandBufferAllocateInfo ca={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool=cpool; ca.commandBufferCount=1; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(d,&ca,&cb));
 VkQueryPoolCreateInfo qp={VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qp.queryType=VK_QUERY_TYPE_TIMESTAMP; qp.queryCount=2; VkQueryPool qu; CK(vkCreateQueryPool(d,&qp,0,&qu));

 // buffers in device memory that the processor also sees
 uint32_t ty=99; for(uint32_t i=0;i<mp.memoryTypeCount&&ty==99;i++) if((mp.memoryTypes[i].propertyFlags&0xff)==7) ty=i;
 VkBuffer bf[2]; VkDeviceMemory mem[2]; void* map[2]; size_t cap=(size_t)n_*n_*8+64; for(int i=0;i<2;i++){ VkBufferCreateInfo b={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; b.size=cap; b.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; CK(vkCreateBuffer(d,&b,0,&bf[i])); VkMemoryRequirements rq; vkGetBufferMemoryRequirements(d,bf[i],&rq); VkMemoryAllocateInfo m={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,0,rq.size,ty}; CK(vkAllocateMemory(d,&m,0,&mem[i])); CK(vkBindBufferMemory(d,bf[i],mem[i],0)); CK(vkMapMemory(d,mem[i],0,VK_WHOLE_SIZE,0,&map[i])); }
 for(int k=0;k<2;k++){ VkDescriptorBufferInfo bi[2]={{bf[k],0,VK_WHOLE_SIZE},{bf[1-k],0,VK_WHOLE_SIZE}}; VkWriteDescriptorSet w={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet=set[k]; w.descriptorCount=2; w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo=bi; vkUpdateDescriptorSets(d,1,&w,0,0); }
 const int n=n_; const size_t N=(size_t)n*n; float*u0=(float*)malloc(N*4),*v0=(float*)malloc(N*4),*u1=(float*)malloc(N*4),*v1=(float*)malloc(N*4);
 auto grab=[&](float*u,float*w){ for(int r=0;r<n;r++)for(int q_=0;q_<n;q_++){ int i=simulationCell(&m_,q_,r); u[(size_t)r*n+q_]=m_.fields.displacement[i]; w[(size_t)r*n+q_]=m_.fields.velocity[i]; } };
 grab(u0,v0); double dt=m_.time_step; if(checks) { for(int i=0;i<checks;) i+=simulationAdvance(&m_,&pool_,8,dt,checks-i,INFINITY); grab(u1,v1); }
 struct {int n; float h,c,d;} pcs={n,(float)dt,(float)m_.regular_coefficient/(float)1,(float)m_.damping};
 pcs.c=m_.regular_runs[m_.regular_run_count/2].coefficient;
 for(int T:{48,56,64,72,80}) for(int S:{2,3,4}) for(int F:{0,2}){ if(only){ char k[32]; snprintf(k,32,"%d_%d_%d",T,S,F); if(!strstr(only,k))continue; }
  char f[64]; snprintf(f,64,"build/gpu_prototype/tile_%d_%d_%d.spv",T,S,F); FILE*fp=fopen(f,"rb"); if(!fp)continue; static uint32_t code[1<<20]; size_t cs=fread(code,1,sizeof code,fp); fclose(fp);
  VkShaderModuleCreateInfo si={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize=cs; si.pCode=code; VkShaderModule sm; CK(vkCreateShaderModule(d,&si,0,&sm)); VkComputePipelineCreateInfo ci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_COMPUTE_BIT,sm,"main",0}; ci.layout=lay; VkPipeline pipe; CK(vkCreateComputePipelines(d,0,1,&ci,0,&pipe));
  auto idx=[&](int r,int c_){ return F==0?(size_t)r*n+c_:((size_t)(r/4)*(n/4)+c_/4)*16+(r%4)*4+c_%4; };
  auto put=[&](){ if(F<2){ float*b=(float*)map[0]; for(int r=0;r<n;r++)for(int k=0;k<n;k++){size_t i=idx(r,k); b[2*i]=u0[(size_t)r*n+k]; b[2*i+1]=v0[(size_t)r*n+k];} } else { for(int r=0;r<n;r+=4)for(int k=0;k<n;k+=4){ uint32_t*b=(uint32_t*)map[0]+(size_t)(r/4*(n/4)+k/4)*18; float a=1e-30f,e=1e-30f; for(int j=0;j<16;j++){size_t i=(size_t)(r+j/4)*n+k+j%4; a=fmaxf(a,fabsf(u0[i])); e=fmaxf(e,fabsf(v0[i]));} memcpy(b,&a,4); memcpy(b+1,&e,4); for(int j=0;j<16;j++){size_t i=(size_t)(r+j/4)*n+k+j%4; int x=lrintf(u0[i]/a*32767),y=lrintf(v0[i]/e*32767); b[2+j]=(x&0xffff)|((uint32_t)y<<16);} } } };
  int cur=0; auto run=[&](int passes){ VkCommandBufferBeginInfo bi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb,&bi)); vkCmdResetQueryPool(cb,qu,0,2); vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe); vkCmdPushConstants(cb,lay,VK_SHADER_STAGE_COMPUTE_BIT,0,16,&pcs); vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,qu,0); int I=T-8*S,g=(n+I-1)/I;
   for(int i=0;i<passes;i++){ vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,lay,0,1,&set[cur],0,0); vkCmdDispatch(cb,g,g,1); cur^=1; VkMemoryBarrier b={VK_STRUCTURE_TYPE_MEMORY_BARRIER,0,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT}; vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,0,0,0); }
   vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,qu,1); CK(vkEndCommandBuffer(cb)); VkSubmitInfo su={VK_STRUCTURE_TYPE_SUBMIT_INFO}; su.commandBufferCount=1; su.pCommandBuffers=&cb; CK(vkQueueSubmit(q,1,&su,0)); CK(vkQueueWaitIdle(q)); uint64_t t[2]; CK(vkGetQueryPoolResults(d,qu,0,2,16,t,8,VK_QUERY_RESULT_64_BIT)); return (t[1]-t[0])*(double)pp.limits.timestampPeriod*1e-6; };
  put(); printf("%4d tile %3d steps %d %-9s",n,T,S,F==0?"rows":F==1?"blocks":"16 bits");
  if(checks){ int left=checks/S; while(left>0){int k=left<20?left:20; run(k); left-=k;} double e=0,w=0,ev=0,wv=0; for(int r=0;r<n;r+=1)for(int k=0;k<n;k++){ float x,y; if(F<2){float*b=(float*)map[cur]+2*idx(r,k); x=b[0];y=b[1];} else { uint32_t*b=(uint32_t*)map[cur]+(size_t)(r/4*(n/4)+k/4)*18; float a[2]; memcpy(a,b,8); uint32_t z=b[2+(r%4)*4+k%4]; x=(int16_t)(z&0xffff)/32767.f*a[0]; y=(int16_t)(z>>16)/32767.f*a[1]; } size_t i=(size_t)r*n+k; e+=(x-u1[i])*(double)(x-u1[i]); w+=u1[i]*(double)u1[i]; ev+=(y-v1[i])*(double)(y-v1[i]); wv+=v1[i]*(double)v1[i]; } printf(" difference with the processor after %d steps: u %.1e v %.1e\n",checks,sqrt(e/w),sqrt(ev/wv)); }
  else { double one=run(4)/4; int k=(int)fmax(4,fmin(200,60/one)); double t[5]; for(double&x:t)x=run(k)/k/S; std::sort(t,t+5); printf(" %.3f ms per step (%.3f-%.3f)\n",t[2],t[0],t[4]); }
  fflush(stdout); vkDestroyPipeline(d,pipe,0); vkDestroyShaderModule(d,sm,0); } }
