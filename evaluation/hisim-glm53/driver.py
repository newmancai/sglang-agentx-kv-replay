import os,sys,json,time,hashlib,array,random,heapq
from pathlib import Path
def load(p):return json.loads(Path(p).read_bytes())
def rid(i,j):return f's{i:02d}t{j}'
def install():
    import torch
    from sglang_simulator.simulation.sglang import scheduler as sim
    out=Path(os.environ['WEKA_OUT'])
    events=open(out/'events.jsonl','a',buffering=1)
    def emit(event,**kw):
        events.write(json.dumps(dict(event=event,t=sim.StateManager.get_global_clock(),**kw),default=str)+'\n')
    plans=load('plan.json')['cases']
    state=dict(seen=set(),ends={},counter=0)
    def pump():
        for i,(k,a) in enumerate(state['plan'].items()):
            if k not in state['pending'] or any(p not in state['ends'] for p,lag in a['wait']):
                continue
            t=max([a['start']/1e9]+[state['ends'][p]+lag/1e9 for p,lag in a['wait']])
            r=state['pending'].pop(k)
            r.sampling_params.custom_params['simulation']['created_time']=t
            heapq.heappush(state['disp'].future_queue,(t,i,r))
            emit('release',key=k,due=t)
    raw=sim.ReqDispatcher.dispatch
    def dispatch(self):
        if self.offline_recv_all_requests and self.future_queue and not state.get('active'):
            pending={x[2].rid:x[2] for x in self.future_queue}
            prefix=next(iter(pending)).split(':')[0]
            case=prefix.split('_')[0]
            plan={prefix+':'+str(i):dict(a,wait=[(prefix+':'+str(j),lag) for p,lag in a['wait'] for j,b in enumerate(plans[case]) if b['key']==p]) for i,a in enumerate(plans[case])}
            assert pending.keys()==plan.keys()
            state.update(active=True,disp=self,plan=plan,pending=pending,ends={})
            self.future_queue.clear()
            emit('begin',name=prefix)
            pump()
        return raw(self)
    sim.ReqDispatcher.dispatch=dispatch
    original=sim.C_SchedulerHook.hook
    def hook(cls,target):
        original(target)
        select=target.get_new_batch_prefill
        commit=target.process_batch_result
        def prefill(self,*args,**kw):
            if not state.get('observed'):
                state['observed']=True
                tr=self.tree_cache
                emit('runtime',device=str(self.device),gpus=torch.cuda.device_count(),tree=type(tr).__name__,
                     core=type(tr.tree_core).__name__,tokens=self.max_total_num_tokens,page=self.page_size,
                     running=self.max_running_requests,allocator=type(self.token_to_kv_pool_allocator).__name__,
                     args={k:getattr(self.server_args,k,None) for k in 'max_mamba_cache_size mamba_track_interval hybrid_cache_checkpoints_level mamba_radix_cache_strategy enable_hierarchical_cache hicache_size kv_cache_dtype disable_overlap_schedule chunked_prefill_size schedule_policy radix_eviction_policy enable_unified_memory'.split()})
            return select(self,*args,**kw)
        def finish(self,batch,result,*args,**kw):
            reqs=tuple(batch.reqs)
            ret=commit(self,batch,result,*args,**kw)
            for r in reqs:
                k=r.rid
                if r.finished() and k not in state['seen']:
                    state['seen'].add(k)
                    emit('end',key=k,n=len(r.origin_input_ids),out=len(r.output_ids),hits=r.cached_tokens,
                         device=getattr(r,'cached_tokens_device',None),host=getattr(r,'cached_tokens_host',None),
                         extra=r.extra_key,planner=self.schedule_planner._waiting_prefix_refresh_calls)
                    if k in state.get('plan',{}):
                        state['ends'][k]=sim.StateManager.get_global_clock()
                        pump()
                        if len(state['ends'])==len(state['plan']):
                            state['active']=False
            return ret
        target.get_new_batch_prefill=prefill
        target.process_batch_result=finish
    sim.C_SchedulerHook.hook=classmethod(hook)
def main(tag,mode,case,draws='012345678'):
    from blocks import block_tokens
    info=load('plan.json')
    for p,digest in info['blobs'].items():
        b=(Path('/sgl-workspace/sglang')/p).read_bytes()
        assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==digest,p
    ms,per=info['linear'] if mode=='cal' else (10,0)
    rep=case
    out=Path('results').resolve()/tag
    out.mkdir()
    (out/'prom').mkdir()
    cfg={'platform':{'accelerator':{'name':'h200','hbm_capacity_gb':141},'disk_read_bandwidth_gb':8,'disk_write_bandwidth_gb':8,
            'memory_read_bandwidth_gb':64,'memory_write_bandwidth_gb':64,'num_device_per_node':8},
         'predictor':{'name':'linear','base_ms':float(ms),'per_token_ms':float(per)},'scheduler':{'backend_name':'sglang','ignore_cpu_overhead':True}}
    (out/'simulation.json').write_text(json.dumps(cfg))
    os.environ.update(WEKA_OUT=str(out),WEKA_MODE=mode,WEKA_REP=rep,SGLANG_SIMULATOR_CONFIG_PATH=str(out/'simulation.json'),
        SGLANG_SIMULATOR_OUTPUT_MODE='OFFLINE',SGLANG_SIMULATOR_OUTPUT_DIR=str(out),PROMETHEUS_MULTIPROC_DIR=str(out/'prom'))
    import torch
    assert torch.cuda.device_count()==0 and not torch.cuda.is_available()
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils.network import get_free_port_below_ephemeral
    from sglang_simulator.dataset import GenericRequest,SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig
    import sglang_simulator
    cap,run,slots=163840,2,128
    cli=['--model-path','/work/model','--host','127.0.0.1','--port',str(get_free_port_below_ephemeral())]+f"""
    --skip-tokenizer-init --disable-multimodal --device cpu --load-format dummy --tp-size 4
    --context-length 98304 --max-total-tokens {cap} --max-running-requests {run}
    --chunked-prefill-size 4096 --max-prefill-tokens 16384 --page-size 256 --kv-cache-dtype bfloat16
    --max-mamba-cache-size {slots} --mamba-ssm-dtype float32 --mamba-radix-cache-strategy extra_buffer_lazy
    --mamba-track-interval 256 --hybrid-cache-checkpoints-level 2 --schedule-policy fcfs
    --radix-eviction-policy lru --mamba-backend triton --linear-attn-backend triton
    --attention-backend triton --disable-prefill-cuda-graph --disable-decode-cuda-graph
    --mem-fraction-static 0.75 --enable-metrics""".split()
    plan=info['cases'][case]
    ids=[]
    for a in plan:
        x=[v for b in a['blocks'] for v in block_tokens(a['tree'],b)]
        assert len(x)==a['n'] and hashlib.sha256(array.array('I',x)).hexdigest()==a['sha256']
        ids.append(x)
    start=time.monotonic()
    args=prepare_server_args(cli)
    runner=SGLangBenchmarkRunner(server_args=args,output_dir=str(out))
    try:
        for j in map(int,draws):
            prefix=f'{case}_{j}'
            runner.flush_cache()
            reqs=[GenericRequest(token_ids=x.copy(),input_length=len(x),output_length=a['outputs'][j],custom_params={'created_time':0.},extra_args={'rid':prefix+':'+str(i)}) for i,(x,a) in enumerate(zip(ids,plan))]
            metrics=runner.benchmark(BenchmarkConfig(request_rate=10,ignore_request_timestamp=False),SimpleDataset(reqs=reqs))
            records=[json.loads(l) for l in (out/'events.jsonl').read_text().splitlines()]
            ends={r['key']:r for r in records if r['event']=='end' and r['key'].startswith(prefix+':')}
            assert len(ends)==metrics['completed']==len(plan),(len(ends),metrics['completed'])
            for i,a in enumerate(plan):
                e=ends[prefix+':'+str(i)]
                assert (e['n'],e['out'])==(a['n'],a['outputs'][j]),e
            assert ends[prefix+':0']['hits']==0
            print('FINISHED',prefix,sum(r['hits'] for r in ends.values()),time.monotonic()-start)
        data=dict(tag=tag,mode=mode,case=case,draws=draws,seconds=time.monotonic()-start,cli=cli,source=sglang_simulator.__file__,
                hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['driver.py','plan.json','model/config.json','blocks.py',str(out/'events.jsonl'),str(out/'simulation.json')]})
        (out/'sealed.json').write_text(json.dumps(data))
        print('SEALED',tag)
    finally:runner.shutdown()
if __name__=='__mp_main__' and 'WEKA_OUT' in os.environ:install()
if __name__=='__main__':main(*sys.argv[1:])
