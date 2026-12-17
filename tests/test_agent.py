import io,json,math,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from agent import Runner, BudgetStop
from core import validate
from tasks import PROFILES,profile
from vision import measure,phase_shift,taper

class FakeSEM:
    def __init__(self,a):
        self.a=a;self.submits=0;self.fail=False
        self.run={'attempts_used':0,'time_used':0,'actions_used':0}
        self.drift='';self.gun=.45
    def call(self,method,path,body=None,raw=False):
        if path.endswith('/schema'):return {'controls':[],'actions':[]}
        if path.endswith('/state') or path.endswith('/wait'):
            return {'controls':{'stageX':0.,'stageY':0.,'srot':0.},'readouts':{'frameTime':.01,'hfw':512e-8,'beam':True,'gunTransmission':self.gun,'panel':{'stageMeta':self.drift},'scan':{'frozen':False},'stage':{'x':0.,'y':0.,'tilt':0.,'rot':0.}},'run':dict(self.run)}
        if path.endswith('/image'):
            b=io.BytesIO();Image.fromarray(self.a.astype('uint16')*257).save(b,format='PNG');return b.getvalue()
        if path.endswith('/submit'):
            self.submits+=1
            if self.fail:raise RuntimeError('Response lost after possible application')
            return {'correct':True,'status':'solved','score':0}
        raise AssertionError(path)

class Tests(unittest.TestCase):
    def test_registration_direction(self):
        a=np.random.default_rng(42).normal(100,20,(128,128))
        shift,_=phase_shift(a,np.roll(a,(3,-5),(0,1)))
        np.testing.assert_allclose(shift,[-5,3],atol=.1)
    def test_measure_square(self):
        a=np.zeros((200,200),dtype='uint8');a[50:150,50:150]=200
        self.assertAlmostEqual(measure(a,[30,30,170,170],1e-8,'square_side')['value'],1e-6)
    def test_reject_distorted_particle(self):
        y,x=np.indices((200,200));a=(((x-100)/40)**2+((y-100)/20)**2<1).astype('uint8')*200
        with self.assertRaises(ValueError):measure(a,[40,60,160,140],1e-8,'particle_diameter')
    def test_taper(self):
        m=taper([[20,30],[120,30]],[[0,80],[140,80]],1e-8,.6e-6)
        self.assertAlmostEqual(m['value'],math.atan(.2/.6))
    def test_validate_units_types(self):
        schema={'controls':[{'key':'stageX','kind':'number','min':-1e-3,'max':1e-3}]}
        for x in (True,float('nan'),1.):
            with self.assertRaises(ValueError):validate({'stageX':x},schema)
    def test_formal_rejected(self):
        with self.assertRaises(ValueError):profile({'title':'Loose particle','answer':'locate'})
    def make_runner(self,label,folder):
        kind,answer,_=PROFILES[label];a=np.zeros((512,512),dtype='uint8')
        y,x=np.indices(a.shape)
        if kind=='unetched_film':a[128:384,128:384]=200
        else:a[(x-256)**2+(y-256)**2<80**2]=200
        c={'id':'demo','title':'Practice '+label,'answer_format':{'type':answer,'tolerance':.1 if answer=='measure' else 2e-6},'budget':{'time':1200,'actions':420,'attempts':3}}
        args=SimpleNamespace(auto=True,allow_submit=True,max_seconds=1100,max_writes=350,max_tokens=150000,max_steps=20)
        r=Runner(FakeSEM(a),'mock',c,args,folder);r.observe()
        box=[166,166,346,346] if kind in ('loose_particle','particle_diameter') else [100,100,412,412]
        r.execute('register_candidate',{'candidate_id':'c','bbox':box,'confidence':.95,'identity_verified':True,'sharp':True,'evidence':'Synthetic centred feature, test only.','polarity':'bright'})
        return r
    def test_nine_profile_tool_paths(self):
        for label in PROFILES:
            with self.subTest(label=label),tempfile.TemporaryDirectory() as d:
                r=self.make_runner(label,Path(d))
                if r.profile['answer']=='locate':r.execute('submit_locate',{'candidate_id':'c'})
                else:
                    if r.profile['kind']=='pillar_taper':
                        result=r.execute('measure_taper',{'candidate_id':'c','top_edge':[[160,180],[320,180]],'base_edge':[[130,300],[350,300]],'projection_verified':True,'projection_evidence':'Synthetic horizontal diameters; assumed frustum for unit test.'})
                    else:result=r.execute('measure_roi',{'candidate_id':'c','polarity':'bright'})
                    mid=json.loads(result[0]['text'])['measurement_id']
                    r.execute('submit_measurement',{'candidate_id':'c','measurement_id':mid})
                self.assertTrue(r.done);self.assertEqual(r.sem.submits,1)
                self.assertTrue((Path(d)/'0001_raw.png').exists())
                self.assertTrue((Path(d)/'last_verdict.json').exists())
    def test_pending_submit_blocks_retry(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('loose particle',Path(d));r.sem.fail=True
            with self.assertRaises(RuntimeError):r.execute('submit_locate',{'candidate_id':'c'})
            with self.assertRaises(RuntimeError):r.execute('submit_locate',{'candidate_id':'c'})
            self.assertEqual(r.sem.submits,1);self.assertTrue(r.pending.exists())
    def test_claude_tool_loop(self):
        class Block:
            def __init__(self,value):self.value=value
            def model_dump(self,**kwargs):return self.value
        class Usage:
            input_tokens=10;output_tokens=5
            def model_dump(self):return {'input_tokens':10,'output_tokens':5}
        class Messages:
            def __init__(self):self.calls=0
            def create(self,**kwargs):
                self.calls+=1
                value={'type':'tool_use','id':'tool1','name':'stop','input':{'reason':'Synthetic scripted loop completed'}}
                return SimpleNamespace(content=[Block(value)],usage=Usage())
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('loose particle',Path(d));client=SimpleNamespace(messages=Messages())
            r.run(client,'mock-model');self.assertTrue(r.done)
            self.assertEqual(r.tokens,15);self.assertEqual(client.messages.calls,1)
    def test_old_candidate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('loose particle',Path(d));r.observe()
            with self.assertRaises(ValueError):r.execute('submit_locate',{'candidate_id':'c'})
            self.assertEqual(r.sem.submits,0)

    def test_last_action_is_reserved_for_submission(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('cracked pad',Path(d))
            r.sem.run['actions_used']=419
            with self.assertRaises(BudgetStop):r.check_budget(r.fresh(),write=True)
            self.assertTrue(r.try_finalize())
            self.assertEqual(r.sem.submits,1)

    def test_late_drift_cannot_be_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('cracked pad',Path(d))
            r.sem.run['time_used']=1172
            r.sem.drift='charge drift 4.02 µm'
            self.assertFalse(r.try_finalize())
            self.assertEqual(r.sem.submits,0)

    def test_archived_measurement_finalizes_after_new_frame(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('particle diameter',Path(d))
            r.measurement('c','bright')
            r.observe()
            r.sem.run['time_used']=1172
            self.assertTrue(r.try_finalize())
            self.assertEqual(r.sem.submits,1)

    def test_manual_mode_disables_auto_finalization(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('cracked pad',Path(d))
            r.args.auto=False
            r.sem.run['time_used']=1172
            self.assertFalse(r.try_finalize())
            self.assertEqual(r.sem.submits,0)

    def test_limit_relaxation_requires_agreeing_radial_frames(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('particle diameter',Path(d))
            r.profile['tolerance']=.04
            r.candidates['c'].pop('polarity')
            c=dict(r.candidates['c'])
            r.store_measurement('c',{'value':1.02e-6,'uncertainty':.06e-6,'method':'radial_outer_edge_polygon'})
            r.sem.run['time_used']=1172
            self.assertFalse(r.try_finalize())
            r.observe()
            r.execute('register_candidate',{key:c[key] for key in ('candidate_id','bbox','confidence','identity_verified','sharp','evidence')})
            r.store_measurement('c',{'value':1.03e-6,'uncertainty':.09e-6,'method':'radial_outer_edge_polygon'})
            self.assertTrue(r.try_finalize())
            self.assertEqual(r.sem.submits,1)

    def test_loose_particle_signal_gate(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_runner('loose particle',Path(d))
            r.sem.gun=.01
            with self.assertRaises(ValueError):r.submission('c')
            self.assertEqual(r.sem.submits,0)

if __name__=='__main__':unittest.main()
