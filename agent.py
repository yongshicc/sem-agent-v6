"""Claude SEM Agent v2 — nine Practice profiles, measured tools, auditable runs."""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import time
from pathlib import Path
from urllib.parse import quote
import numpy as np
from PIL import Image
from dotenv import load_dotenv
from core import SEM, SEMError, BaseRunner, validate
from budget import model_timeout, reserve_actions
from coverage import region_from_image, next_region_step, inside_region
from tasks import profile, SYSTEM
from vision import box_pixels, sharpness, particle_edge_strength, measure, phase_shift, taper, line_anomalies
from blob_scan import bright_blobs


class BudgetStop(RuntimeError): pass


def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def tool(name,description,props,required=()):
    return {'name':name,'description':description,'input_schema':{'type':'object','properties':props,
            'required':list(required),'additionalProperties':False}}
S={'type':'string'};N={'type':'number'};B={'type':'boolean'}
BOX={'type':'array','items':N,'minItems':4,'maxItems':4}
EDGE={'type':'array','items':{'type':'array','items':N,'minItems':2,'maxItems':2},'minItems':2,'maxItems':2}
TOOLS=[
 tool('survey_next','Move to next unvisited overlapping tile within the selected image-derived search region; use only after usable imaging.',{}),
 tool('define_search_region','Map a landmark bounding box visible on this flat overview into a bounded stage search region. For metalens, enclose the entire circular lens, excluding the separate test square. Define each electrode bank or stepped window separately.',{'region_id':S,'bbox':BOX,'label':S,'feature':{'type':'string','enum':['metalens','electrode_bank','track_window','test_area','other']}},('region_id','bbox','label','feature')),
 tool('select_search_region','Select a previously defined region before continuing overlapping scans.',{'region_id':S},('region_id',)),
 tool('auto_survey','Scan a bounded group of overlapping tiles without separate model calls; stop on a proposed defect or a region boundary. Returns a fresh frame for visual verification.',{}),
 tool('observe','Acquire a complete NEW SEM frame; resumes frozen scan and beam if needed. Uses instrument time.',{}),
 tool('set_controls','Set schema-listed controls in SI; validates range. Reacquires full image.',{'values':{'type':'object'},'reason':S},('values','reason')),
 tool('instrument_action','Only beamOn/beamOff/resume/freeze/beamShiftReset/zeroStig, and only if present in schema. No auto corrections.',{'name':S,'reason':S},('name','reason')),
 tool('relax_charge','Temporarily switch off the beam and allow charge to dissipate for 5–30s. Resume and reacquire. Use when physical charge drift exceeds coordinate tolerance.',{'seconds':N},('seconds',)),
 tool('view_roi','View original-pixel crop with full-frame origin; does not irradiate or create a new frame.',{'bbox':BOX},('bbox',)),
 tool('register_candidate','Record latest-frame candidate and visual identity evidence. Re-register after imaging/moving. confidence is your estimate, not ground truth.',
      {'candidate_id':S,'bbox':BOX,'confidence':N,'identity_verified':B,'sharp':B,'evidence':S,'polarity':{'type':'string','enum':['bright','dark']}},('candidate_id','bbox','confidence','identity_verified','sharp','evidence')),
 tool('calibrate_stage','Probe small stage X/Y motions, register images, restore stage and calculate empirical 2x2 Jacobian. Four writes and three acquisitions; use distinctive texture.',{'step_m':N},('step_m',)),
 tool('center_candidate','Use valid empirical Jacobian to move CURRENT registered candidate centre to image centre. Reacquires image; visually verify and re-register.',{'candidate_id':S},('candidate_id',)),
 tool('revisit_candidate','Return to a previously recorded candidate stage coordinate. Does not verify its identity; reacquire and inspect.',{'candidate_id':S},('candidate_id',)),
 tool('focus_sweep','Compare3–7 bounded focus values at a fixed ROI; refuse large feature drift. Heuristic, never proof of sharpness.',{'bbox':BOX,'values_m':{'type':'array','items':N,'minItems':3,'maxItems':7}},('bbox','values_m')),
 tool('optimize_particle_image','At a centred, verified particle, run small bounded focus and stigmation sweeps using fresh images. Re-register on the returned frame.',{'candidate_id':S},('candidate_id',)),
 tool('measure_roi','Measure square side or circular equivalent-area particle diameter using ROI segmentation, on flat stage. Include background margin. Returns estimate and uncertainty lower bound.',
      {'candidate_id':S,'polarity':{'type':'string','enum':['bright','dark']}},('candidate_id','polarity')),
 tool('measure_taper','Estimate circular-frustum sidewall angle from visually resolved top/base horizontal diameter endpoints. Requires verified projection; model assertion is not independent proof.',
      {'candidate_id':S,'top_edge':EDGE,'base_edge':EDGE,'projection_verified':B,'projection_evidence':S},('candidate_id','top_edge','base_edge','projection_verified','projection_evidence')),
 tool('submit_locate','Submit CURRENT stage position, only after latest-frame identity, size, centring and sharpness checks. One pending request, never retry unknown outcome.',{'candidate_id':S},('candidate_id',)),
 tool('submit_measurement','Submit a measured estimate with image evidence. In the final window, same-session saved evidence is eligible. Check uncertainty/identity/units.',{'candidate_id':S,'measurement_id':S},('candidate_id','measurement_id')),
 tool('stop','Stop locally with reason; preserve server run. Does NOT pause wall-clock budget.',{'reason':S},('reason',))
]


def txt(value):return [{'type':'text','text':json.dumps(value,ensure_ascii=False)}]


class Runner(BaseRunner):
    def __init__(self,sem,sid,challenge,args,folder):
        folder.mkdir(parents=True,exist_ok=True)
        super().__init__(sem,sid,challenge,args,folder)
        self.profile=profile(challenge) if challenge else {'kind':'sandbox','answer':None,'instruction':'Practise observing and centring; no submissions.'}
        self.candidates={};self.measurements={};self.jacobian=None;self.pixels=None
        self.pending=folder/'pending_submission.json';self.book=folder/'book.json'
        self.submitted=set();self.observations=[];self.last_result={};self.stage_blocked=False
        self.particle_optimization=None
        self.roi_frame=None;self.roi_count=0
        self.search_regions={};self.active_region=None
        self.focus_history=set()
        self.proposal_cache={}
        self.finished_reason=None
        if self.book.exists():
            saved=json.loads(self.book.read_text());self.candidates=saved.get('candidates',{})
            self.submitted=set(saved.get('submitted_hashes',[]));self.tokens=saved.get('tokens',0)
            self.frame=saved.get('frame',0)
            self.stage_blocked=False  # A failed precision calibration must never block coarse survey.
            self.observations=saved.get('observations',[])
            self.particle_optimization=saved.get('particle_optimization')
            self.search_regions=saved.get('search_regions',{})
            self.active_region=saved.get('active_region')
            self.focus_history=set(saved.get('focus_history',[]))
            # Only versioned evidence explicitly tied to this exact Session is reusable.
            self.measurements={mid:m for mid,m in saved.get('latest_measurements',{}).items()
                               if m.get('session_id')==sid and m.get('evidence')}
            # Never reuse stale image identities, measurements or calibration after restart.
            for c in self.candidates.values():c['frame']=-1
        atomic(folder/'session.json',{'id':sid,'challenge':challenge,'profile':self.profile})

    def checkpoint(self):
        atomic(self.book,{'session_id':self.sid,'frame':self.frame,'tokens':self.tokens,'candidates':self.candidates,
                        'submitted_hashes':sorted(self.submitted),'latest_measurements':self.measurements,
                        'latest_state':self.state,'observations':self.observations[-600:],'stage_blocked':self.stage_blocked,
                        'particle_optimization':self.particle_optimization,'search_regions':self.search_regions,
                        'active_region':self.active_region,'focus_history':sorted(self.focus_history),
                        'finished_reason':self.finished_reason})

    def optimize_particle_image(self,cid):
        self.fresh();c=self.candidate(cid)
        if self.profile['kind'] not in ('loose_particle','particle_diameter') or not c['identity_verified']:
            raise ValueError('Verify the particle on the latest frame first')
        box=c['bbox'];l,t,r,b=box;h,w=self.pixels.shape
        if max(abs((l+r)/2-w/2),abs((t+b)/2-h/2))>min(h,w)*.15:
            raise ValueError('Centre the particle before optimization')
        state=self.sem.call('GET',self.path+'/state')
        self.reserve(4,4)
        if not self.confirm('Optimize gun transmission, particle focus and stigmation?'):
            return txt('Declined')
        controls={v['key']:v for v in self.schema['controls']}
        def bounded(key,values):
            spec=controls[key]
            return sorted({float(min(spec.get('max',math.inf),max(spec.get('min',-math.inf),v))) for v in values})
        report={'candidate_id':cid,'starting_frame':self.frame,'stage':state['readouts']['stage'],'sweeps':{}}
        # A previous formal run lost minutes to a mandatory 32-write optimization.
        # Limit the operation to small coordinate-descent sweeps with final-answer reserve.
        wd=float(state['readouts']['stage']['wd'])
        dof=self.depth_of_field(state) or .00002
        focus_step=min(6e-5,max(1e-7,dof))
        for key,step in (('focus',focus_step),('stigX',.06),('stigY',.06)):
            if key not in controls:continue
            live=self.sem.call('GET',self.path+'/state')
            remaining=self.budget(live)['effective_seconds_left']
            if remaining is not None and remaining<=70:
                report['stopped']='reserve final decision time';break
            try:self.reserve(4,4)
            except ValueError:
                report['stopped']='reserve final answer action';break
            old=float(self.state['controls'][key])
            center=wd if key=='focus' else old
            options=bounded(key,[center-step,center,center+step])
            baseline=float(particle_edge_strength(self.pixels,box))
            best=(baseline,old)
            scores=[best]
            for value in options:
                if value==self.state['controls'][key]:continue
                self.write_controls({key:value});self.observe()
                score=float(particle_edge_strength(self.pixels,box))
                scores.append((score,value))
                if score>best[0]:best=(score,value)
            if best[1]!=self.state['controls'][key]:
                self.write_controls({key:best[1]});self.observe()
            report['sweeps'][key]=scores
        report['final_frame']=self.frame
        report['final_edge_strength']=float(particle_edge_strength(self.pixels,box))
        report['gun_transmission']=self.state['readouts'].get('gunTransmission')
        report['controls']={k:self.state['controls'].get(k) for k in ('focus','stigX','stigY','gtX','gtY')}
        self.particle_optimization=report;self.log('particle_optimization',report);self.checkpoint()
        return txt(report)

    @staticmethod
    def depth_of_field(state):
        lens=state['readouts'].get('panel',{}).get('lensMeta','')
        match=re.search(r'DoF\s*≈\s*([0-9.]+)\s*(nm|µm|μm|mm)',lens)
        if not match:return None
        return float(match.group(1))*{'nm':1e-9,'µm':1e-6,'μm':1e-6,'mm':1e-3}[match.group(2)]

    def check_budget(self,state,write=False,extra_time=0,submission=False):
        try:super().check_budget(state,write,extra_time,submission)
        except ValueError as e:raise BudgetStop(str(e)) from e

    def reserve(self,writes,frames=1):
        state=self.sem.call('GET',self.path+'/state');self.check_budget(state)
        budget=self.budget(state)
        reserve_actions(budget, writes, keep_submission=bool(self.challenge and self.args.allow_submit))
        seconds=(state['readouts'].get('frameTime',1.3)+.05)*frames
        left=budget['effective_seconds_left']
        if left is not None and seconds+10>=left:
            raise ValueError('Not enough time for this compound tool; select a smaller operation')

    def fresh(self):
        state=self.sem.call('GET',self.path+'/state');self.check_budget(state)
        if self.state and state.get('controls')!=self.state.get('controls'):
            raise ValueError('Controls changed after latest image; call observe first')
        return state

    def signature(self):
        # Stage mapping depends on geometry, magnification and image dimensions.
        keys=('rot','tilt','srot','mag','res','bsX','bsY','wd')
        return json.dumps({k:self.state.get('controls',{}).get(k) for k in keys},sort_keys=True)

    def write_controls(self,values):
        validate(values,self.schema)
        state=self.sem.call('GET',self.path+'/state');self.check_budget(state,write=True)
        self.local_writes+=1;self.log('write_requested',{'values':values})
        result=self.sem.call('POST',self.path+'/controls',{'values':values})
        self.log('write_result',result)
        if not result.get('ok',False) or result.get('errors'):
            raise RuntimeError('Instrument partly refused controls; stop and inspect logged result')
        return result

    def action(self,name):
        allowed={'beamOn','beamOff','resume','freeze','beamShiftReset','zeroStig'}
        if name not in allowed or name not in self.schema.get('actions',[]):raise ValueError('Action unavailable or excluded')
        state=self.sem.call('GET',self.path+'/state');self.check_budget(state,write=True)
        self.local_writes+=1;self.log('action_requested',name)
        result=self.sem.call('POST',self.path+'/actions',{'name':name});self.log('action_result',result)
        if result.get('ok') is not True:raise RuntimeError('Instrument action refused')
        return result

    def observe(self):
        state=self.sem.call('GET',self.path+'/state');self.check_budget(state)
        if state['readouts'].get('scan',{}).get('frozen'):self.action('resume')
        if state['readouts'].get('beam') is False:self.action('beamOn')
        content=super().observe()
        self.pixels=np.asarray(Image.open(self.folder/f'{self.frame:04d}_view.png')).copy()
        q=sharpness(self.pixels)
        self.observations.append({'frame':self.frame,'stage':self.state['readouts'].get('stage'),
                                  'hfw':self.state['readouts'].get('hfw'),'run':self.state.get('run'),
                                  'quality_ok':q['contrast_p95_p05']>=8 and q['saturated_fraction']<.65})
        self.proposal_cache.clear()
        self.checkpoint()
        return txt({'task_profile':self.profile,'candidate_book':dict(list(self.candidates.items())[-8:]),'latest_result':self.last_result})+content

    def candidate(self,cid):
        if cid not in self.candidates:raise ValueError('Register candidate first')
        c=self.candidates[cid]
        if c['frame']!=self.frame:raise ValueError('Candidate stale; inspect/re-register on latest frame')
        return c

    def calibration(self,step):
        self.fresh();self.reserve(4,3)
        if not math.isfinite(step) or step<=0 or step>self.state['readouts']['hfw']*.05:
            raise ValueError('Probe step must be positive and <=5% HFW')
        if not self.confirm(f'Calibrate stage: four writes, step {step:g} m?'):return txt('Calibration declined')
        original={k:self.state['controls'][k] for k in ('stageX','stageY')}
        before=self.pixels.copy();sig=self.signature();columns=[];diagnostics=[]
        try:
            for key in ('stageX','stageY'):
                delta=step;trial=original[key]+delta
                control=next(c for c in self.schema['controls'] if c['key']==key)
                if trial>control.get('max',math.inf):delta=-step
                values=dict(original);values[key]+=delta
                self.write_controls(values);self.observe()
                shift,quality=phase_shift(before,self.pixels)
                if np.linalg.norm(shift)<2:raise ValueError('Probe displacement <2px; choose larger step')
                columns.append(shift/delta);diagnostics.append(quality)
                if key=='stageX':self.write_controls(original)
        finally:
            # Restore absolute original stage even on ambiguous registration; never retry the probe itself.
            self.write_controls(original);new_image=self.observe()
        matrix=np.column_stack(columns)
        if np.linalg.cond(matrix)>100:raise ValueError('Ill-conditioned stage mapping; choose another region')
        self.jacobian={'matrix':matrix.tolist(),'signature':sig,'diagnostics':diagnostics}
        self.log('calibration',self.jacobian)
        return txt(self.jacobian)+new_image

    def focus(self,box,values):
        self.fresh();box=box_pixels(box,self.pixels.shape)
        wd=self.state['readouts']['stage']['wd']
        if self.challenge.get('id','').startswith('hunt-') and self.state['readouts'].get('mag',0)>=1000:
            dof=self.depth_of_field(self.state)
            if dof:
                if 0 < dof < .00025 and max(abs(v-wd) for v in values) > 4*dof:
                    # The actual resolution-dependent depth of field bounds useful trials.
                    values=[wd+dof*k for k in (-2,-1,0,1,2)]
        if not 3<=len(values)<=7 or len(set(values))!=len(values):raise ValueError('Need3–7 distinct focus values')
        for v in values:validate({'focus':v},self.schema)
        if self.candidates and any(abs(v-wd)>.00025 for v in values):
            raise ValueError('Candidate focus sweep must stay within 250 µm of WD')
        target=next((c for c in self.candidates.values()
                     if c.get('frame')==self.frame and c.get('task_kind') in ('loose_particle','particle_diameter')
                     and c.get('identity_verified')),None)
        focus_key=json.dumps([self.state['readouts']['stage'],self.state['readouts'].get('mag'),box,values,
                              self.state['controls'].get('stigX'),self.state['controls'].get('stigY')],sort_keys=True)
        if focus_key in self.focus_history:raise ValueError('This focus sweep has already been performed at the same settings')
        self.reserve(len(values)+1,len(values)+1)
        if not self.confirm(f'Focus sweep {values} m, then restore best?'):return txt('Focus sweep declined')
        l,t,r,b=box;old=self.state['controls']['focus'];reference=self.pixels.copy()
        baseline=sharpness(reference[t:b,l:r])
        scores=[{'focus_m':old,**baseline}]
        if target:scores[0]['particle_edge_strength']=particle_edge_strength(reference,target['bbox'])
        chosen=old
        try:
            for v in values:
                self.write_controls({'focus':v});self.observe()
                if target:
                    # The whole-frame phase correlation fails when the particle
                    # defocuses; score its smoothed circular edge instead.
                    strength=particle_edge_strength(self.pixels,target['bbox'])
                    scores.append({'focus_m':v,'particle_edge_strength':strength})
                else:
                    try:shift,_=phase_shift(reference,self.pixels)
                    except ValueError:continue
                    if abs(shift[0])>(r-l)*.2 or abs(shift[1])>(b-t)*.2:
                        continue
                    ll,tt,rr,bb=box_pixels([l+shift[0],t+shift[1],r+shift[0],b+shift[1]],self.pixels.shape)
                    q=sharpness(self.pixels[tt:bb,ll:rr]);scores.append({'focus_m':v,**q})
            chosen=max(scores,key=lambda s:s.get('particle_edge_strength',s.get('normalized_laplacian',0)))['focus_m']
        finally:
            if chosen!=self.state['controls']['focus']:self.write_controls({'focus':chosen})
            image=self.observe()
        self.focus_history.add(focus_key);self.checkpoint()
        self.log('focus_sweep',{'scores':scores,'chosen':chosen})
        return txt({'scores':scores,'chosen_focus_m':chosen,'warning':'Heuristic only; visually verify sharpness'})+image

    def measurement(self,cid,polarity):
        self.fresh();c=self.candidate(cid);stage=self.state['readouts']['stage']
        if not c['identity_verified']:raise ValueError('Verify the object identity before measuring')
        if abs(stage.get('tilt',0))>math.radians(1):raise ValueError('Flatten tilt before2D size measurement')
        kind=self.profile['kind']
        method='square_side' if kind=='unetched_film' else 'particle_diameter' if kind=='particle_diameter' else None
        if method is None:raise ValueError('This task does not use this2D measurement tool')
        if method=='square_side' and (abs(stage.get('rot',0))>math.radians(1) or abs(self.state['controls'].get('srot',0))>math.radians(1)):
            raise ValueError('Align square with image axes for this edge implementation')
        key=('measurement',cid,tuple(c['bbox']),polarity)
        if key in self.proposal_cache:
            result=self.proposal_cache[key]
            if isinstance(result,ValueError):raise result
            return result
        try:
            m=measure(self.pixels,c['bbox'],self.state['readouts']['hfw']/self.pixels.shape[1],method,polarity,
                      allow_elliptical=method=='particle_diameter' and polarity=='bright')
        except ValueError as exc:
            self.proposal_cache[key]=exc
            raise
        m['polarity']=polarity
        result=self.store_measurement(cid,m)
        self.proposal_cache[key]=result
        return result

    def store_measurement(self,cid,m):
        c=self.candidate(cid)
        if not c['identity_verified']:raise ValueError('Verify identity before saving a measurement')
        self.verify_landmark(c)
        if not math.isfinite(m['value']) or m['value']<=0 or not math.isfinite(m['uncertainty']) or m['uncertainty']<0:
            raise ValueError('Invalid measured value or uncertainty')
        mid=f'm{self.frame}_{len(self.measurements)+1}'
        evidence={k:c[k] for k in ('bbox','confidence','identity_verified','sharp','evidence','stage')}
        evidence['image']=f'{self.frame:04d}_view.png'
        m.update(candidate_id=cid,frame=self.frame,signature=self.signature(),session_id=self.sid,evidence=evidence)
        self.measurements[mid]=m;self.log('measurement',{'id':mid,**m});self.checkpoint()
        return txt({'measurement_id':mid,**m})

    def verify_landmark(self,c):
        if not self.challenge.get('id','').startswith('hunt-') or self.profile['kind'] not in ('missing_pillars','unetched_film'):
            return
        regions=[region for region in self.search_regions.values() if region.get('feature')=='metalens']
        if not regions:raise ValueError('Map the entire visible circular metalens on an overview using define_search_region first')
        feature=region_from_image(c['bbox'],self.pixels.shape,self.state,'candidate')
        l,t,r,b=feature['stage_bounds']
        # All candidate corners must lie within the mapped circular lens.
        if not any(all(inside_region(region,point) for point in ((l,t),(l,b),(r,t),(r,b))) for region in regions):
            raise ValueError('Candidate extends outside the mapped circular metalens; inspect lens interior')

    def submission(self,cid,mid=None):
        if not self.args.allow_submit or not self.challenge:raise ValueError('Submissions disabled; require --allow-submit on challenge')
        if self.pending.exists():raise RuntimeError('Uncertain pending submission exists; run reconcile before continuing')
        state=self.fresh()
        late=self.budget(state)['phase'] in ('finalize','submit')
        m=self.measurements.get(mid)
        archival=bool(late and self.profile['answer']=='measure' and m and
                      m.get('session_id')==self.sid and m.get('candidate_id')==cid and m.get('evidence') and
                      (self.folder/f"{m['frame']:04d}_view.png").is_file())
        c=m['evidence'] if archival else self.candidate(cid)
        if c['confidence']<(.55 if late else .85) or not c['identity_verified'] or not c['sharp']:
            raise ValueError('Need image-supported identity and sharpness evidence')
        if self.profile['answer']=='locate':
            self.verify_landmark(c)
            l,t,r,b=c['bbox'];h,w=self.pixels.shape
            if self.profile['kind']=='loose_particle':
                if particle_edge_strength(self.pixels,c['bbox'])<5 or state['readouts'].get('gunTransmission',0)<.1:
                    raise ValueError('Particle edge or gun signal too weak; optimize or reacquire')
            if mid is not None:raise ValueError('Wrong submit tool for locate task')
            if max(r-l,b-t)<15:raise ValueError('Target <15 original pixels')
            if any(abs(state['controls'].get(k,0))>1e-10 for k in ('bsX','bsY')):
                raise ValueError('Reset beam shift before stage-coordinate submission')
            offset=np.array([(l+r-w)/2,(t+b-h)/2])
            if self.jacobian and self.jacobian['signature']==self.signature():
                error=float(np.linalg.norm(np.linalg.solve(np.asarray(self.jacobian['matrix']),offset)))
            else:
                stage=state['readouts']['stage']
                if any(abs(v)>1e-6 for v in (stage.get('tilt',0),stage.get('rot',0),state['controls'].get('srot',0))):
                    raise ValueError('Need empirical calibration for rotated/tilted centring')
                error=float(np.linalg.norm(offset)*state['readouts']['hfw']/w)
            tolerance=self.profile.get('tolerance')
            drift=self.charge_drift(state)
            if tolerance is None or error+(drift or 0)>tolerance*(1 if late else .75):
                raise ValueError('Centre error plus reported charge drift exceeds localisation margin; reduce dose, relax and reacquire')
            stage=state['readouts']['stage'];answer={'x':stage['x'],'y':stage['y']}
        else:
            if m is None:raise ValueError('Need measured estimate from tool, not guessed number')
            if not archival and (m['frame']!=self.frame or m['signature']!=self.signature() or m['candidate_id']!=cid):
                raise ValueError('Measurement stale or belongs to another candidate')
            tol=self.profile.get('tolerance')
            if tol is None:raise ValueError('Missing measurement tolerance')
            relative_uncertainty=m['uncertainty']/max(abs(m['value']),1e-30)
            if relative_uncertainty>(tol if late else tol*.5):
                # In the final window, a resolved outer edge may have larger
                # image uncertainty than the scoring tolerance. Require an
                # independent, agreeing measurement of the same visual target.
                corroborated=(late and m['method']=='radial_outer_edge_polygon'
                              and relative_uncertainty<=max(tol,.10)
                              and any(other.get('session_id')==self.sid and other.get('candidate_id')==cid
                                      and other.get('frame')!=m['frame'] and other.get('evidence',{}).get('sharp')
                                      and other.get('evidence',{}).get('identity_verified')
                                      and (self.folder/f"{other['frame']:04d}_view.png").is_file()
                                      and other['uncertainty']/other['value']<=max(tol,.10)
                                      and abs(other['value']-m['value'])/m['value']<=tol
                                      for other in self.measurements.values()))
                if not corroborated:raise ValueError('Measurement uncertainty too large; reacquire or corroborate on a second image')
            answer={'value':m['value']}
        digest=hashlib.sha256(json.dumps(answer,sort_keys=True).encode()).hexdigest()
        if digest in self.submitted:raise ValueError('Identical answer was already submitted; do not retry')
        if not self.confirm('Submit answer: '+json.dumps(answer)):return txt('Submission declined')
        # Recheck after a potentially long human confirmation.
        state=self.fresh();self.check_budget(state,write=True,submission=True)
        pending={'answer':answer,'hash':digest,'candidate_id':cid,'attempts_before':state.get('run',{}).get('attempts_used'),
                 'challenge_id':self.challenge.get('id'),'created_at':time.time()}
        atomic(self.pending,pending);self.log('submission_pending',pending);self.local_writes+=1
        verdict=self.sem.call('POST',self.path+'/submit',{'answer':answer})
        self.submitted.add(digest);self.last_result=verdict;self.candidates.setdefault(cid,{})['last_verdict']=verdict
        self.log('verdict',{'answer':answer,'candidate_id':cid,'verdict':verdict})
        atomic(self.folder/'last_verdict.json',verdict);self.checkpoint();self.pending.unlink()
        self.done=verdict.get('correct') is True or verdict.get('status') not in ('open',None)
        print('VERDICT:',json.dumps(verdict,ensure_ascii=False))
        return txt(verdict)

    @staticmethod
    def charge_drift(state):
        text=state.get('readouts',{}).get('panel',{}).get('stageMeta','')
        match=re.search(r'charge drift\s+([0-9.]+)\s*(nm|µm|μm|mm)',text)
        return float(match.group(1))*{'nm':1e-9,'µm':1e-6,'μm':1e-6,'mm':1e-3}[match.group(2)] if match else None

    def relax_charge(self,seconds):
        if not isinstance(seconds,(int,float)) or not 5<=seconds<=30:
            raise ValueError('Charge relaxation must be 5–30 seconds')
        self.reserve(2,1)
        state=self.fresh();self.check_budget(state,extra_time=seconds)
        before=self.charge_drift(state)
        self.action('beamOff')
        try:
            self.sem.call('POST',self.path+'/wait',{'seconds':seconds})
        except SEMError as e:
            if e.code!='realtime_clock':raise
            time.sleep(seconds)
        image=self.observe()
        after=self.charge_drift(self.state)
        self.log('charge_relaxation',{'seconds':seconds,'before_m':before,'after_m':after})
        return txt({'before_m':before,'after_m':after})+image

    def survey_next(self):
        live=self.fresh()
        if self.budget(live)['phase'] in ('finalize','submit'):
            raise ValueError('Final answer window: cease broad survey')
        c=self.state['controls']; hfw=float(self.state['readouts']['hfw'])
        h,w=self.pixels.shape
        if hfw<=0 or not math.isfinite(hfw): raise ValueError('Invalid HFW')
        q=sharpness(self.pixels)
        if q['contrast_p95_p05']<8 or q['saturated_fraction']>.65:
            raise ValueError('Recover contrast and signal before survey')
        dx=hfw*.45;dy=dx*min(1,h/w)
        x,y=c['stageX'],c['stageY']
        if self.active_region:
            specs={item['key']:item for item in self.schema['controls']}
            bounds=[specs['stageX']['min'],specs['stageY']['min'],specs['stageX']['max'],specs['stageY']['max']]
            values,progress=next_region_step(self.search_regions[self.active_region],(x,y),
                                              self.observations,hfw,self.pixels.shape,bounds)
            self.log('region_coverage',{'region':self.active_region,**progress})
            if values is None:raise ValueError('Selected region fully covered at this scale; inspect another region')
            if not self.confirm('Survey tile: '+json.dumps(values)):return txt('Declined')
            self.write_controls(values);return self.observe()
        visited=[o for o in self.observations if o.get('stage') and o.get('hfw') and .8*hfw<=o['hfw']<=1.2*hfw]
        choices=[]
        # Pick an adjacent tile before moving farther away; calibration is only needed
        # for precision centring, not for bounded exploration.
        for i,j in [(1,0),(0,1),(-1,0),(0,-1)]:
            v={'stageX':x+i*dx,'stageY':y+j*dy}
            try: validate(v,self.schema)
            except ValueError: continue
            distance=min((math.hypot((v['stageX']-o['stage']['x'])/dx,(v['stageY']-o['stage']['y'])/dy) for o in visited),default=10)
            if distance>.7: choices.append((distance,v))
        if not choices: raise ValueError('No unvisited adjacent tile at this scale; inspect other landmarks or change magnification')
        v=choices[0][1]
        if not self.confirm('Survey tile: '+json.dumps(v)): return txt('Declined')
        self.write_controls(v);return self.observe()

    def auto_survey(self):
        self.fresh()
        kind=self.profile.get('kind')
        if kind not in ('loose_particle','particle_diameter','electrode_gap','open_track','short_circuit'):
            raise ValueError('Automatic survey supports particle or parallel track searches')
        if self.state['controls']['mag']<(2500 if kind=='electrode_gap' else 250):
            raise ValueError('Set mag to 300–500 before particle survey; 100x hides small blobs')
        if not self.confirm('Inspect up to six overlapping tiles, stopping at an image proposal?'):
            return txt('Declined')
        scanned=[];last=None
        for index in range(6):
            live=self.sem.call('GET',self.path+'/state');self.check_budget(live)
            if self.budget(live)['phase'] in ('finalize','submit'):break
            if index or self.proposal_cache.get('survey_checked'):
                try:
                    old_frame=self.frame;last=self.survey_next()
                    if self.frame==old_frame:break
                except ValueError as exc:
                    return txt({'scanned':scanned,'stopped':str(exc),'candidate_id':None})+(last or [])
            quality=sharpness(self.pixels)
            if quality['contrast_p95_p05']<8 or quality['saturated_fraction']>.65:
                return txt({'scanned':scanned,'stopped':'Recover contrast before survey'})+(last or [])
            self.proposal_cache['survey_checked']=True
            if kind=='electrode_gap':
                # The comb produces horizontal or vertical periodic intensity bands.
                # Don't march through a blank substrate after leaving the bank.
                row=np.median(self.pixels,axis=1);col=np.median(self.pixels,axis=0)
                if max(np.percentile(row,95)-np.percentile(row,5),np.percentile(col,95)-np.percentile(col,5))<10:
                    return txt({'scanned':scanned,'stopped':'No electrode contrast at this tile; zoom out and re-localize the comb bank.'})+(last or [])
            if kind in ('open_track','short_circuit'):
                matches=line_anomalies(self.pixels,kind)
                best=matches[0] if matches else None
            else:
                matches=bright_blobs(self.pixels,self.state['readouts']['hfw'])
                best=None
            if kind=='electrode_gap':
                # Reject bright line ends: a particle in the gap must be surrounded
                # by an approximately dark local background away from the electrodes.
                best=None
                for m in matches:
                    x,y=map(int,m['centre']);l,t,r,b=m['bbox']
                    if not (.15<=m['diameter_um_estimate']<=1.5 and m['score']>=95):continue
                    pad=max(12,max(r-l,b-t))
                    patch=self.pixels[max(0,y-pad):y+pad+1,max(0,x-pad):x+pad+1]
                    if min(patch.shape)<10:continue
                    border=np.r_[patch[0,:],patch[-1,:],patch[:,0],patch[:,-1]]
                    if np.percentile(border,90)-np.percentile(border,10)>30:continue
                    best=m;break
            elif kind in ('loose_particle','particle_diameter'):
                best=next((m for m in matches if m['score']>=170 and m['diameter_um_estimate']>=2),None)
            scanned.append({'frame':self.frame,'stage':self.state['readouts']['stage'],
                            'top_blob':matches[0] if matches else None})
            if best:
                cid=f'cv_{self.frame}'
                self.candidates[cid]={'candidate_id':cid,'bbox':best['bbox'],
                    'confidence':0.35,'identity_verified':False,'sharp':False,
                    'evidence':'Computer vision proposal; inspect the actual frame and reject distractors',
                    'frame':self.frame,'stage':self.state['readouts']['stage'],
                    'task_kind':self.profile['kind']}
                self.checkpoint()
                return txt({'scanned':scanned,'candidate_id':cid,
                            'warning':'Proposal only; verify visually and re-register'})+(last or [])
        return txt({'scanned':scanned,'candidate_id':None})+(last or [])

    def revisit_candidate(self,cid):
        if cid not in self.candidates: raise ValueError('Unknown candidate')
        stage=self.candidates[cid]['stage']
        current=self.state['controls']
        hfw=float(self.state['readouts']['hfw'])
        target=np.array([stage['x'],stage['y']],dtype=float)
        here=np.array([current['stageX'],current['stageY']],dtype=float)
        delta=target-here
        length=float(np.linalg.norm(delta))
        if length<1e-9: return txt({'candidate_id':cid,'at_recorded_stage':True})+self.observe()
        # Move through intermediate positions without exceeding the same safe
        # per-move bound used for manual stage search.
        steps=int(math.ceil(length/(hfw*.6)))
        self.reserve(steps,steps)
        if not self.confirm(f'Revisit {cid} in {steps} bounded stage move(s)?'):
            return txt('Declined')
        result=None
        for i in range(1,steps+1):
            point=here+delta*i/steps
            values={'stageX':float(point[0]),'stageY':float(point[1])}
            validate(values,self.schema)
            self.write_controls(values);result=self.observe()
        return txt({'candidate_id':cid,'recorded_stage':stage,'identity_requires_new_frame':True})+result

    def execute(self,name,inp):
        self.log('proposed',{'name':name,'input':inp})
        if self.pending.exists():raise RuntimeError('Submission outcome uncertain; reconcile, never blindly resubmit')
        if name=='stop':
            if self.try_finalize():return txt(self.last_result)
            self.done=True;self.finished_reason=inp.get('reason');self.log('stop',inp);return txt(inp)
        if name=='observe':return self.observe()
        if name=='relax_charge':return self.relax_charge(inp['seconds'])
        if name=='survey_next':return self.survey_next()
        if name=='auto_survey':return self.auto_survey()
        if name=='revisit_candidate':return self.revisit_candidate(inp['candidate_id'])
        state=self.fresh()
        if name=='define_search_region':
            region_id=inp['region_id']
            if not region_id or len(region_id)>64:raise ValueError('Need a bounded region ID')
            region=region_from_image(inp['bbox'],self.pixels.shape,self.state,inp['label'],inp['feature'])
            self.search_regions[region_id]={**region,'frame':self.frame}
            self.active_region=region_id;self.checkpoint()
            return txt(self.search_regions[region_id])
        if name=='select_search_region':
            if inp['region_id'] not in self.search_regions:raise ValueError('Unknown region')
            self.active_region=inp['region_id'];self.checkpoint()
            return txt(self.search_regions[self.active_region])
        if name=='set_controls':
            values=inp.get('values',{})
            if 'focus' in values and self.candidates:
                wd=self.state['readouts']['stage']['wd']
                if abs(values['focus']-wd)>.00025:
                    raise ValueError('Candidate focus must stay within 250 µm of WD; use a bounded sweep')
            if any(k in values for k in ('stageX','stageY')):
                delta=np.array([values.get(k,self.state['controls'].get(k,0))-self.state['controls'].get(k,0) for k in ('stageX','stageY')])
                if np.linalg.norm(delta)>self.state['readouts']['hfw']*.65:
                    raise ValueError('Search jump exceeds65% HFW; use smaller overlapping moves and record coverage')
                if self.budget(state)['phase'] in ('finalize','submit'):
                    raise ValueError('Only candidate centring, no free stage search in final answer window')
            validate(inp['values'],self.schema)
            if not self.confirm(json.dumps(inp,ensure_ascii=False)):return txt('Declined')
            self.write_controls(inp['values']);return self.observe()
        if name=='instrument_action':
            if not self.confirm(json.dumps(inp,ensure_ascii=False)):return txt('Declined')
            result=self.action(inp['name'])
            if inp['name'] in ('freeze','beamOff'):return txt(result)
            return txt(result)+self.observe()
        if name=='view_roi':
            if self.roi_frame!=self.frame:
                self.roi_frame=self.frame;self.roi_count=0
            if self.challenge.get('id','').startswith('hunt-') and self.roi_count>=3:
                raise ValueError('Three crops already inspected on this frame. Acquire a higher-magnification frame, register a candidate, or move to an unvisited survey tile.')
            self.roi_count+=1
            l,t,r,b=box_pixels(inp['bbox'],self.pixels.shape);buf=io.BytesIO()
            Image.fromarray(self.pixels[t:b,l:r]).save(buf,format='PNG')
            return txt({'origin_pixels':[l,t],'frame':self.frame,'ROI_quality':sharpness(self.pixels[t:b,l:r])})+[
                {'type':'image','source':{'type':'base64','media_type':'image/png','data':base64.b64encode(buf.getvalue()).decode()}}]
        if name=='register_candidate':
            box=box_pixels(inp['bbox'],self.pixels.shape);conf=inp['confidence']
            if not isinstance(conf,(int,float)) or not math.isfinite(conf) or not 0<=conf<=1:raise ValueError('confidence outside0..1')
            if any(type(inp[k]) is not bool for k in ('sharp','identity_verified')):raise ValueError('Need booleans')
            cid=inp['candidate_id']
            if not cid or len(cid)>64 or len(inp['evidence'].strip())<15:raise ValueError('Need bounded id and specific visual evidence')
            old=self.candidates.get(cid,{})
            self.candidates[cid]={**old,**inp,'bbox':box,'frame':self.frame,'stage':self.state['readouts']['stage'],'task_kind':self.profile['kind']}
            self.checkpoint();return txt(self.candidates[cid])
        if name=='calibrate_stage':
            try:
                result=self.calibration(inp['step_m'])
                if self.jacobian:self.stage_blocked=False
                self.checkpoint();return result
            except ValueError:
                self.jacobian=None;self.stage_blocked=False;self.checkpoint();raise
        if name=='center_candidate':
            c=self.candidate(inp['candidate_id'])
            l,t,r,b=c['bbox'];h,w=self.pixels.shape;offset=np.array([(l+r-w)/2,(t+b-h)/2])
            if self.jacobian and self.jacobian['signature']==self.signature():
                delta=np.linalg.solve(np.asarray(self.jacobian['matrix']),-offset)
            else:
                controls=self.state['controls'];stage=self.state['readouts']['stage']
                if any(abs(v)>1e-6 for v in (stage['rot'],stage['tilt'],controls['srot'])):
                    raise ValueError('Rotated geometry requires empirical stage calibration')
                # Official stage mapping: +stageX moves the specimen image right.
                delta=-offset*float(self.state['readouts']['hfw'])/w
            if np.linalg.norm(delta)>self.state['readouts']['hfw']*.5:raise ValueError('Move too large; reacquire coarse view')
            values={k:self.state['controls'][k]+float(v) for k,v in zip(('stageX','stageY'),delta)}
            validate(values,self.schema)
            if not self.confirm('Centre candidate: '+json.dumps(values)):return txt('Declined')
            self.write_controls(values);return self.observe()
        if name=='focus_sweep':return self.focus(inp['bbox'],inp['values_m'])
        if name=='optimize_particle_image':return self.optimize_particle_image(inp['candidate_id'])
        if name=='measure_roi':return self.measurement(inp['candidate_id'],inp['polarity'])
        if name=='measure_taper':
            c=self.candidate(inp['candidate_id'])
            if self.profile['kind']!='pillar_taper':raise ValueError('Wrong task for taper tool')
            if inp['projection_verified'] is not True or len(inp['projection_evidence'].strip())<25:
                raise ValueError('Need explicit projection verification evidence')
            for edge in (inp['top_edge'],inp['base_edge']):
                for x,y in edge:
                    if not (c['bbox'][0]<=x<c['bbox'][2] and c['bbox'][1]<=y<c['bbox'][3]):raise ValueError('Endpoints outside candidate')
            m=taper(inp['top_edge'],inp['base_edge'],self.state['readouts']['hfw']/self.pixels.shape[1],self.profile['height_m'])
            m['projection_evidence']=inp['projection_evidence'];return self.store_measurement(inp['candidate_id'],m)
        if name=='submit_locate':return self.submission(inp['candidate_id'])
        if name=='submit_measurement':return self.submission(inp['candidate_id'],inp['measurement_id'])
        raise ValueError('Unknown tool')

    def confirm(self,text):
        started=time.monotonic()
        accepted=super().confirm(text)
        self.log('confirmation', {'accepted':accepted,'seconds':time.monotonic()-started,'automatic':self.args.auto})
        return accepted

    def prepare_imaging(self):
        """Explicit manual settings, never an instrument auto-correction action."""
        if not self.challenge:return
        controls=self.state['controls']
        # This is an initial guess; image-based focus/astigmatism still required.
        wanted={'tilt':0.,'rot':0.,'srot':0.,'bsX':0.,'bsY':0.,
            'mag':300.,'dwell':1e-6,'tvScan':False,'reduced':False}
        wd=self.state['readouts'].get('stage',{}).get('wd')
        if wd is not None:wanted['focus']=wd
        allowed={c['key'] for c in self.schema['controls']}
        values={k:v for k,v in wanted.items() if k in allowed and controls.get(k)!=v}
        if not values:return
        validate(values,self.schema);self.reserve(1,1)
        if not self.confirm('Initial imaging setup (manual values, focus=WD is only a starting guess): '+json.dumps(values)):
            raise RuntimeError('Initial imaging setup declined; stopped before broad search')
        self.write_controls(values);self.observe()
        self.log('imaging_prepared',{'values':values,'warning':'Not proof of sharpness or alignment. Inspect fresh image before search.'})

    def recover_formal_signal(self):
        """Use measured crossover residuals to test manual gun alignment."""
        state = self.sem.call('GET', self.path+'/state')
        if state['readouts'].get('gunTransmission', 1) >= .15:
            return
        controls = state['controls']
        names = {c['key']: c for c in self.schema['controls']}
        if not all(k in names for k in ('gtX', 'gtY', 'xover')):
            return
        try:self.reserve(4,1)
        except ValueError:return
        if not self.confirm('Recover poor measured gun transmission using crossover diagnostic?'):return
        self.write_controls({'xover': True})
        state = self.sem.call('GET', self.path+'/state')
        residual = state['readouts'].get('xover')
        if not isinstance(residual, list) or len(residual) != 2 or not all(abs(v) <= 2 for v in residual):
            self.write_controls({'xover':False});self.observe()
            return
        original = {k: state['controls'][k] for k in ('gtX', 'gtY')}
        best = original
        best_signal = state['readouts'].get('gunTransmission', 0)
        for sign in (-1, 1):
            trial = {k: max(names[k].get('min', -1), min(names[k].get('max', 1), original[k] + sign*v)) for k, v in zip(('gtX', 'gtY'), residual)}
            self.write_controls(trial)
            signal = self.sem.call('GET', self.path+'/state')['readouts'].get('gunTransmission', 0)
            if signal > best_signal:
                best, best_signal = trial, signal
            if best_signal >= .3:
                break
        self.write_controls({**best, 'xover': False})
        self.log('manual_signal_recovery', {'best': best, 'transmission': best_signal})
        self.observe()

    def try_finalize(self,live=None):
        if not self.args.allow_submit or not self.args.auto or not self.challenge or self.pending.exists():
            return False
        live=live or self.sem.call('GET',self.path+'/state')
        if self.budget(live)['phase']!='submit':return False
        candidates=sorted(self.candidates.values(),key=lambda c:c.get('confidence',0),reverse=True)
        if self.profile['answer']=='locate':
            options=[(c['candidate_id'],None) for c in candidates if c.get('frame')==self.frame and c.get('identity_verified')]
        else:
            if self.profile['kind'] in ('particle_diameter','unetched_film'):
                for c in candidates:
                    if c.get('frame')!=self.frame or not c.get('identity_verified') or not c.get('sharp'):continue
                    if 'polarity' not in c:continue
                    try:self.measurement(c['candidate_id'],c['polarity'])
                    except ValueError as exc:self.log('final_measurement_rejected',str(exc))
            ranked=sorted(self.measurements.items(),key=lambda pair:pair[1]['uncertainty']/max(abs(pair[1]['value']),1e-30))
            options=[(m['candidate_id'],mid) for mid,m in ranked]
        for cid,mid in options:
            try:
                self.submission(cid,mid)
            except ValueError as exc:
                self.log('final_candidate_rejected',{'candidate_id':cid,'measurement_id':mid,'reason':str(exc)})
                continue
            return self.done
        return False

    def decision_context(self,last_tools,live_state=None):
        # Each decision is a NEW conversation: never mutate/replay signed thinking.
        # Explicit state and history replace an expanding multimodal transcript.
        schema={'controls':[{k:v for k,v in c.items() if k in ('key','kind','unit','min','max','options')} for c in self.schema['controls']],
                'actions':self.schema.get('actions',[])}
        state={'controls':{k:v for k,v in self.state.get('controls',{}).items() if k not in ('seed','specimen')},
               'readouts':{k:v for k,v in self.state.get('readouts',{}).items() if k not in ('history',)},'run':(live_state or self.state).get('run',{})}
        snapshot=self.budget(live_state or self.state)
        payload={'challenge':{k:v for k,v in self.challenge.items() if k in ('id','title','brief','briefing','description','budget','answer_format')},'profile':self.profile,'schema':schema,'frame':self.frame,
                 'state':state,'budget':snapshot,'image_metrics':self.metrics,'candidate_book':dict(list(self.candidates.items())[-8:]),
                 'measurements':dict(list(self.measurements.items())[-8:]),'stage_search_blocked':self.stage_blocked,
                 'search_regions':self.search_regions,'active_region':self.active_region,
                 'calibration':self.jacobian,'search_history':[{k:o.get(k) for k in ('frame','stage','hfw')} for o in self.observations[-16:]],
                 'recent_tool_results':last_tools[-3:],'submission_enabled':self.args.allow_submit}
        if os.getenv('SEM_TASK_HINT'):
            payload['operator_observation'] = os.getenv('SEM_TASK_HINT')
        if self.profile.get('kind') in ('open_track','short_circuit'):
            if 'lines' not in self.proposal_cache:self.proposal_cache['lines']=line_anomalies(self.pixels,self.profile['kind'])
            payload['line_anomaly_proposals'] = self.proposal_cache['lines']
            payload['line_anomaly_note'] = 'Intensity deviations in parallel lines only; reject line ends and imaging artefacts. Verify defect identity and connections visually.'
        if self.profile.get('kind') in ('particle_diameter', 'electrode_gap', 'short_circuit'):
            quality = sharpness(self.pixels)
            if quality['contrast_p95_p05'] >= 8 and quality['saturated_fraction'] < .5:
                if 'blobs' not in self.proposal_cache:self.proposal_cache['blobs']=bright_blobs(self.pixels,state['readouts']['hfw'],limit=5)
                payload['cv_proposals'] = self.proposal_cache['blobs']
                payload['cv_note'] = 'Local intensity proposals only; verify shape, location and connectivity visually before registration.'
        if self.challenge.get('id','').startswith('hunt-'):
            payload['seconds_remaining'] = snapshot['server_seconds_left']
        content=txt(payload)
        content.append({'type':'image','source':{'type':'base64','media_type':'image/png',
            'data':base64.b64encode((self.folder/f'{self.frame:04d}_view.png').read_bytes()).decode()}})
        # At most the latest explicitly requested crop, retaining its original coordinates.
        if last_tools and last_tools[-1].get('crop'):
            l,t,r,b=last_tools[-1]['crop'];buf=io.BytesIO()
            Image.fromarray(self.pixels[t:b,l:r]).save(buf,format='PNG')
            content+=txt({'crop_origin':[l,t],'frame':self.frame})
            content.append({'type':'image','source':{'type':'base64','media_type':'image/png','data':base64.b64encode(buf.getvalue()).decode()}})
        return [{'role':'user','content':content}]

    def active_tools(self,snapshot=None):
        names={'observe','survey_next','define_search_region','select_search_region','set_controls','instrument_action','view_roi','register_candidate','calibrate_stage','focus_sweep','stop'}
        if self.challenge.get('id','').startswith('hunt-') and self.roi_frame==self.frame and self.roi_count>=3:
            names.discard('view_roi')
        if self.profile.get('answer')=='locate' and all(name in self.schema.get('actions',[]) for name in ('beamOn','beamOff')):
            names.add('relax_charge')
        if self.profile.get('kind') in ('loose_particle','particle_diameter','electrode_gap','open_track','short_circuit'):names.add('auto_survey')
        if self.profile.get('kind') in ('loose_particle','particle_diameter') and self.candidates:names.add('optimize_particle_image')
        if self.candidates:
            names.update(('center_candidate','revisit_candidate'))
            if self.profile.get('answer')=='measure':
                names.add('measure_taper' if self.profile.get('kind')=='pillar_taper' else 'measure_roi')
            if self.args.allow_submit:
                names.add('submit_locate' if self.profile.get('answer')=='locate' else 'submit_measurement')
        if snapshot and snapshot['phase'] in ('finalize','submit'):
            names.difference_update(('survey_next','auto_survey','define_search_region','select_search_region','calibrate_stage','focus_sweep','optimize_particle_image','revisit_candidate'))
            if snapshot['phase']=='submit':
                names.difference_update(('relax_charge','set_controls','instrument_action'))
        return [t for t in TOOLS if t['name'] in names]

    def run(self,client,model):
        if self.pending.exists():raise RuntimeError('Pending submission from previous run: use reconcile')
        # /start can return an older open session absent from the paginated
        # /sessions listing. Do not reset its imaging merely because no local
        # book or explicit --session was supplied.
        current=self.sem.call('GET',self.path+'/state')
        if self.measurements and self.try_finalize(current):return
        resuming=self.frame>0 or bool(getattr(self.args,'session',None)) or current.get('run',{}).get('actions_used',0)>0
        self.observe()
        if not resuming or current.get('run',{}).get('actions_used',0)==0:self.prepare_imaging()
        if self.challenge.get('id','').startswith('hunt-') and self.budget(self.state)['phase']=='survey':
            self.recover_formal_signal()
        recent=[]
        try:
            for step in range(self.args.max_steps):
                live_state = self.sem.call('GET',self.path+'/state')
                self.check_budget(live_state)
                snapshot=self.budget(live_state)
                if self.try_finalize(live_state):break
                timeout=model_timeout(snapshot)
                if timeout<3:
                    self.finished_reason='Insufficient remaining time for another visual decision';break
                # The input image/schema can consume thousands of tokens before max_tokens applies.
                if self.tokens+15000>=self.args.max_tokens:raise BudgetStop('Insufficient token headroom for another image decision')
                request_started=time.monotonic()
                response=client.messages.create(model=model,max_tokens=min(1000,self.args.max_tokens-self.tokens),timeout=timeout,system=SYSTEM+('\nFormal timing: follow budget.phase and live server time. Before 350s survey efficiently, at 350s prioritize supported candidates; at 480s concentrate on verification and measurement; at 540s cease broad searching; submit promptly in the final window. Preserve a final action. Define bounded regions on visible overview landmarks. Never invent measurements or coordinates.' if self.challenge.get('id','').startswith('hunt-') else ''),tools=self.active_tools(snapshot),
                    tool_choice={'type':'auto','disable_parallel_tool_use':True},messages=self.decision_context(recent,live_state))
                self.tokens+=response.usage.input_tokens+response.usage.output_tokens
                blocks=[b.model_dump(exclude_none=True) for b in response.content]
                self.log('model',{'step':step,'content':blocks,'usage':response.usage.model_dump(),'request_seconds':time.monotonic()-request_started});self.checkpoint()
                calls=[b for b in blocks if b['type']=='tool_use']
                for b in blocks:
                    if b['type']=='text':print(b['text'])
                if not calls:
                    self.try_finalize();self.log('stop',{'reason':'Model returned no tool'});break
                # Enforce one action per fresh visual decision, even if a model ignores tool_choice.
                for b in calls[:1]:
                    record={'name':b['name'],'input':b['input']}
                    try:
                        live_state=self.sem.call('GET',self.path+'/state')
                        if self.try_finalize(live_state):break
                        if b['name'] not in {tool['name'] for tool in self.active_tools(self.budget(live_state))}:
                            raise ValueError('Tool unavailable in current budget phase')
                        content=self.execute(b['name'],b['input'])
                        record['result']=[x['text'][:1500] for x in content if x['type']=='text'][:2]
                        if b['name'] in ('observe','survey_next','auto_survey','set_controls','center_candidate','instrument_action'):
                            record['result']={'frame':self.frame,'image_metrics':self.metrics}
                        if b['name']=='view_roi':record['crop']=box_pixels(b['input']['bbox'],self.pixels.shape)
                    except (ValueError,KeyError,TypeError) as e:
                        self.log('tool_rejected',{'error':str(e),'name':b['name']})
                        record['error']=str(e)
                    except SEMError as e:
                        if e.code not in ('instrument_refused', 'unknown_control', 'unknown_action'):
                            raise
                        self.log('tool_rejected', {'error':str(e),'name':b['name']})
                        record['error'] = str(e)
                        # A partially refused control request may still apply some settings.
                        # Refresh from the server before another model decision.
                        self.observe()
                    recent.append(record);recent=recent[-8:]
                if self.done:break
        finally:
            self.checkpoint();print('Run saved:',self.folder.resolve())

def main():
    load_dotenv()
    p=argparse.ArgumentParser(description='SEM Claude Agent v2 — Practice and formal')
    p.add_argument('command',choices=['doctor','models','challenges','sessions','run','reconcile'])
    p.add_argument('--challenge');p.add_argument('--session');p.add_argument('--model',default=os.getenv('ANTHROPIC_MODEL'))
    p.add_argument('--auto',action='store_true');p.add_argument('--allow-submit',action='store_true')
    p.add_argument('--restart',action='store_true',help='Start a new try; closes an open run and removes its server action log')
    p.add_argument('--max-steps',type=int,default=80);p.add_argument('--max-writes',type=int,default=350)
    p.add_argument('--max-seconds',type=float,default=1100);p.add_argument('--max-tokens',type=int,default=150000)
    p.add_argument('--runs',default='runs');a=p.parse_args()
    if min(a.max_steps,a.max_writes,a.max_seconds,a.max_tokens)<=0:p.error('Budgets must be positive')
    if a.challenge and a.challenge.startswith('hunt-'):
        if a.restart:p.error('Formal challenges cannot restart')
        a.max_writes=min(a.max_writes,150)
    if a.restart and (a.command!='run' or not a.challenge or a.session):
        p.error('--restart requires run --challenge and cannot be used with --session')
    if a.command=='models':
        import anthropic
        c=anthropic.Anthropic(max_retries=0)
        for model in c.models.list():print(model.id)
        return
    sem=SEM()
    if a.command in ('doctor','challenges','sessions'):
        route={'doctor':'/me','challenges':'/challenges','sessions':'/sessions'}[a.command]
        print(json.dumps(sem.call('GET',route),ensure_ascii=False,indent=2));return
    def folder(sid):
        return Path(a.runs)/quote(sid,safe='')
    if a.command=='reconcile':
        if not a.session:p.error('--session is required')
        f=folder(a.session);pending=f/'pending_submission.json'
        if not pending.exists():print('No pending submission');return
        data=json.loads(pending.read_text())
        # Read only. Preserve pending marker until a human can review the actual verdict.
        try:state=sem.call('GET','/sessions/'+quote(a.session,safe='')+'/state')
        except SEMError:
            meta=json.loads((f/'session.json').read_text())
            state=sem.call('GET','/challenges/'+quote(meta['challenge']['id'],safe=''))
        atomic(f/'reconciliation_readonly.json',{'pending':data,'server':state})
        print(json.dumps(state,ensure_ascii=False,indent=2))
        print('Saved reconciliation_readonly.json. Pending submission remains blocked; do not resend.');return
    if not a.model:p.error('Set ANTHROPIC_MODEL after running models')
    if not os.getenv('ANTHROPIC_API_KEY'):p.error('Missing ANTHROPIC_API_KEY')
    import anthropic
    client=anthropic.Anthropic(max_retries=0,timeout=60)
    # Validate model before starting the timed instrument session.
    client.models.retrieve(a.model)
    challenge={}
    if a.challenge:
        challenge=sem.call('GET','/challenges/'+quote(a.challenge,safe=''));profile(challenge)
        if a.restart and (challenge.get('restart') is not True or challenge.get('attempts_left',0)<=0):
            raise ValueError('Server does not permit a new restart attempt')
        if not a.restart and challenge.get('status') not in ('available','open','in_progress'):
            raise ValueError('Challenge is closed: '+str(challenge.get('status')))
    if a.session:
        sessions=sem.call('GET','/sessions')['sessions']
        match=next((x for x in sessions if x['id']==a.session),None)
        if match is not None and match.get('challenge')!=a.challenge:raise ValueError('Pass matching --challenge for this session')
        # A session obtained through the website Resume button may not appear in
        # the list. Validate it through the documented direct state endpoint.
        if match is None:
            sem.call('GET','/sessions/'+quote(a.session,safe='')+'/state')
            local=folder(a.session)/'session.json'
            if local.exists() and json.loads(local.read_text()).get('challenge',{}).get('id')!=a.challenge:
                raise ValueError('Explicit session conflicts with local challenge metadata')
        sid=a.session
    elif a.challenge:
        endpoint='restart' if a.restart else 'start'
        sid=sem.call('POST','/challenges/'+quote(a.challenge,safe='')+'/'+endpoint)['id']
    else:
        sid=sem.call('POST','/sessions',{})['id']
    print('Session:',sid)
    Runner(sem,sid,challenge,a,folder(sid)).run(client,a.model)

if __name__=='__main__':
    try:main()
    except (SEMError,ValueError,RuntimeError) as e:
        raise SystemExit(str(e))
