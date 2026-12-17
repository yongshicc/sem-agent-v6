import unittest

import numpy as np

from budget import budget_snapshot, model_timeout, reserve_actions
from coverage import grid, inside_region, next_region_step, region_from_image
from vision import line_anomalies, measure


class BudgetTests(unittest.TestCase):
    def test_server_budget_and_local_ceiling(self):
        challenge={'budget':{'time':600,'actions':150,'attempts':1}}
        state={'run':{'time_used':574,'actions_used':149,'attempts_used':0}}
        snapshot=budget_snapshot(challenge,state,100,150)
        self.assertEqual(snapshot['server_seconds_left'],26)
        self.assertEqual(snapshot['effective_actions_left'],1)
        self.assertEqual(snapshot['phase'],'submit')
        self.assertEqual(model_timeout(snapshot),18)
        with self.assertRaises(ValueError):reserve_actions(snapshot,1)
        reserve_actions(snapshot,1,keep_submission=False)
        self.assertEqual(budget_snapshot(challenge,state,6,150)['effective_seconds_left'],6)


class SearchTests(unittest.TestCase):
    def test_flat_mapping_and_coverage(self):
        state={'readouts':{'hfw':100e-6,'stage':{'x':0.,'y':0.}},
               'controls':{'srot':0.}}
        region=region_from_image([60,20,90,80],(100,100),state,'right bank')
        np.testing.assert_allclose(region['stage_bounds'],[-40e-6,-30e-6,-10e-6,30e-6])
        points=grid(region,20e-6,(100,100))
        observed=[{'stage':{'x':x,'y':y},'hfw':20e-6,'quality_ok':True} for x,y in points]
        move,progress=next_region_step(region,points[0],observed,20e-6,(100,100),[-1,-1,1,1])
        self.assertIsNone(move)
        self.assertTrue(progress['complete'])
        observed[1]['quality_ok']=False
        move,progress=next_region_step(region,points[0],observed,20e-6,(100,100),[-1,-1,1,1])
        self.assertFalse(progress['complete'])
        self.assertLessEqual(np.hypot(move['stageX']-points[0][0],move['stageY']-points[0][1]),10.001e-6)

    def test_track_break_and_endpoint(self):
        frame=np.full((256,256),30,dtype=np.uint8)
        for y in range(25,240,40):frame[y:y+12,:]=200
        frame[105:117,120:139]=30
        frame[65:77,200:]=30
        proposals=line_anomalies(frame,'open_track')
        self.assertTrue(any(l<=130<=r and t<=110<=b for l,t,r,b in (p['bbox'] for p in proposals)))
        self.assertFalse(any(l<=205<=r and t<=70<=b for l,t,r,b in (p['bbox'] for p in proposals)))

    def test_circular_lens_excludes_outside_square(self):
        state={'readouts':{'hfw':100e-6,'stage':{'x':0.,'y':0.}},'controls':{}}
        lens=region_from_image([10,10,90,90],(100,100),state,'circular lens','metalens')
        self.assertTrue(inside_region(lens,(0.,0.)))
        self.assertFalse(inside_region(lens,(38e-6,38e-6)))

    def test_radial_outer_edge_on_hollow_particle(self):
        y,x=np.indices((240,240));r=np.hypot(x-120,y-120)
        a=np.full((240,240),30,dtype=np.uint8)
        a[(r<65)&(r>36)]=190
        # A connected-component area would omit the dark interior.
        m=measure(a,[40,40,200,200],1e-8,'particle_diameter',allow_elliptical=True)
        self.assertEqual(m['method'],'radial_outer_edge_polygon')
        self.assertAlmostEqual(m['value'],130e-8,delta=4e-8)
        self.assertGreater(m['uncertainty'],0)


if __name__=='__main__':
    unittest.main()
