"""Scientific integrity checks for the offline location-context experiment."""
import unittest

import numpy as np
from PIL import Image

from evaluate_location_context import mask_background, metrics, paired_summary, photo_annotation, weak_area
from study_seasonal_location_context import FOLDS, date_part, evidence, geometry_image, merged_membership
from diagnose_seasonal_location_context import auc


class LocationContextChecks(unittest.TestCase):
    def test_masks_all_cats_without_changing_original(self):
        original=Image.new('RGB',(100,100),(255,0,0))
        masked,fraction=mask_background(original,[[.2,.3,.1,.1],[.8,.7,.1,.1]])
        self.assertEqual(masked.getpixel((20,30)),(124,116,104))
        self.assertEqual(masked.getpixel((80,70)),(124,116,104))
        self.assertEqual(masked.getpixel((50,50)),(255,0,0))
        self.assertEqual(original.getpixel((20,30)),(255,0,0))
        self.assertGreater(fraction,.9)
        self.assertLess(fraction,1)

    def test_closeup_abstention_is_possible(self):
        _,fraction=mask_background(Image.new('RGB',(100,100)),[[.5,.5,1,1]])
        self.assertEqual(fraction,0)

    def test_unknown_or_conflicting_rosters_do_not_label_scene(self):
        members={'a':['Lot 50'],'b':['Bookstore'],'c':[],'d':['Lot 50','Bookstore']}
        self.assertIsNone(weak_area(['a','b'],members))
        self.assertIsNone(weak_area(['a','c'],members))
        self.assertIsNone(weak_area(['d'],members))
        self.assertEqual(weak_area(['a','d'],members),'Lot 50')

    def test_invalid_annotation_alignment_is_rejected(self):
        self.assertEqual(photo_annotation({'Box Coordinates':'.5 .5 .2 .2','Box Cat IDs':'a|b'}),([],[]))

    def test_cat_macro_does_not_let_frequent_cat_dominate(self):
        scores=np.asarray([[.9,.1],[.9,.1],[.9,.1],[.9,.1]])
        truth=np.asarray([0,0,0,1])
        result,_,_=metrics(scores,truth,['a','a','a','b'])
        self.assertEqual(result['top1'],.75)
        self.assertEqual(result['cat_macro_top1'],.5)

    def test_paired_correction_and_regression_are_both_reported(self):
        truth=np.asarray([0,1])
        before=np.asarray([[0,1],[0,1]])
        after=np.asarray([[1,0],[1,0]])
        result=paired_summary(before,after,truth,['a','b'])
        self.assertEqual(result['corrections'],1)
        self.assertEqual(result['regressions'],1)
        self.assertEqual(result['micro_difference'],0)

    def test_user_confirmed_ginger_zee_area_is_shared(self):
        members=merged_membership({'ginger':['Zen Gardens Apartments'],'zee':['Mary Kay Apartments']})
        self.assertEqual(members['ginger'],members['zee'])

    def test_signed_evidence_can_reject_lot50_elsewhere(self):
        values=evidence(np.asarray([[.01,.99]]),['Lot 50','Church'],[['Lot 50'],['Church'],[]],'signed',0)
        self.assertLess(values[0,0],0)
        self.assertGreater(values[0,1],0)
        self.assertEqual(values[0,2],0)
        self.assertLessEqual(np.ptp(values[0]),1)

    def test_uncertain_scene_abstains(self):
        values=evidence(np.asarray([[.5,.5]]),['Lot 50','Church'],[['Lot 50'],['Church']],'signed',.7)
        np.testing.assert_array_equal(values,0)

    def test_mask_control_contains_no_original_pixels(self):
        boxes=[[.5,.5,.4,.4]]
        a=geometry_image(Image.new('RGB',(50,50),'red'),boxes)
        b=geometry_image(Image.new('RGB',(50,50),'blue'),boxes)
        np.testing.assert_array_equal(np.asarray(a),np.asarray(b))

    def test_seasonal_test_windows_do_not_overlap(self):
        from datetime import date,timedelta
        day=date(2025,1,1)
        while day<=date(2026,11,15):
            self.assertLessEqual(sum(date_part(day.isoformat(),fold)=='test'for fold in FOLDS),1)
            day+=timedelta(days=1)
        self.assertEqual(date_part('2025-03-01',FOLDS[0]),'unused')

    def test_binary_auc_handles_ties_and_missing_classes(self):
        labels=np.asarray([True,False])
        self.assertEqual(auc(labels,np.asarray([1.,0.]))[0],1.)
        self.assertEqual(auc(labels,np.asarray([.5,.5]))[0],.5)
        self.assertEqual(auc(np.asarray([True,True]),np.asarray([.2,.8])),(None,0))


if __name__=='__main__':unittest.main()
