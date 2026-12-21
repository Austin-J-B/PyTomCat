"""Geometry for provisional, anatomically comparable appearance crops.

Landmark scores are uncalibrated model outputs. Geometry gates and crop
coverage are necessary checks, not proof of anatomy or visibility.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np


def face_alignment(
    landmarks: Mapping[str, Mapping[str, float]], *, size: int = 224,
    minimum_score: float = .8, minimum_eye_distance: float = 12,
) -> dict:
    """Return a similarity transform anchored to the eyes, gated by the nose.

    A uniform scale and rotation preserve facial proportions. The nose checks
    frontal geometry; it is not forced to a template position. Left/right refer
    to image ordering, not a verified anatomical side in mirrored photographs.
    """
    names=('left_eye','right_eye','nose')
    if any(name not in landmarks for name in names):
        return dict(status='abstained',reason='missing face landmarks')
    values=np.array([[landmarks[n][k] for k in ('x','y','score')] for n in names],dtype=float)
    if not np.isfinite(values).all():raise ValueError('Nonfinite landmarks')
    if min(values[:,2])<minimum_score:return dict(status='abstained',reason='low face landmark score')
    eyes=values[:2,:2][np.argsort(values[:2,0])];nose=values[2,:2]
    delta=eyes[1]-eyes[0];distance=float(np.linalg.norm(delta))
    if distance<minimum_eye_distance:return dict(status='abstained',reason='insufficient source eye separation')
    angle=math.atan2(float(delta[1]),float(delta[0]))
    if abs(angle)>math.radians(60):return dict(status='abstained',reason='extreme eye-line rotation')
    axis=delta/distance;down=np.array([-axis[1],axis[0]]);mid=eyes.mean(axis=0)
    nose_x=float((nose-mid)@axis/distance);nose_y=float((nose-mid)@down/distance)
    if not -.75<=nose_x<=.75 or not .15<=nose_y<=1.4:
        return dict(status='abstained',reason='nose geometry inconsistent with near-frontal face')
    scale=.4*size/distance
    rotation=np.stack([axis,down])*scale
    offset=np.array([.5*size,.35*size])-rotation@mid
    return dict(status='candidate',source_to_canonical=np.column_stack([rotation,offset]).tolist(),
                eye_distance_pixels=distance,nose_relative_to_eyes=[nose_x,nose_y],
                eye_line_degrees=math.degrees(angle),canvas_size=size,
                input_region='aligned_face',verified_anatomy=False)


def lower_leg_alignment(
    landmarks: Mapping[str, Mapping[str, float]], *, side: str,
    size: int = 224, minimum_score: float = .8, minimum_length: float = 20,
) -> dict:
    """Align one model-predicted front lower leg from elbow to paw."""
    if side not in ('left','right'):raise ValueError('Unknown model side')
    names=(side+'_elbow',side+'_front_paw')
    if any(n not in landmarks for n in names):return dict(status='abstained',reason='missing lower-leg landmarks')
    values=np.array([[landmarks[n][k] for k in ('x','y','score')] for n in names],dtype=float)
    if not np.isfinite(values).all():raise ValueError('Nonfinite landmarks')
    if min(values[:,2])<minimum_score:return dict(status='abstained',reason='low lower-leg landmark score')
    elbow,paw=values[:,:2];delta=paw-elbow;length=float(np.linalg.norm(delta))
    if length<minimum_length:return dict(status='abstained',reason='insufficient lower-leg source length')
    down=delta/length;across=np.array([down[1],-down[0]])
    rotation=np.stack([across,down])*(.6*size/length)
    offset=np.array([.5*size,.2*size])-rotation@elbow
    return dict(status='candidate',source_to_canonical=np.column_stack([rotation,offset]).tolist(),
                lower_leg_length_pixels=length,model_side=side,canvas_size=size,
                input_region='aligned_front_lower_leg',verified_anatomy=False)
