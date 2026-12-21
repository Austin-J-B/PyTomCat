# Frozen-head transfer annotation protocol

Annotate only visible appearance in the assigned `cache/trait_poc/distinctive_review/images/review_NNN.jpg` images. Inspect each image using the image tool. Do not open identity manifests, descriptions, earlier annotations, embeddings, or head predictions. Existing photo selection is not a prospective blind cohort, but these new judgments must be blind to predictions and identity.

Output JSON array, one record per assigned image: `{"review_id": 1, "quality": "good", "labels": {all 12 keys below, each 0/1/null}, "notes": "visibility issues only"}`. Quality is good when some requested features can be assessed, poor when none can. Zero means clearly absent in a visible relevant region; hidden, tiny, cropped, blurred, ambiguous, or unsuitable view means null. Do not infer any trait from another trait or from posture/personality. No bounding boxes are requested.

This is a new explicit rubric. Comparisons to the earlier training annotations measure transfer plus annotation-rubric sensitivity, not agreement with certified truth.

| Key | Positive | Requirements for a negative |
|---|---|---|
| asymmetric_face | Clearly unequal coat-color markings across the two halves of the face | Face sufficiently frontal and both halves visible; markings approximately symmetric. Do not label profile/occlusion as asymmetry. |
| broad_face | Visibly broad, rounded face with wide cheeks relative to face length | Frontal or near-frontal face visibly narrow/elongated. Borderline unknown. |
| bushy_tail | Clearly voluminous tail with long fur extending around the tail outline | Enough tail visible to establish a thin, close-coated tail. Foreshortening unknown. |
| dark_tail_tip | Terminal end visibly darker than the adjacent tail shaft | Actual terminal end visible and not darker. Rings elsewhere do not establish a dark tip. |
| fluffy_neck_ruff | Clearly projecting longer fur forms a ruff around neck/chest | Neck/chest outline visible with close-lying fur; crouching or occluded outline unknown. |
| large_body_patches | Large distinct regions of contrasting coat color on torso; e.g. white torso interrupted by a large gray patch | Substantial torso visible without large color blocks; thin stripes alone do not count. |
| large_ears | Clearly large ear pinnae relative to head | Both ears sufficiently visible and clearly small/moderate relative to head; borderline unknown. |
| long_coat | Clearly extended coat fibers or tufts along torso outline, beyond ordinary plush short fur | Substantial body outline visible with close-lying short fur. Tail alone is insufficient. |
| pink_nose | Exposed nose leather predominantly pink | Nose leather resolvable and predominantly dark. White muzzle fur is irrelevant. |
| ringed_tail | At least two visible alternating dark/light bands around or across tail | Sufficient tail length visible without repeated bands; tip-only view unknown. |
| white_muzzle | White fur on muzzle around mouth/whisker pads | Mouth/whisker pads visible and clearly nonwhite. White chin alone does not establish white muzzle. |
| white_nose_blaze | White fur extending onto the bridge above nose leather, between/alongside the inner eye area | Nose bridge visible and colored rather than white. White whisker pads alone do not count. |

Never treat TNR status as an ear-size or ear-tip observation. No inference about friendliness, health, age, or sex.
