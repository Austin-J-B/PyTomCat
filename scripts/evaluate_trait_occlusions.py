"""Audit spatial trait evidence with held-out cats and matched-area edits.

The primary hypothesis is forehead-M evidence. Other trait directions and a
cosine-prototype identity comparison are diagnostics. Perturbation effects
are not proof of a natural counterfactual or of the true cause of an ID.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from embedding_trait_poc import _final_cav, _load_gallery, _sha256, _unit
from probe_visual_annotations import bh_adjust, fit_ridge_direction


def vectors(path):
    with np.load(path, allow_pickle=False) as data:
        ids = [int(v) for v in data["review_ids"]]
        x = np.asarray(data["embeddings"], dtype=np.float64)
        metadata = json.loads(str(data["metadata_json"].item()))
    if len(set(ids)) != len(ids) or x.shape != (len(ids),512) or not np.isfinite(x).all():
        raise ValueError("Invalid embedding input")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero embedding input")
    x /= norms
    return {key:x[i] for i,key in enumerate(ids)}, metadata


def paired_summary(values, seed, replicates=10000):
    x = np.asarray(values, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all():
        return {"n":len(x), "status":"insufficient finite effects"}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x),size=(replicates,len(x)))].mean(axis=1)
    result = {"n":len(x), "mean":float(x.mean()), "median":float(np.median(x)),
              "bootstrap_mean95":np.quantile(means,[.025,.975]).tolist(),
              "fraction_positive":float(np.mean(x>0))}
    if len(x) >= 4:
        if len(x) <= 16:
            signs = ((np.arange(2**len(x))[:,None] >> np.arange(len(x))) & 1)*2-1
            null = (signs*x).mean(axis=1)
            p = float(np.mean(np.abs(null) >= abs(x.mean())-1e-12))
            result["sign_flip_test"] = "exact"
        else:
            signs = rng.integers(2,size=(replicates,len(x)))*2-1
            null = (signs*x).mean(axis=1)
            p = float((1+np.sum(np.abs(null)>=abs(x.mean())-1e-12))/(replicates+1))
            result["sign_flip_test"] = "Monte Carlo"
        result["two_sided_p"] = p
    return result


def run(args):
    with args.annotations.open(encoding="utf-8",newline="") as stream:
        references = [r for r in csv.DictReader(stream) if r["excluded"].casefold() != "true"]
    if len({r["cat"].casefold() for r in references}) != len(references):
        raise ValueError("Require one labeled reference crop per cat")
    by_id = {int(r["review_id"]):r for r in references}
    reference, reference_meta = vectors(args.reference_embeddings)
    edited, edited_meta = vectors(args.edited_embeddings)
    reference_report = json.loads(args.reference_report.read_text(encoding="utf-8"))
    if reference_report["metadata"]["review_embeddings_sha256"] != _sha256(args.reference_embeddings):
        raise ValueError("Reference report and embeddings differ")
    if edited_meta["manifest_sha256"] != _sha256(args.variant_manifest):
        raise ValueError("Edited embeddings and manifest differ")
    if edited_meta["encoder_revision"] != reference_meta["encoder_revision"] or edited_meta.get("input_region") != "whole_cat":
        raise ValueError("Require the same encoder and whole-cat inputs")
    variants = json.loads(args.variant_manifest.read_text(encoding="utf-8"))
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if {int(r["review_id"]) for r in variants} != set(edited):
        raise ValueError("Variant IDs do not match embeddings")
    variant_by_source = {}
    for row in variants:
        if row["image_sha256"] != edited_meta["crop_sha256"][str(row["review_id"])]:
            raise ValueError("Variant bytes changed after embedding")
        group = variant_by_source.setdefault(int(row["source_review_id"]),{})
        if row["variant"] in group:
            raise ValueError("Duplicate variant")
        group[row["variant"]] = edited[int(row["review_id"])]
    required = {"baseline","forehead_mean","torso_mean","forehead_blur","torso_blur"}
    if any(set(group)!=required for group in variant_by_source.values()):
        raise ValueError("Every case requires baseline and four matched edits")
    for case in cases["cases"]:
        key = int(case["source_review_id"])
        if key not in by_id or key not in variant_by_source:
            raise ValueError("Unknown reference case")
        if case["source_sha256"] != reference_meta["crop_sha256"][str(key)]:
            raise ValueError("Inspected reference pixels changed")
        a,b = case["forehead_pixel_box"],case["torso_pixel_box"]
        if (a[2]-a[0],a[3]-a[1]) != (b[2]-b[0],b[3]-b[1]):
            raise ValueError("Forehead and torso areas differ")
    if set(variant_by_source) != {int(r["source_review_id"]) for r in cases["cases"]}:
        raise ValueError("Case and variant manifests differ")
    effects, score_rows = [], []
    for source_id, group in sorted(variant_by_source.items()):
        target = by_id[source_id]
        for trait in args.traits:
            train = [r for r in references if r["cat"].casefold()!=target["cat"].casefold() and r.get(trait) in ("0","1")]
            y = np.array([int(r[trait]) for r in train],dtype=np.int8)
            if min(int((y==1).sum()),int((y==0).sum())) < 4:
                continue
            x = np.stack([reference[int(r["review_id"])] for r in train])
            cav = _final_cav(x,y)
            ridge = fit_ridge_direction(x,y)[:3]
            for method,(direction,threshold,scale) in (("cav",cav),("ridge",ridge)):
                scores = {name:float((v@direction-threshold)/scale) for name,v in group.items()}
                for variant,score in scores.items():
                    score_rows.append({"review_id":source_id,"cat":target["cat"],"trait":trait,
                                       "probe":method,"variant":variant,"margin":score})
                for edit in ("mean","blur"):
                    forehead_drop = scores["baseline"]-scores[f"forehead_{edit}"]
                    torso_drop = scores["baseline"]-scores[f"torso_{edit}"]
                    effects.append({"review_id":source_id,"cat":target["cat"],"forehead_label":int(target["forehead_M"]),
                                    "trait":trait,"source_trait_label":target.get(trait,""),"probe":method,"edit":edit,
                                    "baseline_margin":scores["baseline"],"forehead_margin_drop":forehead_drop,
                                    "torso_margin_drop":torso_drop,"forehead_minus_torso_drop":forehead_drop-torso_drop,
                                    "training_margin_scale":float(scale),
                                    "forehead_projection_drop":forehead_drop*scale,"torso_projection_drop":torso_drop*scale,
                                    "controlled_projection_drop":(forehead_drop-torso_drop)*scale})

    # Identity diagnostics use fixed prototype alternatives, excluding all exact query-crop aliases.
    gallery,labels,names,_ = _load_gallery(args.gallery)
    if _sha256(args.gallery) != reference_report["metadata"]["gallery_sha256"]:
        raise ValueError("Gallery changed")
    with np.load(args.gallery,allow_pickle=True) as data:
        gallery_records = json.loads(str(data["meta"].item()))["records"]
    gallery = gallery.astype(np.float64)
    gallery /= np.maximum(np.linalg.norm(gallery,axis=1,keepdims=True),1e-12)
    classes = sorted(set(labels.tolist()))
    name_by_label = {int(label):names[i] for i,label in enumerate(labels)}
    identity_rows,identity_exclusions = [],[]
    for source_id,group in sorted(variant_by_source.items()):
        target = by_id[source_id]
        serial,crop = int(target["serial"]),int(target["crop"])
        excluded = np.array([r.get("serial")==serial and r.get("crop")==crop for r in gallery_records])
        prototypes,prototype_names = [],[]
        for label in classes:
            mask = (labels==label)&~excluded
            if np.any(mask):
                prototypes.append(_unit(gallery[mask].mean(axis=0)))
                prototype_names.append(name_by_label[label])
        if target["cat"] not in prototype_names:
            identity_exclusions.append({"review_id":source_id,"cat":target["cat"],"reason":"no other identity reference after query-crop aliases excluded"})
            continue
        matrix = np.stack(prototypes)
        target_index = prototype_names.index(target["cat"])
        original = matrix@group["baseline"]
        rivals = original.copy(); rivals[target_index] = -np.inf
        rival = int(np.argmax(rivals))
        for variant,vector in group.items():
            scores = matrix@vector
            identity_rows.append({"review_id":source_id,"cat":target["cat"],"variant":variant,
                                  "fixed_alternative":prototype_names[rival],"target_cosine":float(scores[target_index]),
                                  "alternative_cosine":float(scores[rival]),
                                  "cosine_advantage":float(scores[target_index]-scores[rival]),
                                  "target_rank":int(1+np.sum(scores>scores[target_index]))})
    primary,diagnostics,tests = {},{},{}
    counter = 0
    for trait in args.traits:
        for method in ("cav","ridge"):
            for edit in ("mean","blur"):
                for label in (1,0):
                    selected = [r for r in effects if (r['trait'],r['probe'],r['edit'],r['forehead_label'])==(trait,method,edit,label)]
                    counter += 1
                    summary = paired_summary([r["forehead_minus_torso_drop"] for r in selected],args.seed+counter)
                    if selected:
                        summary.update({"mean_forehead_drop":float(np.mean([r['forehead_margin_drop'] for r in selected])),
                                        "mean_torso_drop":float(np.mean([r['torso_margin_drop'] for r in selected]))})
                    key = f"{trait}/{method}/{edit}/forehead_label_{label}"
                    (primary if trait=="forehead_M" else diagnostics)[key] = summary
                    if trait=="forehead_M" and "two_sided_p" in summary:
                        tests[key] = summary["two_sided_p"]
                    # Unit-direction effects avoid overweighting near-interpolating ridge fits
                    # whose within-training-class variance can make standardized margins huge.
                    projection = paired_summary([r["controlled_projection_drop"] for r in selected],args.seed+counter+1000)
                    projection_key = key+"/unit_projection"
                    (primary if trait=="forehead_M" else diagnostics)[projection_key] = projection
                    if trait=="forehead_M" and "two_sided_p" in projection:
                        tests[projection_key] = projection["two_sided_p"]
    for key,q in bh_adjust(tests).items():
        primary[key]["bh_q_primary_family"] = q
    baseline_identity = [r for r in identity_rows if r["variant"]=="baseline"]
    result = {"metadata":{"reference_report_sha256":_sha256(args.reference_report),
                          "reference_embeddings_sha256":_sha256(args.reference_embeddings),
                          "edited_embeddings_sha256":_sha256(args.edited_embeddings),
                          "annotations_sha256":_sha256(args.annotations),"cases_sha256":_sha256(args.cases),
                          "variant_manifest_sha256":_sha256(args.variant_manifest),
                          "encoder_revision":edited_meta["encoder_revision"],"seed":args.seed,
                          "primary_hypothesis":"forehead-M direction responds more to forehead than equal-area torso perturbations",
                          "effect_units":"both standardized margin and normalized-embedding dot unit-direction change; neither is probability",
                          "analysis_refinement":"unit-projection effects added after inspecting fold scale variation; both units retained in the same corrected family",
                          "limitations":"automated labels and approximate regions; artificial perturbations; selected frontal views; no natural counterfactual or causal proof"},
              "cases":len(variant_by_source),"variants":len(variants),
              "forehead_positive_cases":sum(int(by_id[k]['forehead_M'])==1 for k in variant_by_source),
              "forehead_negative_cases":sum(int(by_id[k]['forehead_M'])==0 for k in variant_by_source),
              "primary_results":primary,"diagnostic_results":diagnostics,
              "identity_diagnostic":{"cases":len(baseline_identity),
                  "exclusions":identity_exclusions,
                  "baseline_target_top1_fraction":float(np.mean([r['target_rank']==1 for r in baseline_identity])) if baseline_identity else None,
                  "definition":"cosine to cat prototypes, fixed baseline rival, query-crop aliases excluded; not production ranking"}}
    cards=[]
    for source_id in sorted(variant_by_source):
        target=by_id[source_id]
        measured=[r for r in effects if r["review_id"]==source_id and r["trait"]=="forehead_M"]
        consistent=bool(len(measured)==4 and all(r["controlled_projection_drop"]>0 for r in measured))
        ids={r["variant"]:r for r in identity_rows if r["review_id"]==source_id}
        identity_effects={edit:ids[f"torso_{edit}"]["cosine_advantage"]-ids[f"forehead_{edit}"]["cosine_advantage"]
                          for edit in ("mean","blur")} if ids else {}
        identity_consistent=bool(identity_effects and all(v>0 for v in identity_effects.values()))
        if consistent:
            text="In this stored photo, both fitted directions weakened more under forehead edits than equal-area torso edits, using both fill and blur."
        else:
            text="In this stored photo, the fitted directions did not consistently weaken more under forehead edits than equal-area torso edits."
        if ids and identity_consistent:
            text+=" The reference candidate's cosine advantage also fell more for forehead edits in both edit variants."
        elif ids:
            text+=" The identity comparison did not show the same consistent regional response."
        else:
            text+=" An identity comparison was unavailable after excluding this crop's reference aliases."
        cards.append({"review_id":source_id,"cat":target["cat"],"serial":int(target["serial"]),"crop":int(target["crop"]),
                      "status":"research diagnostic, not a verified explanation",
                      "forehead_M_label":int(target["forehead_M"]),"consistent_trait_response":consistent,
                      "consistent_identity_response":identity_consistent if ids else None,
                      "baseline_candidate_rank":ids["baseline"]["target_rank"] if ids else None,
                      "fixed_alternative":ids["baseline"]["fixed_alternative"] if ids else None,
                      "unit_projection_effects":[{"probe":r["probe"],"edit":r["edit"],"controlled_drop":r["controlled_projection_drop"]} for r in measured],
                      "identity_advantage_effects":identity_effects,"text":text,
                      "limitation":"Consistency across these artificial edits is not statistical confidence or proof that the marking caused recognition."})
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"occlusion_report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (args.output_dir/"evidence_cards.json").write_text(json.dumps({"metadata":result["metadata"],"cards":cards},indent=2),encoding="utf-8")
    for filename,rows in (("trait_effects.csv",effects),("trait_variant_scores.csv",score_rows),("identity_variant_scores.csv",identity_rows)):
        if rows:
            with (args.output_dir/filename).open("w",encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=["# Controlled forehead-versus-torso occlusion", "",
           f"{result['cases']} cats: {result['forehead_positive_cases']} with forehead-M labels, {result['forehead_negative_cases']} without; {len(variants)} inputs embedded by active R6.","",
           "Each cat is excluded from fitting its trait directions. Forehead and torso rectangles have identical pixel dimensions. "
           "Both local-mean fill and blur are tested; fresh baseline inputs share the same JPEG pipeline. "
           "Positive controlled effect means the forehead edit reduced the trait score more than the torso edit. "
           "Both margin and unit-projection effects are retained; projection avoids amplification by tiny training-class scales.","",
           "| Probe | Edit | Forehead label | Units | Cases | Controlled mean effect [bootstrap 95% range] | Two-sided sign-flip p | BH q, primary family |",
           "|---|---|---:|---|---:|---:|---:|---:|"]
    for key,r in primary.items():
        parts=key.split("/");_,probe,edit,label=parts[:4]
        units="projection" if len(parts)>4 else "margin"
        if 'mean' in r:
            interval=r['bootstrap_mean95']
            p=f"{r['two_sided_p']:.3f}" if 'two_sided_p' in r else '—'
            q=f"{r['bh_q_primary_family']:.3f}" if 'bh_q_primary_family' in r else '—'
            lines.append(f"| {probe} | {edit} | {label.rsplit('_',1)[1]} | {units} | {r['n']} | {r['mean']:+.5f} [{interval[0]:+.5f}, {interval[1]:+.5f}] | {p} | {q} |")
    lines.extend(["", "The primary family includes both probe types, both edit types, both label cohorts and both effect units. "
                  "Projection effects were added after initial inspection of fold scale variation, so both analyses are preserved and corrected together. "
                  "Sign-flip tests assume symmetric paired differences under the null. Bootstrap ranges resample cats "
                  "and do not account for label/region uncertainty or shared training sets. Other trait effects are diagnostics, "
                  "not additional corrected discovery claims.","",
                  "Identity CSV uses cosine-prototype comparisons rather than production's reference aggregation. "
                  "An identity score changing when forehead pixels are modified does not prove an M marking caused the original match. "
                  "Artificial edits can affect neighboring features, texture statistics and the embedding distribution.",""])
    (args.output_dir/"occlusion_report.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"cases":len(variant_by_source),"trait_effect_rows":len(effects),"identity_variant_rows":len(identity_rows)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("annotations","reference-embeddings","reference-report","edited-embeddings","variant-manifest","cases","gallery","output-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--traits",nargs="+",default=["forehead_M","fine_body_stripes","large_body_patches","white_muzzle","high_white_body","white_lower_legs"])
    parser.add_argument("--seed",type=int,default=20261022)
    args=parser.parse_args()
    if "forehead_M" not in args.traits:
        parser.error("Primary forehead_M trait is required")
    run(args)
