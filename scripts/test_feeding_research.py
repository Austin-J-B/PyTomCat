"""Meaningful isolation, leakage, tokenizer, and attention checks for research code."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import torch
from collect_ccc_research_logs import collect
from feeding_domain_model import CLS, PAD, SEP, Config, DomainBPE, FeedingEncoder, clean
from feeding_architecture_models import Classifier
from feeding_semantic_families import build_cases
from pretrain_feeding_encoder import variable_mask
from compare_feeding_architectures import load_agent_drafts, select_threshold, verify_recurrent_tokenizer
from pretrain_feeding_gru import RecurrentMLM
from continue_gru_station_pretraining import mark_stations
from label_feeding_teacher import validate
from prepare_feeding_corpus import build
from prepare_reviewed_feeding_panels import position_for_marked
from evaluate_reviewed_feeding import prepare
from pretrain_ccc_causal import CausalConfig, CausalLM, batch as causal_batch, comparison_text, make_examples, mask_custom_emoji, privacy_normalize, rotary, rotary_factors, sequence
from evaluate_ccc_causal import recent_rows
from ccc_causal_cached import infer as cached_infer
from sample_ccc_causal import generate as causal_generate
from ccc_emoji_tokenizer import EmojiBPE, load_tokenizer
from finetune_ccc_synthetic import check_dataset_hold, synthetic_examples


class ResearchChecks(unittest.TestCase):
    def test_synthetic_supervision_does_not_train_on_prompt_or_duplicate_pairs(self):
        tokenizer=DomainBPE.train(['hello there', 'hi friend'],vocab_size=280)
        rows=[{'prompt':'hello there','response':'hi friend'}]
        examples,excluded=synthetic_examples(rows,tokenizer)
        self.assertEqual((len(examples),excluded),(1,0))
        _,labels=sequence(examples[0])
        self.assertEqual(labels[-len(examples[0]['target']):],examples[0]['target'])
        self.assertTrue(all(x==-100 for x in labels[:-len(examples[0]['target'])]))
        with self.assertRaises(ValueError):synthetic_examples(rows+[{'prompt':'HELLO THERE','response':'different'}],tokenizer)
        with self.assertRaises(ValueError):synthetic_examples([{'prompt':'hi','response':''}],tokenizer)
        with tempfile.TemporaryDirectory() as scratch:
            path=Path(scratch)/'train.jsonl'
            check_dataset_hold(path)
            (path.parent/'RESEARCH_HOLD.txt').write_text('hold')
            with self.assertRaises(ValueError):check_dataset_hold(path)

    def test_custom_emoji_tokenizer_is_atomic_and_unknowns_are_explicit(self):
        tokenizer=EmojiBPE.train(['hi [CUSTOM_EMOJI_123]', 'hi [CUSTOM_EMOJI_456]'],base_vocab_size=280)
        a=tokenizer.encode('[CUSTOM_EMOJI_123]');b=tokenizer.encode('[CUSTOM_EMOJI_456]')
        self.assertEqual((len(a),len(b)),(1,1))
        self.assertNotEqual(a,b)
        self.assertEqual(tokenizer.encode('[CUSTOM_EMOJI_999]'),[tokenizer.unknown_id])
        self.assertEqual(tokenizer.decode([tokenizer.unknown_id]),'[custom_emoji_unknown]')
        self.assertEqual(tokenizer.encode('[custom_emoji_unknown]'),[tokenizer.unknown_id])
        original={'context':[a[0],4],'target':[b[0],SEP]}
        import random
        augmented=mask_custom_emoji(original,tokenizer,1.,random.Random(1))
        self.assertEqual(augmented['context'],[tokenizer.unknown_id,4])
        self.assertEqual(augmented['target'],[tokenizer.unknown_id,SEP])
        self.assertEqual(original['context'],[a[0],4])
        sample='Hello :word: 🐈\u200d⬛ [CUSTOM_EMOJI_123]'
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)),clean(sample))
        with tempfile.TemporaryDirectory() as scratch:
            path=Path(scratch)/'tokenizer.json';tokenizer.save(path)
            self.assertEqual(load_tokenizer(path).encode(sample),tokenizer.encode(sample))
            with self.assertRaises(ValueError):DomainBPE.load(path)

    def test_corpus_option_preserves_emoji_id_and_legacy_default(self):
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch);logs=root/'logs';logs.mkdir()
            events=[{'event':'message','channel':'feeding-team','content':t}
                    for t in ['seen <:cat:123>', 'seen <:renamed:123>', 'seen <a:other:456>']]
            (logs/'2026-01-01.ndjson').write_text(''.join(json.dumps(x)+'\n' for x in events))
            identity=root/'identity';generic=root/'generic'
            result=build(logs,identity,custom_emoji_mode='identity')
            default=build(logs,generic)
            rows=[json.loads(s) for s in (identity/'train.jsonl').read_text(encoding='utf8').splitlines()]
            self.assertEqual(result['splits']['train']['unique_nonempty_messages'],2)
            self.assertEqual(default['splits']['train']['unique_nonempty_messages'],1)
            self.assertEqual({r['text'] for r in rows},{'seen [CUSTOM_EMOJI_123]','seen [CUSTOM_EMOJI_456]'})

    def test_cached_causal_generation_matches_full_recomputation(self):
        for variant in ['classic','modern']:
            torch.manual_seed(9)
            model=CausalLM(CausalConfig(vocab_size=280,width=32,heads=4,layers=2,feedforward=64,max_length=8,dropout=0,variant=variant)).eval()
            tokens=torch.tensor([[CLS,7,8,9]])
            logits,cache=cached_infer(model,tokens)
            self.assertTrue(torch.allclose(logits,model(tokens),atol=1e-6),variant)
            for token in [10,11,12]:
                new=torch.tensor([[token]])
                logits,cache=cached_infer(model,new,cache)
                tokens=torch.cat((tokens,new),dim=1)
                self.assertTrue(torch.allclose(logits[:,-1],model(tokens)[:,-1],atol=1e-6),variant)
            with self.assertRaises(ValueError):cached_infer(model,torch.tensor([[13,14]]),cache)
            with self.assertRaises(ValueError):cached_infer(model,torch.tensor([[PAD]]))
            _,full_cache=cached_infer(model,torch.tensor([[13]]),cache)
            with self.assertRaises(ValueError):cached_infer(model,torch.tensor([[14]]),full_cache)

    def test_cached_sampling_matches_recomputation_with_fixed_seed(self):
        torch.manual_seed(15)
        model=CausalLM(CausalConfig(vocab_size=280,width=32,heads=4,layers=2,feedforward=64,max_length=16,dropout=0,variant='modern')).eval()
        tokenizer=DomainBPE.train(['hi'],vocab_size=270)
        torch.manual_seed(22)
        cached=causal_generate(model,tokenizer,'hi','cpu',max_new_tokens=20,top_k=10,use_cache=True)
        torch.manual_seed(22)
        recomputed=causal_generate(model,tokenizer,'hi','cpu',max_new_tokens=20,top_k=10,use_cache=False)
        self.assertEqual(cached,recomputed)

    def test_recent_language_context_breaks_on_bots_duplicates_and_time(self):
        base={'channel':'feeding-team','author_bot':False}
        events=[{**base,'id':'a','ts':'2026-10-01T15:00:00+00:00','content':'first'},
                {**base,'id':'bot','ts':'2026-10-01T15:01:00+00:00','content':'automated','author_bot':True},
                {**base,'id':'b','ts':'2026-10-01T15:02:00+00:00','content':'second'},
                {**base,'id':'c','ts':'2026-10-01T16:00:00+00:00','content':'seen'},
                {**base,'id':'d','ts':'2026-10-01T16:01:00+00:00','content':'third'}]
        rows,stats=recent_rows(events,{'seen'})
        self.assertEqual([r['id'] for r in rows],['a','b','d'])
        self.assertEqual(stats['removed_exact_earlier_period_text'],1)
        tokenizer=DomainBPE.train(['first second third'],vocab_size=270)
        examples,_=make_examples(rows,tokenizer)
        self.assertFalse(any(x['has_context'] for x in examples))

    def test_causal_pretraining_uses_only_local_split_and_masks_context_loss(self):
        tokenizer=DomainBPE.train(['first message', 'another message'], vocab_size=270)
        base={'split':'train','channel':'feeding-team','day':'2026-01-01','context_ids':[]}
        rows=[{**base,'id':'first','text':'first message'},
              {**base,'id':'second','text':'another message','context_ids':['first']},
              {**base,'id':'other','day':'2026-01-02','text':'another message','context_ids':['second']},
              {**base,'id':'holdout','split':'validation','text':'another message','context_ids':['second']}]
        examples,excluded=make_examples(rows,tokenizer,length=128)
        self.assertEqual(excluded,{})
        self.assertEqual([e['has_context'] for e in examples],[False,True,False,False])
        inputs, labels=sequence(examples[1])
        self.assertEqual(len(inputs),len(labels))
        self.assertEqual(labels[-len(examples[1]['target']):],examples[1]['target'])
        self.assertTrue(all(label==-100 for label in labels[:-len(examples[1]['target'])]))
        self.assertEqual(privacy_normalize('hi [PERSON_deadbeef]'), 'hi [PERSON]')
        self.assertEqual(comparison_text('Hi [PERSON_deadbeef]'), comparison_text('hi [PERSON_12345678]'))
        long,_=make_examples([{**base,'id':'long','text':'z'*200}],tokenizer,length=128)
        self.assertFalse(long)

    def test_causal_model_cannot_see_future_tokens_and_ignores_padding(self):
        original=torch.tensor([[CLS,7,8,9]])
        altered=torch.tensor([[CLS,7,8,13]])
        padded=torch.tensor([[CLS,7,8,9,PAD,PAD]])
        for variant in ['classic','modern']:
            torch.manual_seed(7)
            model=CausalLM(CausalConfig(vocab_size=280,width=32,heads=4,layers=2,feedforward=64,max_length=16,dropout=0,variant=variant)).eval()
            self.assertTrue(torch.allclose(model(original)[:,:3],model(altered)[:,:3],atol=1e-6),variant)
            self.assertTrue(torch.allclose(model(original),model(padded)[:,:4],atol=1e-6),variant)
            model(original).square().mean().backward()
            self.assertTrue(torch.isfinite(model.token.weight.grad).all())
        x=torch.randn(1,2,5,8)
        self.assertTrue(torch.allclose(rotary(x)[:,:,0],x[:,:,0],atol=1e-6))
        self.assertTrue(torch.allclose(rotary(x).norm(dim=-1),x.norm(dim=-1),atol=1e-6))
        factors=rotary_factors(x.shape[-2],x.shape[-1],x.device)
        self.assertTrue(torch.equal(rotary(x),rotary(x,factors)))
        ids,labels=causal_batch([{'context':[7,SEP],'target':[8,SEP]}],'cpu')
        self.assertEqual(ids.shape,labels.shape)
        self.assertEqual(labels.tolist()[0],[-100,-100,-100,8,SEP])

    def test_reviewed_span_must_reconstruct_exact_source(self):
        original = 'Lot 50 fed; Lot 50 later'
        marked = 'Lot 50 fed; [target] later'
        self.assertEqual(position_for_marked(original, marked, 'Lot 50'), [12, 18])
        self.assertEqual(position_for_marked(original, marked, {'start': 12, 'end': 18}), [12, 18])
        self.assertIsNone(position_for_marked(original, marked, [0, 6]))
        self.assertIsNone(position_for_marked(original, '[target] fed; changed', 'Lot 50'))
        self.assertIsNone(position_for_marked(original, '[target] fed; [target] later', 'Lot 50'))

    def test_reviewed_evaluator_abstains_on_long_and_requires_target(self):
        tokenizer = DomainBPE.train(['[target] fed', 'x'], vocab_size=270)
        rows = [{'text': '[target] fed', 'completed': True},
                {'text': '[target] ' + 'x' * 300, 'completed': False}]
        ready, abstained = prepare(rows, tokenizer)
        self.assertEqual((len(ready), len(abstained)), (1, 1))
        self.assertTrue(any(ready[0]['target_mask']))
        self.assertEqual(len(ready[0]['tokens']), len(ready[0]['target_mask']))
        with self.assertRaises(ValueError):
            prepare([{'text': 'fed', 'completed': True}], tokenizer)

    def test_corpus_splits_and_context_do_not_cross_days(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            logs = root / "logs"
            logs.mkdir()
            for day, text, channel in [("2026-01-01", "Lot 50 fed", "#feeding-team"),
                                       ("2026-02-01", "LOT 50 FED", "feeding-team"),
                                       ("2026-03-01", "will feed it later", "#feeding-team"),
                                       ("2026-01-02", "normal chatter", "#yapper-committee"),
                                       ("2026-01-03", "not public", "DM")]:
                (logs / f"{day}.ndjson").write_text(json.dumps({"event": "message", "channel": channel,
                                                              "author": "tester", "content": text}) + "\n")
            out = root / "corpus"
            stats = build(logs, out, scope="ccc")
            self.assertEqual(stats["counts"]["selected_messages"], 4)
            train = [json.loads(s) for s in (out / "train.jsonl").read_text().splitlines()]
            val = (out / "validation.jsonl").read_text()
            self.assertEqual(val, "")
            self.assertEqual(len(train), 2)
            self.assertTrue(all(r["annotation"] is None for r in train))
            self.assertTrue(all(not r["context_ids"] for r in train))
            self.assertEqual(stats["counts"]["duplicates_crossing_time_splits"], 1)

    def test_archive_selects_production_and_ignores_mirror(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            active = root / "active"
            active.mkdir()
            (active / "2026-07-03.ndjson").write_text('{"event":"action"}\n')
            archive = root / "logs.tgz"
            with tarfile.open(archive, "w:gz") as tar:
                for name, data in [("logs-archive/prod/machine/2026-07/2026-07-03.ndjson", b'{"event":"message"}\n'),
                                   ("logs-archive/local-mirror/machine/2026-07/2026-07-03.ndjson", b'{"event":"action"}\n')]:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            out = root / "merged"
            collect(active, archive, out)
            self.assertIn('"message"', (out / "2026-07/2026-07-03.ndjson").read_text())
            manifest = json.loads((out / "source_manifest.json").read_text())
            self.assertEqual(manifest["nonmessage_local_files_superseded"], 1)

    def test_tokenizer_roundtrip_and_fallback(self):
        tokenizer = DomainBPE.train(["I haven't fed Lot 50", "Lot 50 will be fed"], vocab_size=290)
        for text in ["I've FED it", "hasn’t been fed 🐈", "unseen café 代码", "\n  double space\t"]:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), clean(text))
        self.assertTrue(all(i not in {PAD, CLS, SEP} for i in tokenizer.encode("fed")))

    def test_attention_ignores_padding_and_backpropagates(self):
        torch.manual_seed(4)
        model = FeedingEncoder(Config(vocab_size=280, width=32, layers=2, heads=4, feedforward=64, max_length=16, dropout=0))
        model.eval()
        short = torch.tensor([[CLS, 10, 11, SEP]])
        padded = torch.tensor([[CLS, 10, 11, SEP, PAD, PAD]])
        self.assertTrue(torch.allclose(model(short), model(padded)[:, :4], atol=1e-6))
        model.mlm(short).square().mean().backward()
        self.assertTrue(torch.isfinite(model.token.weight.grad).all())
        self.assertGreater(model.token.weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 17), dtype=torch.long))

    def test_teacher_output_cannot_invent_stations_or_dates(self):
        names = {"Lot 50"}
        self.assertEqual(validate('{"completed":[]}', names), [])
        self.assertEqual(validate('{"completed":[{"station":"Lot 50","date":"2026-11-15"}]}', names), [("Lot 50", "2026-11-15")])
        for text in ['{"completed":[{"station":"elsewhere","date":"2026-11-15"}]}',
                     '{"completed":[{"station":"Lot 50","date":"2026-02-31"}]}',
                     'Sure! {"completed":[]}', '{"completed":[],"execute":true}']:
            self.assertIsNone(validate(text, names))

    def test_family_splits_do_not_share_authored_families_or_text(self):
        data = build_cases(per_family=4)
        for left, right in [("train","validation"),("train","test"),("validation","test")]:
            self.assertFalse({r["family"] for r in data[left]} & {r["family"] for r in data[right]})
            self.assertFalse({r["text"] for r in data[left]} & {r["text"] for r in data[right]})
        self.assertTrue(all(not r["completed"] for rows in data.values() for r in rows if not r["target_present"]))

    def test_recurrent_and_convolutional_target_pooling_ignore_padding(self):
        for kind in ("bigru", "cnn", "transformer-random"):
            torch.manual_seed(5)
            model = Classifier(kind, Config(vocab_size=280,width=32,layers=2,heads=4,feedforward=64,max_length=16),pooling="target").eval()
            ids = torch.tensor([[CLS, 8, 9, SEP]])
            mask = torch.tensor([[False,True,False,False]])
            padded = torch.tensor([[CLS,8,9,SEP,PAD,PAD]])
            padded_mask = torch.tensor([[False,True,False,False,False,False]])
            self.assertTrue(torch.allclose(model(ids,mask),model(padded,padded_mask),atol=1e-6),kind)
            with self.assertRaises(ValueError):model(ids)

    def test_variable_noise_does_not_mask_special_tokens_or_force_empty_rows(self):
        ids = torch.tensor([[CLS,10,SEP,PAD]] * 64)
        noisy, labels, rates, count = variable_mask(ids, torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(noisy[:,[0,2,3]],ids[:,[0,2,3]]))
        self.assertTrue((labels[:,[0,2,3]] == -100).all())
        self.assertTrue(((rates>=.05)&(rates<=.95)).all())
        self.assertTrue((count==1).all())
        self.assertTrue(labels.eq(-100).all(1).any())

    def test_threshold_selection_rejects_all_negative_behavior(self):
        rows=[{"completed":True},{"completed":False}]
        self.assertIsNone(select_threshold(rows,[.01,.01]))

    def test_near_million_model_adds_real_capacity_and_preserves_legacy_size(self):
        small=Classifier('bigru',Config(),pooling='target',gru_hidden=96)
        large=Classifier('bigru',Config(),pooling='target',gru_hidden=153)
        self.assertEqual(sum(p.numel() for p in small.parameters()),567842)
        self.assertEqual(sum(p.numel() for p in large.parameters()),997394)
        ids=torch.tensor([[CLS,8,9,SEP]])
        target=torch.tensor([[False,True,False,False]])
        self.assertEqual(large(ids,target).shape,(1,2))

    def test_recurrent_mlm_initialization_and_transfer_match_classifier(self):
        torch.manual_seed(15)
        random_classifier=Classifier('bigru',Config(),pooling='target',gru_hidden=96)
        torch.manual_seed(15)
        pretrainer=RecurrentMLM(gru_hidden=96)
        self.assertTrue(torch.equal(random_classifier.embedding.weight,pretrainer.embedding.weight))
        for name,value in pretrainer.rnn.state_dict().items():
            self.assertTrue(torch.equal(value,random_classifier.rnn.state_dict()[name]))
        ids=torch.tensor([[CLS,259,9,SEP]])
        loss=pretrainer.mlm(ids).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(pretrainer.embedding.weight.grad).all())
        checkpoint=pretrainer.checkpoint(250)
        self.assertEqual(checkpoint['training_step'],250)
        transferred=Classifier('bigru-ccc',Config(),pooling='target',gru_hidden=96)
        transferred.embedding.load_state_dict({'weight':checkpoint['state_dict']['embedding.weight']})
        transferred.rnn.load_state_dict({k.removeprefix('rnn.'):v for k,v in checkpoint['state_dict'].items() if k.startswith('rnn.')})
        self.assertTrue(torch.equal(transferred.embedding.weight,pretrainer.embedding.weight))

    def test_real_draft_panel_rejects_holdout_overlap_and_counts_long_cases(self):
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch);training=root/'train.jsonl';heldout=root/'heldout.jsonl'
            tokenizer=DomainBPE.train(['hello world'],vocab_size=270)
            good={'message_id':'a','split':'train','review_status':'agent_reviewed_draft','completed':True,'text':'[target] fed'}
            too_long={**good,'message_id':'long','text':'[target] '+('x'*200)}
            training.write_text(json.dumps(good)+'\n'+json.dumps(too_long)+'\n')
            heldout.write_text(json.dumps({'message_id':'b','text':'[target] was fed'})+'\n')
            usable,excluded=load_agent_drafts(training,tokenizer,heldout)
            self.assertEqual((len(usable),excluded),(1,1))
            heldout.write_text(json.dumps({'message_id':'a','text':'different'})+'\n')
            with self.assertRaises(ValueError):load_agent_drafts(training,tokenizer,heldout)
            heldout.write_text(json.dumps({'message_id':'b','text':'[TARGET]   FED'})+'\n')
            with self.assertRaises(ValueError):load_agent_drafts(training,tokenizer,heldout)
            heldout.write_text('')
            training.write_text(json.dumps({**good,'completed':'false'})+'\n')
            with self.assertRaises(ValueError):load_agent_drafts(training,tokenizer,heldout)

    def test_recurrent_pretraining_requires_matching_tokenizer(self):
        import hashlib
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch);tokenizer=root/'tokenizer.json';report=root/'report.json'
            tokenizer.write_bytes(b'expected')
            report.write_text(json.dumps({'tokenizer_sha256':hashlib.sha256(b'expected').hexdigest()}))
            verify_recurrent_tokenizer(report,tokenizer)
            tokenizer.write_bytes(b'different')
            with self.assertRaises(ValueError):verify_recurrent_tokenizer(report,tokenizer)

    def test_station_marking_preserves_semantic_words_and_avoids_substrings(self):
        self.assertEqual(mark_stations('I fed Microwave but not Lot 50'), 'I fed [target] but not [other]')
        self.assertEqual(mark_stations('Microwave fed, Mike watered'), '[target] fed, [target] watered')
        self.assertEqual(mark_stations('Microwave fed and HOP will be fed tomorrow'),
                         '[target] fed and [other] will be fed tomorrow')
        self.assertIsNone(mark_stations('This microwaveable lunch is hot'))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
