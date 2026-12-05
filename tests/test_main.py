"""CPU regression checks for the released main code; no dataset/weights needed."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dare.config import load_config
from dare.data import MixSampler, UCMTrain, UCMEval, pre_caption
from dare.engine import fuse_local_scores, retrieval_metrics
from dare.model import DARE, ModalitySpecificAdapter
from dare.optim import build_optimizer, build_scheduler
from third_party.open_clip.tokenizer import tokenize

torch.set_num_threads(4)


@pytest.fixture
def heads():
    torch.manual_seed(3)
    config = load_config(Path(__file__).parents[1] / 'configs/ucm.yaml')
    model = DARE.__new__(DARE)
    nn.Module.__init__(model)
    model.config = config
    model.temp = nn.Parameter(torch.tensor(.07))
    model.usct_image_proj = ModalitySpecificAdapter(512, 64)
    model.usct_text_proj = ModalitySpecificAdapter(512, 64)
    model.usct_alpha_raw = nn.Parameter(torch.tensor(-4.))
    model.usct_dustbin = nn.Parameter(torch.tensor(3.))
    for key, value in (('tau_i', .01), ('beta_i', .95), ('tau_t', .012), ('beta_t', .7)):
        model.register_parameter('hadt_log_' + key, nn.Parameter(torch.log(torch.expm1(torch.tensor(value)))))
    model.init_params = {name for name, _ in model.named_parameters() if name.startswith(('usct_', 'hadt_'))}
    return model


def test_tokenizer_and_preprocessing():
    ids = tokenize(['a red building near a road'])
    assert ids.shape == (1, 77)
    assert int(ids[0, 0]) == 49406 and int(ids[0].max()) == 49407
    assert pre_caption('A Red-Building, near/a road!') == 'a red building near a road'


def test_mix3_identities_and_reproducibility():
    class Dataset:
        ann = [{'image_id': i, 'caption': str(c)} for i in range(40) for c in range(5)]
        def __len__(self):
            return len(self.ann)
    dataset = Dataset()
    sampler = MixSampler(dataset, 32, 3, 3)
    first = list(sampler)
    assert first == list(sampler) and len(first) == 192
    for start in range(0, len(first), 32):
        counts = {}
        for i in first[start:start + 32]:
            identity = dataset.ann[i]['image_id']
            counts[identity] = counts.get(identity, 0) + 1
        assert sorted(counts.values()) == [1] * 26 + [2] * 3
    sampler.set_epoch(1)
    assert list(sampler) != first


def test_ucm_annotation_order(tmp_path):
    rows = [{'image': f'images/{i}.tif', 'image_id': str(i), 'caption': f'house number {c}'}
            for i in range(3) for c in range(5)]
    train = tmp_path / 'train.json'
    train.write_text(json.dumps(rows))
    dataset = UCMTrain(train, tmp_path)
    assert dataset.image_names == ['images/0.tif', 'images/1.tif', 'images/2.tif']
    test = tmp_path / 'test.json'
    test.write_text(json.dumps([{'image': 'one.tif', 'caption': ['A house.', 'A road.']}]))
    evaluation = UCMEval(test, tmp_path)
    assert evaluation.text == ['a house', 'a road']
    assert evaluation.txt2img == {0: 0, 1: 0} and evaluation.img2txt == {0: [0, 1]}


def test_ddc_formula_and_gradients(heads):
    sim = torch.randn(4, 5, requires_grad=True) * .01
    ti, bi, tt, bt = heads._hadt_params()
    si, st = heads.hadt_directional_scores(sim_override=sim)
    assert torch.equal(si, sim / ti - bi * torch.logsumexp(sim / ti, dim=0, keepdim=True))
    assert torch.equal(st, sim.T / tt - bt * torch.logsumexp(sim.T / tt, dim=0, keepdim=True))
    (si.square().mean() + st.square().mean()).backward()
    assert heads.hadt_log_tau_i.grad is not None and heads.hadt_log_beta_t.grad is not None


def test_partial_ot_masking_and_backward(heads):
    sim = torch.randn(2, 3, 49, 77, requires_grad=True)
    mask = torch.zeros(3, 77, dtype=torch.bool)
    mask[:, 1:7] = True
    score, coverage = heads._usct_partial_sinkhorn(sim, mask[None])
    assert score.shape == coverage.shape == (2, 3)
    assert torch.isfinite(score).all() and torch.isfinite(coverage).all()
    altered = sim.detach().clone()
    altered[..., 7:] = 1000
    changed, _ = heads._usct_partial_sinkhorn(altered, mask[None])
    assert torch.equal(score.detach(), changed)
    score.sum().backward()
    assert torch.isfinite(sim.grad).all() and heads.usct_dustbin.grad is not None


def test_projection_detaches_backbone_not_adapters(heads):
    local = torch.randn(2, 49, 512, requires_grad=True)
    projected = heads.usct_project_tokens(image_tokens=local)
    projected.sum().backward()
    assert local.grad is None
    assert heads.usct_image_proj.up.weight.grad is not None


def test_grounding_requires_caption_correspondence(heads):
    heads.hadt_image_tokens = F.normalize(torch.randn(2, 49, 512), dim=-1)
    heads.hadt_text_tokens = F.normalize(torch.randn(2, 77, 512), dim=-1)
    heads.hadt_text_ids = tokenize(['a building beside a road', 'a building beside a road'])
    phrases = tokenize(['building', 'tree'])[None].expand(2, -1, -1)
    heads.register_buffer('grounded_phrase_ids', phrases, persistent=False)
    masks = torch.zeros(2, 2, 49)
    masks[:, :, :4] = .5
    heads.register_buffer('grounded_region_masks', masks, persistent=False)
    heads.register_buffer('grounded_phrase_valid', torch.ones(2, 2, dtype=torch.bool), persistent=False)
    heads.register_buffer('grounded_confidence', torch.ones(2, 2), persistent=False)
    heads.register_buffer('grounded_background_masks', masks == 0, persistent=False)
    loss = heads.grounded_affinity_distillation_loss(torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    stats = heads.grounded_affinity_last_stats
    torch.testing.assert_close(loss.detach(), .4 * (stats['raw_loss'] + stats['calibration_loss']))
    # Tree is absent from the current caption and must not supervise any token.
    assert float(heads.grounded_affinity_last_stats['valid_phrases']) == 1.
    loss.backward()
    assert heads.usct_image_proj.up.weight.grad is not None


def test_reranking_union_is_not_double_added():
    class Model:
        def usct_fusion_alpha(self):
            return torch.tensor(.5)
        def usct_selected_scores(self, images, texts, masks, image_ids, text_ids):
            return torch.ones_like(image_ids, dtype=torch.float32)
    images, texts = torch.randn(3, 4), torch.randn(6, 4)
    config = {'usct_rerank_topk': 2, 'usct_rerank_chunk': 2}
    base = images @ texts.T
    result = fuse_local_scores(Model(), images, texts, torch.empty(0), torch.empty(0), torch.empty(0), config)
    expected = base.clone()
    selected = torch.zeros_like(base, dtype=torch.bool)
    selected.scatter_(1, base.topk(2, dim=1).indices, True)
    rows = base.T.topk(2, dim=1).indices
    selected[rows, torch.arange(6)[:, None].expand_as(rows)] = True
    expected[selected] += .5
    assert torch.equal(result, expected)


def test_optimizer_uses_paper_learning_rate(heads):
    optimizer = build_optimizer(heads, heads.config)
    group = next(g for g in optimizer.param_groups if any(p is heads.hadt_log_beta_i for p in g['params']))
    assert group['lr'] == pytest.approx(2e-6)
    assert all(g['lr'] == pytest.approx(2e-6) for g in optimizer.param_groups)
    assert group['weight_decay'] == .04
    scheduler = build_scheduler(optimizer, heads.config, 8400)
    assert optimizer.param_groups[0]['lr'] == 0.
    # Exercise the ordinary post-optimizer schedule path at its final step.
    total_steps = heads.config['epochs'] * ((8400 + heads.config['batch_size_train'] - 1) // heads.config['batch_size_train'])
    scheduler.last_epoch = total_steps - 1
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]['lr'] == 0.


def test_retrieval_metrics():
    scores = np.array([[1., .9, 0., -.1], [0., -.1, 1., .9]])
    result = retrieval_metrics(scores, scores.T, {0: 0, 1: 0, 2: 1, 3: 1}, {0: [0, 1], 1: [2, 3]})
    assert all(x == 100. for x in result.values())


def test_config_matches_paper():
    config = load_config(Path(__file__).parents[1] / 'configs/ucm.yaml')
    assert config['pretrained'] == 'openai'
    assert config['epochs'] == 20
    assert config['optimizer']['lr'] == pytest.approx(2e-6)
    assert config['optimizer']['lr_mult'] == 1
    assert config['grounded_affinity_min_confidence'] == .20
    assert config['usct_epsilon'] == .10
    assert config['local_supervision_weight'] == .4
    assert 'grounded_affinity_loss_weight' not in config
    assert 'grounded_calibration_loss_weight' not in config


@pytest.mark.parametrize('scripted', [False, True])
def test_local_checkpoint_state_formats(tmp_path, scripted):
    # Exercise the checkpoint reader only; the actual CLIP backbone is tested
    # below. All generated fixture weights stay in pytest's temporary folder.
    source = nn.Linear(2, 2)
    path = tmp_path / 'weights.pt'
    if scripted:
        torch.jit.trace(source, torch.randn(1, 2)).save(str(path))
    else:
        torch.save(source.state_dict(), path)
    wrapper = DARE.__new__(DARE)
    nn.Module.__init__(wrapper)
    wrapper.model = nn.Linear(2, 2)
    wrapper.load_backbone(path)
    for key, value in source.state_dict().items():
        assert torch.equal(value, wrapper.model.state_dict()[key])


@pytest.mark.slow
def test_real_vit_b32_feature_shapes(monkeypatch):
    # Actual 12-layer ViT-B/32 + text transformer, not a small stand-in.
    config = load_config(Path(__file__).parents[1] / 'configs/ucm.yaml')
    original_factory = __import__('third_party.open_clip', fromlist=['create_model']).create_model
    calls = []

    def factory_without_download(name, pretrained=None, **kwargs):
        calls.append((name, pretrained))
        # Verify the requested standard pretrained tag without downloading
        # weights in a unit test; still instantiate the actual full backbone.
        return original_factory(name, pretrained=None, **kwargs)

    monkeypatch.setattr('dare.model.open_clip.create_model', factory_without_download)
    model = DARE(config, pretrained=config['pretrained']).eval()
    assert calls == [('ViT-B-32', 'openai')]
    with torch.no_grad():
        image = model.get_vis_emb(torch.randn(1, 3, 224, 224))
        text = model.get_txt_emb(tokenize(['a red building near a road']))
    assert image.shape == text.shape == (1, 512)
    assert model.hadt_image_tokens.shape == (1, 49, 512)
    assert model.hadt_text_tokens.shape == (1, 77, 512)
    assert not model.hadt_text_mask[0, 0]
    assert torch.isfinite(image).all() and torch.isfinite(text).all()
    assert all(b.mmadapter is None for b in model.model.visual.transformer.resblocks)
