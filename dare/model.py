"""UCM main model: CLIP, grounding-guided residual adapters, USCT and DDC.

The legacy parameter names are retained to load historical main checkpoints.
Alternative methods, ablation switches and parameter-sweep code are omitted.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from third_party import open_clip


class ModalitySpecificAdapter(nn.Module):
    def __init__(self, dim=512, bottleneck=64):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.gate = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        delta = self.up(F.gelu(self.down(self.norm(x))))
        return x + torch.sigmoid(self.gate) * delta


class DARE(nn.Module):
    def __init__(self, config, pretrained=None):
        super().__init__()
        self.config = dict(config)
        self.embed_dim = int(config.get('embed_dim', 512))
        if self.embed_dim != 512 or config.get('image_res', 224) != 224:
            raise ValueError('This release contains the CLIP ViT-B/32, 224px main experiment only')
        # Kept for compatibility with historical checkpoints (not used by DDC).
        self.temp = nn.Parameter(torch.tensor(0.07))
        # Training selects the standard CLIP weights. Evaluation passes None
        # because the complete user-supplied DARE checkpoint is loaded next.
        self.model = open_clip.create_model(
            'ViT-B-32', pretrained='openai' if pretrained == 'openai' else None,
            force_quick_gelu=True)
        for block in list(self.model.visual.transformer.resblocks) + list(self.model.transformer.resblocks):
            block.mmadapter = None
        if pretrained is not None and pretrained != 'openai':
            self.load_backbone(pretrained)
        width = int(config.get('usct_adapter_bottleneck', 64))
        self.usct_image_proj = ModalitySpecificAdapter(512, width)
        self.usct_text_proj = ModalitySpecificAdapter(512, width)
        self.usct_alpha_raw = nn.Parameter(torch.tensor(float(config.get('usct_alpha_init', -4.0))))
        self.usct_dustbin = nn.Parameter(torch.tensor(float(config.get('usct_dustbin_init', 3.0))))
        inv_softplus = lambda x: torch.log(torch.expm1(torch.tensor(float(x))))
        self.hadt_log_tau_i = nn.Parameter(inv_softplus(config.get('hadt_tau_i', 0.01)))
        self.hadt_log_beta_i = nn.Parameter(inv_softplus(config.get('hadt_beta_i', 0.95)))
        self.hadt_log_tau_t = nn.Parameter(inv_softplus(config.get('hadt_tau_t', 0.012)))
        self.hadt_log_beta_t = nn.Parameter(inv_softplus(config.get('hadt_beta_t', 0.70)))
        self.init_params = {name for name, _ in self.named_parameters()
                            if name.startswith(('hadt_', 'usct_'))}

    def load_backbone(self, path):
        payload = torch.load(str(Path(path)), map_location='cpu', weights_only=False)
        state = (payload.state_dict() if isinstance(payload, nn.Module)
                 else payload.get('state_dict', payload.get('model', payload)))
        state = {k.removeprefix('module.').removeprefix('model.'): v for k, v in state.items()}
        incompatible = self.model.load_state_dict(state, strict=False)
        # Removed historical adapter parameters are irrelevant. No active
        # backbone parameter may silently remain randomly initialized.
        required = [k for k in incompatible.missing_keys if not k.endswith('gate1')]
        if required:
            raise ValueError('Incomplete CLIP backbone checkpoint: ' + str(required[:10]))

    def load_grounding(self, path, image_names):
        payload = torch.load(str(path), map_location='cpu', weights_only=False)
        if payload.get('image_names') != list(image_names):
            raise ValueError('Grounding cache image_names must match first-occurrence training image order')
        fields = {'grounded_phrase_ids': ('phrase_ids', torch.long),
                  'grounded_region_masks': ('masks', torch.float32),
                  'grounded_phrase_valid': ('valid', torch.bool),
                  'grounded_confidence': ('confidence', torch.float32),
                  'grounded_background_masks': ('background', torch.bool)}
        for name, (key, dtype) in fields.items():
            self.register_buffer(name, payload[key].to(dtype=dtype), persistent=False)
        n, concepts, length = self.grounded_phrase_ids.shape
        if n != len(image_names) or length != 77 or self.grounded_region_masks.shape != (n, concepts, 49):
            raise ValueError('Grounding cache dimensions must be [images, concepts, 77/49]')

    def _hadt_image_features(self, image):
        visual = self.model.visual
        x = visual.conv1(image).reshape(image.size(0), visual.conv1.out_channels, -1).permute(0, 2, 1)
        cls = visual.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.size(0), 1, -1)
        x = torch.cat([cls, x], dim=1) + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x).permute(1, 0, 2)
        x = visual.transformer(x).permute(1, 0, 2)
        x = visual.ln_post(x)
        if visual.proj is not None:
            x = x @ visual.proj
        return F.normalize(x[:, 0], dim=-1), F.normalize(x[:, 1:], dim=-1)

    def _hadt_text_features(self, text):
        cast_dtype = self.model.transformer.get_cast_dtype()
        x = self.model.token_embedding(text).to(cast_dtype)
        x = x + self.model.positional_embedding.to(cast_dtype)
        x = self.model.transformer(x.permute(1, 0, 2), attn_mask=self.model.attn_mask)
        x = self.model.ln_final(x.permute(1, 0, 2)) @ self.model.text_projection
        eot = text.argmax(dim=-1)
        pooled = x[torch.arange(x.size(0), device=x.device), eot]
        return F.normalize(pooled, dim=-1), F.normalize(x, dim=-1)

    def get_vis_emb(self, image):
        global_feat, self.hadt_image_tokens = self._hadt_image_features(image)
        return global_feat

    def get_txt_emb(self, text):
        global_feat, self.hadt_text_tokens = self._hadt_text_features(text)
        eot = text.argmax(dim=-1)
        positions = torch.arange(text.size(1), device=text.device)[None]
        self.hadt_text_mask = text.ne(0) & positions.gt(0) & positions.lt(eot[:, None])
        self.hadt_text_ids = text
        return global_feat

    def usct_project_tokens(self, image_tokens=None, text_tokens=None):
        tokens = image_tokens if image_tokens is not None else text_tokens
        if self.config.get('usct_detach_local_tokens', True):
            tokens = tokens.detach()
        projection = self.usct_image_proj if image_tokens is not None else self.usct_text_proj
        return F.normalize(projection(tokens), dim=-1)

    def usct_fusion_alpha(self):
        return torch.sigmoid(self.usct_alpha_raw)

    def _hadt_params(self):
        return (F.softplus(self.hadt_log_tau_i).clamp_min(1e-4),
                F.softplus(self.hadt_log_beta_i),
                F.softplus(self.hadt_log_tau_t).clamp_min(1e-4),
                F.softplus(self.hadt_log_beta_t))

    def hadt_directional_scores(self, image_feat=None, text_feat=None, sim_override=None):
        sim = image_feat @ text_feat.t() if sim_override is None else sim_override
        tau_i, beta_i, tau_t, beta_t = self._hadt_params()
        z_i, z_t = sim / tau_i, sim.t() / tau_t
        return (z_i - beta_i * torch.logsumexp(z_i, dim=0, keepdim=True),
                z_t - beta_t * torch.logsumexp(z_t, dim=0, keepdim=True))

    def _usct_partial_sinkhorn(self, sim, text_mask):
        score_dtype = sim.dtype
        sim = sim.float()
        valid = text_mask.bool().expand(*sim.shape[:-2], sim.size(-1))
        n_patch, n_token = sim.shape[-2:]
        eps = float(self.config.get('usct_epsilon', 0.10))
        n_valid = valid.sum(-1).clamp_min(1).to(sim.dtype)
        total = n_valid + float(n_patch)
        log_total = total.log()
        log_mu_real = -log_total.unsqueeze(-1).expand(*sim.shape[:-2], n_patch)
        log_mu_bin = (n_valid.log() - log_total).unsqueeze(-1)
        log_mu = torch.cat([log_mu_real, log_mu_bin], dim=-1)
        log_nu_real = -log_total.unsqueeze(-1).expand_as(valid)
        log_nu_real = log_nu_real.masked_fill(~valid, -1e4)
        log_nu_bin = (sim.new_tensor(float(n_patch)).log() - log_total).unsqueeze(-1)
        log_nu = torch.cat([log_nu_real, log_nu_bin], dim=-1)
        real_logits = (sim / eps).masked_fill(~valid.unsqueeze(-2), -1e4)
        bin_logit = self.usct_dustbin.float()
        right_bin = bin_logit.expand(*sim.shape[:-2], n_patch, 1)
        bottom_real = bin_logit.expand(*sim.shape[:-2], 1, n_token)
        bottom_real = bottom_real.masked_fill(~valid.unsqueeze(-2), -1e4)
        bottom_bin = bin_logit.expand(*sim.shape[:-2], 1, 1)
        log_kernel = torch.cat([torch.cat([real_logits, right_bin], dim=-1),
                                torch.cat([bottom_real, bottom_bin], dim=-1)], dim=-2)
        log_u, log_v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
        for _ in range(int(self.config.get('usct_sinkhorn_iters', 10))):
            log_u = log_mu - torch.logsumexp(log_kernel + log_v.unsqueeze(-2), dim=-1)
            log_v = log_nu - torch.logsumexp(log_kernel + log_u.unsqueeze(-1), dim=-2)
        plan = torch.exp((log_u.unsqueeze(-1) + log_kernel + log_v.unsqueeze(-2))[..., :n_patch, :n_token])
        plan = plan.masked_fill(~valid.unsqueeze(-2), 0.0)
        transported_mass = plan.sum(dim=(-2, -1))
        max_mass = torch.minimum(n_valid, sim.new_full(n_valid.shape, float(n_patch))) / total
        coverage = transported_mass / max_mass.clamp_min(1e-8)
        score = (plan * sim).sum(dim=(-2, -1)) / transported_mass.clamp_min(1e-8)
        return score.to(score_dtype), coverage.to(score_dtype)

    def usct_pair_scores(self, image_tokens, text_tokens, text_mask):
        vi = self.usct_project_tokens(image_tokens=image_tokens)
        tt = self.usct_project_tokens(text_tokens=text_tokens)
        sim = torch.einsum('bmd,cnd->bcmn', vi, tt)
        return self._usct_partial_sinkhorn(sim, text_mask.bool().unsqueeze(0))

    @torch.no_grad()
    def usct_selected_scores(self, image_tokens, text_tokens, text_mask, image_indices, text_indices):
        sim = torch.einsum('bkmd,bknd->bkmn', image_tokens[image_indices], text_tokens[text_indices])
        score, _ = self._usct_partial_sinkhorn(sim, text_mask[text_indices])
        return score

    def forward(self, image, text, idx):
        if not hasattr(self, 'grounded_phrase_ids'):
            raise RuntimeError('Training requires a grounding cache; call load_grounding first')
        image_global, text_global = self.get_vis_emb(image), self.get_txt_emb(text)
        local, _ = self.usct_pair_scores(self.hadt_image_tokens, self.hadt_text_tokens, self.hadt_text_mask)
        fused = image_global @ text_global.t() + self.usct_fusion_alpha() * local
        scores_i, scores_t = self.hadt_directional_scores(sim_override=fused)
        positive = torch.eq(idx.view(-1, 1), idx.view(1, -1)).float()
        target_i = positive / positive.sum(1, keepdim=True).clamp_min(1.0)
        target_t = positive.t() / positive.t().sum(1, keepdim=True).clamp_min(1.0)
        retrieval_loss = 0.5 * (-(target_i * F.log_softmax(scores_i, dim=1)).sum(1).mean()
                                - (target_t * F.log_softmax(scores_t, dim=1)).sum(1).mean())
        grounding_loss = self.grounded_affinity_distillation_loss(idx)
        return retrieval_loss, grounding_loss

    def grounded_affinity_distillation_loss(self, idx):
        """Token-grounded supervision and dustbin-anchored affinity calibration."""
        phrase_ids = self.grounded_phrase_ids[idx]
        teacher = self.grounded_region_masks[idx]
        phrase_valid = self.grounded_phrase_valid[idx]
        confidence = self.grounded_confidence[idx]
        background = self.grounded_background_masks[idx]
        batch, num_phrases, seq_len = phrase_ids.shape
        image_local = self.usct_project_tokens(
            image_tokens=self.hadt_image_tokens)
        text_local = self.usct_project_tokens(
            text_tokens=self.hadt_text_tokens)
        if teacher.size(-1) != image_local.size(-2):
            raise ValueError(
                'Grounding heatmap size does not match the visual patch grid: '
                f'{teacher.size(-1)} vs {image_local.size(-2)}')
        affinity = torch.einsum('bmd,bnd->bmn', text_local, image_local)

        # A concept supervises only the lexical tokens that realize that exact
        # concept in the paired sparse caption. This avoids injecting concepts
        # harvested from sibling captions into the current pair.
        membership = torch.zeros(
            batch, num_phrases, text_local.size(1), dtype=torch.bool,
            device=phrase_ids.device)
        for b in range(batch):
            caption = self.hadt_text_ids[b]
            caption_eot = int(caption.argmax().item())
            for c in range(num_phrases):
                phrase = phrase_ids[b, c]
                phrase_eot = int(phrase.argmax().item())
                pattern = phrase[1:phrase_eot]
                if pattern.numel() == 0 or pattern.numel() > caption_eot - 1:
                    continue
                for start in range(1, caption_eot - pattern.numel() + 1):
                    if torch.equal(
                            caption[start:start + pattern.numel()], pattern):
                        membership[b, c, start:start + pattern.numel()] = True

        temperature = float(self.config.get(
            'grounded_affinity_temperature', 0.07))
        log_student = F.log_softmax(affinity.float() / temperature, dim=-1)

        teacher = teacher.float().clamp_min(0.0)
        teacher_mass = teacher.sum(-1, keepdim=True)
        teacher_prob = teacher / teacher_mass.clamp_min(1e-8)
        valid = (phrase_valid & teacher_mass.squeeze(-1).gt(
            float(self.config.get('grounded_affinity_min_mass', 1e-6))) &
            confidence.ge(float(self.config.get(
                'grounded_affinity_min_confidence', 0.20))) &
            membership.any(-1))
        per_concept_token = -torch.einsum(
            'bcn,bmn->bcm', teacher_prob, log_student)
        token_weight = membership & valid.unsqueeze(-1)
        raw = (per_concept_token * token_weight).sum() / token_weight.sum(
            ).clamp_min(1)

        # The original USCT dustbin logit is delta=zeta/epsilon, so recover
        # zeta and detach it before using it as an affinity-space anchor.
        zeta = (float(self.config.get('usct_epsilon', 0.10)) *
                self.usct_dustbin.float()).detach()
        margin = float(self.config.get('grounded_calibration_margin', 0.05))
        positive = teacher.ge(float(self.config.get(
            'grounded_calibration_positive_threshold', 0.15)))
        negative = (teacher.le(float(self.config.get(
            'grounded_calibration_negative_threshold', 0.01))) & background)
        cal_valid = valid & positive.any(-1) & negative.any(-1)
        pos_count = positive.sum(-1).clamp_min(1).float()
        neg_count = negative.sum(-1).clamp_min(1).float()
        expanded_affinity = affinity[:, None]
        positive_loss = (
            F.relu(zeta + margin - expanded_affinity) * positive[:, :, None]
        ).sum(-1) / pos_count[:, :, None]
        negative_loss = (
            F.relu(expanded_affinity - (zeta - margin)) * negative[:, :, None]
        ).sum(-1) / neg_count[:, :, None]
        cal_token_weight = membership & cal_valid.unsqueeze(-1)
        raw_calibration = (
            (positive_loss + negative_loss) * cal_token_weight
        ).sum() / cal_token_weight.sum().clamp_min(1)

        with torch.no_grad():
            student_prob = log_student.exp()
            expected = torch.einsum('bcn,bmn->bcm', teacher_prob, affinity.float())
            pos_affinity = (expanded_affinity * positive[:, :, None]).sum(-1) / pos_count[:, :, None]
            neg_affinity = (expanded_affinity * negative[:, :, None]).sum(-1) / neg_count[:, :, None]
            self.grounded_affinity_last_stats = {
                'raw_loss': raw.detach(),
                'valid_phrases': valid.float().sum(-1).mean().detach(),
                'valid_tokens': token_weight.float().sum(-1).sum(-1).mean().detach(),
                'calibration_loss': raw_calibration.detach(),
                'valid_calibration': cal_valid.float().sum(-1).mean().detach(),
                'teacher_entropy': (-(teacher_prob.clamp_min(1e-8).log() *
                                     teacher_prob).sum(-1) * valid).sum() /
                                   valid.sum().clamp_min(1),
                'student_entropy': ((-(student_prob.clamp_min(1e-8).log() *
                                     student_prob).sum(-1))[:, None, :].expand(
                                         -1, num_phrases, -1) *
                                     token_weight).sum() /
                                   token_weight.sum().clamp_min(1),
                'expected_affinity': (expected * token_weight).sum() /
                                     token_weight.sum().clamp_min(1),
                'positive_affinity': (pos_affinity * cal_token_weight).sum() /
                                     cal_token_weight.sum().clamp_min(1),
                'negative_affinity': (neg_affinity * cal_token_weight).sum() /
                                     cal_token_weight.sum().clamp_min(1),
            }
        return float(self.config.get('local_supervision_weight', 0.4)) * (
            raw + raw_calibration)
