"""Main training and exact bidirectional Top-64-union inference."""
import numpy as np
import torch
from tqdm import tqdm

from third_party.open_clip.tokenizer import tokenize


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    sums = np.zeros(2, dtype=np.float64)
    for pixels, captions, identity in tqdm(loader, desc='Train', leave=False):
        pixels = pixels.to(device, non_blocking=True)
        identity = identity.to(device, non_blocking=True)
        text = tokenize(list(captions)).to(device)
        retrieval, grounding = model(pixels, text, identity)
        loss = retrieval + grounding
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite main training objective')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        sums += [float(retrieval.detach()), float(grounding.detach())]
    return dict(zip(('retrieval_loss', 'weighted_grounding_loss'), (sums / max(len(loader), 1)).tolist()))


@torch.no_grad()
def fuse_local_scores(model, image_global, text_global, image_local, text_local, masks, config):
    base = image_global @ text_global.t()
    fused = base.clone()
    top_text = min(int(config['usct_rerank_topk']), text_global.size(0))
    top_image = min(int(config['usct_rerank_topk']), image_global.size(0))
    chunk = int(config['usct_rerank_chunk'])
    alpha = model.usct_fusion_alpha()
    for start in range(0, image_global.size(0), chunk):
        stop = min(start + chunk, image_global.size(0))
        rows = torch.arange(start, stop, device=base.device)
        columns = base[start:stop].topk(top_text, dim=1).indices
        image_ids = rows[:, None].expand_as(columns)
        local = model.usct_selected_scores(image_local, text_local, masks, image_ids, columns)
        fused[image_ids, columns] = base[image_ids, columns] + alpha * local
    for start in range(0, text_global.size(0), chunk):
        stop = min(start + chunk, text_global.size(0))
        columns = torch.arange(start, stop, device=base.device)
        rows = base[:, start:stop].t().topk(top_image, dim=1).indices
        text_ids = columns[:, None].expand_as(rows)
        local = model.usct_selected_scores(image_local, text_local, masks, rows, text_ids)
        # Intersection pairs are overwritten, never added twice.
        fused[rows, text_ids] = base[rows, text_ids] + alpha * local
    return fused


@torch.no_grad()
def evaluate(model, loader, config, device):
    model.eval()
    image_global, image_local, text_global, text_local, masks = [], [], [], [], []
    for pixels, _ in tqdm(loader, desc='Image features', leave=False):
        image_global.append(model.get_vis_emb(pixels.to(device)))
        image_local.append(model.usct_project_tokens(image_tokens=model.hadt_image_tokens))
    texts = loader.dataset.text
    text_batch = int(config['batch_size_test_text'])
    for start in range(0, len(texts), text_batch):
        ids = tokenize(texts[start:start + text_batch]).to(device)
        text_global.append(model.get_txt_emb(ids))
        text_local.append(model.usct_project_tokens(text_tokens=model.hadt_text_tokens))
        masks.append(model.hadt_text_mask.bool())
    fused = fuse_local_scores(model, torch.cat(image_global), torch.cat(text_global),
        torch.cat(image_local), torch.cat(text_local), torch.cat(masks), config)
    scores_i, scores_t = model.hadt_directional_scores(sim_override=fused)
    si, st = scores_i.cpu().numpy(), scores_t.cpu().numpy()
    return retrieval_metrics(si, st, loader.dataset.txt2img, loader.dataset.img2txt), si, st


def retrieval_metrics(scores_i, scores_t, txt2img, img2txt):
    image_ranks = np.zeros(len(scores_i), dtype=np.int64)
    text_ranks = np.zeros(len(scores_t), dtype=np.int64)
    for i, values in enumerate(scores_i):
        order = np.empty(len(values), dtype=np.int64)
        order[np.argsort(values)[::-1]] = np.arange(len(values))
        image_ranks[i] = min(order[int(j)] for j in img2txt[i])
    for j, values in enumerate(scores_t):
        order = np.empty(len(values), dtype=np.int64)
        order[np.argsort(values)[::-1]] = np.arange(len(values))
        text_ranks[j] = order[int(txt2img[j])]
    keys = ('txt_r1', 'txt_r5', 'txt_r10', 'img_r1', 'img_r5', 'img_r10')
    values = [100 * float((ranks < k).mean()) for ranks in (image_ranks, text_ranks) for k in (1, 5, 10)]
    result = {k: round(v, 2) for k, v in zip(keys, values)}
    # Historical selection used the two-decimal mR written by itm_eval.
    result['r_mean'] = round(float(np.mean(values)), 2)
    return result
