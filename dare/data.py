"""UCM annotations, historical augmentations and the main Mix-3 sampler."""
import json
from pathlib import Path
import random
import re

from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .randaugment import RandomAugment

ImageFile.LOAD_TRUNCATED_IMAGES = True


def pre_caption(caption, max_words=30):
    caption = re.sub(r"([,.'!?\"()*#:;~])", '', caption.lower())
    caption = caption.replace('-', ' ').replace('/', ' ').replace('<person>', 'person')
    caption = re.sub(r'\s{2,}', ' ', caption).rstrip('\n').strip(' ')
    caption = ' '.join(caption.split(' ')[:max_words])
    if not caption:
        raise ValueError('Caption is empty after preprocessing')
    return caption


def image_transform(training):
    normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                     (0.26862954, 0.26130258, 0.27577711))
    if training:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            RandomAugment(2, 7, isPIL=True, augs=['Identity', 'AutoContrast', 'Equalize', 'Brightness',
                'Sharpness', 'ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate']),
            transforms.ToTensor(), normalize])
    return transforms.Compose([transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
                               transforms.ToTensor(), normalize])


class UCMTrain(Dataset):
    def __init__(self, annotation, image_root, max_words=30):
        self.ann = json.loads(Path(annotation).read_text(encoding='utf-8'))
        self.image_root = Path(image_root)
        self.transform = image_transform(True)
        self.max_words = max_words
        self.img_ids, self.image_names = {}, []
        for row in self.ann:
            if not isinstance(row['caption'], str):
                raise ValueError('Training JSON must have one caption string per row')
            identity = row['image_id']
            if identity not in self.img_ids:
                self.img_ids[identity] = len(self.img_ids)
                self.image_names.append(row['image'])
            elif self.image_names[self.img_ids[identity]] != row['image']:
                raise ValueError('One image_id refers to multiple images')

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, index):
        row = self.ann[index]
        with Image.open(self.image_root / row['image']) as image:
            pixels = self.transform(image.convert('RGB'))
        return pixels, pre_caption(row['caption'], self.max_words), self.img_ids[row['image_id']]


class UCMEval(Dataset):
    def __init__(self, annotation, image_root, max_words=30):
        self.ann = json.loads(Path(annotation).read_text(encoding='utf-8'))
        self.image_root = Path(image_root)
        self.transform = image_transform(False)
        self.image, self.text, self.txt2img, self.img2txt = [], [], {}, {}
        for i, row in enumerate(self.ann):
            if not isinstance(row['caption'], list) or not row['caption']:
                raise ValueError('Test JSON must have a nonempty caption list per image')
            self.image.append(row['image'])
            self.img2txt[i] = []
            for caption in row['caption']:
                j = len(self.text)
                self.text.append(pre_caption(caption, max_words))
                self.txt2img[j] = i
                self.img2txt[i].append(j)

    def __len__(self):
        return len(self.image)

    def __getitem__(self, index):
        with Image.open(self.image_root / self.image[index]) as image:
            return self.transform(image.convert('RGB')), index


class MixSampler(Sampler):
    """Exactly Z two-caption identities plus B-2Z singleton identities per batch.

    Same image order, Python RNG, caption pools and drop-last behavior as the
    original main experiment. An epoch samples identities across batches; it
    is not a permutation of all annotation rows.
    """
    def __init__(self, dataset, batch_size=32, paired_images=3, seed=3):
        self.dataset, self.batch_size = dataset, int(batch_size)
        self.paired_images, self.seed, self.epoch = int(paired_images), int(seed), 0
        if not 0 <= self.paired_images <= self.batch_size // 2:
            raise ValueError('Invalid number of paired image identities')
        self.pools = {}
        for index, row in enumerate(dataset.ann):
            self.pools.setdefault(row['image_id'], []).append(index)
        self.image_ids = list(self.pools)
        self.groups = self.batch_size - self.paired_images
        if len(self.image_ids) < self.groups or min(map(len, self.pools.values())) < 2:
            raise ValueError('Mix sampler requires enough identities and at least two captions per image')
        self.batches = len(dataset) // self.batch_size

    def __len__(self):
        return self.batches * self.batch_size

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        pools, offsets = {}, {}
        for identity, indices in self.pools.items():
            pools[identity] = list(indices)
            rng.shuffle(pools[identity])
            offsets[identity] = 0

        def next_captions(identity, count):
            selected = []
            while len(selected) < count:
                pool, offset = pools[identity], offsets[identity]
                if offset == len(pool):
                    rng.shuffle(pool)
                    offset = 0
                take = min(count - len(selected), len(pool) - offset)
                selected.extend(pool[offset:offset + take])
                offsets[identity] = offset + take
            return selected

        indices = []
        for _ in range(self.batches):
            identities = rng.sample(self.image_ids, self.groups)
            batch = []
            for identity in identities[:self.paired_images]:
                batch.extend(next_captions(identity, 2))
            for identity in identities[self.paired_images:]:
                batch.extend(next_captions(identity, 1))
            rng.shuffle(batch)
            indices.extend(batch)
        return iter(indices)
