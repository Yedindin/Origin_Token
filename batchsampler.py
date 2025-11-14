from torch.utils.data import Sampler
from collections import defaultdict
import random

class SceneRegisterPairSampler(Sampler):
    def __init__(self, dataset, labels, batch_size=16, num_scene=8, num_register=8, is_register_list=None):
        assert batch_size == num_scene + num_register
        self.dataset = dataset
        self.labels = labels
        self.batch_size = batch_size
        self.num_scene = num_scene
        self.num_register = num_register

        self.label_to_register_idx = defaultdict(list)
        self.label_to_scene_idx = defaultdict(list)

        for idx, (label, is_register) in enumerate(zip(labels, is_register_list)):
            if is_register:
                self.label_to_register_idx[label].append(idx)
            else:
                self.label_to_scene_idx[label].append(idx)

        self.valid_labels = [label for label in self.label_to_register_idx if label in self.label_to_scene_idx]

        # 총 샘플 수 기준 배치 개수 추정
        self.total_batches = len(self.dataset) // self.batch_size

    def __iter__(self):
        for _ in range(self.total_batches):
            batch_register = []
            batch_scene = []
            used_labels = set()

            # 1~2쌍 등록-현장 페어링
            pair_count = random.choice([1,2])
            pair_inserted = 0
            random.shuffle(self.valid_labels)

            for label in self.valid_labels:
                if pair_inserted >= pair_count:
                    break
                reg_list = self.label_to_register_idx[label]
                scene_list = self.label_to_scene_idx[label]
                if len(reg_list) > 0 and len(scene_list) > 0:
                    reg_idx = random.choice(reg_list)
                    scene_idx = random.choice(scene_list)
                    batch_register.append(reg_idx)
                    batch_scene.append(scene_idx)
                    used_labels.add(label)
                    pair_inserted += 1

            # 등록 이미지 채우기
            reg_remaining = self.num_register - len(batch_register)
            reg_candidates = [idx for label in self.label_to_register_idx if label not in used_labels
                              for idx in self.label_to_register_idx[label]]
            random.shuffle(reg_candidates)
            for idx in reg_candidates:
                label = self.labels[idx]
                if len(batch_register) >= self.num_register:
                    break
                if label not in used_labels:
                    batch_register.append(idx)
                    used_labels.add(label)

            # 현장 이미지 채우기
            scene_remaining = self.num_scene - len(batch_scene)
            scene_candidates = [idx for label in self.label_to_scene_idx if label not in used_labels
                                for idx in self.label_to_scene_idx[label]]
            random.shuffle(scene_candidates)
            for idx in scene_candidates:
                label = self.labels[idx]
                if len(batch_scene) >= self.num_scene:
                    break
                if label not in used_labels:
                    batch_scene.append(idx)
                    used_labels.add(label)

            # 완전히 채워진 경우만 반환
            if len(batch_register) == self.num_register and len(batch_scene) == self.num_scene:
                batch = batch_register + batch_scene
                random.shuffle(batch)
                yield batch

    def __len__(self):
        return self.total_batches
